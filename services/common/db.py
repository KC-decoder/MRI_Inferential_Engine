"""Persistent job / study / review store on SQLite (WAL).

SQLite is sufficient for a single-host deployment with a handful of workers and
survives process/container restarts.  All state transitions go through
`transition()` which also appends to `job_events` (audit log).
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

JOB_STATES = ["QUEUED", "VALIDATING", "PREPROCESSING", "INFERENCING", "POSTPROCESSING", "MEASURING",
              "EXPORTING", "REVIEW_REQUIRED", "COMPLETED", "FAILED", "CANCELLED"]
ACTIVE_STATES = ["VALIDATING", "PREPROCESSING", "INFERENCING", "POSTPROCESSING", "MEASURING", "EXPORTING"]
TERMINAL_STATES = ["REVIEW_REQUIRED", "COMPLETED", "FAILED", "CANCELLED"]
REVIEW_STATES = ["PENDING_REVIEW", "APPROVED", "CORRECTION_REQUIRED", "CORRECTED", "REJECTED"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS studies (
  study_id TEXT PRIMARY KEY, study_uid TEXT, source_format TEXT NOT NULL, orthanc_study_id TEXT,
  series TEXT NOT NULL, created_at REAL NOT NULL, meta TEXT);
CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT PRIMARY KEY, model_id TEXT NOT NULL, study_id TEXT NOT NULL, status TEXT NOT NULL,
  params TEXT NOT NULL, dedup_key TEXT NOT NULL, priority INTEGER DEFAULT 0, attempts INTEGER DEFAULT 0,
  max_attempts INTEGER DEFAULT 2, timeout_s REAL, created_at REAL NOT NULL, updated_at REAL NOT NULL,
  started_at REAL, finished_at REAL, heartbeat_at REAL, worker_id TEXT, cancel_requested INTEGER DEFAULT 0,
  error TEXT, result TEXT, provenance TEXT, warnings TEXT);
CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(status, model_id, priority, created_at);
CREATE INDEX IF NOT EXISTS jobs_dedup ON jobs(dedup_key);
CREATE TABLE IF NOT EXISTS job_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL, ts REAL NOT NULL, status TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS reviews (
  review_id TEXT PRIMARY KEY, study_id TEXT NOT NULL, job_id TEXT NOT NULL, version INTEGER NOT NULL,
  status TEXT NOT NULL, reviewer TEXT, comment TEXT, created_at REAL NOT NULL,
  segmentation_path TEXT, segmentation_sha256 TEXT, measurements TEXT, dicom_seg TEXT, parent_review_id TEXT);
CREATE INDEX IF NOT EXISTS reviews_study ON reviews(study_id, job_id, version);
CREATE TABLE IF NOT EXISTS workers (
  worker_id TEXT PRIMARY KEY, model_id TEXT NOT NULL, device TEXT, started_at REAL, last_seen REAL, info TEXT);
"""


def db_path() -> str:
    return os.environ.get("PLATFORM_DB", str(Path(os.environ.get("DATA_DIR", "data")) / "platform.db"))


def connect(path: str | None = None) -> sqlite3.Connection:
    path = path or db_path()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path, timeout=30, isolation_level=None, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA busy_timeout=30000")
    c.executescript(SCHEMA)
    return c


@contextmanager
def tx(c: sqlite3.Connection):
    c.execute("BEGIN IMMEDIATE")
    try:
        yield c
        c.execute("COMMIT")
    except BaseException:
        c.execute("ROLLBACK")
        raise


def _row(r):
    if r is None:
        return None
    d = dict(r)
    for k in ("params", "error", "result", "provenance", "warnings", "series", "meta", "measurements", "dicom_seg"):
        if k in d and isinstance(d[k], str):
            try:
                d[k] = json.loads(d[k])
            except json.JSONDecodeError:
                pass
    return d


def event(c, job_id, status, message=""):
    c.execute("INSERT INTO job_events(job_id, ts, status, message) VALUES (?,?,?,?)", (job_id, time.time(), status, message))


# ----------------------------------------------------------------------------- studies
def add_study(c, study_id, source_format, series, study_uid=None, orthanc_study_id=None, meta=None):
    with tx(c):
        c.execute("INSERT OR REPLACE INTO studies VALUES (?,?,?,?,?,?,?)",
                  (study_id, study_uid, source_format, orthanc_study_id, json.dumps(series), time.time(), json.dumps(meta or {})))
    return get_study(c, study_id)


def get_study(c, study_id):
    return _row(c.execute("SELECT * FROM studies WHERE study_id=?", (study_id,)).fetchone())


def list_studies(c):
    return [_row(r) for r in c.execute("SELECT * FROM studies ORDER BY created_at DESC")]


# ----------------------------------------------------------------------------- jobs
def create_job(c, model_id, study_id, params, dedup_key, timeout_s, max_attempts, priority=0, force=False):
    with tx(c):
        if not force:
            r = c.execute("SELECT * FROM jobs WHERE dedup_key=? AND status NOT IN ('FAILED','CANCELLED') "
                          "ORDER BY created_at DESC LIMIT 1", (dedup_key,)).fetchone()
            if r is not None:
                return _row(r), True
        job_id = uuid.uuid4().hex
        now = time.time()
        c.execute("INSERT INTO jobs(job_id, model_id, study_id, status, params, dedup_key, priority, max_attempts, "
                  "timeout_s, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (job_id, model_id, study_id, "QUEUED", json.dumps(params), dedup_key, priority, max_attempts,
                   timeout_s, now, now))
        event(c, job_id, "QUEUED", "created")
    return get_job(c, job_id), False


def get_job(c, job_id):
    return _row(c.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone())


def list_jobs(c, study_id=None, limit=200):
    if study_id:
        rows = c.execute("SELECT * FROM jobs WHERE study_id=? ORDER BY created_at DESC LIMIT ?", (study_id, limit))
    else:
        rows = c.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))
    return [_row(r) for r in rows]


def job_events(c, job_id):
    return [dict(r) for r in c.execute("SELECT ts, status, message FROM job_events WHERE job_id=? ORDER BY id", (job_id,))]


def claim_job(c, model_id, worker_id):
    with tx(c):
        r = c.execute("SELECT job_id FROM jobs WHERE status='QUEUED' AND model_id=? AND cancel_requested=0 "
                      "ORDER BY priority DESC, created_at LIMIT 1", (model_id,)).fetchone()
        if r is None:
            return None
        now = time.time()
        c.execute("UPDATE jobs SET status='VALIDATING', worker_id=?, attempts=attempts+1, started_at=?, "
                  "heartbeat_at=?, updated_at=?, error=NULL WHERE job_id=? AND status='QUEUED'",
                  (worker_id, now, now, now, r["job_id"]))
        event(c, r["job_id"], "VALIDATING", f"claimed by {worker_id}")
    return get_job(c, r["job_id"])


def transition(c, job_id, status, message="", **fields):
    assert status in JOB_STATES, status
    now = time.time()
    sets = ["status=?", "updated_at=?"]
    vals = [status, now]
    if status in TERMINAL_STATES:
        sets.append("finished_at=?")
        vals.append(now)
    for k, v in fields.items():
        sets.append(f"{k}=?")
        vals.append(json.dumps(v) if isinstance(v, (dict, list)) else v)
    with tx(c):
        c.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE job_id=?", (*vals, job_id))
        event(c, job_id, status, message)

def update_job_evidence(
    c,
    job_id,
    result,
    provenance,
    message="job evidence updated",
):
    """Update result/provenance without changing the job workflow state."""
    with tx(c):
        current = c.execute(
            "SELECT status FROM jobs WHERE job_id=?",
            (job_id,),
        ).fetchone()
        if current is None:
            raise KeyError(f"job {job_id!r} not found")

        c.execute(
            "UPDATE jobs SET result=?, provenance=?, updated_at=? "
            "WHERE job_id=?",
            (
                json.dumps(result),
                json.dumps(provenance),
                time.time(),
                job_id,
            ),
        )
        event(c, job_id, current["status"], message)

def heartbeat(c, job_id):
    c.execute("UPDATE jobs SET heartbeat_at=? WHERE job_id=?", (time.time(), job_id))


def request_cancel(c, job_id):
    with tx(c):
        j = c.execute("SELECT status FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if j is None:
            return None
        if j["status"] == "QUEUED":
            c.execute("UPDATE jobs SET status='CANCELLED', cancel_requested=1, updated_at=?, finished_at=? WHERE job_id=?",
                      (time.time(), time.time(), job_id))
            event(c, job_id, "CANCELLED", "cancelled while queued")
        elif j["status"] in ACTIVE_STATES:
            c.execute("UPDATE jobs SET cancel_requested=1, updated_at=? WHERE job_id=?", (time.time(), job_id))
            event(c, job_id, j["status"], "cancel requested")
    return get_job(c, job_id)


def recover_stale(c, stale_after_s=90.0, model_id=None):
    """Requeue (or fail) jobs whose worker stopped heartbeating (crash/restart)."""
    cutoff = time.time() - stale_after_s
    q = f"SELECT * FROM jobs WHERE status IN ({','.join('?' * len(ACTIVE_STATES))}) AND heartbeat_at < ?"
    args = [*ACTIVE_STATES, cutoff]
    if model_id:
        q += " AND model_id=?"
        args.append(model_id)
    out = []
    with tx(c):
        for r in c.execute(q, args).fetchall():
            if r["cancel_requested"]:
                new, msg = "CANCELLED", "worker lost after cancel request"
            elif r["attempts"] < r["max_attempts"]:
                new, msg = "QUEUED", f"requeued: worker {r['worker_id']} stopped heartbeating"
            else:
                new, msg = "FAILED", "worker lost; max attempts reached"
            fin = time.time() if new != "QUEUED" else None
            err = json.dumps({"code": "WORKER_LOST", "message": msg}) if new == "FAILED" else r["error"]
            c.execute("UPDATE jobs SET status=?, updated_at=?, finished_at=?, worker_id=NULL, error=? WHERE job_id=?",
                      (new, time.time(), fin, err, r["job_id"]))
            event(c, r["job_id"], new, msg)
            out.append((r["job_id"], new))
    return out


def status_counts(c):
    return {r["status"]: r["n"] for r in c.execute("SELECT status, COUNT(*) n FROM jobs GROUP BY status")}


# ----------------------------------------------------------------------------- reviews
def add_review(c, study_id, job_id, status, reviewer=None, comment=None, segmentation_path=None,
               segmentation_sha256=None, measurements=None, dicom_seg=None):
    assert status in REVIEW_STATES, status
    with tx(c):
        prev = c.execute("SELECT review_id, version FROM reviews WHERE job_id=? ORDER BY version DESC LIMIT 1",
                         (job_id,)).fetchone()
        version = (prev["version"] + 1) if prev else 0
        rid = uuid.uuid4().hex
        c.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (rid, study_id, job_id, version, status, reviewer, comment, time.time(), segmentation_path,
                   segmentation_sha256, json.dumps(measurements) if measurements is not None else None,
                   json.dumps(dicom_seg) if dicom_seg is not None else None, prev["review_id"] if prev else None))
    return _row(c.execute("SELECT * FROM reviews WHERE review_id=?", (rid,)).fetchone())


def list_reviews(c, study_id):
    return [_row(r) for r in c.execute("SELECT * FROM reviews WHERE study_id=? ORDER BY job_id, version", (study_id,))]


def latest_review(c, job_id):
    return _row(c.execute("SELECT * FROM reviews WHERE job_id=? ORDER BY version DESC LIMIT 1", (job_id,)).fetchone())


# ----------------------------------------------------------------------------- workers
def worker_seen(c, worker_id, model_id, device=None, info=None, started=False):
    now = time.time()
    if started:
        c.execute("INSERT OR REPLACE INTO workers VALUES (?,?,?,?,?,?)",
                  (worker_id, model_id, device, now, now, json.dumps(info or {})))
    else:
        c.execute("UPDATE workers SET last_seen=? WHERE worker_id=?", (now, worker_id))


def live_workers(c, max_age_s=30.0):
    cutoff = time.time() - max_age_s
    return [dict(r) for r in c.execute("SELECT worker_id, model_id, device, started_at, last_seen FROM workers "
                                       "WHERE last_seen >= ? ORDER BY model_id", (cutoff,))]
