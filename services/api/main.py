"""FastAPI inference & review API.

Inference is asynchronous: POST /inference/jobs persists a job in SQLite; GPU
workers (services/workers/worker.py) claim and execute it.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from models.registry import config_hash, list_models, load_config
from services.common import db
from services.common.logging_setup import setup_logging
from services.common.orthanc import Orthanc
from services.ingestion.dicom_intake import (
    DicomIntakeError,
    extract_dicom_zip,
    inspect_dicom_study,
)
from services.ingestion.volume import GeometryError, load_nifti, sha256_array, sha256_file
from services.measurements.measure import MEASUREMENT_ALGORITHM_VERSION, measure_labelmap
from services.common.mlflow_tracking import tracking_allows_promotion
from services.common.governed_datasets import (
    GovernedDatasetError,
    recognize_governed_study,
)

setup_logging()
log = logging.getLogger("api")
DATA = Path(os.environ.get("DATA_DIR", "data"))
ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))
STATIC = Path(__file__).parent / "static"
app = FastAPI(title="MRI Inference & Review Platform", version="0.1.0",
              description="Research platform – NOT a clinically validated diagnostic device.")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
conn = db.connect()
orthanc = Orthanc()

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

    REQS = Counter("mri_api_requests_total", "HTTP requests", ["method", "path", "code"])
    JOBS = Gauge("mri_jobs", "Jobs by status", ["status"])
    WORKERS_LIVE = Gauge("mri_workers_live", "Workers with a heartbeat in the last 30 s", ["model_id"])
    DEP_UP = Gauge("mri_dependency_up", "Dependency reachable from the API (1/0)", ["dependency"])
    STALE_JOBS = Gauge("mri_stale_active_jobs", "Active jobs without a heartbeat for STALE_AFTER_S")
except ImportError:  # pragma: no cover
    REQS = None


RECOVERY_INTERVAL_S = float(os.environ.get("RECOVERY_INTERVAL_S", "30"))
STALE_AFTER_S = float(os.environ.get("STALE_AFTER_S", "90"))


def _recovery_loop():
    """Requeue/fail jobs whose worker died, even when no worker of that model is alive."""
    c = db.connect()
    while True:
        try:
            for jid, new in db.recover_stale(c, STALE_AFTER_S):
                log.warning(json.dumps({"event": "recovered_by_api", "job_id": jid, "new_status": new}))
        except Exception as e:  # noqa: BLE001
            log.error(json.dumps({"event": "recovery_error", "error": str(e)[:300]}))
        time.sleep(RECOVERY_INTERVAL_S)


@app.on_event("startup")
def _start_recovery():
    import threading

    threading.Thread(target=_recovery_loop, daemon=True, name="stale-job-recovery").start()


@app.middleware("http")
async def access_log(request: Request, call_next):
    t = time.perf_counter()
    rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    resp = await call_next(request)
    route = request.scope.get("route")
    path = getattr(route, "path", request.url.path)
    if REQS:
        REQS.labels(request.method, path, resp.status_code).inc()
    log.info(json.dumps({"event": "http", "rid": rid, "method": request.method, "path": request.url.path,
                         "status": resp.status_code, "ms": round((time.perf_counter() - t) * 1000, 1)}))
    resp.headers["x-request-id"] = rid
    return resp


def _err(status, code, message):
    raise HTTPException(status_code=status, detail={"code": code, "message": message})


@app.get("/", include_in_schema=False)
def user_interface():
    return FileResponse(STATIC / "index.html")


# ------------------------------------------------------------------------------- health
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    checks = {"database": True, "orthanc": orthanc.alive()}
    try:
        conn.execute("SELECT 1").fetchone()
    except Exception:
        checks["database"] = False
    cutoff = time.time() - 120
    active = conn.execute("SELECT model_id, COUNT(*) n, MAX(heartbeat_at) hb FROM jobs WHERE status IN "
                          "('VALIDATING','PREPROCESSING','INFERENCING','POSTPROCESSING','MEASURING','EXPORTING') "
                          "GROUP BY model_id").fetchall()
    checks["stale_active_jobs"] = [r["model_id"] for r in active if (r["hb"] or 0) < cutoff]
    live = db.live_workers(conn)
    models_cfg = list(load_config()["models"])
    checks["workers"] = {m: [w["worker_id"] for w in live if w["model_id"] == m] for m in models_cfg}
    checks["models_without_live_worker"] = [m for m, ws in checks["workers"].items() if not ws]
    ok = checks["database"] and checks["orthanc"]
    return JSONResponse(status_code=200 if ok else 503, content={"ready": ok, "checks": checks})


@app.get("/metrics")
def metrics():
    if not REQS:
        return PlainTextResponse("prometheus_client not installed", status_code=501)
    counts = db.status_counts(conn)
    for s in db.JOB_STATES:
        JOBS.labels(s).set(counts.get(s, 0))
    # health as metrics: lets Prometheus/Grafana alert on worker liveness and dependencies
    live = db.live_workers(conn)
    for m in load_config()["models"]:
        WORKERS_LIVE.labels(m).set(sum(1 for w in live if w["model_id"] == m))
    DEP_UP.labels("orthanc").set(1 if orthanc.alive() else 0)
    try:
        conn.execute("SELECT 1").fetchone()
        DEP_UP.labels("database").set(1)
    except Exception:
        DEP_UP.labels("database").set(0)
    cutoff = time.time() - STALE_AFTER_S
    STALE_JOBS.set(conn.execute(
        f"SELECT COUNT(*) FROM jobs WHERE status IN ({','.join('?' * len(db.ACTIVE_STATES))}) AND heartbeat_at < ?",
        (*db.ACTIVE_STATES, cutoff)).fetchone()[0])
    return PlainTextResponse(generate_latest().decode(), media_type=CONTENT_TYPE_LATEST)


# ------------------------------------------------------------------------------- models
@app.get("/models")
def models():
    return list_models()


@app.get("/models/{model_id}")
def model(model_id: str):
    ms = list_models()
    if model_id not in ms:
        _err(404, "NOT_FOUND", f"unknown model {model_id}")
    m = dict(ms[model_id])
    m["model_id"] = model_id
    # last provenance recorded by a worker for this model (weights checksums, versions)
    r = conn.execute("SELECT provenance FROM jobs WHERE model_id=? AND provenance IS NOT NULL ORDER BY finished_at DESC "
                     "LIMIT 1", (model_id,)).fetchone()
    if r:
        p = json.loads(r["provenance"])
        m["last_seen"] = {"model": p.get("model"), "model_weights_sha256": p.get("model_weights_sha256"),
                          "gpu": p.get("gpu")}
    return m


# ------------------------------------------------------------------------------- studies
@app.get("/studies")
def studies():
    return db.list_studies(conn)


@app.get("/studies/{study_id}")
def study(study_id: str):
    s = db.get_study(conn, study_id)
    if not s:
        _err(404, "NOT_FOUND", "study not found")
    s["jobs"] = [{k: j[k] for k in ("job_id", "model_id", "status", "created_at")} for j in db.list_jobs(conn, study_id)]
    return s


@app.post("/studies/upload")
async def upload(files: list[UploadFile] = File(...), sequences: Optional[str] = Form(None),
                 study_id: Optional[str] = Form(None)):
    """Upload either NIfTI volume(s) or DICOM instances (individual files and/or .zip).

    For NIfTI, `sequences` is a JSON object mapping filename -> sequence name
    (e.g. {"t1c.nii.gz": "T1c", ...}); a single NIfTI defaults to "image".
    DICOM instances are stored in Orthanc (the PACS of record).
    """
    seqmap = json.loads(sequences) if sequences else {}
    tmp = Path(tempfile.mkdtemp(prefix="upload_"))
    try:
        paths = []
        for f in files:
            name = Path(f.filename or "upload").name
            p = tmp / name
            with open(p, "wb") as fh:
                shutil.copyfileobj(f.file, fh)
            if name.lower().endswith(".zip"):
                try:
                    paths.extend(extract_dicom_zip(p, tmp / "unzipped"))
                except DicomIntakeError as exc:
                    _err(422, exc.code, str(exc))
            else:
                paths.append(p)
        nifti = [p for p in paths if p.name.endswith((".nii", ".nii.gz"))]
        if nifti:
            return _ingest_nifti(nifti, seqmap, study_id)
        return _ingest_dicom(paths, study_id)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _ingest_nifti(paths, seqmap, study_id):
    sid = study_id or f"nifti-{uuid.uuid4().hex[:12]}"
    dest = DATA / "studies" / sid
    dest.mkdir(parents=True, exist_ok=True)
    series = []
    for p, seq in _resolve_nifti_sequences(paths, seqmap):
        try:
            v = load_nifti(p, name=seq)
        except GeometryError as e:
            _err(422, "INVALID_GEOMETRY", str(e))
        q = dest / f"{seq}.nii.gz" if p.name.endswith(".gz") else dest / f"{seq}.nii"
        shutil.copy(p, q)
        series.append({"sequence": seq, "path": str(q), "sha256": sha256_file(q), "shape": list(v.data.shape),
                       "spacing": list(v.spacing), "axcodes": v.axcodes, "original_filename": p.name})
    try:
        recognition = recognize_governed_study(series)
    except GovernedDatasetError as exc:
        _err(409, "GOVERNED_DATASET_INTEGRITY_FAILED", str(exc))

    meta = {
        "dataset_recognition": {
            "status": "server_verified" if recognition else "unregistered_input",
        }
    }
    if recognition:
        meta["dataset_recognition"].update({
            "dataset_id": recognition["dataset_evidence"]["dataset_id"],
            "subject": recognition["subject"],
        })
        meta["dataset_evidence"] = recognition["dataset_evidence"]

    study = db.add_study(conn, sid, "nifti", series, meta=meta)
    if recognition:
        case = recognition["evaluation_case"]
        db.register_evaluation_case(
            conn,
            sid,
            case["dataset_id"],
            case["subject"],
            case["reference_path"],
            case["reference_file_sha256"],
            case["reference_array_sha256"],
            case["evaluator_git_commit"],
        )
    return study


def _nifti_stem(filename: str) -> str:
    name = Path(filename).name.lower()
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")


def _infer_brats_sequence(filename: str) -> str | None:
    """Resolve a BraTS sequence from a conventional NIfTI filename."""
    tokens = set(_nifti_stem(filename).split("_"))
    aliases = (
        ("FLAIR", {"flair", "t2flair"}),
        ("T1c", {"t1c", "t1ce", "t1gd", "t1post", "postcontrast"}),
        ("T2", {"t2"}),
        ("T1", {"t1"}),
    )
    for sequence, names in aliases:
        if tokens & names:
            return sequence
    return None


def _is_reference_label(filename: str) -> bool:
    tokens = set(_nifti_stem(filename).split("_"))
    return bool(tokens & {"label", "labels", "seg", "segmentation", "mask", "reference"})


def _resolve_nifti_sequences(paths, seqmap):
    """Return input paths with authoritative sequence names.

    A single NIfTI remains a generic 3D image. Multi-volume uploads are treated
    as one BraTS subject. Reference labels in the selected directory are never
    passed to the model.
    """
    if seqmap:
        resolved = []
        for path in paths:
            sequence = seqmap.get(path.name)
            if sequence is None:
                _err(422, "SEQUENCE_REQUIRED", f"no sequence name given for {path.name}")
            resolved.append((path, sequence))
        return resolved

    if len(paths) == 1:
        return [(paths[0], "image")]

    resolved = []
    by_sequence = {}
    unrecognized = []
    for path in paths:
        if _is_reference_label(path.name):
            continue
        sequence = _infer_brats_sequence(path.name)
        if sequence is None:
            unrecognized.append(path.name)
            continue
        if sequence in by_sequence:
            _err(
                422,
                "DUPLICATE_SEQUENCE",
                f"multiple files resolve to {sequence}: {by_sequence[sequence].name}, {path.name}",
            )
        by_sequence[sequence] = path
        resolved.append((path, sequence))

    if unrecognized:
        _err(
            422,
            "UNRECOGNIZED_SEQUENCE",
            "could not resolve BraTS sequence names for: " + ", ".join(sorted(unrecognized)),
        )

    required = {"T1", "T1c", "T2", "FLAIR"}
    missing = sorted(required - set(by_sequence))
    if missing:
        _err(422, "MISSING_SEQUENCE", "BraTS subject is missing: " + ", ".join(missing))
    return resolved


def _ingest_dicom(paths, study_id):
    try:
        intake = inspect_dicom_study([Path(path) for path in paths])
    except DicomIntakeError as exc:
        _err(422, exc.code, str(exc))

    # Orthanc mutation happens only after every uploaded instance passes preflight.
    uploaded = []
    for p in paths:
        try:
            uploaded.append(orthanc.upload_instance(Path(p).read_bytes()))
        except Exception as exc:
            log.error(json.dumps({"event": "orthanc_upload_failed", "file": Path(p).name, "error": str(exc)[:200]}))
            _err(502, "ORTHANC_UPLOAD_FAILED", f"Orthanc rejected {Path(p).name}")

    study_uid = intake["study_uid"]
    series = intake["series"]
    for item in series:
        item["orthanc_series_id"] = orthanc.lookup_series(item["series_uid"])
    orthanc_study = uploaded[0].get("ParentStudy") if uploaded else None
    sid = study_id or f"dicom-{hashlib.sha256(study_uid.encode()).hexdigest()[:12]}"
    existing = db.get_study(conn, sid)
    if existing:  # merge additional series into an existing study
        known = {s["series_uid"] for s in existing["series"]}
        series = existing["series"] + [s for s in series if s["series_uid"] not in known]
    meta = {
        "dicom_intake": {
            "status": "server_validated",
            "patient_id": intake["patient_id"],
            "instance_count": intake["instance_count"],
            "selected_series_uid": intake["selected_series_uid"],
        }
    }
    return db.add_study(conn, sid, "dicom", series, study_uid=study_uid,
                        orthanc_study_id=orthanc_study, meta=meta)


# ------------------------------------------------------------------------------- jobs
class DatasetEvidence(BaseModel):
    dataset_id: str
    dvc_file: str
    dvc_hash: str = Field(
        ...,
        pattern=r"^[0-9a-f]{32}\.dir$",
    )
    git_commit: str = Field(
        ...,
        pattern=r"^[0-9a-f]{40}$",
    )
    manifest_sha256: str = Field(
        ...,
        pattern=r"^[0-9a-f]{64}$",
    )
    verification_status: str = Field(
        "client_declared",
        pattern=r"^client_declared$",
    )


class JobRequest(BaseModel):
    study_id: str
    model_id: str
    dataset_evidence: Optional[DatasetEvidence] = None
    series_uids: Optional[list[str]] = None
    sequence_map: Optional[dict[str, str]] = Field(None, description="DICOM series_uid -> sequence name (BraTS)")
    export_dicom_seg: bool = True
    push_to_orthanc: bool = True
    priority: int = 0
    force: bool = Field(False, description="bypass de-duplication")


@app.post("/inference/jobs", status_code=202)
def submit(req: JobRequest):
    cfg = load_config()
    if req.model_id not in cfg["models"]:
        _err(404, "UNKNOWN_MODEL", f"unknown model {req.model_id}")
    st = db.get_study(conn, req.study_id)
    if not st:
        _err(404, "NOT_FOUND", "study not found")
    server_evidence = (st.get("meta") or {}).get("dataset_evidence")
    client_evidence = (
        req.dataset_evidence.model_dump()
        if req.dataset_evidence is not None
        else None
    )
    if client_evidence and not server_evidence:
        _err(
            422,
            "UNVERIFIED_DATASET_CLAIM",
            "dataset evidence must be derived from uploaded content by the server",
        )
    if client_evidence and any(
        client_evidence.get(key) != server_evidence.get(key)
        for key in ("dataset_id", "dvc_file", "dvc_hash", "git_commit", "manifest_sha256")
    ):
        _err(409, "DATASET_EVIDENCE_MISMATCH", "dataset claim does not match server-verified evidence")
    params = req.model_dump(exclude={"study_id", "model_id", "priority", "force"})
    params["dataset_evidence"] = server_evidence
    if st["source_format"] == "dicom" and req.model_id == "totalsegmentator_mri":
        eligible = {
            series["series_uid"]: series
            for series in st["series"]
            if series.get("eligible_for_totalseg")
        }
        if req.series_uids:
            if len(req.series_uids) != 1 or req.series_uids[0] not in eligible:
                _err(422, "INELIGIBLE_DICOM_SERIES", "select exactly one eligible 3D MR series")
            selected_uid = req.series_uids[0]
        else:
            selected_uid = (st.get("meta") or {}).get("dicom_intake", {}).get("selected_series_uid")
            if selected_uid not in eligible:
                _err(422, "NO_ELIGIBLE_DICOM_SERIES", "study has no eligible 3D MR series")
        params["series_uids"] = [selected_uid]
    inputs = sorted(s.get("sha256") or s.get("series_uid") for s in st["series"])
    key = hashlib.sha256(json.dumps({"m": req.model_id, "c": config_hash(req.model_id, cfg), "s": req.study_id,
                                     "i": inputs, "p": params}, sort_keys=True).encode()).hexdigest()
    mc = cfg["models"][req.model_id]
    job, dup = db.create_job(conn, req.model_id, req.study_id, params, key, timeout_s=mc.get("timeout_s", 900),
                             max_attempts=1 + int(mc.get("max_retries", 1)), priority=req.priority, force=req.force)
    return {**_job_view(job), "deduplicated": dup}


def _job_view(j):
    return {k: j[k] for k in ("job_id", "model_id", "study_id", "status", "attempts", "max_attempts", "created_at",
                              "updated_at", "started_at", "finished_at", "error", "warnings", "params", "cancel_requested")}


def _validation_result_view(result):
    """Return governed evidence without exposing server filesystem paths."""
    if not result:
        return None
    allowed = (
        "schema_version",
        "created_at",
        "job_id",
        "dataset_id",
        "subject",
        "checksums",
        "evaluator_git_commit",
        "source_inference_run_id",
        "clinical_review_status",
        "label_mapping",
        "metrics",
        "integration_gate",
        "experiment_tracking",
    )
    return {key: result[key] for key in allowed if key in result}


def _validation_view(validation_job):
    fields = (
        "validation_job_id",
        "inference_job_id",
        "status",
        "attempts",
        "max_attempts",
        "created_at",
        "updated_at",
        "started_at",
        "finished_at",
        "error",
    )
    view = {key: validation_job[key] for key in fields}
    view["result"] = _validation_result_view(validation_job.get("result"))
    view["events"] = db.validation_events(
        conn,
        validation_job["validation_job_id"],
    )
    return view


@app.get("/inference/jobs")
def jobs(study_id: Optional[str] = None):
    return [_job_view(j) for j in db.list_jobs(conn, study_id)]


@app.get("/inference/jobs/{job_id}")
def job(job_id: str):
    j = db.get_job(conn, job_id)
    if not j:
        _err(404, "NOT_FOUND", "job not found")
    v = _job_view(j)
    v["events"] = db.job_events(conn, job_id)
    if j["provenance"]:
        v["timings_s"] = j["provenance"].get("timings_s")
    return v


@app.get("/inference/jobs/{job_id}/validation")
def validation(job_id: str):
    if not db.get_job(conn, job_id):
        _err(404, "NOT_FOUND", "job not found")
    validation_job = db.validation_job_for_inference(conn, job_id)
    if validation_job is None:
        return {
            "available": False,
            "inference_job_id": job_id,
            "reason": "no_registered_reference",
        }
    return {"available": True, **_validation_view(validation_job)}


@app.get("/inference/jobs/{job_id}/results")
def results(job_id: str, file: Optional[str] = None):
    j = db.get_job(conn, job_id)
    if not j:
        _err(404, "NOT_FOUND", "job not found")
    if not j["result"]:
        _err(409, "NOT_READY", f"job status {j['status']}")
    if file:
        allowed = {"segmentation.nii.gz", "measurements.json", "provenance.json", "seg.dcm", "sr.dcm"}
        if file not in allowed:
            _err(400, "BAD_FILE", f"file must be one of {sorted(allowed)}")
        p = ARTIFACTS / "jobs" / job_id / file
        if not p.exists():
            _err(404, "NOT_FOUND", f"{file} not produced for this job")
        return FileResponse(p)
    return {"job_id": job_id, "status": j["status"], "result": j["result"], "provenance": j["provenance"],
            "review": db.latest_review(conn, job_id)}


@app.get("/inference/jobs/{job_id}/measurements")
def measurements(job_id: str):
    j = db.get_job(conn, job_id)
    if not j:
        _err(404, "NOT_FOUND", "job not found")
    if not j["result"]:
        _err(409, "NOT_READY", f"job status {j['status']}")
    rows = json.loads(Path(j["result"]["measurements"]).read_text())
    rev = db.latest_review(conn, job_id)
    for r in rows:
        r["review_status"] = rev["status"] if rev else "PENDING_REVIEW"
    out = {"job_id": job_id, "model_output": rows}
    if rev and rev.get("measurements"):
        out["corrected"] = rev["measurements"]
    return out


@app.post("/inference/jobs/{job_id}/cancel")
def cancel(job_id: str):
    j = db.request_cancel(conn, job_id)
    if not j:
        _err(404, "NOT_FOUND", "job not found")
    return _job_view(j)


# ------------------------------------------------------------------------------- reviews
@app.post("/reviews")
async def review(job_id: str = Form(...), status: str = Form(...), reviewer: str = Form(...),
                 comment: Optional[str] = Form(None), corrected_segmentation: Optional[UploadFile] = File(None),
                 corrected_seg_sop_uid: Optional[str] = Form(None)):
    """Record a human review. A corrected mask (NIfTI, same grid as the model output) is
    stored as a NEW version; the original model prediction is never modified.

    Alternatively `corrected_seg_sop_uid` names a DICOM SEG already in Orthanc (e.g. edited in
    OHIF's segmentation mode and stored via STOW-RS); it is converted to the model's label grid."""
    if status not in db.REVIEW_STATES or status == "PENDING_REVIEW":
        _err(422, "BAD_STATUS", f"status must be one of {[s for s in db.REVIEW_STATES if s != 'PENDING_REVIEW']}")
    j = db.get_job(conn, job_id)
    if not j or not j["result"]:
        _err(409, "NOT_READY", "job has no result to review")
    if not tracking_allows_promotion(
        j.get("provenance"),
        status,
        os.environ.get("MLFLOW_TRACKING_URI"),
    ):
        _err(
            409,
            "TRACKING_INCOMPLETE",
            "output cannot be approved until experiment tracking is complete",
        )
    if status == "CORRECTED" and corrected_segmentation is None and not corrected_seg_sop_uid:
        _err(422, "MASK_REQUIRED", "status CORRECTED requires corrected_segmentation or corrected_seg_sop_uid")
    seg_path = sha = meas = dseg = None
    if corrected_segmentation is not None or corrected_seg_sop_uid:
        version = (db.latest_review(conn, job_id) or {"version": -1})["version"] + 1
        d = ARTIFACTS / "jobs" / job_id / "reviews" / f"v{version}"
        d.mkdir(parents=True, exist_ok=False)
        seg_path = d / "segmentation_corrected.nii.gz"
        orig = nib.load(j["result"]["nifti"])
        if corrected_segmentation is not None:
            with open(seg_path, "wb") as fh:
                shutil.copyfileobj(corrected_segmentation.file, fh)
        else:
            try:
                dseg = _dicom_seg_to_nifti(corrected_seg_sop_uid, j, orig, seg_path)
            except HTTPException:
                shutil.rmtree(d)
                raise
        try:
            corr = nib.load(str(seg_path))
        except Exception as e:
            shutil.rmtree(d)
            _err(422, "BAD_MASK", f"cannot read NIfTI: {e}")
        if corr.shape != orig.shape or not np.allclose(corr.affine, orig.affine, atol=1e-3):
            shutil.rmtree(d)
            _err(422, "GRID_MISMATCH", f"corrected mask grid {corr.shape} does not match model output {orig.shape}")
        lab = np.asarray(corr.dataobj).astype(np.int32)
        sha = sha256_array(lab.astype(np.uint8 if lab.max() < 256 else np.uint16))
        names = {int(k): v for k, v in j["result"]["label_names"].items()}
        meas = measure_labelmap(lab, corr.affine, names, surface=False)
        for r in meas:
            r.update({"measurement_algorithm_version": MEASUREMENT_ALGORITHM_VERSION, "source": "human_correction",
                      "review_version": version})
        (d / "measurements.json").write_text(json.dumps(meas, indent=2))
        prov = j["provenance"] or {}
        src = (prov.get("inputs") or {}).get("series") or []
        if dseg is None and j["result"].get("dicom_seg") and src and src[0].get("orthanc_series_id"):
            dseg = _corrected_dicom_seg(lab, names, src[0]["orthanc_series_id"], d, j["model_id"], version)
    rev = db.add_review(conn, j["study_id"], job_id, status, reviewer=reviewer, comment=comment,
                        segmentation_path=str(seg_path) if seg_path else None, segmentation_sha256=sha,
                        measurements=meas, dicom_seg=dseg)
    if status in ("APPROVED", "CORRECTED", "REJECTED"):
        db.transition(conn, job_id, "COMPLETED", f"review {status} by {reviewer}")
    elif status == "CORRECTION_REQUIRED":
        db.transition(conn, job_id, "REVIEW_REQUIRED", f"correction requested by {reviewer}")
    return rev


def _dicom_seg_to_nifti(sop_uid, job, orig_img, out_path):
    """Convert a (reviewer-edited) DICOM SEG in Orthanc to a label map on the model output grid.

    Segments are mapped to model label ids by SegmentLabel; unknown labels are rejected."""
    import highdicom as hd

    from services.ingestion.volume import dicom_series_to_volume

    r = orthanc.s.post(orthanc.url + "/tools/lookup", data=sop_uid, timeout=60)
    r.raise_for_status()
    inst = next((x["ID"] for x in r.json() if x["Type"] == "Instance"), None)
    if inst is None:
        _err(404, "SEG_NOT_FOUND", f"SOPInstanceUID {sop_uid} not in Orthanc")
    seg = hd.seg.Segmentation.from_dataset(
        __import__("pydicom").dcmread(io.BytesIO(orthanc._get(f"/instances/{inst}/file").content)))
    src = ((job["provenance"] or {}).get("inputs") or {}).get("series") or []
    if not src or not src[0].get("orthanc_series_id"):
        _err(422, "NO_DICOM_SOURCE", "job input was not a DICOM series")
    names = {v: int(k) for k, v in job["result"]["label_names"].items()}
    with tempfile.TemporaryDirectory() as tmp:
        files = orthanc.download_series(src[0]["orthanc_series_id"], Path(tmp))
        v = dicom_series_to_volume([str(f) for f in files])
    if v.data.shape != orig_img.shape or not np.allclose(v.affine, orig_img.affine, atol=1e-3):
        _err(422, "GRID_MISMATCH", "source series grid differs from model output grid")
    nums = list(seg.segment_numbers)
    seglabels = {n: seg.get_segment_description(n).SegmentLabel for n in nums}
    unknown = sorted(set(seglabels.values()) - set(names))
    if unknown:
        _err(422, "UNKNOWN_SEGMENTS", f"segment labels not in model label set: {unknown[:10]}")
    arr = seg.get_pixels_by_source_instance(source_sop_instance_uids=v.slice_sop_uids, segment_numbers=nums,
                                            combine_segments=False, ignore_spatial_locations=True,
                                            assert_missing_frames_are_empty=True)
    lab = np.zeros(v.data.shape, np.uint8)
    for i, n in enumerate(nums):
        lab[arr[..., i].transpose(2, 1, 0) > 0] = names[seglabels[n]]
    img = nib.Nifti1Image(lab, orig_img.affine)
    img.set_qform(orig_img.affine, 1)
    img.set_sform(orig_img.affine, 1)
    nib.save(img, str(out_path))
    return {"sop_instance_uid": sop_uid, "series_instance_uid": str(seg.SeriesInstanceUID), "source": "orthanc",
            "n_segments": len(nums)}


def _corrected_dicom_seg(lab, names, orthanc_series_id, d, model_id, version):
    from services.dicom_export.seg import labelmap_to_dicom_seg
    from services.ingestion.volume import dicom_series_to_volume

    with tempfile.TemporaryDirectory() as tmp:
        files = orthanc.download_series(orthanc_series_id, Path(tmp))
        v = dicom_series_to_volume([str(f) for f in files])
        if v.data.shape != lab.shape:
            raise HTTPException(422, "corrected mask does not match source DICOM grid")
        info = labelmap_to_dicom_seg(lab, names, v.slice_files, d / "seg_corrected.dcm",
                                     algorithm_name=f"{model_id}+human", algorithm_version=f"review-v{version}",
                                     series_description=f"Corrected {model_id} v{version}"[:64],
                                     series_number=950 + version, algorithm_type="SEMIAUTOMATIC")
        info["orthanc"] = orthanc.upload_instance((d / "seg_corrected.dcm").read_bytes())
    return info


@app.get("/reviews/{study_id}")
def reviews(study_id: str):
    return db.list_reviews(conn, study_id)
