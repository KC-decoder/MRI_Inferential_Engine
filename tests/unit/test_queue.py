import time

from services.common import db


def _c(tmp_path):
    return db.connect(str(tmp_path / "t.db"))


def test_lifecycle_dedup_claim(tmp_path):
    c = _c(tmp_path)
    j, dup = db.create_job(c, "m", "s", {}, "k1", 60, 2)
    assert j["status"] == "QUEUED" and not dup
    j2, dup2 = db.create_job(c, "m", "s", {}, "k1", 60, 2)
    assert dup2 and j2["job_id"] == j["job_id"]
    j3, dup3 = db.create_job(c, "m", "s", {}, "k1", 60, 2, force=True)
    assert not dup3 and j3["job_id"] != j["job_id"]
    assert db.claim_job(c, "other-model", "w") is None
    got = db.claim_job(c, "m", "w")
    assert got["job_id"] == j["job_id"] and got["status"] == "VALIDATING" and got["attempts"] == 1
    for s in ["PREPROCESSING", "INFERENCING", "POSTPROCESSING", "MEASURING", "EXPORTING", "REVIEW_REQUIRED"]:
        db.transition(c, j["job_id"], s)
    assert db.get_job(c, j["job_id"])["finished_at"] is not None
    assert [e["status"] for e in db.job_events(c, j["job_id"])][-1] == "REVIEW_REQUIRED"


def test_persistence_across_connections(tmp_path):
    c = _c(tmp_path)
    j, _ = db.create_job(c, "m", "s", {"a": 1}, "k", 60, 2)
    c.close()
    c2 = _c(tmp_path)
    assert db.get_job(c2, j["job_id"])["params"] == {"a": 1}


def test_cancel_queued_and_running(tmp_path):
    c = _c(tmp_path)
    a, _ = db.create_job(c, "m", "s", {}, "a", 60, 2)
    assert db.request_cancel(c, a["job_id"])["status"] == "CANCELLED"
    b, _ = db.create_job(c, "m", "s", {}, "b", 60, 2)
    db.claim_job(c, "m", "w")
    r = db.request_cancel(c, b["job_id"])
    assert r["status"] == "VALIDATING" and r["cancel_requested"] == 1


def test_stale_recovery_requeue_then_fail(tmp_path):
    c = _c(tmp_path)
    j, _ = db.create_job(c, "m", "s", {}, "k", 60, max_attempts=2)
    db.claim_job(c, "m", "w1")
    c.execute("UPDATE jobs SET heartbeat_at=? WHERE job_id=?", (time.time() - 1000, j["job_id"]))
    assert db.recover_stale(c, 90) == [(j["job_id"], "QUEUED")]
    db.claim_job(c, "m", "w2")
    c.execute("UPDATE jobs SET heartbeat_at=? WHERE job_id=?", (time.time() - 1000, j["job_id"]))
    assert db.recover_stale(c, 90) == [(j["job_id"], "FAILED")]
    assert db.get_job(c, j["job_id"])["error"]["code"] == "WORKER_LOST"


def test_reviews_are_versioned(tmp_path):
    c = _c(tmp_path)
    r0 = db.add_review(c, "s", "j", "PENDING_REVIEW")
    r1 = db.add_review(c, "s", "j", "CORRECTED", reviewer="dr", segmentation_path="/x", segmentation_sha256="h")
    assert (r0["version"], r1["version"]) == (0, 1)
    assert r1["parent_review_id"] == r0["review_id"]
    assert len(db.list_reviews(c, "s")) == 2
def test_update_job_evidence_preserves_status_and_adds_event(tmp_path):
    c = db.connect(str(tmp_path / "jobs.db"))
    db.add_study(c, "study-1", "nifti", [])
    job, _ = db.create_job(
        c,
        "model-1",
        "study-1",
        {},
        "dedup-1",
        60,
        1,
    )
    db.transition(c, job["job_id"], "REVIEW_REQUIRED")

    result = {"nifti": "segmentation.nii.gz"}
    provenance = {
        "experiment_tracking": {
            "status": "succeeded",
            "run_id": "run-1",
        }
    }

    db.update_job_evidence(
        c,
        job["job_id"],
        result,
        provenance,
        message="experiment tracking reconciled",
    )

    updated = db.get_job(c, job["job_id"])
    events = db.job_events(c, job["job_id"])

    assert updated["status"] == "REVIEW_REQUIRED"
    assert updated["result"] == result
    assert updated["provenance"] == provenance
    assert events[-1]["status"] == "REVIEW_REQUIRED"
    assert events[-1]["message"] == "experiment tracking reconciled"
