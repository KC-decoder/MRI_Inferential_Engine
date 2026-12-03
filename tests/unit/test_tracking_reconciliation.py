import json

from services.common import db
from services.common.tracking_reconciliation import reconcile_tracking


def _completed_job(tmp_path):
    connection = db.connect(str(tmp_path / "jobs.db"))
    db.add_study(connection, "study-1", "nifti", [])

    job, _ = db.create_job(
        connection,
        "model-1",
        "study-1",
        {},
        "dedup-1",
        60,
        1,
    )
    db.transition(connection, job["job_id"], "REVIEW_REQUIRED")

    artifact_dir = tmp_path / "artifacts" / job["job_id"]
    artifact_dir.mkdir(parents=True)
    provenance_path = artifact_dir / "provenance.json"

    provenance = {
        "job_id": job["job_id"],
        "experiment_tracking": {"status": "failed"},
    }
    result = {"provenance": str(provenance_path)}
    provenance_path.write_text(json.dumps(provenance))

    db.update_job_evidence(
        connection,
        job["job_id"],
        result,
        provenance,
    )
    return connection, job["job_id"], provenance_path


def test_reconcile_tracking_updates_file_and_database(tmp_path):
    connection, job_id, provenance_path = _completed_job(tmp_path)

    def successful_tracking(provenance, artifact_dir):
        assert artifact_dir == provenance_path.parent
        return {"status": "succeeded", "run_id": "run-1"}

    receipt = reconcile_tracking(
        connection,
        job_id,
        tracking_function=successful_tracking,
    )
    updated = db.get_job(connection, job_id)
    disk_provenance = json.loads(provenance_path.read_text())

    assert receipt["run_id"] == "run-1"
    assert updated["status"] == "REVIEW_REQUIRED"
    assert updated["provenance"]["experiment_tracking"] == receipt
    assert disk_provenance["experiment_tracking"] == receipt
    assert updated["result"]["provenance_sha256"]


def test_failed_reconciliation_does_not_replace_evidence(tmp_path):
    connection, job_id, provenance_path = _completed_job(tmp_path)
    before = provenance_path.read_text()

    receipt = reconcile_tracking(
        connection,
        job_id,
        tracking_function=lambda provenance, artifact_dir: {
            "status": "failed",
            "error": "MLflow unavailable",
        },
    )

    updated = db.get_job(connection, job_id)

    assert receipt["status"] == "failed"
    assert provenance_path.read_text() == before
    assert updated["provenance"]["experiment_tracking"]["status"] == "failed"


def test_successful_reconciliation_is_idempotent(tmp_path):
    connection, job_id, _ = _completed_job(tmp_path)
    calls = []

    def successful_tracking(provenance, artifact_dir):
        calls.append(job_id)
        return {"status": "succeeded", "run_id": "run-1"}

    first = reconcile_tracking(
        connection,
        job_id,
        tracking_function=successful_tracking,
    )
    second = reconcile_tracking(
        connection,
        job_id,
        tracking_function=successful_tracking,
    )

    assert first == second
    assert calls == [job_id]
