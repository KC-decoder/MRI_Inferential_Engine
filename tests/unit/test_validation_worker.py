import time

from services.common import db
from services.workers import validation_worker



def test_worker_retries_then_fails_validation(tmp_path, monkeypatch):
    database_path = tmp_path / "platform.db"
    artifacts_path = tmp_path / "artifacts"

    monkeypatch.setenv("PLATFORM_DB", str(database_path))
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts_path))

    connection = db.connect(str(database_path))

    db.add_study(connection, "study-1", "nifti", [])

    db.register_evaluation_case(
        connection,
        "study-1",
        "dataset-1",
        "SUBJECT_1",
        "/protected/reference.nii.gz",
        "a" * 64,
        "b" * 64,
        "c" * 40,
    )

    inference, _ = db.create_job(
        connection,
        "monai_brats_mri",
        "study-1",
        {},
        "dedup-study-1",
        timeout_s=300,
        max_attempts=2,
    )

    db.transition(
        connection,
        inference["job_id"],
        "REVIEW_REQUIRED",
        "inference complete",
        result={"nifti": "/artifacts/jobs/job-1/segmentation.nii.gz"},
        provenance={},
    )

    validation_job, _ = db.enqueue_validation_for_inference(
        connection,
        inference["job_id"],
    )

    def failing_validation(*args, **kwargs):
        raise RuntimeError("temporary validation failure")

    monkeypatch.setattr(
        validation_worker,
        "validate_job",
        failing_validation,
    )

    worker = validation_worker.ValidationWorker(poll_s=0)

    assert worker.run_once() is True

    first_attempt = db.get_validation_job(
        connection,
        validation_job["validation_job_id"],
    )

    assert first_attempt["status"] == "QUEUED"
    assert first_attempt["attempts"] == 1
    assert first_attempt["worker_id"] is None

    assert worker.run_once() is True

    final_attempt = db.get_validation_job(
        connection,
        validation_job["validation_job_id"],
    )

    assert final_attempt["status"] == "FAILED"
    assert final_attempt["attempts"] == 2

    events = db.validation_events(
        connection,
        validation_job["validation_job_id"],
    )

    assert [event["status"] for event in events] == [
        "QUEUED",
        "VALIDATING",
        "QUEUED",
        "VALIDATING",
        "FAILED",
    ]



def test_worker_marks_passing_validation(tmp_path, monkeypatch):
    database_path = tmp_path / "platform.db"
    artifacts_path = tmp_path / "artifacts"

    monkeypatch.setenv("PLATFORM_DB", str(database_path))
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts_path))

    connection = db.connect(str(database_path))

    db.add_study(
        connection,
        "study-1",
        "nifti",
        [],
    )

    db.register_evaluation_case(
        connection,
        "study-1",
        "msd-task01-brats-smoke-v1",
        "BRATS_002",
        "/protected/BRATS_002/label_msd.nii.gz",
        "a" * 64,
        "b" * 64,
        "c" * 40,
    )

    inference, duplicate = db.create_job(
        connection,
        "monai_brats_mri",
        "study-1",
        {},
        "dedup-study-1",
        timeout_s=300,
        max_attempts=2,
    )

    assert duplicate is False

    db.transition(
        connection,
        inference["job_id"],
        "REVIEW_REQUIRED",
        "inference complete",
        result={
            "nifti": "/artifacts/jobs/job-1/segmentation.nii.gz",
            "segmentation_sha256": "b" * 64,
            "segmentation_file_sha256": "a" * 64,
        },
        provenance={
            "experiment_tracking": {
                "status": "succeeded",
                "run_id": "run-1",
            }
        },
    )

    validation_job, duplicate = db.enqueue_validation_for_inference(
        connection,
        inference["job_id"],
    )

    assert duplicate is False

    def fake_validate_job(
        inference_job,
        evaluation_case,
        output_path,
        artifacts_root,
        validation_root,
        clinical_review_status,
    ):
        return {
            "job_id": inference_job["job_id"],
            "clinical_review_status": clinical_review_status,
            "integration_gate": {
                "passed": True,
            },
            "experiment_tracking": {
                "status": "succeeded",
            },
        }

    monkeypatch.setattr(
        validation_worker,
        "validate_job",
        fake_validate_job,
    )

    worker = validation_worker.ValidationWorker(poll_s=0)
    assert worker.run_once() is True

    completed = db.get_validation_job(
        connection,
        validation_job["validation_job_id"],
    )

    assert completed["status"] == "PASSED"
    assert completed["result"]["integration_gate"]["passed"] is True
    assert completed["attempts"] == 1


def test_worker_recovers_job_after_previous_worker_crash(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "platform.db"
    artifacts_path = tmp_path / "artifacts"

    monkeypatch.setenv("PLATFORM_DB", str(database_path))
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts_path))

    connection = db.connect(str(database_path))
    db.add_study(connection, "study-1", "nifti", [])
    db.register_evaluation_case(
        connection,
        "study-1",
        "dataset-1",
        "SUBJECT_1",
        "/protected/reference.nii.gz",
        "a" * 64,
        "b" * 64,
        "c" * 40,
    )

    inference, _ = db.create_job(
        connection,
        "monai_brats_mri",
        "study-1",
        {},
        "dedup-study-1",
        timeout_s=300,
        max_attempts=2,
    )
    db.transition(
        connection,
        inference["job_id"],
        "REVIEW_REQUIRED",
        "inference complete",
        result={"nifti": "/artifacts/jobs/job-1/segmentation.nii.gz"},
        provenance={},
    )
    queued, _ = db.enqueue_validation_for_inference(
        connection,
        inference["job_id"],
    )

    abandoned = db.claim_validation_job(connection, "crashed-worker")
    assert abandoned["status"] == "VALIDATING"
    connection.execute(
        "UPDATE validation_jobs SET heartbeat_at=? "
        "WHERE validation_job_id=?",
        (time.time() - 120, queued["validation_job_id"]),
    )

    def passing_validation(*args, **kwargs):
        return {
            "integration_gate": {"passed": True},
            "experiment_tracking": {"status": "succeeded"},
        }

    monkeypatch.setattr(
        validation_worker,
        "validate_job",
        passing_validation,
    )

    restarted_worker = validation_worker.ValidationWorker(
        poll_s=0,
        heartbeat_s=0.01,
        recovery_s=1,
        stale_after_s=90,
    )
    restarted_worker._recover_stale()

    recovered = db.get_validation_job(
        connection,
        queued["validation_job_id"],
    )
    assert recovered["status"] == "QUEUED"
    assert recovered["worker_id"] is None

    assert restarted_worker.run_once() is True

    completed = db.get_validation_job(
        connection,
        queued["validation_job_id"],
    )
    assert completed["status"] == "PASSED"
    assert completed["attempts"] == 2

    events = db.validation_events(
        connection,
        queued["validation_job_id"],
    )
    assert [event["status"] for event in events] == [
        "QUEUED",
        "VALIDATING",
        "QUEUED",
        "VALIDATING",
        "PASSED",
    ]


def test_worker_retries_only_mlflow_after_tracking_failure(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "platform.db"
    artifacts_path = tmp_path / "artifacts"
    monkeypatch.setenv("PLATFORM_DB", str(database_path))
    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts_path))

    connection = db.connect(str(database_path))
    db.add_study(connection, "study-1", "nifti", [])
    db.register_evaluation_case(
        connection,
        "study-1",
        "dataset-1",
        "SUBJECT_1",
        "/protected/reference.nii.gz",
        "a" * 64,
        "b" * 64,
        "c" * 40,
    )
    inference, _ = db.create_job(
        connection,
        "monai_brats_mri",
        "study-1",
        {},
        "dedup-study-1",
        timeout_s=300,
        max_attempts=2,
    )
    db.transition(
        connection,
        inference["job_id"],
        "REVIEW_REQUIRED",
        "inference complete",
        result={"nifti": "/artifacts/jobs/job-1/segmentation.nii.gz"},
        provenance={},
    )
    validation_job, _ = db.enqueue_validation_for_inference(
        connection,
        inference["job_id"],
    )

    calls = {"validation": 0, "tracking_retry": 0}

    def validation_with_tracking_failure(*args, **kwargs):
        calls["validation"] += 1
        return {
            "source_inference_run_id": "run-1",
            "evaluator_git_commit": "c" * 40,
            "checksums": {},
            "metrics": {"WT": {"dice": 0.9}},
            "integration_gate": {"passed": True},
            "experiment_tracking": {
                "status": "failed",
                "error": "tracking server unavailable",
            },
        }

    def successful_tracking_retry(validation, output_path):
        calls["tracking_retry"] += 1
        validation = dict(validation)
        validation["experiment_tracking"] = {
            "status": "succeeded",
            "run_id": "run-1",
        }
        return validation

    monkeypatch.setattr(
        validation_worker,
        "validate_job",
        validation_with_tracking_failure,
    )
    monkeypatch.setattr(
        validation_worker,
        "retry_validation_tracking",
        successful_tracking_retry,
    )

    worker = validation_worker.ValidationWorker(
        poll_s=0,
        heartbeat_s=0.01,
    )
    assert worker.run_once() is True

    retryable = db.get_validation_job(
        connection,
        validation_job["validation_job_id"],
    )
    assert retryable["status"] == "QUEUED"
    assert retryable["attempts"] == 1
    assert retryable["result"]["metrics"]["WT"]["dice"] == 0.9
    assert retryable["error"]["type"] == "MLFLOW_TRACKING_FAILED"

    assert worker.run_once() is True

    completed = db.get_validation_job(
        connection,
        validation_job["validation_job_id"],
    )
    assert completed["status"] == "PASSED"
    assert completed["attempts"] == 2
    assert calls == {"validation": 1, "tracking_retry": 1}
