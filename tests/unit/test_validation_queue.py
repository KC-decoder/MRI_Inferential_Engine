import pytest

from services.common import db
from services.workers import worker as inference_worker


def add_study(connection, study_id="study-1"):
    db.add_study(
        connection,
        study_id,
        "nifti",
        [],
    )


def create_immutable_inference(connection, study_id="study-1"):
    job, duplicate = db.create_job(
        connection,
        "monai_brats_mri",
        study_id,
        {},
        f"dedup-{study_id}",
        timeout_s=300,
        max_attempts=2,
    )
    assert duplicate is False
    db.transition(
        connection,
        job["job_id"],
        "REVIEW_REQUIRED",
        "inference complete",
    )
    return db.get_job(connection, job["job_id"])


def register_case(connection, study_id="study-1"):
    return db.register_evaluation_case(
        connection,
        study_id,
        "msd-task01-brats-smoke-v1",
        "BRATS_002",
        "/protected/BRATS_002/label_msd.nii.gz",
        "a" * 64,
        "b" * 64,
        "c" * 40,
    )


def test_registration_is_idempotent(tmp_path):
    connection = db.connect(str(tmp_path / "platform.db"))
    add_study(connection)

    first, first_duplicate = register_case(connection)
    second, second_duplicate = register_case(connection)

    assert first_duplicate is False
    assert second_duplicate is True
    assert first["evaluation_case_id"] == second["evaluation_case_id"]


def test_conflicting_active_reference_is_rejected(tmp_path):
    connection = db.connect(str(tmp_path / "platform.db"))
    add_study(connection)
    register_case(connection)

    with pytest.raises(ValueError, match="conflict"):
        db.register_evaluation_case(
            connection,
            "study-1",
            "msd-task01-brats-smoke-v1",
            "BRATS_002",
            "/protected/BRATS_002/different-label.nii.gz",
            "d" * 64,
            "e" * 64,
            "c" * 40,
        )


def test_unlabeled_study_does_not_enqueue_validation(tmp_path):
    connection = db.connect(str(tmp_path / "platform.db"))
    add_study(connection)
    inference = create_immutable_inference(connection)

    validation, duplicate = db.enqueue_validation_for_inference(
        connection,
        inference["job_id"],
    )

    assert validation is None
    assert duplicate is False


def test_labeled_study_enqueues_exactly_once(tmp_path):
    connection = db.connect(str(tmp_path / "platform.db"))
    add_study(connection)
    register_case(connection)
    inference = create_immutable_inference(connection)

    first, first_duplicate = db.enqueue_validation_for_inference(
        connection,
        inference["job_id"],
    )
    second, second_duplicate = db.enqueue_validation_for_inference(
        connection,
        inference["job_id"],
    )

    assert first_duplicate is False
    assert second_duplicate is True
    assert first["validation_job_id"] == second["validation_job_id"]
    assert first["status"] == "QUEUED"


def test_validation_cannot_start_before_immutable_inference(tmp_path):
    connection = db.connect(str(tmp_path / "platform.db"))
    add_study(connection)
    register_case(connection)

    inference, _ = db.create_job(
        connection,
        "monai_brats_mri",
        "study-1",
        {},
        "dedup-active",
        timeout_s=300,
        max_attempts=2,
    )

    with pytest.raises(ValueError, match="not immutable"):
        db.enqueue_validation_for_inference(
            connection,
            inference["job_id"],
        )


def test_validation_claim_and_transition_are_separate(tmp_path):
    connection = db.connect(str(tmp_path / "platform.db"))
    add_study(connection)
    register_case(connection)
    inference = create_immutable_inference(connection)

    queued, _ = db.enqueue_validation_for_inference(
        connection,
        inference["job_id"],
    )
    claimed = db.claim_validation_job(
        connection,
        "validator-1",
    )

    assert claimed["validation_job_id"] == queued["validation_job_id"]
    assert claimed["status"] == "VALIDATING"
    assert claimed["attempts"] == 1

    db.transition_validation(
        connection,
        claimed["validation_job_id"],
        "PASSED",
        "engineering validation passed",
        result={"gate_passed": True},
    )

    completed = db.get_validation_job(
        connection,
        claimed["validation_job_id"],
    )
    inference_after = db.get_job(connection, inference["job_id"])

    assert completed["status"] == "PASSED"
    assert completed["result"]["gate_passed"] is True
    assert completed["finished_at"] is not None
    assert inference_after["status"] == "REVIEW_REQUIRED"

    events = db.validation_events(
        connection,
        claimed["validation_job_id"],
    )
    assert [event["status"] for event in events] == [
        "QUEUED",
        "VALIDATING",
        "PASSED",
    ]


def test_validation_enqueue_failure_does_not_requeue_inference(
    tmp_path,
    monkeypatch,
):
    connection = db.connect(str(tmp_path / "platform.db"))
    add_study(connection)
    inference = create_immutable_inference(connection)

    def fail_enqueue(*args, **kwargs):
        raise RuntimeError("validation queue unavailable")

    monkeypatch.setattr(
        inference_worker.db,
        "enqueue_validation_for_inference",
        fail_enqueue,
    )

    result = inference_worker.enqueue_validation_safely(
        connection,
        inference["job_id"],
    )

    inference_after = db.get_job(connection, inference["job_id"])
    events = db.job_events(connection, inference["job_id"])

    assert result is None
    assert inference_after["status"] == "REVIEW_REQUIRED"
    assert events[-1]["status"] == "REVIEW_REQUIRED"
    assert events[-1]["message"] == (
        "validation enqueue failed: RuntimeError"
    )
