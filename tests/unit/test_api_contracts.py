import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

os.environ.setdefault("PLATFORM_DB", "/tmp/mri-api-contract-tests.db")

from services.api import main as api  # noqa: E402
from services.api.main import JobRequest  # noqa: E402
from services.common import db  # noqa: E402


def valid_request():
    return {
        "study_id": "study-123",
        "model_id": "monai_brats_mri",
        "dataset_evidence": {
            "dataset_id": "msd-task01-brats-smoke-v1",
            "dvc_file": "datasets/brats-smoke.dvc",
            "dvc_hash": "47a72624c29fed8f9748bb313d71edb7.dir",
            "git_commit": "db4bb70d3b9b7bb07df4a0ce214ed728c13a8530",
            "manifest_sha256": "a" * 64,
        },
    }


def test_job_request_accepts_structured_dataset_evidence():
    request = JobRequest.model_validate(valid_request())
    evidence = request.model_dump()["dataset_evidence"]

    assert evidence["dataset_id"] == "msd-task01-brats-smoke-v1"
    assert evidence["dvc_hash"].endswith(".dir")
    assert evidence["verification_status"] == "client_declared"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dvc_hash", "not-a-dvc-hash"),
        ("git_commit", "short"),
        ("manifest_sha256", "not-a-sha256"),
        ("verification_status", "server_verified"),
    ],
)
def test_job_request_rejects_malformed_dataset_evidence(field, value):
    payload = valid_request()
    payload["dataset_evidence"][field] = value

    with pytest.raises(ValidationError):
        JobRequest.model_validate(payload)


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    connection = db.connect(str(tmp_path / "platform.db"))
    monkeypatch.setattr(api, "conn", connection)
    yield TestClient(api.app), connection
    connection.close()


def _inference_job(connection, study_id="study-1"):
    db.add_study(connection, study_id, "nifti", [])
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
    return job


def test_totalseg_job_uses_server_selected_eligible_dicom_series(api_client):
    client, connection = api_client
    db.add_study(
        connection,
        "hospital-study",
        "dicom",
        [
            {
                "series_uid": "eligible-series",
                "modality": "MR",
                "eligible_for_totalseg": True,
            },
            {
                "series_uid": "localizer-series",
                "modality": "MR",
                "eligible_for_totalseg": False,
                "exclusion_reasons": ["localizer_or_scout"],
            },
        ],
        study_uid="study-uid",
        meta={"dicom_intake": {"selected_series_uid": "eligible-series"}},
    )

    response = client.post(
        "/inference/jobs",
        json={"study_id": "hospital-study", "model_id": "totalsegmentator_mri"},
    )

    assert response.status_code == 202
    assert response.json()["params"]["series_uids"] == ["eligible-series"]


def test_totalseg_job_rejects_study_without_eligible_dicom_series(api_client):
    client, connection = api_client
    db.add_study(
        connection,
        "localizer-only",
        "dicom",
        [{
            "series_uid": "localizer-series",
            "modality": "MR",
            "eligible_for_totalseg": False,
            "exclusion_reasons": ["localizer_or_scout"],
        }],
        study_uid="study-uid-2",
        meta={"dicom_intake": {"selected_series_uid": None}},
    )

    response = client.post(
        "/inference/jobs",
        json={"study_id": "localizer-only", "model_id": "totalsegmentator_mri"},
    )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "NO_ELIGIBLE_DICOM_SERIES"


def test_validation_endpoint_rejects_unknown_inference_job(api_client):
    client, _ = api_client

    response = client.get("/inference/jobs/missing/validation")

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "NOT_FOUND"


def test_validation_endpoint_reports_unregistered_reference(api_client):
    client, connection = api_client
    job = _inference_job(connection)

    response = client.get(
        f"/inference/jobs/{job['job_id']}/validation"
    )

    assert response.status_code == 200
    assert response.json() == {
        "available": False,
        "inference_job_id": job["job_id"],
        "reason": "no_registered_reference",
    }


def test_validation_endpoint_returns_sanitized_evidence(api_client):
    client, connection = api_client
    job = _inference_job(connection, "study-validated")
    db.register_evaluation_case(
        connection,
        "study-validated",
        "msd-task01-brats-smoke-v1",
        "BRATS_002",
        "/validation-data/BRATS_002/label_msd.nii.gz",
        "a" * 64,
        "b" * 64,
        "c" * 40,
    )
    db.transition(
        connection,
        job["job_id"],
        "REVIEW_REQUIRED",
        "inference complete",
    )
    validation_job, duplicate = db.enqueue_validation_for_inference(
        connection,
        job["job_id"],
    )
    assert duplicate is False
    claimed = db.claim_validation_job(connection, "validator-1")
    assert claimed["validation_job_id"] == validation_job["validation_job_id"]
    result = {
        "schema_version": "1.1",
        "job_id": job["job_id"],
        "dataset_id": "msd-task01-brats-smoke-v1",
        "subject": "BRATS_002",
        "prediction_path": "/artifacts/jobs/private/segmentation.nii.gz",
        "reference_path": "/validation-data/BRATS_002/label_msd.nii.gz",
        "checksums": {"prediction_array_sha256": "d" * 64},
        "clinical_review_status": "PENDING_REVIEW",
        "metrics": {"WT": {"dice": 0.92}},
        "integration_gate": {"passed": True},
        "experiment_tracking": {
            "status": "succeeded",
            "run_id": "run-1",
        },
    }
    db.transition_validation(
        connection,
        validation_job["validation_job_id"],
        "PASSED",
        "engineering gate passed",
        result=result,
    )

    response = client.get(
        f"/inference/jobs/{job['job_id']}/validation"
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is True
    assert payload["status"] == "PASSED"
    assert payload["result"]["subject"] == "BRATS_002"
    assert payload["result"]["metrics"]["WT"]["dice"] == 0.92
    assert [event["status"] for event in payload["events"]] == [
        "QUEUED",
        "VALIDATING",
        "PASSED",
    ]
    serialized = response.text
    assert "prediction_path" not in serialized
    assert "reference_path" not in serialized
    assert "/validation-data" not in serialized


def test_results_page_and_assets_are_served(api_client):
    client, _ = api_client

    page = client.get("/")
    script = client.get("/static/app.js")

    assert page.status_code == 200
    assert "MRI Evidence Workspace" in page.text
    assert script.status_code == 200
    assert "/validation" in script.text


def _write_nifti(path: Path):
    nib.save(
        nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.float32), np.eye(4)),
        path,
    )


def test_upload_attaches_server_evidence_and_registers_reference(
    api_client,
    tmp_path,
    monkeypatch,
):
    client, connection = api_client
    monkeypatch.setattr(api, "DATA", tmp_path / "data")
    evidence = {
        "dataset_id": "dataset-v1",
        "dvc_file": "datasets/example.dvc",
        "dvc_hash": "a" * 32 + ".dir",
        "git_commit": "b" * 40,
        "manifest_sha256": "c" * 64,
        "verification_status": "server_verified",
    }
    monkeypatch.setattr(
        api,
        "recognize_governed_study",
        lambda series: {
            "subject": "CASE_1",
            "dataset_evidence": evidence,
            "evaluation_case": {
                "dataset_id": "dataset-v1",
                "subject": "CASE_1",
                "reference_path": "/validation-data/CASE_1/label.nii.gz",
                "reference_file_sha256": "d" * 64,
                "reference_array_sha256": "e" * 64,
                "evaluator_git_commit": "f" * 40,
            },
        },
    )
    paths = []
    for sequence in ("T1c", "T1", "T2", "FLAIR"):
        path = tmp_path / f"{sequence}.nii.gz"
        _write_nifti(path)
        paths.append((sequence, path))

    with client:
        response = client.post(
            "/studies/upload",
            files=[
                ("files", (path.name, path.read_bytes(), "application/gzip"))
                for _, path in paths
            ],
            data={"sequences": json.dumps({path.name: sequence for sequence, path in paths})},
        )

    assert response.status_code == 200
    study = response.json()
    assert study["meta"]["dataset_recognition"] == {
        "status": "server_verified",
        "dataset_id": "dataset-v1",
        "subject": "CASE_1",
    }
    assert study["meta"]["dataset_evidence"] == evidence
    case = db.active_evaluation_case(connection, study["study_id"])
    assert case["subject"] == "CASE_1"


def test_unregistered_upload_is_explicit_and_has_no_reference(
    api_client,
    tmp_path,
    monkeypatch,
):
    client, connection = api_client
    monkeypatch.setattr(api, "DATA", tmp_path / "data")
    monkeypatch.setattr(api, "recognize_governed_study", lambda series: None)
    path = tmp_path / "scan.nii.gz"
    _write_nifti(path)

    response = client.post(
        "/studies/upload",
        files={"files": (path.name, path.read_bytes(), "application/gzip")},
    )

    assert response.status_code == 200
    study = response.json()
    assert study["meta"]["dataset_recognition"]["status"] == "unregistered_input"
    assert db.active_evaluation_case(connection, study["study_id"]) is None


def test_brats_subject_upload_resolves_sequences_from_filenames(
    api_client,
    tmp_path,
    monkeypatch,
):
    client, _ = api_client
    monkeypatch.setattr(api, "DATA", tmp_path / "data")
    monkeypatch.setattr(api, "recognize_governed_study", lambda series: None)
    paths = []
    for filename in (
        "CASE_3_t1.nii.gz",
        "CASE_3_t1ce.nii.gz",
        "CASE_3_t2.nii.gz",
        "CASE_3_flair.nii.gz",
        "label_msd.nii.gz",
    ):
        path = tmp_path / filename
        _write_nifti(path)
        paths.append(path)

    response = client.post(
        "/studies/upload",
        files=[
            ("files", (path.name, path.read_bytes(), "application/gzip"))
            for path in paths
        ],
    )

    assert response.status_code == 200
    study = response.json()
    assert {item["sequence"] for item in study["series"]} == {
        "T1", "T1c", "T2", "FLAIR",
    }
    assert all(
        item["original_filename"] != "label_msd.nii.gz"
        for item in study["series"]
    )


def test_brats_subject_upload_rejects_missing_sequence(
    api_client,
    tmp_path,
    monkeypatch,
):
    client, _ = api_client
    monkeypatch.setattr(api, "DATA", tmp_path / "data")
    paths = []
    for filename in (
        "CASE_3_t1.nii.gz",
        "CASE_3_t1c.nii.gz",
        "CASE_3_t2.nii.gz",
    ):
        path = tmp_path / filename
        _write_nifti(path)
        paths.append(path)

    response = client.post(
        "/studies/upload",
        files=[
            ("files", (path.name, path.read_bytes(), "application/gzip"))
            for path in paths
        ],
    )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "MISSING_SEQUENCE"


def test_submit_rejects_unverified_client_dataset_claim(api_client):
    client, connection = api_client
    db.add_study(connection, "new-study", "nifti", [])
    payload = valid_request()
    payload["study_id"] = "new-study"

    response = client.post("/inference/jobs", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "UNVERIFIED_DATASET_CLAIM"


def test_submit_uses_server_evidence_without_browser_claim(api_client):
    client, connection = api_client
    evidence = {
        "dataset_id": "dataset-v1",
        "dvc_file": "datasets/example.dvc",
        "dvc_hash": "a" * 32 + ".dir",
        "git_commit": "b" * 40,
        "manifest_sha256": "c" * 64,
        "verification_status": "server_verified",
    }
    db.add_study(
        connection,
        "verified-study",
        "nifti",
        [],
        meta={"dataset_evidence": evidence},
    )

    response = client.post(
        "/inference/jobs",
        json={"study_id": "verified-study", "model_id": "monai_brats_mri"},
    )

    assert response.status_code == 202
    assert response.json()["params"]["dataset_evidence"] == evidence


def test_submit_rejects_claim_that_disagrees_with_server_evidence(api_client):
    client, connection = api_client
    evidence = {
        "dataset_id": "dataset-v1",
        "dvc_file": "datasets/example.dvc",
        "dvc_hash": "a" * 32 + ".dir",
        "git_commit": "b" * 40,
        "manifest_sha256": "c" * 64,
        "verification_status": "server_verified",
    }
    db.add_study(
        connection,
        "verified-study",
        "nifti",
        [],
        meta={"dataset_evidence": evidence},
    )
    claim = valid_request()["dataset_evidence"]
    claim["dataset_id"] = "different-dataset"

    response = client.post(
        "/inference/jobs",
        json={
            "study_id": "verified-study",
            "model_id": "monai_brats_mri",
            "dataset_evidence": claim,
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "DATASET_EVIDENCE_MISMATCH"
