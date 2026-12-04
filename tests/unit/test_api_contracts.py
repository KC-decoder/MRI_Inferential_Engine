import os

import pytest
from pydantic import ValidationError

os.environ.setdefault("PLATFORM_DB", "/tmp/mri-api-contract-tests.db")

from services.api.main import JobRequest  # noqa: E402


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
