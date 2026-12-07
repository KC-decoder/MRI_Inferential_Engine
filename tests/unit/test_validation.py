import nibabel as nib
import numpy as np
import pytest

from services.common import validation
from services.ingestion.volume import sha256_array, sha256_file


def test_validate_job_checksums_geometry_and_metrics(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    prediction_path = artifacts / "jobs" / "job-1" / "segmentation.nii.gz"
    reference_path = tmp_path / "protected" / "label.nii.gz"
    output_path = artifacts / "validation" / "validation-1.json"

    prediction_path.parent.mkdir(parents=True)
    reference_path.parent.mkdir(parents=True)

    affine = np.eye(4)

    prediction = np.zeros((4, 4, 4), dtype=np.uint8)
    reference = np.zeros((4, 4, 4), dtype=np.uint8)

    prediction[1, 1, 1] = 1
    reference[1, 1, 1] = 2

    nib.save(nib.Nifti1Image(prediction, affine), prediction_path)
    nib.save(nib.Nifti1Image(reference, affine), reference_path)

    monkeypatch.setattr(
        validation,
        "log_validation_to_run",
        lambda *args, **kwargs: {
            "status": "succeeded",
            "run_id": "run-1",
        },
    )

    inference_job = {
        "job_id": "job-1",
        "status": "REVIEW_REQUIRED",
        "result": {
            "nifti": "/artifacts/jobs/job-1/segmentation.nii.gz",
            "segmentation_sha256": sha256_array(prediction),
            "segmentation_file_sha256": sha256_file(prediction_path),
        },
        "provenance": {
            "experiment_tracking": {
                "status": "succeeded",
                "run_id": "run-1",
            }
        },
    }

    evaluation_case = {
        "dataset_id": "synthetic",
        "subject": "SUBJECT_1",
        "reference_path": str(reference_path),
        "reference_file_sha256": sha256_file(reference_path),
        "reference_array_sha256": sha256_array(reference),
        "evaluator_git_commit": "test-commit",
    }

    result = validation.validate_job(
        inference_job,
        evaluation_case,
        output_path,
        artifacts_root=artifacts,
        validation_root=tmp_path / "protected",
        clinical_review_status="APPROVED",
    )
    assert result["clinical_review_status"] == "APPROVED"
    assert result["experiment_tracking"]["status"] == "succeeded"
    assert result["integration_gate"]["passed"] is True
    assert result["metrics"]["WT"]["dice"] == 1.0
    assert output_path.exists()

def test_reference_path_accepts_relative_path_inside_root(tmp_path):
    validation_root = tmp_path / "validation-data"

    resolved = validation._reference_path(
        "BRATS_002/label_msd.nii.gz",
        validation_root,
    )

    assert resolved == (
        validation_root / "BRATS_002" / "label_msd.nii.gz"
    ).resolve()


def test_reference_path_rejects_escape_from_root(tmp_path):
    validation_root = tmp_path / "validation-data"
    outside_path = tmp_path / "outside" / "secret.nii.gz"

    with pytest.raises(
        validation.ValidationError,
        match="outside validation root",
    ):
        validation._reference_path(
            str(outside_path),
            validation_root,
        )
