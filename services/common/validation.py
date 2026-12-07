"""Protected offline validation for immutable inference results."""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np

from scripts.evaluate_brats import evaluate_arrays
from services.common.provenance import now_iso
from services.common.validation_tracking import log_validation_to_run
from services.ingestion.volume import sha256_array, sha256_file


class ValidationError(RuntimeError):
    pass


def _artifact_path(container_path: str, artifacts_root: Path) -> Path:
    path = Path(container_path)

    try:
        relative = path.relative_to("/artifacts")
    except ValueError as exc:
        raise ValidationError(
            f"prediction path is outside /artifacts: {container_path}"
        ) from exc

    return artifacts_root / relative


def _reference_path(
    configured_path: str,
    validation_root: Path,
) -> Path:
    """Resolve a reference while preventing escape from protected storage."""
    root = validation_root.resolve()
    path = Path(configured_path)

    if path.is_absolute():
        resolved = path.resolve()
    else:
        resolved = (root / path).resolve()

    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValidationError(
            f"reference path is outside validation root: {configured_path}"
        ) from exc

    return resolved

def _verify(name: str, actual: str, expected: str | None) -> None:
    if not expected:
        raise ValidationError(f"missing expected {name}")

    if actual != expected:
        raise ValidationError(
            f"{name} mismatch: expected={expected}, actual={actual}"
        )


def validate_job(
    inference_job: dict,
    evaluation_case: dict,
    output_path: Path,
    artifacts_root: Path = Path("/artifacts"),
    validation_root: Path = Path("/validation-data"),
    clinical_review_status: str = "UNKNOWN",
) -> dict:
    if inference_job["status"] not in {"REVIEW_REQUIRED", "COMPLETED"}:
        raise ValidationError(
            f"inference is not immutable: {inference_job['status']}"
        )

    result = inference_job.get("result") or {}
    provenance = inference_job.get("provenance") or {}

    tracking = provenance.get("experiment_tracking") or {}
    if tracking.get("status") != "succeeded" or not tracking.get("run_id"):
        raise ValidationError("inference has no successful MLflow tracking receipt")

    prediction_path = _artifact_path(result["nifti"], artifacts_root)
    reference_path = _reference_path(
      evaluation_case["reference_path"],
      validation_root,
    )

    if not prediction_path.is_file():
        raise FileNotFoundError(prediction_path)

    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)

    prediction_file_sha256 = sha256_file(prediction_path)
    _verify(
        "prediction file SHA-256",
        prediction_file_sha256,
        result.get("segmentation_file_sha256"),
    )

    reference_file_sha256 = sha256_file(reference_path)
    _verify(
        "reference file SHA-256",
        reference_file_sha256,
        evaluation_case["reference_file_sha256"],
    )

    prediction_image = nib.load(str(prediction_path))
    reference_image = nib.load(str(reference_path))

    prediction = np.asarray(prediction_image.dataobj, dtype=np.uint8)
    reference = np.asarray(reference_image.dataobj, dtype=np.uint8)

    prediction_array_sha256 = sha256_array(prediction)
    _verify(
        "prediction array SHA-256",
        prediction_array_sha256,
        result.get("segmentation_array_sha256")
        or result.get("segmentation_sha256"),
    )

    reference_array_sha256 = sha256_array(reference)
    _verify(
        "reference array SHA-256",
        reference_array_sha256,
        evaluation_case["reference_array_sha256"],
    )

    if prediction.shape != reference.shape:
        raise ValidationError(
            f"shape mismatch: prediction={prediction.shape}, "
            f"reference={reference.shape}"
        )

    if not np.allclose(
        prediction_image.affine,
        reference_image.affine,
        rtol=0,
        atol=1e-5,
    ):
        raise ValidationError("prediction/reference affine mismatch")

    checksums = {
        "prediction_array_sha256": prediction_array_sha256,
        "prediction_file_sha256": prediction_file_sha256,
        "reference_array_sha256": reference_array_sha256,
        "reference_file_sha256": reference_file_sha256,
    }

    validation = {
        "schema_version": "1.1",
        "created_at": now_iso(),
        "job_id": inference_job["job_id"],
        "dataset_id": evaluation_case["dataset_id"],
        "subject": evaluation_case["subject"],
        "prediction_path": result["nifti"],
        "reference_path": evaluation_case["reference_path"],
        "checksums": checksums,
        "evaluator_git_commit": evaluation_case["evaluator_git_commit"],
        "source_inference_run_id": tracking["run_id"],
        "clinical_review_status": clinical_review_status,
        **evaluate_arrays(prediction, reference),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(validation, indent=2) + "\n")

    receipt = log_validation_to_run(
        validation,
        output_path,
        tracking["run_id"],
        evaluation_case["evaluator_git_commit"],
        checksums,
    )

    validation["experiment_tracking"] = receipt
    output_path.write_text(json.dumps(validation, indent=2) + "\n")

    return validation


def retry_validation_tracking(
    validation: dict,
    output_path: Path,
) -> dict:
    """Retry only Lflow attachment for already-computed validation evidence."""
    required = (
        "source_inference_run_id",
        "evaluator_git_commit",
        "checksums",
        "metrics",
        "integration_gate",
    )
    missing = [key for key in required if key not in validation]
    if missing:
        raise ValidationError(
            f"stored validation evidence is incomplete: {missing}"
        )

    validation = dict(validation)
    receipt = log_validation_to_run(
        validation,
        output_path,
        validation["source_inference_run_id"],
        validation["evaluator_git_commit"],
        validation["checksums"],
    )
    validation["experiment_tracking"] = receipt
    output_path.write_text(json.dumps(validation, indent=2) + "\n")
    return validation
