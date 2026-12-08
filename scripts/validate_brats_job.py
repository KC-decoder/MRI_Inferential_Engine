#!/usr/bin/env python3
"""Validate a completed BraTS inference job and attach evidence to MLflow."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

from scripts.evaluate_brats import evaluate_arrays
from services.common.provenance import now_iso
from services.common.validation_tracking import log_validation_to_run
from services.ingestion.volume import sha256_array, sha256_file


VALID_JOB_STATES = {"REVIEW_REQUIRED", "COMPLETED"}


def fetch_results(api_url: str, job_id: str) -> dict:
    url = f"{api_url.rstrip('/')}/inference/jobs/{job_id}/results"
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)


def resolve_artifact_path(
    container_path: str,
    artifacts_root: Path,
) -> Path:
    path = Path(container_path)
    try:
        relative = path.relative_to("/artifacts")
    except ValueError as exc:
        raise ValueError(
            f"prediction path is outside /artifacts: {container_path}"
        ) from exc
    return artifacts_root / relative


def verify_equal(name: str, actual: str, expected: str | None) -> None:
    if not expected:
        raise ValueError(f"missing expected {name}")
    if actual != expected:
        raise ValueError(
            f"{name} mismatch: expected={expected}, actual={actual}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://api:8100")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--evaluator-git-commit", required=True)
    parser.add_argument("--artifacts-root", default="/artifacts")
    args = parser.parse_args()

    response = fetch_results(args.api_url, args.job_id)
    if response["status"] not in VALID_JOB_STATES:
        raise ValueError(
            f"job {args.job_id} is not ready for validation: "
            f"{response['status']}"
        )

    result = response.get("result") or {}
    provenance = response.get("provenance") or {}
    review = response.get("review") or {}

    if review.get("status") != "PENDING_REVIEW":
        raise ValueError(
            "offline validation requires PENDING_REVIEW; "
            f"found {review.get('status')}"
        )

    tracking = provenance.get("experiment_tracking") or {}
    if tracking.get("status") != "succeeded" or not tracking.get("run_id"):
        raise ValueError(
            "inference has no successful MLflow tracking receipt"
        )

    prediction_path = resolve_artifact_path(
        result["nifti"],
        Path(args.artifacts_root),
    )
    reference_path = Path(args.reference)

    if not prediction_path.is_file():
        raise FileNotFoundError(prediction_path)
    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)

    prediction_file_sha256 = sha256_file(prediction_path)
    verify_equal(
        "prediction file SHA-256",
        prediction_file_sha256,
        result.get("segmentation_file_sha256"),
    )

    prediction_image = nib.load(str(prediction_path))
    reference_image = nib.load(str(reference_path))

    prediction = np.asarray(
        prediction_image.dataobj,
        dtype=np.uint8,
    )
    reference = np.asarray(
        reference_image.dataobj,
        dtype=np.uint8,
    )

    prediction_array_sha256 = sha256_array(prediction)
    verify_equal(
        "prediction array SHA-256",
        prediction_array_sha256,
        result.get("segmentation_sha256"),
    )

    if prediction.shape != reference.shape:
        raise ValueError(
            f"shape mismatch: prediction={prediction.shape}, "
            f"reference={reference.shape}"
        )

    if not np.allclose(
        prediction_image.affine,
        reference_image.affine,
        rtol=0,
        atol=1e-5,
    ):
        raise ValueError("prediction/reference affine mismatch")

    checksums = {
        "prediction_array_sha256": prediction_array_sha256,
        "prediction_file_sha256": prediction_file_sha256,
        "reference_array_sha256": sha256_array(reference),
        "reference_file_sha256": sha256_file(reference_path),
    }

    validation = {
        "schema_version": "1.1",
        "created_at": now_iso(),
        "job_id": args.job_id,
        "dataset_id": args.dataset_id,
        "subject": args.subject,
        "prediction_path": result["nifti"],
        "reference_path": str(reference_path),
        "checksums": checksums,
        "evaluator_git_commit": args.evaluator_git_commit,
        "source_inference_run_id": tracking["run_id"],
        "clinical_review_status": review["status"],
        **evaluate_arrays(prediction, reference),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(validation, indent=2) + "\n")

    receipt = log_validation_to_run(
        validation,
        output_path,
        tracking["run_id"],
        args.evaluator_git_commit,
        checksums,
    )
    validation["experiment_tracking"] = receipt
    output_path.write_text(json.dumps(validation, indent=2) + "\n")

    print(json.dumps(validation, indent=2))

    if receipt.get("status") != "succeeded":
        print(
            "Validation completed, but MLflow logging failed.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if not validation["integration_gate"]["passed"]:
        print(
            "Engineering smoke-test gate did not pass.",
            file=sys.stderr,
        )
        raise SystemExit(3)


if __name__ == "__main__":
    main()
