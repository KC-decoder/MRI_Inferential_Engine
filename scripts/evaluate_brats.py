#!/usr/bin/env python3
"""Evaluate BraTS regional segmentation against an MSD Task01 reference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def _region_metrics(prediction: np.ndarray, reference: np.ndarray) -> dict:
    intersection = int(np.logical_and(prediction, reference).sum())
    predicted_count = int(prediction.sum())
    reference_count = int(reference.sum())
    total = predicted_count + reference_count

    return {
        "dice": 2.0 * intersection / total if total else 1.0,
        "precision": (
            intersection / predicted_count if predicted_count else 1.0
        ),
        "recall": (
            intersection / reference_count if reference_count else 1.0
        ),
        "predicted_volume_ml": predicted_count / 1000.0,
        "reference_volume_ml": reference_count / 1000.0,
        "relative_volume_error": (
            abs(predicted_count - reference_count) / reference_count
            if reference_count
            else None
        ),
    }


def evaluate_arrays(prediction: np.ndarray, reference: np.ndarray) -> dict:
    if prediction.shape != reference.shape:
        raise ValueError(
            f"shape mismatch: prediction={prediction.shape}, "
            f"reference={reference.shape}"
        )

    regions = {
        "TC": (
            np.isin(prediction, [1, 4]),
            np.isin(reference, [2, 3]),
        ),
        "WT": (
            prediction > 0,
            reference > 0,
        ),
        "ET": (
            prediction == 4,
            reference == 3,
        ),
    }

    metrics = {
        name: _region_metrics(pred, ref)
        for name, (pred, ref) in regions.items()
    }

    wt_error = metrics["WT"]["relative_volume_error"]
    gate = {
        "name": "wt_relative_volume_error",
        "policy_version": "existing-integration-contract-v1",
        "threshold_lte": 0.25,
        "observed": wt_error,
        "passed": wt_error is not None and wt_error <= 0.25,
        "scope": "engineering_smoke_only",
    }

    return {
        "label_mapping": {
            "reference_msd": {
                "background": 0,
                "edema": 1,
                "non_enhancing_core": 2,
                "enhancing_tumor": 3,
            },
            "prediction": {
                "background": 0,
                "non_enhancing_core": 1,
                "edema": 2,
                "enhancing_tumor": 4,
            },
        },
        "metrics": metrics,
        "integration_gate": gate,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--subject", required=True)
    args = parser.parse_args()

    prediction = np.asarray(
        nib.load(args.prediction).dataobj,
        dtype=np.uint8,
    )
    reference = np.asarray(
        nib.load(args.reference).dataobj,
        dtype=np.uint8,
    )

    result = {
        "schema_version": "1.0",
        "job_id": args.job_id,
        "dataset_id": args.dataset_id,
        "subject": args.subject,
        **evaluate_arrays(prediction, reference),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
