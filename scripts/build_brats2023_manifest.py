#!/usr/bin/env python3
"""Validate BraTS 2023 images and emit a checksummed subject manifest."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np

from brats2023_common import MODALITIES, read_mapping, sha256_file

EXPECTED_SHAPE = (240, 240, 155)
EXPECTED_SPACING = (1.0, 1.0, 1.0)
ALLOWED_LABELS = {0, 1, 2, 3}


def inspect_subject(subject_dir: Path, mapping: dict) -> dict:
    subject = subject_dir.name
    files = {}
    reference_affine = None
    for modality in MODALITIES:
        path = subject_dir / f"{subject}-{modality}.nii.gz"
        if not path.is_file():
            raise ValueError(f"missing {path}")
        image = nib.load(path)
        shape = tuple(int(x) for x in image.shape)
        spacing = tuple(float(x) for x in image.header.get_zooms()[:3])
        if shape != EXPECTED_SHAPE:
            raise ValueError(f"{subject}/{modality}: shape {shape}")
        if not np.allclose(spacing, EXPECTED_SPACING, atol=1e-5):
            raise ValueError(f"{subject}/{modality}: spacing {spacing}")
        affine = np.asarray(image.affine)
        if reference_affine is None:
            reference_affine = affine
        elif not np.allclose(affine, reference_affine, atol=1e-5):
            raise ValueError(f"{subject}/{modality}: affine mismatch")
        array = np.asanyarray(image.dataobj)
        if not np.isfinite(array).all():
            raise ValueError(f"{subject}/{modality}: non-finite values")
        detail = {
            "path": str(path), "bytes": path.stat().st_size,
            "sha256": sha256_file(path), "shape": list(shape), "spacing": list(spacing),
            "dtype": str(array.dtype),
        }
        if modality == "seg":
            labels = {int(x) for x in np.unique(array)}
            if not labels.issubset(ALLOWED_LABELS) or not labels:
                raise ValueError(f"{subject}/seg: labels {sorted(labels)}")
            detail["labels"] = sorted(labels)
        elif float(np.std(array)) == 0:
            raise ValueError(f"{subject}/{modality}: constant image")
        files[modality] = detail
    return {"subject_id": subject, **mapping, "modalities": files}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    mapping = read_mapping(args.mapping)
    subject_dirs = sorted(path for path in args.dataset_root.iterdir() if path.is_dir())
    if set(path.name for path in subject_dirs) != set(mapping):
        raise SystemExit("extracted subjects and mapping subjects differ")
    records = []
    for number, subject_dir in enumerate(subject_dirs, 1):
        records.append(inspect_subject(subject_dir, mapping[subject_dir.name]))
        if number % 25 == 0 or number == len(subject_dirs):
            print(f"validated {number}/{len(subject_dirs)} subjects", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.output_dir / "subjects.jsonl"
    jsonl.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records))
    summary = {
        "schema_version": "1.0", "dataset_id": "brats2023-gli-training-v1",
        "created_at": datetime.now(timezone.utc).isoformat(), "subject_count": len(records),
        "modalities": list(MODALITIES), "expected_shape": list(EXPECTED_SHAPE),
        "expected_spacing_mm": list(EXPECTED_SPACING), "allowed_segmentation_labels": sorted(ALLOWED_LABELS),
        "source": {
            "archive": args.archive.name, "archive_sha256": sha256_file(args.archive),
            "mapping": args.mapping.name, "mapping_sha256": sha256_file(args.mapping),
        },
        "site_counts": dict(sorted(Counter(record["site_id"] for record in records).items())),
        "subjects_manifest": {"path": jsonl.name, "sha256": sha256_file(jsonl)},
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("BRATS 2023 IMAGE AND MANIFEST CONTRACT: PASSED")


if __name__ == "__main__":
    main()
