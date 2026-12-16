#!/usr/bin/env python3
"""Safely extract the governed BraTS 2023 GLI training archive."""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from brats2023_common import MODALITIES, archive_members


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-subjects", type=int, default=1251)
    args = parser.parse_args()
    members = archive_members(args.archive)
    if len(members) != args.expected_subjects:
        raise SystemExit(f"expected {args.expected_subjects} subjects, found {len(members)}")
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as zf:
        for number, subject in enumerate(sorted(members), 1):
            subject_dir = args.output / subject
            subject_dir.mkdir(exist_ok=True)
            for modality in MODALITIES:
                destination = subject_dir / f"{subject}-{modality}.nii.gz"
                if not destination.exists() or destination.stat().st_size != members[subject][modality].file_size:
                    temporary = destination.with_suffix(destination.suffix + ".partial")
                    with zf.open(members[subject][modality]) as source, temporary.open("wb") as target:
                        shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
                    temporary.replace(destination)
            if number % 100 == 0 or number == len(members):
                print(f"extracted {number}/{len(members)} subjects", flush=True)
    print("BRATS 2023 SAFE EXTRACTION: PASSED")


if __name__ == "__main__":
    main()
