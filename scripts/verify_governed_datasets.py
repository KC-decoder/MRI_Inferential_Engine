#!/usr/bin/env python3
"""Cross-check the governed registry against its Git/DVC manifest metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml


SHA256 = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA = re.compile(r"^[0-9a-f]{40}$")
DVC_DIR = re.compile(r"^[0-9a-f]{32}\.dir$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(registry_path: Path, manifest_path: Path, dvc_path: Path) -> None:
    registry = json.loads(registry_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    dvc = yaml.safe_load(dvc_path.read_text())
    datasets = registry.get("datasets", [])
    if len(datasets) != 1:
        raise ValueError("registry must contain exactly one smoke dataset")
    dataset = datasets[0]

    if dataset["dataset_id"] != manifest["dataset_id"]:
        raise ValueError("registry/manifest dataset_id mismatch")
    if dataset["manifest_sha256"] != sha256_file(manifest_path):
        raise ValueError("registry manifest SHA-256 mismatch")
    if dataset["dvc_hash"] != dvc["outs"][0]["md5"]:
        raise ValueError("registry/DVC directory hash mismatch")
    if dataset["dvc_file"] != str(dvc_path):
        raise ValueError("registry DVC path mismatch")
    if not DVC_DIR.fullmatch(dataset["dvc_hash"]):
        raise ValueError("invalid DVC directory hash")
    if not GIT_SHA.fullmatch(dataset["git_commit"]):
        raise ValueError("invalid dataset Git commit")
    if not GIT_SHA.fullmatch(dataset["evaluator_git_commit"]):
        raise ValueError("invalid evaluator Git commit")

    files = {item["path"]: item for item in manifest["files"]}
    manifest_subjects = set(manifest["source"]["subjects"])
    registered_subjects = set(dataset["subjects"])
    if registered_subjects != manifest_subjects:
        raise ValueError("registry/manifest subject mismatch")

    required_sequences = set(manifest["preparation"]["channels"])
    for subject, case in dataset["subjects"].items():
        if set(case["inputs"]) != required_sequences:
            raise ValueError(f"{subject}: input sequence contract mismatch")
        for sequence, digest in case["inputs"].items():
            path = f"{subject}/{sequence}.nii.gz"
            if path not in files or files[path]["sha256"] != digest:
                raise ValueError(f"{subject}: {sequence} hash mismatch")
            if not SHA256.fullmatch(digest):
                raise ValueError(f"{subject}: invalid {sequence} SHA-256")
        reference_path = case["reference_path"]
        if reference_path not in files:
            raise ValueError(f"{subject}: reference absent from manifest")
        if files[reference_path]["sha256"] != case["reference_file_sha256"]:
            raise ValueError(f"{subject}: reference file hash mismatch")
        if not SHA256.fullmatch(case["reference_array_sha256"]):
            raise ValueError(f"{subject}: invalid reference array SHA-256")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=Path("configs/governed_datasets.json"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/datasets/brats-smoke-manifest.json"),
    )
    parser.add_argument("--dvc", type=Path, default=Path("datasets/brats-smoke.dvc"))
    args = parser.parse_args()
    verify(args.registry, args.manifest, args.dvc)
    print("GOVERNED DATASET REGISTRY: VERIFIED")


if __name__ == "__main__":
    main()
