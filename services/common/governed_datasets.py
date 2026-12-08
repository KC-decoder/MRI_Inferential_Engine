"""Server-side recognition of immutable, DVC-governed evaluation inputs."""
from __future__ import annotations

import json
import os
from pathlib import Path

from services.ingestion.volume import sha256_file


class GovernedDatasetError(RuntimeError):
    """The governed registry or protected evidence failed integrity checks."""


def _inside(root: Path, relative_path: str) -> Path:
    root = root.resolve()
    resolved = (root / relative_path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise GovernedDatasetError(
            f"governed path escapes validation root: {relative_path}"
        ) from exc
    return resolved


def recognize_governed_study(
    series: list[dict],
    registry_path: str | Path | None = None,
    validation_root: str | Path | None = None,
) -> dict | None:
    """Return verified evidence for an exact sequence/hash match, else ``None``."""
    registry_path = Path(
        registry_path
        or os.environ.get(
            "GOVERNED_DATASETS_CONFIG",
            "configs/governed_datasets.json",
        )
    )
    validation_root = Path(
        validation_root
        or os.environ.get("VALIDATION_DATA_DIR", "/validation-data")
    )
    registry = json.loads(registry_path.read_text())

    observed = {}
    for item in series:
        sequence = item.get("sequence")
        digest = item.get("sha256")
        if not sequence or not digest or sequence in observed:
            return None
        observed[sequence] = digest

    for dataset in registry.get("datasets", []):
        for subject, case in dataset.get("subjects", {}).items():
            if observed != case.get("inputs"):
                continue

            manifest = _inside(validation_root, dataset["manifest_path"])
            reference = _inside(validation_root, case["reference_path"])
            if not manifest.is_file():
                raise GovernedDatasetError(f"missing governed manifest: {manifest}")
            if not reference.is_file():
                raise GovernedDatasetError(f"missing protected reference: {reference}")
            if sha256_file(manifest) != dataset["manifest_sha256"]:
                raise GovernedDatasetError("governed manifest SHA-256 mismatch")
            if sha256_file(reference) != case["reference_file_sha256"]:
                raise GovernedDatasetError("protected reference SHA-256 mismatch")

            evidence = {
                key: dataset[key]
                for key in (
                    "dataset_id",
                    "dvc_file",
                    "dvc_hash",
                    "git_commit",
                    "manifest_sha256",
                )
            }
            evidence["verification_status"] = "server_verified"
            return {
                "subject": subject,
                "dataset_evidence": evidence,
                "evaluation_case": {
                    "dataset_id": dataset["dataset_id"],
                    "subject": subject,
                    "reference_path": f"/validation-data/{case['reference_path']}",
                    "reference_file_sha256": case["reference_file_sha256"],
                    "reference_array_sha256": case["reference_array_sha256"],
                    "evaluator_git_commit": dataset["evaluator_git_commit"],
                },
            }
    return None
