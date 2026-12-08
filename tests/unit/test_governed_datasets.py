import hashlib
import json

import pytest

from services.common.governed_datasets import (
    GovernedDatasetError,
    recognize_governed_study,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _registry(tmp_path):
    root = tmp_path / "protected"
    root.mkdir()
    manifest = root / "manifest.json"
    reference = root / "CASE_1" / "label.nii.gz"
    reference.parent.mkdir()
    manifest.write_bytes(b"manifest")
    reference.write_bytes(b"reference")
    registry = {
        "datasets": [{
            "dataset_id": "dataset-v1",
            "dvc_file": "datasets/example.dvc",
            "dvc_hash": "a" * 32 + ".dir",
            "git_commit": "b" * 40,
            "manifest_path": "manifest.json",
            "manifest_sha256": _sha(b"manifest"),
            "evaluator_git_commit": "c" * 40,
            "subjects": {
                "CASE_1": {
                    "inputs": {"T1": "1" * 64, "T2": "2" * 64},
                    "reference_path": "CASE_1/label.nii.gz",
                    "reference_file_sha256": _sha(b"reference"),
                    "reference_array_sha256": "d" * 64,
                }
            },
        }]
    }
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps(registry))
    return registry_path, root


def test_exact_hash_set_is_server_verified(tmp_path):
    registry, root = _registry(tmp_path)
    match = recognize_governed_study(
        [
            {"sequence": "T2", "sha256": "2" * 64},
            {"sequence": "T1", "sha256": "1" * 64},
        ],
        registry,
        root,
    )

    assert match["subject"] == "CASE_1"
    assert match["dataset_evidence"]["verification_status"] == "server_verified"
    assert match["evaluation_case"]["reference_path"] == "/validation-data/CASE_1/label.nii.gz"


@pytest.mark.parametrize(
    "series",
    [
        [{"sequence": "T1", "sha256": "9" * 64}, {"sequence": "T2", "sha256": "2" * 64}],
        [{"sequence": "T1", "sha256": "1" * 64}],
        [{"sequence": "T1", "sha256": "1" * 64}, {"sequence": "T1", "sha256": "1" * 64}],
    ],
)
def test_changed_missing_or_duplicate_inputs_are_not_recognized(tmp_path, series):
    registry, root = _registry(tmp_path)
    assert recognize_governed_study(series, registry, root) is None


def test_tampered_protected_manifest_is_rejected(tmp_path):
    registry, root = _registry(tmp_path)
    (root / "manifest.json").write_bytes(b"tampered")

    with pytest.raises(GovernedDatasetError, match="manifest SHA-256 mismatch"):
        recognize_governed_study(
            [{"sequence": "T1", "sha256": "1" * 64}, {"sequence": "T2", "sha256": "2" * 64}],
            registry,
            root,
        )
