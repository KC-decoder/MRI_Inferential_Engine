"""Validated model-release lifecycle metadata."""
from __future__ import annotations

import os
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RELEASES = ROOT / "configs" / "model_releases.yaml"

VALID_STATES = {
    "evaluation_only",
    "demo_approved",
    "production_approved",
    "retired",
}

VALID_APPROVAL_STATUSES = {
    "not_reviewed",
    "approved",
    "rejected",
}


def load_release_config(path: str | Path | None = None) -> dict:
    path = Path(
        path
        or os.environ.get("MODEL_RELEASES_CONFIG", DEFAULT_RELEASES)
    )
    data = yaml.safe_load(path.read_text())

    if data.get("schema_version") != "1.0":
        raise ValueError("unsupported model-release schema version")

    releases = data.get("releases")
    if not isinstance(releases, dict) or not releases:
        raise ValueError("model-release manifest contains no releases")

    for model_id, release in releases.items():
        _validate_release(model_id, release)

    return data


def model_release(model_id: str, data: dict | None = None) -> dict:
    data = data or load_release_config()
    try:
        return data["releases"][model_id]
    except KeyError as exc:
        available = sorted(data["releases"])
        raise KeyError(
            f"no release metadata for {model_id!r}; available: {available}"
        ) from exc


def _validate_release(model_id: str, release: dict) -> None:
    required = {
        "release_id",
        "source_type",
        "lifecycle_state",
        "allowed_environments",
        "approval",
    }
    missing = sorted(required - set(release))
    if missing:
        raise ValueError(
            f"{model_id}: missing release fields: {missing}"
        )

    state = release["lifecycle_state"]
    if state not in VALID_STATES:
        raise ValueError(
            f"{model_id}: invalid lifecycle_state {state!r}"
        )

    approval = release["approval"]
    status = approval.get("status")
    if status not in VALID_APPROVAL_STATUSES:
        raise ValueError(
            f"{model_id}: invalid approval status {status!r}"
        )

    if state in {"demo_approved", "production_approved"}:
        required_evidence = {
            "mlflow_registered_model": release.get(
                "mlflow_registered_model"
            ),
            "mlflow_model_version": release.get(
                "mlflow_model_version"
            ),
            "validation_dataset_dvc": release.get(
                "validation_dataset_dvc"
            ),
            "approved_by": approval.get("approved_by"),
            "approved_at": approval.get("approved_at"),
            "evidence_uri": approval.get("evidence_uri"),
        }
        absent = sorted(
            key for key, value in required_evidence.items()
            if not value
        )
        if status != "approved" or absent:
            raise ValueError(
                f"{model_id}: approved release lacks evidence: {absent}"
            )

    if state == "production_approved":
        environments = set(release["allowed_environments"])
        if "production" not in environments:
            raise ValueError(
                f"{model_id}: production approval must allow production"
            )
