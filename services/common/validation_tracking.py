"""Attach reference-based validation evidence to an inference MLflow run."""
from __future__ import annotations

import importlib
import os
from pathlib import Path


def log_validation_to_run(
    validation: dict,
    artifact_path: str | Path,
    run_id: str,
    evaluator_git_commit: str,
    checksums: dict,
    mlflow_module=None,
) -> dict:
    """Log validation evidence to the MLflow run that produced the prediction."""

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        return {
            "enabled": False,
            "status": "disabled",
            "reason": "MLFLOW_TRACKING_URI is not configured",
        }

    try:
        mlflow = mlflow_module or importlib.import_module("mlflow")
        mlflow.set_tracking_uri(tracking_uri)

        metrics = {}
        for region, values in validation["metrics"].items():
            for name, value in values.items():
                if value is not None:
                    metrics[f"validation.{region}.{name}"] = float(value)

        gate = validation["integration_gate"]
        metrics["validation.gate_passed"] = float(bool(gate["passed"]))
        if gate.get("observed") is not None:
            metrics["validation.gate_observed"] = float(gate["observed"])

        tags = {
            "validation.status": (
                "passed" if gate["passed"] else "failed"
            ),
            "validation.scope": gate["scope"],
            "validation.policy_name": gate["name"],
            "validation.policy_version": gate["policy_version"],
            "validation.dataset_id": validation["dataset_id"],
            "validation.subject": validation["subject"],
            "validation.evaluator_git_commit": evaluator_git_commit,
        }

        for name, value in checksums.items():
            if value:
                tags[f"validation.checksum.{name}"] = value

        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics)
            mlflow.set_tags(tags)
            mlflow.log_artifact(
                str(Path(artifact_path)),
                artifact_path="validation",
            )

        return {
            "enabled": True,
            "status": "succeeded",
            "tracking_uri": tracking_uri,
            "run_id": run_id,
            "gate_passed": bool(gate["passed"]),
            "artifact_path": "validation",
        }

    except Exception as exc:
        return {
            "enabled": True,
            "status": "failed",
            "tracking_uri": tracking_uri,
            "run_id": run_id,
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
        }
