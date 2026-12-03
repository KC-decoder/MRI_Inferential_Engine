"""Optional MLflow tracking for completed inference jobs."""
from __future__ import annotations

import importlib
import os
from pathlib import Path


DEFAULT_EXPERIMENT = "mri-inference"


def log_completed_inference(
    provenance: dict,
    artifact_dir: str | Path,
    mlflow_module=None,
) -> dict:
    """Mirror completed inference evidence to MLflow.

    Tracking is optional and failure-isolated. This function always returns
    a receipt instead of raising an MLflow error into the inference pipeline.
    """
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        return {
            "enabled": False,
            "status": "disabled",
            "reason": "MLFLOW_TRACKING_URI is not configured",
        }

    experiment_name = os.environ.get(
        "MLFLOW_INFERENCE_EXPERIMENT",
        DEFAULT_EXPERIMENT,
    )
    artifact_dir = Path(artifact_dir)

    try:
        mlflow = mlflow_module or importlib.import_module("mlflow")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        release = provenance.get("model_release") or {}
        environment = provenance.get("environment") or {}
        timings = provenance.get("timings_s") or {}

        run_name = f"inference-{provenance['job_id']}"

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({
                "model_id": provenance.get("model_id"),
                "release_id": release.get("release_id"),
                "lifecycle_state": release.get("lifecycle_state"),
                "model_config_hash": provenance.get(
                    "model_config_hash"
                ),
                "config_version": provenance.get("config_version"),
                "adapter_version": provenance.get("adapter_version"),
                "platform_git_commit": environment.get(
                    "platform_git_commit"
                ),
            })

            mlflow.log_metrics({
                f"stage_seconds.{name}": float(value)
                for name, value in timings.items()
            })
            mlflow.log_metric(
                "peak_gpu_mem_bytes",
                float(provenance.get("peak_gpu_mem_bytes", 0)),
            )

            mlflow.set_tags({
                "job_id": provenance["job_id"],
                "tracking_kind": "inference",
                "review_state": "PENDING_REVIEW",
            })

            for filename in (
                "measurements.json",
                "segmentation.nii.gz",
                "seg.dcm",
                "sr.dcm",
            ):
                path = artifact_dir / filename
                if path.is_file():
                    mlflow.log_artifact(
                        str(path),
                        artifact_path="inference_outputs",
                    )

            return {
                "enabled": True,
                "status": "succeeded",
                "tracking_uri": tracking_uri,
                "experiment_name": experiment_name,
                "experiment_id": run.info.experiment_id,
                "run_id": run.info.run_id,
                "artifact_uri": run.info.artifact_uri,
            }

    except Exception as exc:  # tracking must not invalidate inference
        return {
            "enabled": True,
            "status": "failed",
            "tracking_uri": tracking_uri,
            "experiment_name": experiment_name,
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
        }
def tracking_allows_promotion(
    provenance: dict | None,
    review_status: str,
    tracking_uri: str | None,
) -> bool:
    """Require successful tracking for evidence-accepting review decisions."""
    if not (tracking_uri or "").strip():
        return True
    if review_status not in {"APPROVED", "CORRECTED"}:
        return True
    receipt = (provenance or {}).get("experiment_tracking") or {}
    return receipt.get("status") == "succeeded"
