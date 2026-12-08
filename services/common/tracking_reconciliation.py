"""Recover MLflow tracking for completed inference jobs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

from services.common import db
from services.common.mlflow_tracking import log_completed_inference


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str))
    temporary.replace(path)


def reconcile_tracking(
    connection,
    job_id: str,
    tracking_function: Callable = log_completed_inference,
) -> dict:
    """Retry tracking without rerunning model inference."""
    job = db.get_job(connection, job_id)
    if job is None:
        raise KeyError(f"job {job_id!r} not found")
    if not job.get("result") or not job.get("provenance"):
        raise ValueError("job has no completed inference evidence")

    result = dict(job["result"])
    provenance = dict(job["provenance"])

    provenance_value = result.get("provenance")
    if not provenance_value:
        raise ValueError("job result has no provenance path")

    provenance_path = Path(provenance_value)
    artifact_dir = provenance_path.parent

    # Recover from a previous attempt that wrote the file but failed before
    # updating SQLite. This prevents an unnecessary duplicate MLflow run.
    if provenance_path.is_file():
        disk_provenance = json.loads(provenance_path.read_text())
        disk_receipt = disk_provenance.get("experiment_tracking") or {}
        if disk_receipt.get("status") == "succeeded":
            result["provenance_sha256"] = _sha256_file(provenance_path)
            db.update_job_evidence(
                connection,
                job_id,
                result,
                disk_provenance,
                message="experiment tracking receipt recovered",
            )
            return disk_receipt

    existing_receipt = provenance.get("experiment_tracking") or {}
    if existing_receipt.get("status") == "succeeded":
        return existing_receipt

    receipt = tracking_function(provenance, artifact_dir)
    if receipt.get("status") != "succeeded":
        return receipt

    provenance["experiment_tracking"] = receipt
    _write_json_atomic(provenance_path, provenance)

    result["provenance"] = str(provenance_path)
    result["provenance_sha256"] = _sha256_file(provenance_path)

    db.update_job_evidence(
        connection,
        job_id,
        result,
        provenance,
        message="experiment tracking reconciled",
    )
    return receipt
