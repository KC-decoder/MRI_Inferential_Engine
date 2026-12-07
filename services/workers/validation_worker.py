"""CPU worker for protected offline validation jobs."""
from __future__ import annotations

import logging
import os
import socket
import threading
import time
from pathlib import Path

from services.common import db
from services.common.validation import (
    ValidationError,
    retry_validation_tracking,
    validate_job,
)

log = logging.getLogger("validation-worker")


try:
    from prometheus_client import (
        Counter,
        Gauge,
        Histogram,
        start_http_server,
    )

    M_VALIDATION_JOBS = Counter(
        "mri_validation_jobs_total",
        "Validation jobs processed",
        ["outcome"],
    )
    M_VALIDATION_DURATION = Histogram(
        "mri_validation_job_seconds",
        "Validation job duration",
        buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120),
    )
    M_VALIDATION_RECOVERIES = Counter(
        "mri_validation_recoveries_total",
        "Stale validation jobs recovered",
        ["outcome"],
    )
    M_VALIDATION_UP = Gauge(
        "mri_validation_worker_up",
        "Validation worker process is running",
    )
except ImportError:  # pragma: no cover
    start_http_server = None


class ValidationWorker:
    def __init__(
        self,
        poll_s: float = 1.0,
        heartbeat_s: float | None = None,
        recovery_s: float | None = None,
        stale_after_s: float | None = None,
    ):
        self.poll_s = poll_s
        self.heartbeat_s = heartbeat_s or float(
            os.environ.get("VALIDATION_HEARTBEAT_S", "10")
        )
        self.recovery_s = recovery_s or float(
            os.environ.get("VALIDATION_RECOVERY_S", "30")
        )
        self.stale_after_s = stale_after_s or float(
            os.environ.get("VALIDATION_STALE_AFTER_S", "90")
        )
        self.worker_id = f"{socket.gethostname()}:{os.getpid()}:validation"
        self.connection = db.connect()
        self.artifacts_root = Path(
            os.environ.get("ARTIFACTS_DIR", "artifacts")
        )
        self.validation_root = Path(
            os.environ.get("VALIDATION_DATA_DIR", "/validation-data")
        )
        self._last_recovery = 0.0


    def _heartbeat_loop(
        self,
        validation_job_id: str,
        stop: threading.Event,
    ) -> None:
        connection = db.connect()
        try:
            while not stop.wait(self.heartbeat_s):
                db.heartbeat_validation(connection, validation_job_id)
        finally:
            connection.close()


    def _recover_stale(self) -> None:
        recovered = db.recover_stale_validation_jobs(
            self.connection,
            stale_after_s=self.stale_after_s,
        )
        self._last_recovery = time.monotonic()
        for validation_job_id, status in recovered:
            log.warning(
                "recovered stale validation job %s as %s",
                validation_job_id,
                status,
            )
            if start_http_server is not None:
                M_VALIDATION_RECOVERIES.labels(status.lower()).inc()


    def run_once(self) -> bool:
        job = db.claim_validation_job(
            self.connection,
            self.worker_id,
        )

        if job is None:
            return False

        validation_job_id = job["validation_job_id"]
        started = time.monotonic()
        heartbeat_stop = threading.Event()
        heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            args=(validation_job_id, heartbeat_stop),
            name=f"validation-heartbeat-{validation_job_id[:8]}",
            daemon=True,
        )
        heartbeat_thread.start()

        try:
            inference = db.get_job(
                self.connection,
                job["inference_job_id"],
            )
            evaluation_case = db.get_evaluation_case(
                self.connection,
                job["evaluation_case_id"],
            )

            if inference is None:
                raise ValidationError("inference job not found")

            if evaluation_case is None:
                raise ValidationError("evaluation case not found")

            output_path = (
                self.artifacts_root
                / "validation"
                / f"{validation_job_id}.json"
            )

            stored_validation = job.get("result") or {}
            stored_tracking = (
                stored_validation.get("experiment_tracking") or {}
            )
            if (
                stored_validation
                and stored_tracking.get("status") != "succeeded"
            ):
                validation = retry_validation_tracking(
                    stored_validation,
                    output_path,
                )
            else:
                latest_review = db.latest_review(
                    self.connection,
                    inference["job_id"],
                )
                clinical_review_status = (
                    latest_review["status"]
                    if latest_review is not None
                    else "UNKNOWN"
                )
                validation = validate_job(
                    inference,
                    evaluation_case,
                    output_path,
                    artifacts_root=self.artifacts_root,
                    validation_root=self.validation_root,
                    clinical_review_status=clinical_review_status,
                )

            tracking = validation.get("experiment_tracking") or {}

            if tracking.get("status") != "succeeded":
                error = {
                    "type": "MLFLOW_TRACKING_FAILED",
                    "message": tracking.get("error")
                    or tracking.get("reason")
                    or "validation tracking did not succeed",
                }
                if job["attempts"] < job["max_attempts"]:
                    status = "QUEUED"
                    message = "retry after MLflow validation tracking failure"
                else:
                    status = "TRACKING_FAILED"
                    message = (
                        "validation completed but MLflow tracking failed "
                        "after maximum attempts"
                    )
            elif validation["integration_gate"]["passed"]:
                status = "PASSED"
                message = "validation passed"
                error = None
            else:
                status = "GATE_FAILED"
                message = "validation gate failed"
                error = None

            fields = {"result": validation}
            if error is not None:
                fields["error"] = error
            if status == "QUEUED":
                fields["worker_id"] = None

            db.transition_validation(
                self.connection,
                validation_job_id,
                status,
                message,
                **fields,
            )
            if start_http_server is not None:
                M_VALIDATION_JOBS.labels(status.lower()).inc()

        except Exception as exc:
            log.exception(
                "validation job failed: %s",
                validation_job_id,
            )

            error = {
                "type": type(exc).__name__,
                "message": str(exc)[:500],
            }

            if job["attempts"] < job["max_attempts"]:
                db.transition_validation(
                    self.connection,
                    validation_job_id,
                    "QUEUED",
                    f"retry after validation failure: {error['type']}",
                    error=error,
                    worker_id=None,
                )
                outcome = "retry"
            else:
                db.transition_validation(
                    self.connection,
                    validation_job_id,
                    "FAILED",
                    str(exc),
                    error=error,
                )
                outcome = "failed"
            if start_http_server is not None:
                M_VALIDATION_JOBS.labels(outcome).inc()

        finally:
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=self.heartbeat_s + 1.0)
            if start_http_server is not None:
                M_VALIDATION_DURATION.observe(time.monotonic() - started)

        return True

    def run_forever(self) -> None:
        self._recover_stale()

        while True:
            if time.monotonic() - self._last_recovery >= self.recovery_s:
                self._recover_stale()

            claimed = self.run_once()

            if not claimed:
                time.sleep(self.poll_s)


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
    )

    metrics_port = int(
        os.environ.get("VALIDATION_METRICS_PORT", "9102")
    )
    if start_http_server is not None and metrics_port:
        start_http_server(metrics_port)
        M_VALIDATION_UP.set(1)

    ValidationWorker().run_forever()


if __name__ == "__main__":
    main()
