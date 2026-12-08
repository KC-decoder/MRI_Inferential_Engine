from types import SimpleNamespace

from services.common.mlflow_tracking import (
    log_completed_inference,
    tracking_allows_promotion,
)


def _provenance():
    return {
        "job_id": "job-123",
        "model_id": "monai_brats_mri",
        "model_release": {
            "release_id": "brats-evaluation",
            "lifecycle_state": "evaluation_only",
        },
        "model_config_hash": "abc123",
        "config_version": "1",
        "adapter_version": "2",
        "environment": {
            "platform_git_commit": "deadbeef",
        },
        "timings_s": {
            "preprocess": 1.5,
            "inference": 2.5,
        },
        "peak_gpu_mem_bytes": 1024,
    }


class FakeRun:
    def __init__(self):
        self.info = SimpleNamespace(
            experiment_id="experiment-1",
            run_id="run-1",
            artifact_uri="mlflow-artifacts:/1/run-1/artifacts",
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


class FakeMlflow:
    def __init__(self):
        self.tracking_uri = None
        self.experiment_name = None
        self.params = {}
        self.metrics = {}
        self.tags = {}
        self.artifacts = []

    def set_tracking_uri(self, uri):
        self.tracking_uri = uri

    def set_experiment(self, name):
        self.experiment_name = name

    def start_run(self, run_name):
        self.run_name = run_name
        return FakeRun()

    def log_params(self, values):
        self.params.update(values)

    def log_metrics(self, values):
        self.metrics.update(values)

    def log_metric(self, name, value):
        self.metrics[name] = value

    def set_tags(self, values):
        self.tags.update(values)

    def log_artifact(self, path, artifact_path=None):
        self.artifacts.append((path, artifact_path))


class BrokenMlflow:
    def set_tracking_uri(self, uri):
        raise ConnectionError("tracking server unavailable")


def test_tracking_is_disabled_without_uri(monkeypatch, tmp_path):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    receipt = log_completed_inference(_provenance(), tmp_path)

    assert receipt["enabled"] is False
    assert receipt["status"] == "disabled"


def test_tracking_logs_metadata_and_artifacts(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI",
        "http://mlflow:5000",
    )
    (tmp_path / "measurements.json").write_text("[]")
    fake = FakeMlflow()

    receipt = log_completed_inference(
        _provenance(),
        tmp_path,
        mlflow_module=fake,
    )

    assert receipt["status"] == "succeeded"
    assert receipt["run_id"] == "run-1"
    assert fake.params["model_id"] == "monai_brats_mri"
    assert fake.metrics["stage_seconds.inference"] == 2.5
    assert fake.tags["job_id"] == "job-123"
    assert len(fake.artifacts) == 1


def test_tracking_failure_does_not_raise(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI",
        "http://mlflow:5000",
    )

    receipt = log_completed_inference(
        _provenance(),
        tmp_path,
        mlflow_module=BrokenMlflow(),
    )

    assert receipt["enabled"] is True
    assert receipt["status"] == "failed"
    assert receipt["error_type"] == "ConnectionError"


def test_promotion_allowed_when_tracking_is_disabled():
    assert tracking_allows_promotion({}, "APPROVED", "") is True


def test_promotion_requires_successful_receipt_when_tracking_is_enabled():
    uri = "http://mlflow:5000"

    assert tracking_allows_promotion({}, "APPROVED", uri) is False
    assert tracking_allows_promotion(
        {"experiment_tracking": {"status": "failed"}},
        "APPROVED",
        uri,
    ) is False
    assert tracking_allows_promotion(
        {"experiment_tracking": {"status": "succeeded"}},
        "APPROVED",
        uri,
    ) is True
    assert tracking_allows_promotion(
        {"experiment_tracking": {"status": "succeeded"}},
        "CORRECTED",
        uri,
    ) is True


def test_non_promoting_review_decisions_remain_available():
    uri = "http://mlflow:5000"
    failed = {"experiment_tracking": {"status": "failed"}}

    for status in ("REJECTED", "CORRECTION_REQUIRED"):
        assert tracking_allows_promotion(failed, status, uri) is True
