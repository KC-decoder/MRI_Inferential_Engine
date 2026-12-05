from types import SimpleNamespace

from services.common.validation_tracking import log_validation_to_run


def validation_result():
    return {
        "dataset_id": "msd-task01-brats-smoke-v1",
        "subject": "BRATS_002",
        "metrics": {
            "TC": {
                "dice": 0.91,
                "precision": 0.90,
                "recall": 0.92,
                "relative_volume_error": 0.08,
            },
            "WT": {
                "dice": 0.89,
                "precision": 0.83,
                "recall": 0.96,
                "relative_volume_error": 0.20,
            },
            "ET": {
                "dice": 0.87,
                "precision": 0.85,
                "recall": 0.89,
                "relative_volume_error": None,
            },
        },
        "integration_gate": {
            "name": "wt_relative_volume_error",
            "policy_version": "existing-integration-contract-v1",
            "threshold_lte": 0.25,
            "observed": 0.20,
            "passed": True,
            "scope": "engineering_smoke_only",
        },
    }


class FakeRun:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


class FakeMlflow:
    def __init__(self):
        self.tracking_uri = None
        self.run_id = None
        self.metrics = {}
        self.tags = {}
        self.artifacts = []

    def set_tracking_uri(self, uri):
        self.tracking_uri = uri

    def start_run(self, run_id):
        self.run_id = run_id
        return FakeRun()

    def log_metrics(self, values):
        self.metrics.update(values)

    def set_tags(self, values):
        self.tags.update(values)

    def log_artifact(self, path, artifact_path=None):
        self.artifacts.append((path, artifact_path))


class BrokenMlflow:
    def set_tracking_uri(self, uri):
        raise ConnectionError("MLflow unavailable")


def test_validation_tracking_disabled_without_uri(monkeypatch, tmp_path):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    artifact = tmp_path / "metrics.json"
    artifact.write_text("{}")

    receipt = log_validation_to_run(
        validation_result(),
        artifact,
        "run-123",
        "a" * 40,
        {},
    )

    assert receipt["status"] == "disabled"
    assert receipt["enabled"] is False


def test_validation_tracking_logs_to_existing_run(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    artifact = tmp_path / "metrics.json"
    artifact.write_text("{}")
    fake = FakeMlflow()

    receipt = log_validation_to_run(
        validation_result(),
        artifact,
        "run-123",
        "a" * 40,
        {
            "prediction_file_sha256": "b" * 64,
            "reference_file_sha256": "c" * 64,
        },
        mlflow_module=fake,
    )

    assert receipt["status"] == "succeeded"
    assert fake.run_id == "run-123"
    assert fake.metrics["validation.TC.dice"] == 0.91
    assert fake.metrics["validation.gate_passed"] == 1.0
    assert fake.tags["validation.status"] == "passed"
    assert fake.tags["validation.subject"] == "BRATS_002"
    assert (
        fake.tags["validation.checksum.prediction_file_sha256"]
        == "b" * 64
    )
    assert fake.artifacts == [(str(artifact), "validation")]


def test_validation_tracking_failure_is_reported(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    artifact = tmp_path / "metrics.json"
    artifact.write_text("{}")

    receipt = log_validation_to_run(
        validation_result(),
        artifact,
        "run-123",
        "a" * 40,
        {},
        mlflow_module=BrokenMlflow(),
    )

    assert receipt["status"] == "failed"
    assert receipt["error_type"] == "ConnectionError"
