import os
from pathlib import Path

import mlflow


tracking_uri = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000",
)

mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("mri-mlops-foundation-smoke-test")

artifact_path = Path("/tmp/mri-mlops-smoke-test.txt")
artifact_path.write_text(
    "MRI MLOps foundation artifact storage is working.\n",
    encoding="utf-8",
)

with mlflow.start_run(run_name="foundation-check") as run:
    mlflow.log_param("pipeline_stage", "mlops-foundation")
    mlflow.log_param("input_type", "synthetic-test")
    mlflow.log_metric("test_dice_score", 0.91)
    mlflow.log_artifact(artifact_path, artifact_path="verification")

    print(f"run_id={run.info.run_id}")
    print(f"artifact_uri={run.info.artifact_uri}")
