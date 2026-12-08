from copy import deepcopy

import pytest
import yaml

from models.registry import load_config
from models.releases import load_release_config, model_release


def test_every_runtime_model_has_one_release():
    runtime_models = set(load_config()["models"])
    release_data = load_release_config()
    release_models = set(release_data["releases"])

    assert runtime_models == release_models


def test_release_ids_are_unique():
    release_data = load_release_config()
    release_ids = [
        release["release_id"]
        for release in release_data["releases"].values()
    ]

    assert len(release_ids) == len(set(release_ids))


def test_current_releases_are_evaluation_only():
    release_data = load_release_config()

    for model_id in release_data["releases"]:
        release = model_release(model_id, release_data)
        assert release["lifecycle_state"] == "evaluation_only"
        assert release["approval"]["status"] == "not_reviewed"
        assert release["allowed_environments"] == ["development"]


def test_demo_approval_fails_without_evidence(tmp_path):
    release_data = deepcopy(load_release_config())
    release = release_data["releases"]["monai_brats_mri"]

    release["lifecycle_state"] = "demo_approved"
    release["approval"]["status"] = "approved"

    invalid_manifest = tmp_path / "model_releases.yaml"
    invalid_manifest.write_text(
        yaml.safe_dump(release_data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="lacks evidence"):
        load_release_config(invalid_manifest)
