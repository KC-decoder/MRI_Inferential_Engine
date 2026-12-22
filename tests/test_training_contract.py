import json
from pathlib import Path

import pytest

from federated.training import train_centralized
import numpy as np
import torch

from federated.training.train_centralized import (
    build_model,
    crop_or_pad,
    dice_scores,
    target_channels,
)


ROOT = Path(__file__).parents[1]
CONFIG = json.loads((ROOT / "configs/train-centralized-brats2023.json").read_text())


VALID_COMMIT = "4d22958f6dfdf62e47706d387fb2ad90bdd31141"


def test_repository_commit_accepts_valid_full_hash(monkeypatch):
    monkeypatch.setenv("FEDERATED_GIT_COMMIT", VALID_COMMIT)

    assert train_centralized.repository_commit() == VALID_COMMIT


def test_repository_commit_rejects_missing_variable(monkeypatch):
    monkeypatch.delenv("FEDERATED_GIT_COMMIT", raising=False)

    with pytest.raises(
        RuntimeError,
        match="FEDERATED_GIT_COMMIT must contain",
    ):
        train_centralized.repository_commit()


@pytest.mark.parametrize(
    "invalid_commit",
    [
        "4d22958",                                  # abbreviated hash
        "not-a-git-commit",                         # arbitrary text
        "g" * 40,                                   # non-hexadecimal
        "A" * 40,                                   # uppercase not canonical
        "4d22958f6dfdf62e47706d387fb2ad90bdd311410", # 41 characters
    ],
)
def test_repository_commit_rejects_malformed_value(
    monkeypatch,
    invalid_commit,
):
    monkeypatch.setenv("FEDERATED_GIT_COMMIT", invalid_commit)

    with pytest.raises(
        RuntimeError,
        match="FEDERATED_GIT_COMMIT must contain",
    ):
        train_centralized.repository_commit()


def test_training_contract_matches_upstream_segresnet():
    assert CONFIG["model"] == {
        "architecture": "SegResNet",
        "spatial_dims": 3,
        "in_channels": 4,
        "out_channels": 3,
        "init_filters": 16,
        "dropout_prob": 0.2,
        "blocks_down": [1, 2, 2, 4],
        "blocks_up": [1, 1, 1],
    }
    assert CONFIG["training"]["epochs"] == 300
    assert CONFIG["training"]["learning_rate"] == 0.0001
    assert CONFIG["dataset"]["modality_order"] == ["t1c", "t1n", "t2w", "t2f"]
    assert CONFIG["training"]["validation_cases"] == 8
    assert CONFIG["training"]["smoke_validation_cases"] == 1
    assert CONFIG["training"]["checkpoint_metric"] == "mean_dice"


def test_target_mapping_and_deterministic_crop():
    labels = np.zeros((20, 20, 20), dtype=np.uint8)
    labels[8:12, 8:12, 8:12] = 1
    labels[9:11, 9:11, 9:11] = 3
    target = target_channels(labels)
    assert target.shape == (3, 20, 20, 20)
    assert target[0].sum() == target[1].sum()
    assert target[2].sum() == 8
    image = np.zeros((4, 20, 20, 20), dtype=np.float32)
    first = crop_or_pad(image, target, (16, 16, 16))
    second = crop_or_pad(image, target, (16, 16, 16))
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_model_produces_three_brats_channels():
    model = build_model(CONFIG).eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 4, 32, 32, 32))
    assert output.shape == (1, 3, 32, 32, 32)


def test_dice_scores_are_region_specific_and_bounded():
    target = torch.zeros(1, 3, 4, 4, 4)
    target[:, 0, 1:3, 1:3, 1:3] = 1
    target[:, 1, 1:3, 1:3, 1:3] = 1
    target[:, 2, 1:2, 1:2, 1:2] = 1
    logits = torch.where(
        target > 0,
        torch.tensor(20.0),
        torch.tensor(-20.0),
    )

    assert dice_scores(logits, target) == {
        "TC": 1.0,
        "WT": 1.0,
        "ET": 1.0,
        "mean_dice": 1.0,
    }
