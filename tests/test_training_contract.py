import json
from pathlib import Path

import numpy as np
import torch

from federated.training.train_centralized import build_model, crop_or_pad, target_channels


ROOT = Path(__file__).parents[1]
CONFIG = json.loads((ROOT / "configs/train-centralized-brats2023.json").read_text())


def test_training_contract_matches_upstream_segresnet():
    assert CONFIG["model"] == {
        "architecture": "SegResNet",
        "spatial_dims": 3,
        "in_channels": 4,
        "out_channels": 3,
        "init_filters": 16,
        "dropout_prob": 0.2,
    }
    assert CONFIG["training"]["epochs"] == 300
    assert CONFIG["training"]["learning_rate"] == 0.0001
    assert CONFIG["dataset"]["modality_order"] == ["t1n", "t1c", "t2w", "t2f"]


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
