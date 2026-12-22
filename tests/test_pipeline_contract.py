"""Tests for behavior that must survive changes to training and inference."""
from copy import deepcopy
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from monai.transforms import NormalizeIntensity

from federated.training import train_centralized as training
from federated.training.pipeline_contract import (
    export_labelmap, load_contract, load_image_case, load_reference,
    normalize_image_stack, reference_channels, validate_dataset_config,
)

ROOT = Path(__file__).parents[1]


@pytest.fixture
def contract():
    return load_contract()


@pytest.fixture
def config():
    return json.loads((ROOT / "configs/train-centralized-brats2023.json").read_text())


@pytest.fixture
def case(tmp_path):
    rng = np.random.default_rng(19)
    modalities = {}
    for name in ("t1n", "t2f", "t1c", "t2w"):
        data = rng.normal(30, 8, (12, 12, 12)).astype(np.float32)
        data[:4] = 0
        path = tmp_path / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(data, np.eye(4)), path)
        modalities[name] = {"path": str(path)}
    labels = np.zeros((12, 12, 12), dtype=np.uint8)
    labels[4:8, 4:8, 4:8] = 2
    labels[5:8, 5:8, 5:8] = 1
    labels[6:8, 6:8, 6:8] = 3
    path = tmp_path / "seg.nii.gz"
    nib.save(nib.Nifti1Image(labels, np.eye(4)), path)
    modalities["seg"] = {"path": str(path)}
    return {"subject_id": "synthetic-contract-case", "modalities": modalities}


def test_contract_checks_pinned_upstream_content(contract):
    validate_dataset_config(json.loads((ROOT / "configs/train-centralized-brats2023.json").read_text()), contract)
    upstream = json.loads((ROOT / contract["upstream"]["inference_config"]).read_text())
    transforms = upstream["preprocessing"]["transforms"]
    normalization = next(x for x in transforms if x["_target_"] == "NormalizeIntensityd")
    assert normalization["nonzero"] is contract["normalization"]["nonzero"]
    assert normalization["channel_wise"] is contract["normalization"]["channel_wise"]
    metadata = json.loads((ROOT / "upstream/monai-brats-segresnet-0.5.4/configs/metadata.json").read_text())
    names = metadata["network_data_format"]["inputs"]["image"]["channel_def"]
    assert [names[str(i)] for i in range(4)] == [m["inference_name"] for m in contract["modalities"]]


@pytest.mark.parametrize("order, message", [
    (["t1c", "t1n", "t2w"], "missing or unsupported"),
    (["t1c", "t1n", "t2w", "adc"], "missing or unsupported"),
    (["t1c", "t1n", "t2w", "t2w"], "duplicate"),
    (["t1n", "t1c", "t2w", "t2f"], "channel order"),
])
def test_invalid_sequence_definitions_fail(config, contract, order, message):
    config["dataset"]["modality_order"] = order
    with pytest.raises(ValueError, match=message):
        validate_dataset_config(config, contract)


def test_loader_uses_named_sequences_and_upstream_normalization(case, config, contract):
    image, _ = load_image_case(case, config, contract)
    raw = np.stack([np.asarray(nib.load(case["modalities"][key]["path"]).dataobj, dtype=np.float32)
                    for key in config["dataset"]["modality_order"]])
    expected = NormalizeIntensity(nonzero=True, channel_wise=True)(torch.from_numpy(raw))
    assert image.dtype == torch.float32
    assert torch.equal(image[0], expected)
    assert torch.count_nonzero(image[:, :, :4]) == 0
    for channel in image[0]:
        values = channel[4:]
        assert abs(float(values.mean())) < 1e-5
        assert abs(float(values.std(unbiased=False)) - 1) < 1e-5


def test_normalization_constant_and_empty_channels(contract):
    image = np.zeros((4, 4, 4, 4), dtype=np.float32)
    image[1, 1:3] = 7
    image[2] = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
    image[3] = -image[2]
    result = normalize_image_stack(image, contract)
    assert torch.isfinite(result).all()
    assert not result[0, :2].any()
    assert torch.equal(result[0, 2], -result[0, 3])


def test_missing_sequence_fails_before_stacking(case, config, contract):
    del case["modalities"]["t1c"]
    with pytest.raises(ValueError, match="missing required sequence t1c"):
        load_image_case(case, config, contract)


@pytest.mark.parametrize("kind", ["shape", "affine", "spacing", "nonfinite", "four_dimensional"])
def test_invalid_mri_geometry_or_values_fail(case, config, contract, kind):
    path = case["modalities"]["t2w"]["path"]
    data = np.ones((12, 12, 12), dtype=np.float32)
    affine = np.eye(4)
    if kind == "shape":
        data = data[:8]
    elif kind == "affine":
        affine[0, 3] = 10
    elif kind == "spacing":
        affine[0, 0] = 2
    elif kind == "nonfinite":
        data[0, 0, 0] = np.nan
    else:
        data = data[..., None]
    nib.save(nib.Nifti1Image(data, affine), path)
    with pytest.raises(ValueError):
        load_image_case(case, config, contract)


def test_reference_grid_must_match_all_mri_sequences(case, config, contract):
    _, geometry = load_image_case(case, config, contract)
    affine = np.eye(4)
    affine[1, 3] = 2
    nib.save(nib.Nifti1Image(np.zeros((12, 12, 12), dtype=np.uint8), affine), case["modalities"]["seg"]["path"])
    with pytest.raises(ValueError, match="shape or affine"):
        load_reference(case, geometry, contract)


@pytest.mark.parametrize("invalid", [4.0, 1.5, -1.0, float("nan")])
def test_reference_convention_rejects_wrong_or_fractional_labels(contract, invalid):
    labels = np.zeros((2, 2, 2), dtype=np.float32)
    labels[0, 0, 0] = invalid
    with pytest.raises(ValueError, match="invalid BraTS 2023 labels"):
        reference_channels(labels, contract)


def test_label_translation_preserves_tissue_meaning(contract):
    labels = np.array([0, 1, 2, 3], dtype=np.uint8).reshape(1, 1, 4)
    channels = reference_channels(labels, contract)
    assert channels[:, 0, 0].tolist() == [[0, 1, 0, 1], [0, 1, 1, 1], [0, 0, 0, 1]]
    assert export_labelmap(channels, contract).reshape(-1).tolist() == [0, 1, 2, 4]


def test_evaluation_inputs_do_not_require_a_reference_mask(case, config, contract):
    expected, _ = load_image_case(case, config, contract)
    Path(case["modalities"].pop("seg")["path"]).unlink()
    actual, _ = load_image_case(case, config, contract)
    assert actual.shape == (1, 4, 12, 12, 12)
    assert torch.equal(actual, expected)


def test_validation_predicts_full_volume_before_opening_reference(case, config, contract, monkeypatch):
    contract = deepcopy(contract)
    contract["evaluation"]["roi_size"] = [8, 8, 8]
    calls = []

    class PointwiseModel(torch.nn.Module):
        def forward(self, x):
            calls.append("predict")
            return x[:, :3]

    model = PointwiseModel().eval()
    original_reference = training.load_reference
    original_scores = training.dice_scores
    predictions = []

    def reference(*args, **kwargs):
        assert calls and calls[-1] == "predict"
        calls.append("reference")
        return original_reference(*args, **kwargs)

    def scores(logits, target):
        assert logits.shape == target.shape == (1, 3, 12, 12, 12)
        predictions.append(logits.clone())
        return original_scores(logits, target)

    monkeypatch.setattr(training, "load_reference", reference)
    monkeypatch.setattr(training, "dice_scores", scores)
    first = training.validate_model(model, ["case"], {"case": case}, config, contract, torch.device("cpu"), False, 1)
    assert not model.training
    assert calls.count("predict") > 1  # several windows, one complete output
    nib.save(nib.Nifti1Image(np.zeros((12, 12, 12), dtype=np.uint8), np.eye(4)), case["modalities"]["seg"]["path"])
    second = training.validate_model(model, ["case"], {"case": case}, config, contract, torch.device("cpu"), False, 1)
    assert torch.equal(predictions[0], predictions[1])
    assert first["mean_dice"] != second["mean_dice"]


def test_threshold_includes_exact_half_probability():
    target = torch.ones(1, 3, 1, 1, 1)
    assert training.dice_scores(torch.zeros_like(target), target)["mean_dice"] == 1


@pytest.mark.skipif(not os.environ.get("MRI_PLATFORM_ROOT"), reason="set MRI_PLATFORM_ROOT for actual adapter compatibility")
def test_actual_platform_adapter_matches_contract(case, config, contract):
    from scripts.verify_pipeline_contract import verify
    result = verify(Path(os.environ["MRI_PLATFORM_ROOT"]), case, config, contract, ROOT)
    assert result["normalized_tensor_equal"]
    assert result["region_interpretation_equal"]
    assert result["threshold_boundary_equal"]
