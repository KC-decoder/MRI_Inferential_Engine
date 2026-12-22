"""Versioned MONAI BraTS input/output contract, independent of training patches.

MRI-only loading never opens the reference mask. Evaluation must generate its
prediction through that path before loading the reference for scoring.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.transforms import NormalizeIntensity

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT = ROOT / "configs/brats-pipeline-contract-v1.json"


def load_contract(path: str | Path = DEFAULT_CONTRACT) -> dict:
    contract = json.loads(Path(path).read_text())
    # This version is intentionally fixed to the audited bundle. Semantic changes
    # require a new contract version rather than silently altering this loader.
    if contract["schema_version"] != "1.0" or contract["contract_id"] != "monai-brats-segresnet-0.5.4-io-v1":
        raise ValueError("unsupported pipeline contract schema")
    if (contract["upstream"]["bundle_version"], contract["upstream"]["revision"]) != (
        "0.5.4", "370f7f9d062745fbac445e7fe6d6616d35df04ec",
    ):
        raise ValueError("contract does not identify the pinned MONAI bundle")
    if contract["geometry"] != {
        "spatial_dims": 3, "spacing_mm": [1.0, 1.0, 1.0],
        "spacing_atol_mm": 0.05, "affine_atol": 0.001,
        "affine_rtol": 0.00001, "resample": False,
    }:
        raise ValueError("unsupported geometry contract")
    expected_modalities = [
        {"dataset_key": "t1c", "inference_name": "T1c"},
        {"dataset_key": "t1n", "inference_name": "T1"},
        {"dataset_key": "t2w", "inference_name": "T2"},
        {"dataset_key": "t2f", "inference_name": "FLAIR"},
    ]
    if contract["modalities"] != expected_modalities:
        raise ValueError("contract modalities differ from pinned MONAI channel order")
    if contract["target_channels"] != ["TC", "WT", "ET"]:
        raise ValueError("contract output order must be TC, WT, ET")
    if contract["normalization"] != {
        "implementation": "monai.transforms.NormalizeIntensity",
        "nonzero": True, "channel_wise": True, "dtype": "float32",
    }:
        raise ValueError("unsupported normalization contract")
    if contract["reference"] != {
        "convention": "BraTS2023", "allowed_labels": [0, 1, 2, 3],
        "regions": {"TC": [1, 3], "WT": [1, 2, 3], "ET": [3]},
    }:
        raise ValueError("unsupported reference-label convention")
    if contract["export"] != {
        "convention": "MONAI-BraTS2018",
        "region_labels": {"TC": 1, "WT": 2, "ET": 4},
        "precedence": ["ET", "TC", "WT"],
    }:
        raise ValueError("unsupported export-label convention")
    upstream = ROOT / contract["upstream"]["inference_config"]
    if hashlib.sha256(upstream.read_bytes()).hexdigest() != contract["upstream"]["inference_config_sha256"]:
        raise ValueError("pinned upstream inference configuration checksum mismatch")
    pinned = json.loads(upstream.read_text())
    expected_network = {k: v for k, v in pinned["network_def"].items() if k != "_target_"}
    expected_network.update(architecture="SegResNet", spatial_dims=3)
    if contract["network"] != expected_network:
        raise ValueError("network differs from pinned MONAI architecture")
    evaluation = contract["evaluation"]
    for name in ("roi_size", "sw_batch_size", "overlap"):
        if evaluation[name] != pinned["inferer"][name]:
            raise ValueError(f"evaluation {name} differs from pinned MONAI")
    if (evaluation["scope"], evaluation["mode"], evaluation["threshold"], evaluation["threshold_operator"]) != (
        "full_volume", "constant", 0.5, ">=",
    ):
        raise ValueError("unsupported evaluation contract")
    if evaluation["empty_region_dice"] != 1.0:
        raise ValueError("unsupported empty-region Dice policy")
    return contract


def validate_dataset_config(config: dict, contract: dict) -> None:
    dataset = config["dataset"]
    order = dataset["modality_order"]
    allowed = {entry["dataset_key"] for entry in contract["modalities"]}
    if not isinstance(order, list) or any(not isinstance(key, str) for key in order):
        raise ValueError("modality_order must be a list of sequence names")
    if len(order) != len(set(order)):
        raise ValueError("duplicate sequences in modality_order")
    if set(order) != allowed:
        raise ValueError("modality_order has missing or unsupported sequences")
    if order != [entry["dataset_key"] for entry in contract["modalities"]]:
        raise ValueError("modality_order differs from pinned MONAI channel order")
    if dataset["target_channels"] != contract["target_channels"]:
        raise ValueError("target_channels differ from the pipeline contract")
    if config["model"] != contract["network"]:
        raise ValueError("model configuration differs from the pipeline contract")


def normalize_image_stack(image: np.ndarray, contract: dict) -> torch.Tensor:
    if image.ndim != 4 or image.shape[0] != len(contract["modalities"]):
        raise ValueError("expected a four-channel 3D image")
    if not np.isfinite(image).all():
        raise ValueError("MRI contains non-finite values")
    settings = contract["normalization"]
    tensor = torch.from_numpy(np.asarray(image, dtype=np.float32))
    normalized = NormalizeIntensity(
        nonzero=settings["nonzero"], channel_wise=settings["channel_wise"],
    )(tensor)
    return torch.as_tensor(normalized).unsqueeze(0)


def _read_volume(path: Path, name: str, contract: dict) -> nib.Nifti1Image:
    if not path.is_file():
        raise ValueError(f"missing required volume {name}: {path}")
    image = nib.load(path)
    geometry = contract["geometry"]
    if image.ndim != geometry["spatial_dims"]:
        raise ValueError(f"{name}: expected a 3D volume, got {image.shape}")
    if int(image.header["qform_code"]) == 0 and int(image.header["sform_code"]) == 0:
        raise ValueError(f"{name}: neither qform nor sform is set")
    if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-6:
        raise ValueError(f"{name}: invalid affine")
    # Match the inference adapter, which measures spacing from affine columns.
    spacing = np.linalg.norm(image.affine[:3, :3], axis=0)
    if np.any(np.abs(spacing - geometry["spacing_mm"]) > geometry["spacing_atol_mm"]):
        raise ValueError(f"{name}: spacing {spacing.tolist()} is not approximately 1 mm")
    return image


def _same_grid(image: nib.Nifti1Image, reference: nib.Nifti1Image, name: str, contract: dict) -> None:
    geometry = contract["geometry"]
    if image.shape != reference.shape or not np.allclose(
        image.affine, reference.affine,
        atol=geometry["affine_atol"], rtol=geometry["affine_rtol"],
    ):
        raise ValueError(f"{name}: shape or affine differs from the reference MRI grid")


def load_image_case(subject: dict, config: dict, contract: dict, root: Path | None = None) -> tuple[torch.Tensor, nib.Nifti1Image]:
    """Load/normalize complete MRI inputs; never access segmentation paths."""
    validate_dataset_config(config, contract)
    root = Path.cwd() if root is None else Path(root)
    images = []
    reference = None
    for name in config["dataset"]["modality_order"]:
        if name not in subject["modalities"]:
            raise ValueError(f"missing required sequence {name}")
        image = _read_volume(root / subject["modalities"][name]["path"], name, contract)
        if reference is None:
            reference = image
        else:
            _same_grid(image, reference, name, contract)
        images.append(np.asarray(image.dataobj, dtype=np.float32))
    return normalize_image_stack(np.stack(images), contract), reference


def reference_channels(labels: np.ndarray, contract: dict) -> np.ndarray:
    values = np.unique(labels)
    if not np.isfinite(values).all() or not np.isin(values, contract["reference"]["allowed_labels"]).all():
        raise ValueError("reference contains invalid BraTS 2023 labels; expected 0, 1, 2, 3")
    return np.stack([
        np.isin(labels, contract["reference"]["regions"][name])
        for name in contract["target_channels"]
    ]).astype(np.float32)


def load_reference(subject: dict, reference: nib.Nifti1Image, contract: dict, root: Path | None = None) -> torch.Tensor:
    root = Path.cwd() if root is None else Path(root)
    if "seg" not in subject["modalities"]:
        raise ValueError("missing required reference mask")
    image = _read_volume(root / subject["modalities"]["seg"]["path"], "seg", contract)
    _same_grid(image, reference, "seg", contract)
    labels = np.asarray(image.dataobj)
    return torch.from_numpy(reference_channels(labels, contract)).unsqueeze(0)


def export_labelmap(channels: np.ndarray, contract: dict) -> np.ndarray:
    channels = np.asarray(channels, dtype=bool)
    if channels.ndim != 4 or channels.shape[0] != len(contract["target_channels"]):
        raise ValueError("expected TC/WT/ET channels with three spatial dimensions")
    result = np.zeros(channels.shape[1:], dtype=np.uint8)
    for name in reversed(contract["export"]["precedence"]):
        index = contract["target_channels"].index(name)
        result[channels[index]] = contract["export"]["region_labels"][name]
    return result
