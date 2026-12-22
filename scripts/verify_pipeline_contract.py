#!/usr/bin/env python3
"""Compare a training-partition case against the actual inference adapter.

No weights are loaded and no model is trained. Run inside the platform's Python
environment with both repositories and the governed data mounted read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from federated.training.pipeline_contract import (
    export_labelmap, load_contract, load_image_case, load_reference,
    validate_dataset_config,
)


def verify(platform_root: Path, subject: dict, config: dict, contract: dict, data_root: Path) -> dict:
    sys.path.insert(0, str(platform_root))
    from models.brats.adapter import BratsSegResNet, CHANNELS, REGIONS
    from services.ingestion.volume import Study, load_nifti

    validate_dataset_config(config, contract)
    platform_config = yaml.safe_load((platform_root / "configs/models.yaml").read_text())
    adapter_config = platform_config["models"]["monai_brats_mri"]
    settings = contract["evaluation"]
    for name in ("roi_size", "overlap", "sw_batch_size"):
        if adapter_config[name] != settings[name]:
            raise AssertionError(f"platform {name} differs from contract")
    if adapter_config["resample_to_1mm"] != contract["geometry"]["resample"]:
        raise AssertionError("platform resampling differs from contract")
    if CHANNELS != [entry["inference_name"] for entry in contract["modalities"]]:
        raise AssertionError("platform sequence order differs from contract")
    adapter = BratsSegResNet(adapter_config)
    volumes = {
        entry["inference_name"]: load_nifti(
            data_root / subject["modalities"][entry["dataset_key"]]["path"],
            name=entry["inference_name"],
        )
        for entry in contract["modalities"]
    }
    study = Study(study_id=subject["subject_id"], volumes=volumes)
    warnings = adapter.validate_input(study)
    platform_inputs = adapter.preprocess(study)
    actual, geometry = load_image_case(subject, config, contract, data_root)
    expected = platform_inputs["x"]
    if actual.dtype != torch.float32 or not torch.equal(actual, expected):
        raise AssertionError("normalized training and inference tensors differ")
    maximum_difference = float((actual - expected).abs().max())
    target = load_reference(subject, geometry, contract, data_root)[0].numpy()
    exported = export_labelmap(target, contract)
    platform_export = adapter.postprocess({**platform_inputs, "mask": target.astype(bool)}).labelmap
    if not np.array_equal(exported, platform_export):
        raise AssertionError("export labelmaps differ")
    for index, name in enumerate(contract["target_channels"]):
        if not np.array_equal(np.isin(platform_export, REGIONS[name]), target[index].astype(bool)):
            raise AssertionError(f"{name} interpretation differs after export")

    # Exercise the actual inference threshold without loading weights or using a
    # GPU. This checks the important exact-0.5 probability boundary as well.
    adapter.device = "cpu"
    logits = torch.tensor([-1.0, 0.0, 1.0]).reshape(1, 3, 1, 1, 1)
    adapter._sliding = lambda image: logits
    result = adapter.infer({"x": torch.zeros(1, 4, 1, 1, 1)})
    boundary_ok = np.array_equal(result["mask"].reshape(-1), [False, True, True])
    if not boundary_ok:
        raise AssertionError("inference threshold does not match upstream >= 0.5")
    return {
        "contract_id": contract["contract_id"],
        "subject_id": subject["subject_id"],
        "input_shape": list(actual.shape),
        "input_dtype": str(actual.dtype),
        "normalized_tensor_equal": True,
        "maximum_absolute_difference": maximum_difference,
        "region_interpretation_equal": True,
        "export_labelmap_equal": True,
        "threshold_boundary_equal": boundary_ok,
        "exported_labels": np.unique(exported).tolist(),
        "platform_adapter_version": adapter.adapter_version,
        "platform_config_version": platform_config["config_version"],
        "platform_adapter_sha256": hashlib.sha256((platform_root / "models/brats/adapter.py").read_bytes()).hexdigest(),
        "torch_version": torch.__version__,
        "monai_version": __import__("monai").__version__,
        "warnings": warnings,
        "scope": "input/output compatibility; no pretrained prediction or performance claim",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train-centralized-brats2023.json")
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--subject-id")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    contract_path = ROOT / config["pipeline_contract"]
    contract = load_contract(contract_path)
    manifest_path = ROOT / config["dataset"]["manifest"]
    manifest = json.loads(manifest_path.read_text())
    records_path = manifest_path.parent / manifest["subjects_manifest"]["path"]
    if hashlib.sha256(records_path.read_bytes()).hexdigest() != manifest["subjects_manifest"]["sha256"]:
        raise ValueError("subject manifest checksum mismatch")
    splits_path = ROOT / config["dataset"]["splits"]
    splits = json.loads(splits_path.read_text())
    subject_id = args.subject_id or splits["subjects"]["train"][0]
    if subject_id not in splits["subjects"]["train"]:
        raise ValueError("compatibility checks must use a training-partition subject")
    subject = next(json.loads(line) for line in records_path.read_text().splitlines() if json.loads(line)["subject_id"] == subject_id)
    result = verify(args.platform_root.resolve(), subject, config, contract, args.data_root)
    result["sha256"] = {
        "loader_source": hashlib.sha256((ROOT / "federated/training/pipeline_contract.py").read_bytes()).hexdigest(),
        "trainer_source": hashlib.sha256((ROOT / "federated/training/train_centralized.py").read_bytes()).hexdigest(),
        "verifier_source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "contract": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
        "config": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "manifest": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "splits": hashlib.sha256(splits_path.read_bytes()).hexdigest(),
        "case_files": {name: hashlib.sha256((args.data_root / entry["path"]).read_bytes()).hexdigest() for name, entry in subject["modalities"].items()},
    }
    for name, digest in result["sha256"]["case_files"].items():
        if digest != subject["modalities"][name]["sha256"]:
            raise ValueError(f"{name}: case file checksum differs from manifest")
    result["case_file_checksums_verified"] = True
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
