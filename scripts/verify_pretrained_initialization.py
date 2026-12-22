#!/usr/bin/env python3
"""Verify pretrained weights and full-volume predictions; never train a model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from federated.training.pipeline_contract import export_labelmap, load_contract, load_image_case, validate_dataset_config
from federated.training.pretrained import initialize_from_config, sha256_file, state_dict_digest
from federated.training.prediction import predict_full_volume
from federated.training.train_centralized import build_model


def source_identity(root: Path, label: str) -> dict:
    try:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True)
        return {"head": commit, "dirty": bool(status), "status": status.splitlines()}
    except (OSError, subprocess.CalledProcessError):
        # The existing platform image does not contain Git. The shell wrapper
        # captures host identity before starting the read-only container.
        supplied = os.environ.get("VERIFICATION_SOURCE_IDENTITY")
        if supplied:
            identity = json.loads(supplied)[label]
            if not isinstance(identity.get("dirty"), bool) or len(identity.get("head", "")) != 40:
                raise ValueError("invalid host source identity")
            return {**identity, "captured_by": "host wrapper; exact code hashes recorded inside container"}
        return {"head": None, "dirty": None, "reason": "Git metadata unavailable; use recorded source file hashes"}


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def load_training_subject(config: dict, data_root: Path, subject_id: str | None) -> tuple[dict, dict]:
    manifest_path = ROOT / config["dataset"]["manifest"]
    splits_path = ROOT / config["dataset"]["splits"]
    manifest = json.loads(manifest_path.read_text())
    subjects_path = manifest_path.parent / manifest["subjects_manifest"]["path"]
    if sha256_file(subjects_path) != manifest["subjects_manifest"]["sha256"]:
        raise ValueError("subject manifest checksum mismatch")
    splits = json.loads(splits_path.read_text())
    selected = subject_id or splits["subjects"]["train"][0]
    if selected not in splits["subjects"]["train"] or any(
        selected in splits["subjects"][part] for part in ("validation", "test")
    ) or selected in splits["historical_holdout"]:
        raise ValueError("verification requires an exclusively training-partition subject")
    subject = next((json.loads(line) for line in subjects_path.read_text().splitlines()
                    if json.loads(line)["subject_id"] == selected), None)
    if subject is None:
        raise ValueError("subject missing from governed manifest")
    hashes = {}
    # MRI-only verification: never open a ground-truth segmentation.
    for name in config["dataset"]["modality_order"]:
        entry = subject["modalities"][name]
        observed = sha256_file(data_root / entry["path"])
        if observed != entry["sha256"]:
            raise ValueError(f"MRI checksum mismatch for {name}")
        hashes[name] = observed
    return subject, {
        "manifest": sha256_file(manifest_path), "subjects": sha256_file(subjects_path),
        "splits": sha256_file(splits_path), "case_files": hashes,
    }


def compare_predictions(logits: torch.Tensor, expected: torch.Tensor, platform_mask: np.ndarray, contract: dict, precision: str) -> dict:
    actual = logits.detach().cpu().float()
    expected = expected.detach().cpu().float()
    if actual.shape != expected.shape or not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("prediction shape mismatch or non-finite logits")
    tolerance = 1e-5 if precision == "fp32" else 1e-3
    delta = (actual - expected).abs()
    close = torch.allclose(actual, expected, atol=tolerance, rtol=tolerance)
    mask = (torch.sigmoid(actual)[0] >= contract["evaluation"]["threshold"]).numpy()
    mismatch = int(np.count_nonzero(mask != platform_mask))
    if not close or mismatch:
        raise ValueError(f"{precision} prediction mismatch: max_logit_difference={float(delta.max())}, channel_voxels_differing={mismatch}")
    return {
        "precision": precision, "shape": list(actual.shape),
        "logits_equal": bool(torch.equal(actual, expected)),
        "logits_close": bool(close), "atol": tolerance, "rtol": tolerance,
        "maximum_absolute_logit_difference": float(delta.max()),
        "mean_absolute_logit_difference": float(delta.mean()),
        "channel_voxels_differing": mismatch,
    }


def verify(args) -> dict:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("the actual inference-adapter comparison requires an available CUDA device")
    config = json.loads(args.config.read_text())
    contract_path = ROOT / config["pipeline_contract"]
    contract = load_contract(contract_path)
    validate_dataset_config(config, contract)
    spec_path = ROOT / config["initialization"]["checkpoint_spec"]
    spec = json.loads(spec_path.read_text())
    bundle = args.bundle_root.resolve()
    checkpoint = args.pretrained_checkpoint or bundle / "models/model.pt"
    if sha256_file(bundle / "configs/inference.json") != contract["upstream"]["inference_config_sha256"]:
        raise ValueError("inference bundle configuration differs from pinned contract")
    adapter_checkpoint = bundle / "models/model.pt"
    if sha256_file(adapter_checkpoint) != spec["sha256"]:
        raise ValueError("inference adapter checkpoint differs from pinned identity")
    platform = args.platform_root.resolve()
    lock_path = platform / "configs/upstream.lock.json"
    lock = json.loads(lock_path.read_text())["brats_mri_segmentation"]
    if (lock["model_pt_sha256"], lock["hf_revision"], lock["bundle_version"]) != (
        spec["sha256"], spec["revision"], spec["bundle_version"],
    ):
        raise ValueError("checkpoint specification differs from inference-platform source lock")
    sys.path.insert(0, str(platform))
    from models.brats.adapter import BratsSegResNet, CHANNELS
    from services.ingestion.volume import Study, load_nifti

    platform_config = yaml.safe_load((platform / "configs/models.yaml").read_text())
    adapter_config = platform_config["models"]["monai_brats_mri"].copy()
    if CHANNELS != [m["inference_name"] for m in contract["modalities"]]:
        raise ValueError("inference adapter channel order differs from contract")
    for key in ("roi_size", "sw_batch_size", "overlap"):
        if adapter_config[key] != contract["evaluation"][key]:
            raise ValueError(f"inference adapter {key} differs from contract")
    if not adapter_config["deterministic"] or adapter_config["resample_to_1mm"]:
        raise ValueError("verification requires deterministic inference without resampling")
    adapter_config["bundle_dir"] = str(bundle)
    subject, data_hashes = load_training_subject(config, args.data_root, args.subject_id)
    image, _ = load_image_case(subject, config, contract, args.data_root)
    study = Study(study_id=subject["subject_id"], volumes={
        m["inference_name"]: load_nifti(args.data_root / subject["modalities"][m["dataset_key"]]["path"], name=m["inference_name"])
        for m in contract["modalities"]
    })
    adapter = BratsSegResNet(adapter_config)
    warnings = adapter.validate_input(study)
    inputs = adapter.preprocess(study)
    if not torch.equal(image, inputs["x"]):
        raise ValueError("normalized input tensors differ")
    model = build_model(config)
    initialization = initialize_from_config(model, config, contract, checkpoint)
    model = model.to(device).eval()
    adapter.load(str(device))
    if state_dict_digest(model) != state_dict_digest(adapter.net):
        raise ValueError("initialized models have different state tensors")
    before = state_dict_digest(model)
    comparisons = []
    precisions = ("fp32", "fp16") if args.precision == "both" else (args.precision,)
    for precision in precisions:
        adapter.config["precision"] = precision
        # Capture logits from the real adapter method; do not replace its network
        # or inference implementation with the trainer's implementation.
        captured = {}
        original = adapter._sliding

        def capture(x):
            value = original(x)
            captured["logits"] = value.detach().cpu()
            return value

        adapter._sliding = capture
        try:
            with torch.inference_mode():
                logits = predict_full_volume(model, image, contract, device, precision == "fp16")
                prediction = adapter.infer(inputs)
            comparison = compare_predictions(logits, captured["logits"], prediction["mask"], contract, precision)
            mask = (torch.sigmoid(logits.float())[0] >= contract["evaluation"]["threshold"]).numpy()
            exported = export_labelmap(mask, contract)
            platform_export = adapter.postprocess(prediction).labelmap
            label_mismatch = int(np.count_nonzero(exported != platform_export))
            if label_mismatch:
                raise ValueError(f"{precision} exported labelmaps differ at {label_mismatch} voxels")
            comparison.update(export_voxels_differing=label_mismatch, exported_labels=np.unique(exported).tolist())
            comparisons.append(comparison)
        finally:
            adapter._sliding = original
    unchanged = state_dict_digest(model) == state_dict_digest(adapter.net) == before
    if not unchanged or any(p.grad is not None for p in model.parameters()):
        raise ValueError("verification changed model state or accumulated gradients")
    if sha256_file(checkpoint) != initialization["checkpoint_sha256"] or sha256_file(adapter_checkpoint) != spec["sha256"]:
        raise ValueError("checkpoint changed during prediction verification")
    return {
        "status": "passed", "scope": "pretrained initialization and inference equivalence; no performance or clinical claim",
        "subject_id": subject["subject_id"], "partition": "train",
        "input_shape": list(image.shape), "input_dtype": str(image.dtype),
        "normalized_inputs_equal": True, "reference_mask_used": False,
        "initialization": initialization, "comparisons": comparisons,
        "model_state_unchanged": unchanged, "optimizer_steps": 0,
        "device": str(device), "gpu": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__, "monai_version": __import__("monai").__version__,
        "cuda_version": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
        "numerical_settings": {
            "cudnn_enabled": torch.backends.cudnn.enabled,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        },
        "execution_image": os.environ.get("VERIFICATION_CONTAINER_IMAGE", "not supplied"),
        "contract_id": contract["contract_id"], "platform_adapter_version": adapter.adapter_version,
        "platform_config_version": platform_config["config_version"], "warnings": warnings,
        "sources": {"federated": source_identity(ROOT, "federated"), "inference": source_identity(platform, "inference")},
        "sha256": {
            "config": sha256_file(args.config), "contract": sha256_file(contract_path),
            "checkpoint_spec": sha256_file(spec_path), "platform_lock": sha256_file(lock_path),
            "platform_config": sha256_file(platform / "configs/models.yaml"),
            "adapter_source": sha256_file(platform / "models/brats/adapter.py"),
            "initializer_source": sha256_file(ROOT / "federated/training/pretrained.py"),
            "prediction_source": sha256_file(ROOT / "federated/training/prediction.py"),
            "loader_source": sha256_file(ROOT / "federated/training/pipeline_contract.py"),
            "trainer_source": sha256_file(ROOT / "federated/training/train_centralized.py"),
            "verifier_source": sha256_file(Path(__file__)), **data_hashes,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform-root", type=Path, required=True)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--pretrained-checkpoint", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train-centralized-brats2023.json")
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--subject-id")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp32", "fp16", "both"), default="both")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/pretrained-initialization/verification.json")
    args = parser.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    try:
        receipt = verify(args)
    except Exception as exc:
        receipt = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc), "optimizer_steps": 0}
    receipt.update(schema_version="1.0", started_at=started, completed_at=datetime.now(timezone.utc).isoformat())
    atomic_json(args.output, receipt)
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
