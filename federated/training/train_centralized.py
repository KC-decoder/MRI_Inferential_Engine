#!/usr/bin/env python3
"""Reproducible MONAI SegResNet baseline for governed BraTS 2023 data."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.losses import DiceLoss
from monai.networks.nets import SegResNet


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repository_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_subjects(manifest_path: Path) -> dict[str, dict]:
    manifest = json.loads(manifest_path.read_text())
    subject_path = manifest_path.parent / manifest["subjects_manifest"]["path"]
    return {
        row["subject_id"]: row
        for row in (json.loads(line) for line in subject_path.read_text().splitlines())
    }


def normalize(volume: np.ndarray) -> np.ndarray:
    result = volume.astype(np.float32, copy=True)
    foreground = result != 0
    if foreground.any():
        values = result[foreground]
        result[foreground] = (values - values.mean()) / max(float(values.std()), 1e-8)
    return result


def target_channels(labels: np.ndarray) -> np.ndarray:
    """Return MONAI BraTS channels: tumor core, whole tumor, enhancing tumor."""
    return np.stack(
        [np.isin(labels, (1, 3)), labels > 0, labels == 3], axis=0
    ).astype(np.float32)


def crop_or_pad(
    image: np.ndarray, target: np.ndarray, size: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically crop around the tumor and pad if a dimension is short."""
    foreground = np.argwhere(target[1] > 0)
    center = foreground.mean(axis=0).astype(int) if len(foreground) else np.array(image.shape[1:]) // 2
    starts = []
    for dimension, requested, midpoint in zip(image.shape[1:], size, center):
        starts.append(max(0, min(int(midpoint) - requested // 2, dimension - requested)))
    slices = tuple(slice(start, start + requested) for start, requested in zip(starts, size))
    image_crop = image[(slice(None), *slices)]
    target_crop = target[(slice(None), *slices)]
    padding = [(0, 0)] + [(0, max(0, requested - actual)) for actual, requested in zip(image_crop.shape[1:], size)]
    return np.pad(image_crop, padding), np.pad(target_crop, padding)


def load_case(subject: dict, crop_size: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    root = Path.cwd()
    channels = []
    for modality in ("t1n", "t1c", "t2w", "t2f"):
        channels.append(normalize(np.asarray(nib.load(root / subject["modalities"][modality]["path"]).dataobj)))
    labels = np.asarray(nib.load(root / subject["modalities"]["seg"]["path"]).dataobj).astype(np.uint8)
    image, target = crop_or_pad(np.stack(channels), target_channels(labels), crop_size)
    return torch.from_numpy(image).unsqueeze(0), torch.from_numpy(target).unsqueeze(0)


def build_model(config: dict) -> SegResNet:
    model = config["model"]
    return SegResNet(
        spatial_dims=model["spatial_dims"],
        in_channels=model["in_channels"],
        out_channels=model["out_channels"],
        init_filters=model["init_filters"],
        dropout_prob=model["dropout_prob"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    splits = json.loads(args.splits.read_text())
    subjects = load_subjects(args.manifest)
    seed = int(config["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(args.device)
    model = build_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    loss_function = DiceLoss(sigmoid=True)
    use_amp = bool(config["training"]["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crop_key = "smoke_crop_size" if args.mode == "smoke" else "crop_size"
    crop_size = tuple(config["training"][crop_key])
    training_ids = splits["subjects"]["train"]
    epochs = 1 if args.mode == "smoke" else int(config["training"]["epochs"])
    max_steps = int(config["training"]["smoke_steps"]) if args.mode == "smoke" else None

    started = time.time()
    losses: list[float] = []
    used_subjects: list[str] = []
    model.train()
    steps = 0
    for _epoch in range(epochs):
        for subject_id in training_ids:
            image, target = load_case(subjects[subject_id], crop_size)
            image, target = image.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                prediction = model(image)
                loss = loss_function(prediction, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
            used_subjects.append(subject_id)
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break
        if max_steps is not None and steps >= max_steps:
            break

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "model.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "steps": steps}, checkpoint)
    evidence = {
        "schema_version": "1.0",
        "experiment_id": config["experiment_id"],
        "run_kind": "pipeline_integration_smoke" if args.mode == "smoke" else "centralized_baseline_training",
        "scientific_result": args.mode == "full",
        "mode": args.mode,
        "steps": steps,
        "epochs_requested": config["training"]["epochs"],
        "subjects_used": used_subjects,
        "losses": losses,
        "final_loss": losses[-1],
        "duration_seconds": time.time() - started,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "monai_version": __import__("monai").__version__,
        "repository_commit": repository_commit(),
        "sha256": {
            "config": sha256_file(args.config),
            "manifest": sha256_file(args.manifest),
            "splits": sha256_file(args.splits),
            "checkpoint": sha256_file(checkpoint),
        },
    }
    evidence_path = args.output_dir / "evidence.json"
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
