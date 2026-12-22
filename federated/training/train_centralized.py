
#!/usr/bin/env python3
"""Reproducible MONAI SegResNet baseline for governed BraTS 2023 data."""
from __future__ import annotations

import re
import os
import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from monai.losses import DiceLoss
from monai.networks.nets import SegResNet

# Preserve both module and direct-script invocation from the repository root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from federated.training.pipeline_contract import (
    load_contract, load_image_case, load_reference, reference_channels,
    validate_dataset_config,
)

from federated.training.pretrained import initialize_from_config
from federated.training.prediction import predict_full_volume


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repository_commit() -> str:
    commit = os.environ.get("FEDERATED_GIT_COMMIT", "").strip()

    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(
            "FEDERATED_GIT_COMMIT must contain the full 40-character Git commit"
        )

    return commit


def load_subjects(manifest_path: Path) -> dict[str, dict]:
    manifest = json.loads(manifest_path.read_text())
    subject_path = manifest_path.parent / manifest["subjects_manifest"]["path"]
    return {
        row["subject_id"]: row
        for row in (json.loads(line) for line in subject_path.read_text().splitlines())
    }


def target_channels(labels: np.ndarray) -> np.ndarray:
    """BraTS 2023 labels to pinned MONAI TC/WT/ET channel semantics."""
    return reference_channels(labels, load_contract())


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


def load_training_case(
    subject: dict, config: dict, contract: dict, crop_size: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Only training patches may be positioned using reference masks."""
    image, geometry = load_image_case(subject, config, contract)
    target = load_reference(subject, geometry, contract)
    image_crop, target_crop = crop_or_pad(image[0].numpy(), target[0].numpy(), crop_size)
    return torch.from_numpy(image_crop).unsqueeze(0), torch.from_numpy(target_crop).unsqueeze(0)


def build_model(config: dict) -> SegResNet:
    model = config["model"]
    return SegResNet(
        spatial_dims=model["spatial_dims"],
        in_channels=model["in_channels"],
        out_channels=model["out_channels"],
        init_filters=model["init_filters"],
        dropout_prob=model["dropout_prob"],
        blocks_down=tuple(model["blocks_down"]),
        blocks_up=tuple(model["blocks_up"]),
    )


def log_event(event: str, **fields) -> None:
    """Emit compact, machine-readable progress without delaying terminal output."""
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    print(json.dumps(payload, default=float), flush=True)


def dice_scores(logits: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Compute bounded per-region Dice scores for BraTS TC, WT, and ET."""
    prediction = torch.sigmoid(logits.float()) >= 0.5
    reference = target >= 0.5
    scores: dict[str, float] = {}
    for index, name in enumerate(("TC", "WT", "ET")):
        predicted = prediction[:, index]
        expected = reference[:, index]
        intersection = torch.logical_and(predicted, expected).sum().item()
        total = predicted.sum().item() + expected.sum().item()
        scores[name] = 1.0 if total == 0 else 2.0 * intersection / total
    scores["mean_dice"] = sum(scores.values()) / 3.0
    return scores


def validate_model(
    model: torch.nn.Module,
    validation_ids: list[str],
    subjects: dict[str, dict],
    config: dict,
    contract: dict,
    device: torch.device,
    use_amp: bool,
    epoch: int,
) -> dict[str, float | int]:
    """Score complete volumes; prediction cannot read the reference mask."""
    if not validation_ids:
        raise ValueError("validation split is empty")

    totals = {"TC": 0.0, "WT": 0.0, "ET": 0.0, "mean_dice": 0.0}
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for case_index, subject_id in enumerate(validation_ids, start=1):
                subject = subjects[subject_id]
                image, geometry = load_image_case(subject, config, contract)
                # Window execution may use the GPU, but full-volume tensors stay on
                # CPU. No reference mask is opened until prediction is complete.
                logits = predict_full_volume(model, image, contract, device, use_amp)
                target = load_reference(subject, geometry, contract)
                scores = dice_scores(logits, target)
                for name, value in scores.items():
                    totals[name] += value
                log_event(
                    "validation_case",
                    epoch=epoch,
                    case=case_index,
                    cases=len(validation_ids),
                    subject_id=subject_id,
                    **scores,
                )
    finally:
        model.train(was_training)

    result = {name: value / len(validation_ids) for name, value in totals.items()}
    result["case_count"] = len(validation_ids)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pretrained-checkpoint", type=Path, help="Pinned MONAI model.pt; alternatively set BRATS_PRETRAINED_CHECKPOINT")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    contract_path = Path(config["pipeline_contract"])
    contract = load_contract(contract_path)
    validate_dataset_config(config, contract)
    splits = json.loads(args.splits.read_text())
    subjects = load_subjects(args.manifest)
    source_commit = repository_commit()
    seed = int(config["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device requested but unavailable: {args.device}"
        )
    model = build_model(config)
    initialization = initialize_from_config(model, config, contract, args.pretrained_checkpoint)
    log_event("pretrained_initialized", **initialization)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    loss_function = DiceLoss(sigmoid=True)
    use_amp = bool(config["training"]["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crop_key = "smoke_crop_size" if args.mode == "smoke" else "crop_size"
    crop_size = tuple(config["training"][crop_key])
    training_ids = splits["subjects"]["train"]
    epochs = 1 if args.mode == "smoke" else int(config["training"]["epochs"])
    max_steps = int(config["training"]["smoke_steps"]) if args.mode == "smoke" else None

    training_config = config["training"]
    validation_limit = int(
        training_config["smoke_validation_cases"]
        if args.mode == "smoke"
        else training_config["validation_cases"]
    )
    validation_ids = splits["subjects"]["validation"][:validation_limit]
    if not validation_ids:
        raise ValueError("validation split is empty")
    validation_every = max(
        1, int(training_config["validation_every_epochs"])
    )
    log_every = max(1, int(training_config["log_every_steps"]))
    checkpoint_metric = training_config["checkpoint_metric"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "model.pt"
    gpu_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else None
    )

    started = time.time()
    losses: list[float] = []
    used_subjects: list[str] = []
    training_history: list[dict] = []
    validation_history: list[dict] = []
    best_metric = float("-inf")
    best_epoch: int | None = None
    model.train()
    steps = 0
    epochs_completed = 0

    log_event(
        "run_started",
        mode=args.mode,
        device=str(device),
        gpu=gpu_name,
        epochs=epochs,
        training_subjects=len(training_ids),
        validation_cases=len(validation_ids),
        crop_size=list(crop_size),
        amp=use_amp,
        seed=seed,
    )

    for epoch in range(1, epochs + 1):
        epoch_started = time.time()
        epoch_losses: list[float] = []
        log_event("epoch_started", epoch=epoch, epochs=epochs)
        for subject_id in training_ids:
            image, target = load_training_case(subjects[subject_id], config, contract, crop_size)
            image, target = image.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                prediction = model(image)
                loss = loss_function(prediction, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_value = float(loss.detach().cpu())
            losses.append(loss_value)
            epoch_losses.append(loss_value)
            used_subjects.append(subject_id)
            steps += 1
            if steps % log_every == 0:
                log_event(
                    "training_step",
                    epoch=epoch,
                    epochs=epochs,
                    step=steps,
                    subject_id=subject_id,
                    loss=loss_value,
                    learning_rate=optimizer.param_groups[0]["lr"],
                )
            if max_steps is not None and steps >= max_steps:
                break

        epochs_completed = epoch
        training_record = {
            "epoch": epoch,
            "steps": len(epoch_losses),
            "mean_loss": float(np.mean(epoch_losses)),
            "duration_seconds": time.time() - epoch_started,
        }
        training_history.append(training_record)
        log_event("epoch_completed", **training_record)

        reached_smoke_limit = (
            max_steps is not None and steps >= max_steps
        )
        should_validate = (
            epoch % validation_every == 0
            or epoch == epochs
            or reached_smoke_limit
        )
        if should_validate:
            validation_started = time.time()
            validation = validate_model(
                model,
                validation_ids,
                subjects,
                config,
                contract,
                device,
                use_amp,
                epoch,
            )
            validation_record = {
                "epoch": epoch,
                **validation,
                "duration_seconds": time.time() - validation_started,
            }
            validation_history.append(validation_record)
            log_event("validation_completed", **validation_record)

            current_metric = float(validation[checkpoint_metric])
            if current_metric > best_metric:
                best_metric = current_metric
                best_epoch = epoch
                torch.save(
                    {
                        "model": model.state_dict(),
                        "initialization": initialization,
                        "optimizer": optimizer.state_dict(),
                        "steps": steps,
                        "epoch": epoch,
                        "checkpoint_metric": checkpoint_metric,
                        "checkpoint_value": current_metric,
                    },
                    checkpoint,
                )
                log_event(
                    "checkpoint_saved",
                    epoch=epoch,
                    metric=checkpoint_metric,
                    value=current_metric,
                    path=str(checkpoint),
                )

        if reached_smoke_limit:
            break

    if best_epoch is None or not checkpoint.is_file():
        raise RuntimeError(
            "training completed without a validation checkpoint"
        )
    evidence = {
        "schema_version": "1.3",
        "experiment_id": config["experiment_id"],
        "run_kind": "pipeline_integration_smoke" if args.mode == "smoke" else "centralized_baseline_training",
        "scientific_result": False,
        "initialization": initialization,
        "pipeline_contract": {
            "id": contract["contract_id"],
            "sha256": sha256_file(contract_path),
            "validation_scope": contract["evaluation"]["scope"],
            "reference_convention": contract["reference"]["convention"],
            "export_convention": contract["export"]["convention"],
        },
        "mode": args.mode,
        "steps": steps,
        "epochs_completed": epochs_completed,
        "epochs_requested": config["training"]["epochs"],
        "subjects_used": used_subjects,
        "losses": losses,
        "final_loss": losses[-1],
        "training_history": training_history,
        "validation_history": validation_history,
        "best_checkpoint": {
            "path": str(checkpoint),
            "metric": checkpoint_metric,
            "value": best_metric,
            "epoch": best_epoch,
        },
        "duration_seconds": time.time() - started,
        "device": str(device),
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "monai_version": __import__("monai").__version__,
        "repository_commit": source_commit,
        "sha256": {
            "config": sha256_file(args.config),
            "manifest": sha256_file(args.manifest),
            "splits": sha256_file(args.splits),
            "checkpoint": sha256_file(checkpoint),
            "trainer_source": sha256_file(Path(__file__)),
            "pretrained_source": sha256_file(Path(__file__).with_name("pretrained.py")),
            "prediction_source": sha256_file(Path(__file__).with_name("prediction.py")),
        },
    }
    evidence_path = args.output_dir / "evidence.json"
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
    log_event(
        "run_completed",
        mode=args.mode,
        steps=steps,
        epochs_completed=epochs_completed,
        final_loss=losses[-1],
        best_metric=checkpoint_metric,
        best_metric_value=best_metric,
        best_epoch=best_epoch,
        duration_seconds=evidence["duration_seconds"],
        evidence_path=str(evidence_path),
    )
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
