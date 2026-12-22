"""The same full-volume prediction path used by validation and verification."""
from __future__ import annotations

import torch
from monai.inferers import SlidingWindowInferer


def predict_full_volume(
    model: torch.nn.Module, image: torch.Tensor, contract: dict,
    device: torch.device, use_amp: bool,
) -> torch.Tensor:
    if use_amp and device.type != "cuda":
        raise ValueError("FP16 verification/evaluation requires CUDA")
    settings = contract["evaluation"]
    inferer = SlidingWindowInferer(
        roi_size=settings["roi_size"], sw_batch_size=settings["sw_batch_size"],
        overlap=settings["overlap"], mode=settings["mode"],
        sw_device=device, device="cpu",
    )
    was_training = model.training
    model.eval()
    try:
        # Match the inference adapter's deterministic cuDNN mode. A full-volume
        # output is assembled on CPU; only windows occupy device memory.
        with torch.inference_mode(), torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled,
            benchmark=False, deterministic=True,
            allow_tf32=torch.backends.cudnn.allow_tf32,
        ):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                return inferer(image, model)
    finally:
        model.train(was_training)
