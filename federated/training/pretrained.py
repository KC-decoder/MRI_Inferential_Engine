"""Fail-closed initialization from an explicitly identified pretrained checkpoint.

This is fine-tuning initialization, not resume. Training checkpoints containing
optimizer/model wrappers are deliberately not accepted as upstream weights.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import re

import torch

from federated.training.pipeline_contract import ROOT


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return _stream_digest(stream)


def _stream_digest(stream) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint_spec(path: Path, contract: dict) -> dict:
    spec = json.loads(path.read_text())
    if spec.get("schema_version") != "1.0" or spec.get("format") != "plain_state_dict":
        raise ValueError("unsupported pretrained checkpoint specification")
    for name in ("bundle_version", "revision"):
        if spec.get(name) != contract["upstream"][name]:
            raise ValueError(f"checkpoint {name} does not match pipeline contract")
    if spec.get("source") != "https://huggingface.co/MONAI/brats_mri_segmentation":
        raise ValueError("unsupported pretrained checkpoint source")
    if not re.fullmatch(r"[0-9a-f]{64}", spec.get("sha256", "")):
        raise ValueError("checkpoint specification requires a full SHA-256 digest")
    if not spec.get("checkpoint_id"):
        raise ValueError("checkpoint specification requires an identity")
    return spec


def state_dict_digest(model: torch.nn.Module) -> str:
    """Fingerprint tensor names, shapes, dtypes, and exact bytes, including buffers."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def initialize_pretrained(model: torch.nn.Module, checkpoint_path: Path, spec: dict) -> dict:
    """Verify bytes before safe deserialization, strict load, and exact comparison."""
    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise ValueError(f"pretrained checkpoint does not exist: {checkpoint_path}")
    # Read/hash/load/re-hash one open file; changing a file during initialization
    # must not create a receipt for a different set of weights.
    with checkpoint_path.open("rb") as stream:
        observed = _stream_digest(stream)
        if observed != spec["sha256"]:
            raise ValueError(f"pretrained checkpoint SHA-256 mismatch: expected {spec['sha256']}, got {observed}")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
        stream.seek(0)
        if _stream_digest(stream) != observed:
            raise ValueError("pretrained checkpoint changed during loading")
    if not isinstance(state, Mapping) or not state or not all(
        isinstance(name, str) and isinstance(value, torch.Tensor)
        for name, value in state.items()
    ):
        raise ValueError("pretrained checkpoint must be a nonempty plain tensor state_dict")
    expected = model.state_dict()
    if set(expected) != set(state):
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        raise ValueError(f"checkpoint keys do not match model: missing={missing}, unexpected={unexpected}")
    # Reject silent dtype conversion and incompatible tensors before mutating the
    # model. Strict PyTorch loading remains required as a second check.
    for name, value in state.items():
        if value.shape != expected[name].shape or value.dtype != expected[name].dtype:
            raise ValueError(f"checkpoint tensor shape/dtype mismatch: {name}")
        if not torch.isfinite(value).all():
            raise ValueError(f"checkpoint tensor contains non-finite values: {name}")
    model.load_state_dict(state, strict=True)
    loaded = model.state_dict()
    for name, value in state.items():
        actual = loaded[name].detach().cpu()
        if actual.dtype != value.dtype or not torch.equal(actual, value):
            raise RuntimeError(f"loaded tensor does not exactly match checkpoint: {name}")
    return {
        "kind": "verified_pretrained",
        "checkpoint_id": spec["checkpoint_id"],
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": observed,
        "source": spec["source"],
        "bundle_version": spec["bundle_version"],
        "revision": spec["revision"],
        "format": spec["format"],
        "strict_load": True,
        "all_state_tensors_equal": True,
        "state_tensor_count": len(state),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "initial_state_sha256": state_dict_digest(model),
        "optimizer_state_loaded": False,
    }


def initialize_from_config(model: torch.nn.Module, config: dict, contract: dict, checkpoint_path: Path | None = None) -> dict:
    settings = config.get("initialization") or {}
    if settings.get("kind") != "verified_pretrained":
        raise ValueError("configuration must explicitly request verified_pretrained initialization")
    spec_path = ROOT / settings["checkpoint_spec"]
    spec = load_checkpoint_spec(spec_path, contract)
    selected = checkpoint_path or os.environ.get("BRATS_PRETRAINED_CHECKPOINT")
    if not selected:
        raise ValueError("provide --pretrained-checkpoint or BRATS_PRETRAINED_CHECKPOINT; random fallback is disabled")
    receipt = initialize_pretrained(model, Path(selected), spec)
    receipt["spec_path"] = str(spec_path)
    receipt["spec_sha256"] = sha256_file(spec_path)
    return receipt
