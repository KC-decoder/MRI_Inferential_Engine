"""Provenance capture: code, data, model, environment and hardware."""
from __future__ import annotations

import functools
import importlib.metadata as md
import json
import os
import platform
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ["torch", "monai", "TotalSegmentator", "nnunetv2", "numpy", "nibabel", "pydicom", "highdicom",
            "SimpleITK", "scipy", "scikit-image", "fastapi"]


@functools.lru_cache(maxsize=1)
def environment() -> dict:
    vers = {}
    for p in PACKAGES:
        try:
            vers[p] = md.version(p)
        except md.PackageNotFoundError:
            vers[p] = None
    env = {
        "python": platform.python_version(),
        "packages": vers,
        "platform_git_commit": os.environ.get("PLATFORM_GIT_COMMIT") or _git_commit(),
        "container_image": os.environ.get("CONTAINER_IMAGE"),
        "container_image_id": os.environ.get("CONTAINER_IMAGE_ID"),
        "hostname": platform.node(),
    }
    try:
        env["upstream"] = json.loads((ROOT / "configs" / "upstream.lock.json").read_text())
    except FileNotFoundError:
        env["upstream"] = None
    return env


def _git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return None


def gpu_info(device: str | None) -> dict:
    out = {}
    try:
        import torch

        if device and str(device).startswith("cuda") and torch.cuda.is_available():
            d = torch.device(device)
            p = torch.cuda.get_device_properties(d)
            out = {"name": p.name, "compute_capability": f"{p.major}.{p.minor}",
                   "total_memory_gib": round(p.total_memory / 2**30, 2), "torch_cuda": torch.version.cuda,
                   "cudnn": torch.backends.cudnn.version(), "uuid": str(getattr(p, "uuid", ""))}
    except Exception as e:  # pragma: no cover
        out["error"] = str(e)
    try:
        q = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True)
        out["driver_version"] = q.strip().splitlines()[0]
    except Exception:
        out["driver_version"] = None
    out["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    out["NVIDIA_VISIBLE_DEVICES"] = os.environ.get("NVIDIA_VISIBLE_DEVICES")
    return out


def now_iso(ts=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts or time.time()))
