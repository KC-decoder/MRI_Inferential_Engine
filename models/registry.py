"""Model registry: loads versioned model configs and instantiates adapters."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "models.yaml"


def _expand(v):
    if isinstance(v, str):
        return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), str(ROOT / "data" / "weights") if m.group(1) == "WEIGHTS_DIR" else ""), v)
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    return v


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path or os.environ.get("MODELS_CONFIG", DEFAULT_CONFIG))
    return _expand(yaml.safe_load(path.read_text()))


def model_config(model_id: str, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    if model_id not in cfg["models"]:
        raise KeyError(f"unknown model_id {model_id!r}; available: {sorted(cfg['models'])}")
    return cfg["models"][model_id]


def config_hash(model_id: str, cfg: dict | None = None) -> str:
    cfg = cfg or load_config()
    blob = json.dumps({"v": cfg["config_version"], "m": cfg["models"][model_id]}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def create_model(model_id: str, cfg: dict | None = None):
    c = model_config(model_id, cfg)
    mod, cls = c["class"].split(":")
    return getattr(importlib.import_module(mod), cls)(c)


def list_models(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    return {k: {**v, "config_hash": config_hash(k, cfg)} for k, v in cfg["models"].items()}
