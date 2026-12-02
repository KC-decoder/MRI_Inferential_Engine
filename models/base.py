"""Model adapter interface."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from services.ingestion.volume import Study, Volume
from services.measurements.measure import MEASUREMENT_ALGORITHM_VERSION, measure_labelmap


class ModelError(RuntimeError):
    code = "MODEL_ERROR"


class GPUOutOfMemory(ModelError):
    code = "GPU_OOM"


@dataclass
class SegmentationResult:
    labelmap: np.ndarray  # integer labels on the reference grid
    affine: np.ndarray
    label_names: dict[int, str]
    reference: Volume  # the source volume whose grid the labelmap shares
    timings: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


class BaseMRIModel(ABC):
    model_id: str = "base"
    #: increments when preprocessing/inference/postprocessing semantics change
    adapter_version: str = "0"

    def __init__(self, config: dict):
        self.config = config
        self.device = None
        self.loaded = False
        self.load_seconds: float | None = None

    # lifecycle ---------------------------------------------------------------
    @abstractmethod
    def load(self, device: str) -> None: ...

    def unload(self) -> None:
        import gc

        import torch

        self._release()
        self.loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _release(self) -> None:  # pragma: no cover - overridden
        pass

    def warmup(self) -> None:  # optional
        pass

    def health(self) -> dict:
        import torch

        h = {"model_id": self.model_id, "loaded": self.loaded, "device": str(self.device)}
        if self.loaded and self.device is not None and str(self.device).startswith("cuda"):
            idx = torch.device(self.device).index or 0
            h["gpu_mem_allocated_gib"] = round(torch.cuda.memory_allocated(idx) / 2**30, 3)
        return h

    # pipeline ----------------------------------------------------------------
    @abstractmethod
    def validate_input(self, study: Study) -> list[str]:
        """Raise InputValidationError on fatal problems; return warnings."""

    @abstractmethod
    def preprocess(self, study: Study) -> Any: ...

    @abstractmethod
    def infer(self, inputs: Any) -> Any: ...

    @abstractmethod
    def postprocess(self, prediction: Any) -> SegmentationResult: ...

    def measure(self, seg: SegmentationResult) -> list[dict]:
        rows = measure_labelmap(seg.labelmap, seg.affine, seg.label_names, surface=self.config.get("surface_area", True))
        for r in rows:
            r["measurement_algorithm_version"] = MEASUREMENT_ALGORITHM_VERSION
        return rows

    def export(self, result: SegmentationResult, out_dir) -> dict:
        import nibabel as nib
        from pathlib import Path

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        img = nib.Nifti1Image(result.labelmap.astype(np.uint8 if result.labelmap.max() < 256 else np.uint16), result.affine)
        img.set_qform(result.affine, code=1)
        img.set_sform(result.affine, code=1)
        p = out_dir / "segmentation.nii.gz"
        nib.save(img, str(p))
        return {"nifti": str(p)}

    # convenience -------------------------------------------------------------
    def run(self, study: Study) -> tuple[SegmentationResult, list[str]]:
        import torch

        t = {}
        t0 = time.perf_counter()
        warnings = self.validate_input(study)
        t["validate_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        x = self.preprocess(study)
        t["preprocess_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        try:
            y = self.infer(x)
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise GPUOutOfMemory(str(e)) from e
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t["inference_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        res = self.postprocess(y)
        t["postprocess_s"] = time.perf_counter() - t0
        res.timings.update(t)
        return res, warnings
