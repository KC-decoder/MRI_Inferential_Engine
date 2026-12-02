"""TotalSegmentator `total_mr` adapter with persistent (cached) nnU-Net predictors.

Upstream `totalsegmentator.nnunet.nnUNetv2_predict` constructs an nnUNetPredictor
and reads checkpoints from disk on every call.  We replace that module-level
function with one that keeps predictors resident on the GPU, keyed by
(model folder, folds, device, step size, precision).  All of TotalSegmentator's
own preprocessing (canonical reorientation, resampling, multi-part merging,
inverse resampling to the input grid) is reused unchanged.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np

from models.base import BaseMRIModel, ModelError, SegmentationResult
from services.ingestion.volume import InputValidationError, Study

_PREDICTOR_CACHE: dict = {}
_RUNTIME = {"precision": "fp16", "step_size": None, "deterministic": True}  # None -> upstream choice (0.8 for total_mr)


def _make_predictor_cls():
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    class CachedPredictor(nnUNetPredictor):
        def predict_sliding_window_return_logits(self, input_image):
            if _RUNTIME["precision"] == "fp32":
                orig = torch.autocast

                def no_amp(*a, **k):
                    k["enabled"] = False
                    return orig(*a, **k)

                torch.autocast = no_amp
                try:
                    return super().predict_sliding_window_return_logits(input_image)
                finally:
                    torch.autocast = orig
            return super().predict_sliding_window_return_logits(input_image)

    return CachedPredictor


def _cached_nnunetv2_predict(dir_in, dir_out, task_id, model="3d_fullres", folds=None, trainer="nnUNetTrainer",
                             tta=False, num_threads_preprocessing=3, num_threads_nifti_save=2, plans="nnUNetPlans",
                             device="cuda", quiet=False, step_size=0.5, save_probabilities_path=None,
                             use_cropped_logits_resampling=False):
    import torch
    from nnunetv2.utilities.file_path_utilities import get_output_folder as gof

    if save_probabilities_path is not None:
        raise ModelError("save_probabilities not supported by cached predictor")
    model_folder = gof(task_id, trainer, plans, model)
    dev = device if isinstance(device, torch.device) else torch.device("cuda" if device == "cuda" else device)
    step = float(_RUNTIME["step_size"] if _RUNTIME["step_size"] is not None else step_size)
    key = (str(model_folder), tuple(folds) if folds else None, str(dev), step, bool(tta))
    pred = _PREDICTOR_CACHE.get(key)
    if pred is None:
        cls = _make_predictor_cls()
        pred = cls(tile_step_size=step, use_gaussian=True, use_mirroring=bool(tta),
                   perform_everything_on_device=True, device=dev, verbose=False, verbose_preprocessing=False,
                   allow_tqdm=False)
        pred.initialize_from_trained_model_folder(model_folder, use_folds=folds, checkpoint_name="checkpoint_final.pth")
        _PREDICTOR_CACHE[key] = pred
    # Sequential path: no spawn()ed worker processes inside the long-lived GPU worker.
    if dev.type == "cuda":
        # nnU-Net enables cudnn.benchmark (autotuning) which makes fp16 outputs vary between processes
        # (~0.002% voxels measured); deterministic mode gives bit-identical repeat runs.
        torch.backends.cudnn.benchmark = not _RUNTIME["deterministic"]
        torch.backends.cudnn.deterministic = bool(_RUNTIME["deterministic"])
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    pred.predict_from_files_sequential(str(dir_in), str(dir_out), save_probabilities=False, overwrite=True,
                                       folder_with_segs_from_prev_stage=None)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    # nnU-Net network time incl. its own normalisation + export of the low-res seg (per part)
    _RUNTIME.setdefault("nnunet_predict_s", []).append(time.perf_counter() - t0)


def _install_patch():
    import totalsegmentator.nnunet as tsn

    if getattr(tsn.nnUNetv2_predict, "_cached", False):
        return
    _cached_nnunetv2_predict._cached = True  # type: ignore[attr-defined]
    tsn.nnUNetv2_predict = _cached_nnunetv2_predict


MODES = {"default": {"task_ids": [850, 851], "resample_mm": 1.5},
         "fast": {"task_ids": [852], "resample_mm": 3.0},
         "fastest": {"task_ids": [853], "resample_mm": 6.0}}


class TotalSegmentatorMRI(BaseMRIModel):
    model_id = "totalsegmentator_mri"
    adapter_version = "1.0.0"

    def __init__(self, config: dict):
        super().__init__(config)
        self.mode = config.get("mode", "default")
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode}")
        self.task = "total_mr"
        self._label_names = None

    # ------------------------------------------------------------------ lifecycle
    def load(self, device: str = "cuda:0") -> None:
        import torch
        from totalsegmentator.config import set_config_key, setup_nnunet, setup_totalseg
        from totalsegmentator.map_to_binary import class_map

        t0 = time.perf_counter()
        setup_nnunet()
        setup_totalseg()
        set_config_key("send_usage_stats", False)
        _install_patch()
        _RUNTIME["precision"] = self.config.get("precision", "fp16")
        _RUNTIME["deterministic"] = bool(self.config.get("deterministic", True))
        ts = self.config.get("tile_step_size")
        _RUNTIME["step_size"] = None if ts in (None, "upstream") else float(ts)
        self.device = device
        self._label_names = {int(k): v for k, v in class_map[self.task].items()}
        torch.cuda.set_device(torch.device(device))
        self.loaded = True
        # weights are materialised on first (warmup) inference and then cached
        self.load_seconds = time.perf_counter() - t0

    def _release(self):
        _PREDICTOR_CACHE.clear()

    def warmup(self) -> None:
        """Run a small synthetic volume so all predictors are resident on the GPU."""
        import nibabel as nib

        t0 = time.perf_counter()
        r = MODES[self.mode]["resample_mm"]
        shape = (int(160 / r) + 8,) * 3
        rng = np.random.default_rng(0)
        aff = np.diag([r, r, r, 1.0])
        self._run_ts(nib.Nifti1Image(rng.normal(100, 20, shape).astype(np.float32), aff))
        self.warmup_seconds = time.perf_counter() - t0
        self.load_seconds = (self.load_seconds or 0) + self.warmup_seconds

    def weight_checksums(self) -> dict[str, str]:
        from totalsegmentator.config import get_weights_dir

        out = {}
        wd = Path(get_weights_dir())
        for tid in MODES[self.mode]["task_ids"]:
            for p in sorted(wd.glob(f"Dataset{tid}_*/**/checkpoint_final.pth")):
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                out[str(p.relative_to(wd))] = h
        return out

    def describe(self) -> dict:
        import importlib.metadata as md

        return {
            "model_id": self.model_id,
            "architecture": "nnU-Net v2 3d_fullres (TotalSegmentator total_mr)",
            "task": self.task,
            "mode": self.mode,
            "task_ids": MODES[self.mode]["task_ids"],
            "resample_mm": MODES[self.mode]["resample_mm"],
            "totalsegmentator_version": md.version("TotalSegmentator"),
            "nnunetv2_version": md.version("nnunetv2"),
            "precision": self.config.get("precision", "fp16"),
            "deterministic_cudnn": bool(self.config.get("deterministic", True)),
            "tile_step_size": self.config.get("tile_step_size") or "upstream (0.8 for total_mr)",
            "n_labels": len(self._label_names or {}),
            "license": "Apache-2.0 (code and total_mr weights)",
        }

    @property
    def label_names(self) -> dict[int, str]:
        if self._label_names is None:
            from totalsegmentator.map_to_binary import class_map

            self._label_names = {int(k): v for k, v in class_map[self.task].items()}
        return self._label_names

    # ------------------------------------------------------------------ pipeline
    def validate_input(self, study: Study) -> list[str]:
        if len(study.volumes) != 1:
            raise InputValidationError(f"total_mr expects exactly one MRI volume, got {list(study.volumes)}")
        v = study.primary()
        if v.data.ndim != 3:
            raise InputValidationError(f"expected 3D volume, got {v.data.shape}")
        warnings = []
        if min(v.data.shape) < 8:
            raise InputValidationError(f"volume too thin for 3D inference: {v.data.shape}")
        mod = v.meta.get("Modality")
        if mod and mod != "MR":
            raise InputValidationError(f"Modality is {mod}, total_mr requires MR")
        if max(v.spacing) > 10:
            warnings.append(f"very coarse spacing {v.spacing}; accuracy may degrade")
        return warnings

    def preprocess(self, study: Study):
        v = study.primary()
        return {"volume": v, "nifti": v.to_nifti(np.float32)}

    def _run_ts(self, img):
        from totalsegmentator.python_api import totalsegmentator

        import torch

        dev_idx = torch.device(self.device).index or 0
        return totalsegmentator(img, None, ml=True, task=self.task, fast=self.mode == "fast",
                                fastest=self.mode == "fastest", device=f"gpu:{dev_idx}", quiet=True,
                                nr_thr_resamp=int(self.config.get("resample_threads", 4)),
                                nr_thr_saving=1, skip_saving=True)

    def infer(self, inputs):
        _RUNTIME["nnunet_predict_s"] = []
        out = self._run_ts(inputs["nifti"])
        self.last_nnunet_predict_s = sum(_RUNTIME["nnunet_predict_s"])
        return {"seg_img": out, "volume": inputs["volume"]}

    def postprocess(self, prediction) -> SegmentationResult:
        img, v = prediction["seg_img"], prediction["volume"]
        seg = np.asarray(img.dataobj).astype(np.uint8)
        if seg.shape != v.data.shape or not np.allclose(img.affine, v.affine, atol=1e-3):
            raise ModelError("segmentation grid does not match input grid (geometry not preserved)")
        return SegmentationResult(labelmap=seg, affine=v.affine.copy(), label_names=self.label_names, reference=v)
