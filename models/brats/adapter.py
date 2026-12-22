"""MONAI BraTS bundle (brats_mri_segmentation 0.5.x) adapter.

Facts taken from the bundle's configs (verified):
  * SegResNet(blocks_down=[1,2,2,4], blocks_up=[1,1,1], init_filters=16, in=4, out=3)
  * input channel order: T1c, T1, T2, FLAIR
  * preprocessing: NormalizeIntensity(nonzero=True, channel_wise=True) only
  * SlidingWindowInferer roi=[240,240,160], overlap=0.5; sigmoid, threshold 0.5
  * outputs TC, WT, ET -> label map ET=4, else TC=1, else WT=2 (BraTS convention:
    1 = necrotic/non-enhancing core, 2 = edema, 4 = enhancing tumour)

The bundle performs no reorientation/resampling: inputs must already be
co-registered, skull-stripped, ~1 mm isotropic (BraTS-preprocessed).
Optionally (`resample_to_1mm: true`) non-1mm co-registered inputs are resampled
to 1 mm and the prediction is mapped back to the original grid (exact inverse of
the affine resampling; nearest neighbour on labels).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from models.base import BaseMRIModel, ModelError, SegmentationResult
from services.ingestion.volume import InputValidationError, Study, same_grid

CHANNELS = ["T1c", "T1", "T2", "FLAIR"]
LABELS = {1: "tumor_core_non_enhancing", 2: "peritumoral_edema", 4: "enhancing_tumor"}
REGIONS = {"TC": (1, 4), "WT": (1, 2, 4), "ET": (4,)}


class BratsSegResNet(BaseMRIModel):
    model_id = "monai_brats_mri"
    adapter_version = "1.0.1"

    def __init__(self, config: dict):
        super().__init__(config)
        self.bundle_dir = Path(config["bundle_dir"])
        self.net = None

    def _bundle_cfg(self):
        return json.loads((self.bundle_dir / "configs" / "inference.json").read_text())

    def load(self, device: str = "cuda:1") -> None:
        import torch
        from monai.networks.nets import SegResNet

        t0 = time.perf_counter()
        nd = self._bundle_cfg()["network_def"]
        nd = {k: v for k, v in nd.items() if k != "_target_"}
        net = SegResNet(**nd)
        sd = torch.load(self.bundle_dir / "models" / "model.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(sd)
        self.device = device
        self.net = net.to(torch.device(device)).eval()
        self.loaded = True
        self.load_seconds = time.perf_counter() - t0

    def _release(self):
        self.net = None

    def warmup(self):
        import torch

        t0 = time.perf_counter()
        x = torch.zeros(1, 4, 240, 240, 155, device=self.device)
        self._sliding(x)
        torch.cuda.synchronize()
        self.warmup_seconds = time.perf_counter() - t0

    def weight_checksums(self):
        p = self.bundle_dir / "models" / "model.pt"
        return {"models/model.pt": hashlib.sha256(p.read_bytes()).hexdigest()}

    def describe(self):
        import importlib.metadata as md

        meta = json.loads((self.bundle_dir / "configs" / "metadata.json").read_text())
        cfg = self._bundle_cfg()
        return {
            "model_id": self.model_id,
            "architecture": "MONAI SegResNet",
            "network_def": cfg["network_def"],
            "bundle_version": meta["version"],
            "monai_version": md.version("monai"),
            "input_channels": CHANNELS,
            "output_channels": ["TC", "WT", "ET"],
            "label_map": LABELS,
            "roi_size": self.config.get("roi_size", cfg["inferer"]["roi_size"]),
            "overlap": self.config.get("overlap", cfg["inferer"]["overlap"]),
            "precision": self.config.get("precision", "fp16"),
            "deterministic_cudnn": bool(self.config.get("deterministic", True)),
            "license": "Apache-2.0 (bundle); training data BraTS 2018 DUA",
        }

    @property
    def label_names(self):
        return LABELS

    # ------------------------------------------------------------------ pipeline
    def validate_input(self, study: Study) -> list[str]:
        missing = [c for c in CHANNELS if c not in study.volumes]
        if missing:
            raise InputValidationError(f"missing required sequences {missing}; need exactly {CHANNELS}")
        extra = [k for k in study.volumes if k not in CHANNELS]
        warnings = [f"ignoring extra sequences {extra}"] if extra else []
        ref = study.volumes[CHANNELS[0]]
        for c in CHANNELS[1:]:
            if not same_grid(ref, study.volumes[c]):
                raise InputValidationError(
                    f"{c} is not on the same voxel grid as {CHANNELS[0]} (shape/affine differ); "
                    "sequences must be co-registered and resampled to a common grid"
                )
        sp = np.array(ref.spacing)
        if np.any(np.abs(sp - 1.0) > 0.05):
            if not self.config.get("resample_to_1mm", False):
                raise InputValidationError(f"spacing {tuple(sp.round(3))} mm is not 1 mm isotropic (bundle requirement)")
            warnings.append(f"resampling from {tuple(sp.round(3))} mm to 1 mm isotropic")
        bg = float(np.mean(ref.data == 0))
        if bg < 0.3:
            warnings.append(f"only {bg:.0%} zero-valued voxels: input may not be skull-stripped (bundle expects it)")
        return warnings

    def preprocess(self, study: Study):
        import torch
        from monai.transforms import NormalizeIntensity

        ref = study.volumes[CHANNELS[0]]
        vols = [study.volumes[c].data.astype(np.float32) for c in CHANNELS]
        x = np.stack(vols, 0)
        resample = None
        if np.any(np.abs(np.array(ref.spacing) - 1.0) > 0.05):
            x, resample = self._resample_1mm(x, ref.affine)
        x = NormalizeIntensity(nonzero=True, channel_wise=True)(torch.from_numpy(x))
        return {"x": torch.as_tensor(x)[None], "ref": ref, "resample": resample}

    def _resample_1mm(self, x, affine):
        from scipy.ndimage import affine_transform

        sp = np.linalg.norm(affine[:3, :3], axis=0)
        new_shape = np.ceil(np.array(x.shape[1:]) * sp).astype(int)
        scale = 1.0 / sp  # output voxel (1mm) -> input voxel
        out = np.stack([affine_transform(c, np.diag(scale), output_shape=tuple(new_shape), order=1) for c in x])
        return out.astype(np.float32), {"orig_shape": x.shape[1:], "scale": scale}

    def _sliding(self, x):
        import torch
        from monai.inferers import SlidingWindowInferer

        cfg = self._bundle_cfg()["inferer"]
        inf = SlidingWindowInferer(roi_size=self.config.get("roi_size", cfg["roi_size"]),
                                   sw_batch_size=int(self.config.get("sw_batch_size", 1)),
                                   overlap=float(self.config.get("overlap", cfg["overlap"])), mode="constant")
        amp = self.config.get("precision", "fp16") == "fp16"
        det = bool(self.config.get("deterministic", True))
        torch.backends.cudnn.benchmark = not det
        torch.backends.cudnn.deterministic = det
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return inf(x, self.net)

    def infer(self, inputs):
        import torch

        x = inputs["x"].to(self.device)
        logits = self._sliding(x)
        prob = torch.sigmoid(logits.float())[0]
        return {**inputs, "mask": (prob >= 0.5).cpu().numpy()}

    def postprocess(self, prediction) -> SegmentationResult:
        m = prediction["mask"]  # TC, WT, ET
        seg = np.where(m[2], 4, np.where(m[0], 1, np.where(m[1], 2, 0))).astype(np.uint8)
        rs = prediction["resample"]
        ref = prediction["ref"]
        if rs is not None:
            from scipy.ndimage import affine_transform

            inv = np.diag(1.0 / rs["scale"])  # input voxel -> 1mm voxel
            seg = affine_transform(seg, inv, output_shape=tuple(rs["orig_shape"]), order=0).astype(np.uint8)
        if seg.shape != ref.data.shape:
            raise ModelError(f"output grid {seg.shape} != input grid {ref.data.shape}")
        return SegmentationResult(labelmap=seg, affine=ref.affine.copy(), label_names=LABELS, reference=ref)

    def measure(self, seg):
        rows = super().measure(seg)
        vv = abs(np.linalg.det(seg.affine[:3, :3]))
        for name, labs in REGIONS.items():
            n = int(np.isin(seg.labelmap, labs).sum())
            rows.append({"label_id": None, "structure": f"region_{name}", "voxel_count": n,
                         "volume_mm3": n * vv, "volume_ml": n * vv / 1000.0,
                         "measurement_algorithm_version": rows[0]["measurement_algorithm_version"] if rows else None})
        return rows
