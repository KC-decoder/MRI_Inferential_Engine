# 04 — Models

Both models are used **as published** (no retraining). Every fact below was taken from the upstream
source code or configuration and verified by running it.

## 4.1 Adapter interface (`models/base.py`)

```python
class BaseMRIModel:
    def load(self, device): ...          # load weights once, onto one GPU
    def warmup(self): ...                # run a synthetic volume so kernels/weights are resident
    def validate_input(self, study): ... # raise InputValidationError, or return warnings
    def preprocess(self, study): ...     # model-specific
    def infer(self, inputs): ...         # GPU forward pass
    def postprocess(self, prediction): ...  # → SegmentationResult on the input grid
    def measure(self, segmentation): ... # physical measurements
    def export(self, result, out_dir): ... # NIfTI (DICOM SEG/SR are written by the worker)
    def unload(self): ...                # release GPU memory
    def health(self): ...                # loaded?, device, allocated GPU memory
```

Models are registered in `configs/models.yaml` and instantiated by `models/registry.py`. Every config has a
`config_version`; a hash of the model's config is stored in provenance and in the job de-duplication key.

## 4.2 TotalSegmentator MRI (`totalsegmentator_mri`)

| Property | Value |
|---|---|
| Upstream | TotalSegmentator 2.18.0 (repo inspected at `88060518`), task `total_mr` |
| Network | nnU-Net v2 `3d_fullres`, trainer `nnUNetTrainer_2000epochs_NoMirroring` |
| Modes | `default`: tasks 850 + 851 (two parts, merged), 1.5 mm · `fast`: task 852, 3 mm · `fastest`: task 853, 6 mm |
| Classes | 50 anatomical structures (organs, vessels, muscles, bones, vertebrae, intervertebral discs …) |
| Weights | ~609 MB, cached in `data/weights/totalsegmentator`; sha256 per checkpoint in provenance |
| License | Apache-2.0 for code and `total_mr` weights; no license key required |

**How it is integrated.** The adapter calls TotalSegmentator's own Python API, so its preprocessing
(canonical reorientation, resampling, two-part merge, inverse resampling to the input grid) is reused unchanged.
One upstream function is replaced: `totalsegmentator.nnunet.nnUNetv2_predict`, which upstream rebuilds an
`nnUNetPredictor` and reads checkpoints from disk on **every** call. The replacement keeps predictors resident
on the GPU (keyed by model folder, folds, device, step size) and runs nnU-Net's sequential prediction path
(no spawned subprocesses inside the long-lived worker).

**Upstream behaviours handled explicitly**

| Upstream behaviour | Platform handling |
|---|---|
| Sends anonymous usage statistics by default | Disabled (`send_usage_stats: false`) |
| Uses tile step 0.8 for `total_mr` | Kept (`tile_step_size: upstream`); using 0.5 changed 17k voxels |
| Enables cuDNN autotuning (non-deterministic: up to 163 voxels differ between runs/GPUs) | `deterministic: true` → bit-identical reruns and identical results on both GPUs |
| Always autocasts to fp16 | `precision: fp32` option disables autocast for the forward pass |

**Configuration (`configs/models.yaml`)**: `mode`, `precision`, `deterministic`, `tile_step_size`,
`resample_threads`, `surface_area`, `timeout_s`, `max_retries`, `gpu`.

## 4.3 MONAI BraTS (`monai_brats_mri`)

| Property | Value (from bundle `configs/inference.json` / `metadata.json`) |
|---|---|
| Upstream | `MONAI/brats_mri_segmentation` bundle 0.5.4 (HF revision `370f7f9d`), model-zoo `c1f50fb8` |
| Network | SegResNet, `blocks_down=[1,2,2,4]`, `blocks_up=[1,1,1]`, `init_filters=16`, 4 → 3 channels, 4.70 M parameters |
| **Input channel order** | **T1c, T1, T2, FLAIR** |
| Preprocessing | `NormalizeIntensity(nonzero=True, channel_wise=True)` only — **no reorientation, no resampling** |
| Inference | `SlidingWindowInferer(roi=[240,240,160], overlap=0.5)`, AMP |
| Output | sigmoid channels TC, WT, ET, threshold 0.5 → labels: 4 = enhancing tumour, 1 = tumour core (non-enhancing), 2 = edema |
| Weights | `models/model.pt`, sha256 `860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae` |
| License | Apache-2.0; training data BraTS 2018 (data use agreement, citation required) |

**Why sequences are mapped by name.** Public BraTS data is often stored in a different order (the Medical
Segmentation Decathlon uses FLAIR, T1w, T1gd, T2w). Feeding it in stored order runs without error but drops
tumour-core Dice from 0.85–0.96 to 0.25–0.68. The adapter therefore requires named sequences, assembles them in
bundle order, rejects any missing sequence, and is regression-tested for order independence.

**Input requirements enforced**: four sequences on an identical grid (co-registered), 1 mm isotropic (optionally
`resample_to_1mm: true` resamples and maps predictions back with the exact inverse transform). Skull-stripping is
checked heuristically (warning only).

**Measurements**: per label (1, 2, 4) plus composite regions `region_TC` (1+4), `region_WT` (1+2+4), `region_ET` (4).

## 4.4 GPU placement and memory

| Model | GPU | Peak GPU memory (fp16) | Resident after warmup |
|---|---|---|---|
| TotalSegmentator default | 0 | 2.0 GiB | yes |
| BraTS | 1 | 2.9 GiB | yes |

Each worker container sees exactly one physical GPU (`NVIDIA_VISIBLE_DEVICES`), which appears as `cuda:0`
inside the container. Reassign with `TOTALSEG_GPU` / `BRATS_GPU` in `.env`.

## 4.5 Adding a model

1. Implement a `BaseMRIModel` subclass in `models/<name>/adapter.py` with its own validation and preprocessing.
2. Add an entry to `configs/models.yaml` (class path, GPU, precision, timeout, retries) and bump `config_version`.
3. Add a worker service to `docker-compose.yml` with `--model <id>` and its GPU.
4. Add regression tests against ground truth in `tests/regression/`.
