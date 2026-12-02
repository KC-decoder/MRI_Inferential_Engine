# 11 — Provenance, Data Sources and Licenses

## 11.1 Provenance record

Every job writes `artifacts/jobs/<job_id>/provenance.json` (also stored in the job row and returned by
`GET /inference/jobs/{id}/results`).

| Section | Fields |
|---|---|
| Identity | `job_id`, `attempt`, `worker_id`, `started_at`, `finished_at` |
| Inputs | study ID, StudyInstanceUID, per series: SeriesInstanceUID, Orthanc ID, instance count, digest of instance SHA-256s (DICOM) or file SHA-256 (NIfTI) |
| Model | architecture, task/mode or bundle version, package versions, precision, deterministic flag, step size/ROI, license |
| Weights | SHA-256 of every checkpoint file |
| Configuration | model config, `config_version`, config hash, adapter version, job parameters |
| Code & environment | platform source commit (or source-tree hash), container image and image ID, Python and key package versions, upstream lock (`configs/upstream.lock.json`) |
| Hardware | GPU name, compute capability, memory, UUID, driver, CUDA and cuDNN versions, visible-device mapping |
| Execution | per-stage timings, peak GPU memory, warnings |
| Outputs | output shape and affine, segmentation SHA-256, measurement algorithm version |

Human review history (who, when, decision, comment, corrected-mask checksum, parent version) is stored in the
`reviews` table and served by `GET /reviews/{study_id}`.

**Tracing a number back.** A volume in `measurements.json` → its `job_id` → `provenance.json` gives the input
hashes (data), weight checksums + config hash (model), and source commit + image ID (code).

## 11.2 Upstream components

| Component | Version | License |
|---|---|---|
| TotalSegmentator | 2.18.0 (repo `88060518`) | Apache-2.0 (code and `total_mr` weights) |
| nnU-Net v2 | 2.8.1 | Apache-2.0 |
| MONAI | 1.6.2 | Apache-2.0 |
| MONAI BraTS bundle | 0.5.4 (HF `370f7f9d`) | Apache-2.0; training data under BraTS 2018 DUA |
| PyTorch | 2.11.0 + cu128 | BSD-3-Clause |
| highdicom / pydicom | 0.29.0 / 3.0.2 | MIT |
| Orthanc | 1.13.1 (`orthancteam/orthanc:26.11.1`) | GPLv3 / AGPL (separate service, unmodified) |
| OHIF Viewer | v3.13.16 | MIT |
| ONNX Runtime / TensorRT (benchmarks only) | 1.32.0 / 10.16.1 | MIT / NVIDIA license |

Other TotalSegmentator tasks may require a license key; only `total_mr` (open) is used.

## 11.3 Validation datasets

Only public, de-identified research data is used; only the files needed were downloaded.

| Dataset | Used items | License | Notes |
|---|---|---|---|
| TotalSegmentator MRI v2.0.0 — Zenodo 14710732 | test-split s0002, s0016, s0038 + 50 GT masks each | CC BY-NC-SA 2.0 | non-commercial; fetched by HTTP range from a 5.1 GB zip |
| Medical Segmentation Decathlon Task01_BrainTumour | BRATS_001–003 + labels | CC BY-SA 4.0 | channel order FLAIR, T1w, T1gd, T2w; derived from BraTS 2016/17 |
| NCI Imaging Data Commons — CMB-CRC, MSB-01262 | 1 axial T1 abdominal MR series (88 instances) | CC BY 4.0 | used for PACS / DICOM SEG / OHIF |

Synthetic phantoms (`tests/synthetic.py`) are generated geometric shapes marked `SYNTHETIC-PHANTOM`; they are
never presented as clinical data.

## 11.4 Citations

* Wasserthal J. et al. TotalSegmentator MRI. *Radiology* (2025), doi:10.1148/radiol.241613.
* Isensee F. et al. nnU-Net. *Nature Methods* 18, 203–211 (2021).
* Myronenko A. 3D MRI brain tumor segmentation using autoencoder regularization. BrainLes 2018, arXiv:1810.11654.
* Menze B. et al. The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS). *IEEE TMI* (2015); Bakas S. et al. *Sci Data* (2017).
* Antonelli M. et al. The Medical Segmentation Decathlon. *Nature Communications* (2022).
* Fedorov A. et al. NCI Imaging Data Commons. *RadioGraphics* (2023).
