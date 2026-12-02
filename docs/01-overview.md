# 01 — Overview

## 1.1 Purpose

The platform runs pretrained MRI segmentation models on GPUs, turns their output into
quantitative measurements and standard DICOM objects, shows the results in a web viewer next to the
source images, and records human review and correction — with every result traceable to the exact
model, data and code that produced it.

It is a **research and engineering platform**. It is not a medical device and has not been clinically validated.

## 1.2 Capabilities

| Capability | Implementation |
|---|---|
| Ingestion | DICOM (instances or zip, stored in Orthanc) and NIfTI (with explicit sequence names) |
| Study / sequence identification | DICOM UIDs, series grouping, heuristic sequence labelling from SeriesDescription |
| Geometry validation | Orientation, slice ordering, spacing, missing/duplicate slices, co-registration checks |
| GPU inference | Two independent persistent workers, one model per GPU |
| Segmentation | TotalSegmentator `total_mr` (50 anatomical structures), MONAI BraTS (tumour sub-regions) |
| Measurements | Volume (mm³, mL), voxel count, extents (mm), centroid (RAS mm), surface area, connected components |
| Exports | NIfTI label map, JSON measurements, DICOM SEG, DICOM SR (TID 1500), provenance JSON |
| Viewing | OHIF v3 via DICOMweb (QIDO-RS / WADO-RS / STOW-RS) from Orthanc |
| Review | Approve / request correction / correct / reject; corrections stored as new versions |
| Operations | Async job queue with retries, timeouts, cancellation, de-duplication, crash recovery |
| Observability | Structured JSON logs, Prometheus metrics, NVIDIA DCGM GPU metrics |
| Reproducibility | Versioned model configs, weight checksums, deterministic GPU kernels, per-job provenance |

## 1.3 Models

| Model ID | Source | Output | Input requirement | Default GPU |
|---|---|---|---|---|
| `totalsegmentator_mri` | TotalSegmentator 2.18.0, task `total_mr` (nnU-Net v2) | 50 labelled anatomical structures | One MR volume, any orientation | 0 |
| `monai_brats_mri` | MONAI model-zoo `brats_mri_segmentation` 0.5.4 (SegResNet) | Tumour core, edema, enhancing tumour | T1c, T1, T2, FLAIR — co-registered, skull-stripped, 1 mm | 1 |

Details: [04 — Models](04-models.md).

## 1.4 System boundaries

**In scope:** inference on supplied studies, measurement, DICOM export, viewing, review, provenance, benchmarking.

**Out of scope (by design):**
* Model training or fine-tuning.
* Skull-stripping and atlas registration for BraTS (inputs must already be BraTS-preprocessed).
* Clinical decision support, reporting to EHRs, user authentication/authorisation for the API
  (services bind to `127.0.0.1` by default; Orthanc is password-protected).

## 1.5 Technology stack

| Layer | Technology |
|---|---|
| Deep learning | PyTorch 2.11 (CUDA 12.8 wheels, required for Blackwell sm_120), nnU-Net v2 2.8.1, MONAI 1.6.2 |
| Medical imaging | pydicom 3.0.2, highdicom 0.29.0, nibabel 5.5.0, SimpleITK 2.5.8, scikit-image, SciPy |
| Services | FastAPI, Uvicorn, SQLite (WAL), Prometheus client |
| Infrastructure | Docker Compose, NVIDIA container runtime, Orthanc 1.13.1 (`orthancteam/orthanc:26.11.1`), OHIF v3.13.16, Prometheus 3.5, DCGM exporter |

## 1.6 Repository layout

```
├── README.md                 quick start
├── docker-compose.yml        full stack definition
├── Dockerfile                platform image (API + workers)
├── Makefile                  operational entry points
├── configs/                  models.yaml (versioned), Orthanc, OHIF, nginx proxy, Prometheus, upstream lock
├── models/                   adapter interface, registry, TotalSegmentator and BraTS adapters
├── services/
│   ├── api/                  FastAPI application
│   ├── workers/              GPU worker process
│   ├── ingestion/            DICOM/NIfTI loading and geometry validation
│   ├── measurements/         physical measurements
│   ├── dicom_export/         DICOM SEG and SR writers
│   └── common/               job store, Orthanc client, provenance, logging
├── tests/                    unit/, regression/ (GPU), integration/ (live stack)
├── benchmarks/               benchmark scripts, raw results, RESULTS.md
├── scripts/                  environment check, downloads, build, smoke test, tools/
└── docs/                     this documentation
```

Not in Git: `data/` (weights, samples, database), `artifacts/` (job outputs), `.venv/`, `.env`.
