# MRI Inference & Review Platform

GPU-accelerated MRI segmentation with PACS integration, quantitative measurements,
human review and full provenance.

> **Research and engineering platform only. Not a clinically validated diagnostic product.
> Outputs must not be used for patient care.**

| Model | Task | GPU | Inputs |
|---|---|---|---|
| `totalsegmentator_mri` | TotalSegmentator `total_mr`, 50 anatomical structures (nnU-Net) | 0 | one MR volume (NIfTI or DICOM series) |
| `monai_brats_mri` | MONAI BraTS SegResNet: tumour core / edema / enhancing tumour | 1 | co-registered, skull-stripped, 1 mm T1c + T1 + T2 + FLAIR |

**Documentation: [docs/](docs/README.md)** — overview, architecture, pipeline, models, data & geometry, API,
review workflow, operations, validation & benchmarks, implementation status, provenance & licenses,
decision records and findings. **Learning guide:** [docs/learn/](docs/learn/README.md) — system design explained
through this platform, with ASCII diagrams and hands-on exercises.

## Requirements

* Linux, NVIDIA driver supporting CUDA 12.8+ (Blackwell needs PyTorch cu128 wheels), Docker with
  the NVIDIA runtime (`docker info | grep nvidia`), `uv` for the host dev env.
* ~15 GB disk for images, ~1 GB for weights, ~100 MB of sample data.

## Quick start

```bash
make check      # GPUs, drivers, docker runtime, ports (read-only)
make venv       # project-local .venv (torch 2.11 cu128 + locked deps)
make weights    # TotalSegmentator total_mr (tasks 850-853) + MONAI BraTS bundle, checksums verified
make data       # minimal public samples (see below)
make build      # platform image (API + workers)
make up         # orthanc, ohif, api, worker-totalseg (GPU 0), worker-brats (GPU 1)
make smoke      # upload DICOM → inference → SEG in Orthanc → API restart persistence
make test-unit test test-integration
```

Endpoints (bound to `127.0.0.1` by default; set `BIND_ADDR=0.0.0.0` in `.env` to expose):

| Service | URL |
|---|---|
| API (OpenAPI docs) | http://localhost:8100/docs |
| OHIF viewer | http://localhost:3030 |
| Orthanc Explorer 2 | http://localhost:8042/ui/app/ (user/password in `.env`) |
| Prometheus (`make monitoring`) | http://localhost:9091 |
| Grafana (`make monitoring`) | http://localhost:3300 (user `admin`, password `GRAFANA_ADMIN_PASSWORD` in `.env`) |

## API

```
GET  /health  /ready  /metrics  /models  /models/{id}
GET  /studies  /studies/{study_id}           POST /studies/upload
POST /inference/jobs                          GET  /inference/jobs/{job_id}
GET  /inference/jobs/{job_id}/results[?file=segmentation.nii.gz|measurements.json|provenance.json|seg.dcm|sr.dcm]
GET  /inference/jobs/{job_id}/measurements    POST /inference/jobs/{job_id}/cancel
POST /reviews                                 GET  /reviews/{study_id}
```

```bash
# DICOM study (zip of one study) -> TotalSegmentator
curl -F files=@study.zip localhost:8100/studies/upload
curl -H 'content-type: application/json' -d '{"study_id":"dicom-…","model_id":"totalsegmentator_mri"}' localhost:8100/inference/jobs

# BraTS: four NIfTIs with explicit sequence names (never inferred from file order)
curl -F files=@t1c.nii.gz -F files=@t1.nii.gz -F files=@t2.nii.gz -F files=@flair.nii.gz \
     -F 'sequences={"t1c.nii.gz":"T1c","t1.nii.gz":"T1","t2.nii.gz":"T2","flair.nii.gz":"FLAIR"}' localhost:8100/studies/upload

# Review: approve, or upload a corrected mask (same grid) -> stored as a new version
curl -F job_id=… -F status=APPROVED -F reviewer=alice localhost:8100/reviews
curl -F job_id=… -F status=CORRECTED -F reviewer=alice -F corrected_segmentation=@fixed.nii.gz localhost:8100/reviews
```

## Viewing and correcting results

* **OHIF**: open the study from the study list; the AI SEG series (`AI totalsegmentator_mri`) and
  the SR (`AI volumes …`) appear alongside the source MR. Drag the SEG into a viewport (or open
  the "Segmentation" mode) to overlay it in axial/sagittal/coronal views.
* **3D Slicer** (independent check): install the *QuantitativeReporting* extension, then
  DICOM → import `artifacts/jobs/<job>/seg.dcm` with the source series, or load
  `segmentation.nii.gz` over the source volume. Edit with Segment Editor, export the labelmap as
  NIfTI and upload it via `POST /reviews` with `status=CORRECTED`.
* MONAI Label: investigated, not integrated (see IMPLEMENTATION_STATUS.md).

## Sample data (public, de-identified research data; not in Git)

| Use | Source | License |
|---|---|---|
| total_mr accuracy | TotalSegmentator MRI v2.0.0, Zenodo 14710732 — test-split s0002/s0016/s0038 + GT | CC BY-NC-SA 2.0 |
| BraTS | Medical Segmentation Decathlon Task01 — BRATS_001–003 + labels | CC BY-SA 4.0 |
| PACS / DICOM SEG | NCI Imaging Data Commons, CMB-CRC MSB-01262, axial T1 3D FS pre-contrast | CC BY 4.0 |

Only the needed members are fetched from the large archives using HTTP range requests.

## Layout

```
configs/      models.yaml (versioned), orthanc.json, ohif-config.js, nginx proxy, prometheus, upstream.lock.json
models/       base.py (adapter interface), registry.py, totalsegmentator/, brats/
services/     api/, workers/, ingestion/ (DICOM/NIfTI + geometry), measurements/, dicom_export/ (SEG, SR), common/
tests/        unit/ (phantoms, DICOM geometry, queue), regression/ (GPU accuracy), integration/ (live stack)
benchmarks/   bench_models.py, bench_dual_gpu.py, results/, RESULTS.md
scripts/      check_environment, download_models, download_sample_data, smoke_test, benchmark, tools/
```

## Licenses

Platform code: Apache-2.0. TotalSegmentator code and `total_mr` weights: Apache-2.0 (no license
key needed; other TotalSegmentator tasks may require one). MONAI BraTS bundle: Apache-2.0; its
training data is governed by the BraTS 2018 data use agreement (citation required). Sample
datasets keep their own licenses (above); CC BY-NC-SA data is non-commercial.
