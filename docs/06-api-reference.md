# 06 — API Reference

Base URL: `http://localhost:8100` (configurable via `API_PORT`, `BIND_ADDR`).
Interactive OpenAPI documentation: `http://localhost:8100/docs`.

Errors use `{"detail": {"code": "...", "message": "..."}}`. Every response carries an `x-request-id` header.

## 6.1 Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness (process up) |
| GET | `/ready` | Readiness: database, Orthanc, live workers per model, stale jobs (503 if not ready) |
| GET | `/metrics` | Prometheus metrics (requests, jobs by status) |
| GET | `/models` | All configured models with config hash |
| GET | `/models/{model_id}` | One model, plus last-seen weights checksums and GPU from provenance |
| GET | `/studies` | All studies |
| GET | `/studies/{study_id}` | Study, its series and jobs |
| POST | `/studies/upload` | Upload DICOM (files or zip) or NIfTI (+ `sequences`) |
| POST | `/inference/jobs` | Submit an asynchronous job (202) |
| GET | `/inference/jobs` | List jobs (`?study_id=`) |
| GET | `/inference/jobs/{job_id}` | Job status, attempts, errors, event history, stage timings |
| GET | `/inference/jobs/{job_id}/results` | Result index, provenance, latest review; `?file=` downloads an output |
| GET | `/inference/jobs/{job_id}/measurements` | Model measurements (+ corrected measurements if reviewed) |
| POST | `/inference/jobs/{job_id}/cancel` | Cancel a job |
| POST | `/reviews` | Record a review (optionally with a corrected mask) |
| GET | `/reviews/{study_id}` | Full review history for a study |

## 6.2 Upload

```bash
# DICOM — a zip of one study (or several files=@…)
curl -F files=@study.zip http://localhost:8100/studies/upload

# NIfTI — explicit sequence names (required for BraTS)
curl -F files=@t1c.nii.gz -F files=@t1.nii.gz -F files=@t2.nii.gz -F files=@flair.nii.gz \
     -F 'sequences={"t1c.nii.gz":"T1c","t1.nii.gz":"T1","t2.nii.gz":"T2","flair.nii.gz":"FLAIR"}' \
     http://localhost:8100/studies/upload
```

Response: the study record (`study_id`, `source_format`, `study_uid`, `series[]`).

Errors: `SEQUENCE_REQUIRED`, `INVALID_GEOMETRY`, `NO_DICOM`, `MULTIPLE_STUDIES` (422).

## 6.3 Submit a job

```bash
curl -H 'content-type: application/json' \
     -d '{"study_id":"dicom-9a67a9aa9150","model_id":"totalsegmentator_mri"}' \
     http://localhost:8100/inference/jobs
```

| Field | Default | Meaning |
|---|---|---|
| `study_id`, `model_id` | required | what to run |
| `series_uids` | all MR series (first only for TotalSegmentator) | DICOM series to use |
| `sequence_map` | — | DICOM series UID → sequence name (BraTS from DICOM) |
| `export_dicom_seg` | `true` | write DICOM SEG/SR (DICOM inputs) |
| `push_to_orthanc` | `true` | upload SEG/SR to Orthanc |
| `priority` | `0` | higher runs first |
| `force` | `false` | bypass de-duplication |

Response (202): job view + `"deduplicated": true|false`.

## 6.4 Job status and results

```bash
curl http://localhost:8100/inference/jobs/<job_id>                 # status, events, timings
curl http://localhost:8100/inference/jobs/<job_id>/measurements    # per-structure measurements
curl -o seg.nii.gz "http://localhost:8100/inference/jobs/<job_id>/results?file=segmentation.nii.gz"
```

`file` ∈ `segmentation.nii.gz`, `measurements.json`, `provenance.json`, `seg.dcm`, `sr.dcm`.
Results before completion → 409 `NOT_READY`.

Example measurement row:

```json
{
  "label_id": 5, "structure": "liver",
  "voxel_count": 274214, "voxel_volume_mm3": 3.797, "volume_mm3": 1041152.4, "volume_ml": 1041.15,
  "centroid_ras_mm": [-62.1, -18.4, 101.7], "bbox_extent_ras_mm": [180.0, 150.8, 162.0],
  "surface_area_mm2": 61520.3, "connected_components": 1, "largest_component_ml": 1041.15,
  "measurement_algorithm_version": "1.1.0",
  "study_id": "dicom-…", "job_id": "…", "model": "totalsegmentator_mri",
  "model_version": "2.18.0+cfg<hash>", "review_status": "PENDING_REVIEW"
}
```
(values illustrative)

## 6.5 Job states and error codes

States: `QUEUED`, `VALIDATING`, `PREPROCESSING`, `INFERENCING`, `POSTPROCESSING`, `MEASURING`, `EXPORTING`,
`REVIEW_REQUIRED`, `COMPLETED`, `FAILED`, `CANCELLED` ([state machine](03-pipeline.md#33-job-state-machine)).

| Error code | Meaning | Retried |
|---|---|---|
| `INVALID_INPUT` | geometry or model input requirements not met | no |
| `GPU_OOM` | CUDA out of memory | yes |
| `TIMEOUT` | job exceeded `timeout_s` | no |
| `WORKER_LOST` | worker stopped heartbeating, attempts exhausted | — |
| `INTERNAL` / `MODEL_ERROR` | unexpected failure (traceback stored) | yes |

## 6.6 Reviews

```bash
# approve
curl -F job_id=<id> -F status=APPROVED -F reviewer=alice http://localhost:8100/reviews
# correction as NIfTI (same grid as the model output)
curl -F job_id=<id> -F status=CORRECTED -F reviewer=alice \
     -F corrected_segmentation=@fixed.nii.gz http://localhost:8100/reviews
# correction as a DICOM SEG already stored in Orthanc (e.g. edited in OHIF)
curl -F job_id=<id> -F status=CORRECTED -F reviewer=alice \
     -F corrected_seg_sop_uid=<SOPInstanceUID> http://localhost:8100/reviews
```

`status` ∈ `APPROVED`, `CORRECTION_REQUIRED`, `CORRECTED`, `REJECTED`.
Errors: `BAD_STATUS`, `MASK_REQUIRED`, `BAD_MASK`, `GRID_MISMATCH`, `SEG_NOT_FOUND`, `UNKNOWN_SEGMENTS` (422), `NOT_READY` (409).
