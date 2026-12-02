# 03 — Inference Pipeline

This chapter follows one study from upload to a reviewed result. Each stage names the code that
implements it and the checks it performs.

## 3.1 End-to-end flow

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as API
    participant O as Orthanc
    participant Q as Job store (SQLite)
    participant W as GPU worker
    participant V as OHIF

    C->>A: POST /studies/upload (DICOM zip or NIfTI + sequence names)
    A->>O: store DICOM instances
    A->>Q: register study (UIDs, series, hashes)
    C->>A: POST /inference/jobs {study_id, model_id}
    A->>Q: create job (dedup key) → QUEUED
    W->>Q: claim job → VALIDATING
    W->>O: download source series
    W->>W: validate → preprocess → infer → postprocess → measure
    W->>O: upload DICOM SEG + SR
    W->>Q: result + provenance → REVIEW_REQUIRED, review PENDING_REVIEW
    V->>O: QIDO/WADO-RS (MR + SEG + SR)
    C->>A: POST /reviews (APPROVED / CORRECTED …)
    A->>Q: new review version → job COMPLETED
```

## 3.2 Stage by stage

### Stage 0 — Ingestion (`POST /studies/upload`, `services/api/main.py`)

| Input | Behaviour |
|---|---|
| DICOM instances or zip | Headers read and grouped by SeriesInstanceUID; every instance stored in Orthanc via REST; exactly one StudyInstanceUID allowed per upload; per-series modality, description, instance count and heuristic sequence label recorded. Study ID = `dicom-<hash of StudyInstanceUID>`; later uploads of the same study merge series. |
| NIfTI files | Each file needs a sequence name (`sequences` JSON; a single file defaults to `image`). Files without qform/sform are rejected. Files are copied to `data/studies/<id>/<SEQ>.nii.gz` and their SHA-256 recorded. |

### Stage 1 — Job submission (`POST /inference/jobs`)

* Unknown model or study → 404.
* A **de-duplication key** = SHA-256 of (model ID, model config hash, study ID, input hashes / series UIDs, job params).
  If a non-failed, non-cancelled job with the same key exists, it is returned with `"deduplicated": true`
  (override with `"force": true`).
* The job is persisted as `QUEUED` with its timeout and maximum attempts from `configs/models.yaml`.

### Stage 2 — Claim (`services/common/db.py: claim_job`)

Each worker polls its own model's queue. A claim is a single `BEGIN IMMEDIATE` transaction, so two
workers can never take the same job. Order: priority (desc), then creation time. State → `VALIDATING`,
attempt counter +1, heartbeat starts.

### Stage 3 — Load and validate (`VALIDATING`)

* **NIfTI studies:** files re-hashed and compared with the hashes recorded at upload (tampering/corruption check).
* **DICOM studies:** the series is downloaded from Orthanc and converted by
  `services/ingestion/volume.py: dicom_series_to_volume`, which rejects missing orientation/position/spacing,
  inconsistent orientation or matrix size, duplicate slice positions and non-uniform slice spacing (missing slices).
* **Model-specific validation** (`validate_input`):
  * TotalSegmentator — exactly one 3D MR volume, at least 8 voxels along each axis; warns on spacing > 10 mm.
  * BraTS — all of T1c, T1, T2, FLAIR present; all four on an identical voxel grid (shape + affine);
    1 mm isotropic (±0.05 mm); warns if the image does not look skull-stripped.

Invalid input fails the job immediately with `INVALID_INPUT` (no retry).

### Stage 4 — Preprocess (`PREPROCESSING`)

Model-specific, never shared:
* TotalSegmentator — volume passed in memory to the upstream TotalSegmentator pipeline, which itself performs
  canonical reorientation and resampling to 1.5 mm (default) / 3 mm (fast).
* BraTS — channels stacked **by name** in bundle order (T1c, T1, T2, FLAIR) and z-normalised per channel over
  non-zero voxels, exactly as the bundle's config.

### Stage 5 — Inference (`INFERENCING`)

Runs on the worker's GPU with the model already resident in memory. GPU out-of-memory is caught,
the CUDA cache released, and the job retried (`GPU_OOM`) up to the attempt limit.

### Stage 6 — Postprocess (`POSTPROCESSING`)

The label map is brought back to the **original input grid** and the adapter asserts that shape and affine
equal the input (otherwise `ModelError`). TotalSegmentator inverts its own resampling; BraTS thresholds sigmoid
outputs and maps them to BraTS labels 1 / 2 / 4.

### Stage 7 — Measure (`MEASURING`)

Per structure (`services/measurements/measure.py`): voxel count, volume (mm³ and mL), bounding extents (mm),
centroid (RAS mm), surface area (mm²), connected components and largest component volume. BraTS also gets
composite regions TC, WT and ET. Computation is cropped to each structure's bounding box.

### Stage 8 — Export (`EXPORTING`)

Written to `artifacts/jobs/<job_id>/`:

| File | Content |
|---|---|
| `segmentation.nii.gz` | label map on the input grid |
| `measurements.json` | one row per structure, with model version and review status |
| `seg.dcm` | DICOM SEG referencing the source instances (DICOM inputs only) |
| `sr.dcm` | DICOM SR TID 1500 with one volume per SEG segment (DICOM inputs only) |
| `provenance.json` | complete provenance record ([chapter 11](11-provenance-and-licenses.md)) |

SEG and SR are uploaded to Orthanc into the same study as the source series.

### Stage 9 — Review (`REVIEW_REQUIRED` → `COMPLETED`)

A `PENDING_REVIEW` review row is created automatically. Reviewers approve, request correction, upload a
correction or reject ([chapter 07](07-review-workflow.md)).

## 3.3 Job state machine

```mermaid
stateDiagram-v2
    [*] --> QUEUED
    QUEUED --> VALIDATING: worker claims
    QUEUED --> CANCELLED: cancel
    VALIDATING --> PREPROCESSING --> INFERENCING --> POSTPROCESSING --> MEASURING --> EXPORTING --> REVIEW_REQUIRED
    VALIDATING --> FAILED: invalid input
    INFERENCING --> QUEUED: error / GPU OOM, attempts left
    VALIDATING --> QUEUED: worker lost (heartbeat > 90 s), attempts left
    INFERENCING --> FAILED: timeout / attempts exhausted
    PREPROCESSING --> CANCELLED: cancel requested (checked at each stage boundary)
    REVIEW_REQUIRED --> COMPLETED: APPROVED / CORRECTED / REJECTED
    REVIEW_REQUIRED --> REVIEW_REQUIRED: CORRECTION_REQUIRED
```

(Every active state can move to `QUEUED`, `FAILED` or `CANCELLED`; the diagram shows representative edges.)

## 3.4 Reliability mechanisms

| Mechanism | How it works |
|---|---|
| Persistence | All state in SQLite (WAL) on a host volume; API and worker restarts lose nothing |
| Heartbeat | Workers update `heartbeat_at` every 5 s and their own liveness row |
| Crash recovery | The API (every 30 s) and every worker requeue active jobs with no heartbeat for 90 s, or fail them after max attempts (`WORKER_LOST`) |
| Retries | Transient errors and GPU OOM retried up to `max_retries` (default 1 → 2 attempts) |
| Timeouts | Checked at every stage boundary; a watchdog kills a worker stuck > timeout + 30 s (container restarts, job recovered) |
| Cancellation | Queued → immediate; running → at the next stage boundary |
| Idempotent outputs | A retried attempt deletes partial outputs of the previous attempt before starting |

Verified: killing a worker with SIGKILL mid-inference → container restarted → job requeued after the 90 s
stale window → completed on attempt 2 (see [chapter 09](09-validation-and-benchmarks.md)).
