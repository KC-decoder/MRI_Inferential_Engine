# 02 — Architecture

This chapter describes the system at three levels: deployed **services** and how they talk to each other,
the **code modules** inside the platform image and their dependencies, and the **data stores** that hold
state. Design rationale for each choice is recorded in the [decision log](12-decisions.md).

## 2.1 Service topology

```mermaid
flowchart TB
    subgraph host["Host (127.0.0.1 by default)"]
        user(["Browser / client / PACS"])
    end

    subgraph net["Docker network: mri-platform"]
        ohif["ohif<br/>OHIF v3.13.16 + nginx<br/>:3030"]
        orthanc["orthanc<br/>Orthanc 1.13.1 + DICOMweb<br/>:8042 HTTP · :4242 DICOM"]
        api["api<br/>FastAPI / Uvicorn<br/>:8100"]
        wts["worker-totalseg<br/>TotalSegmentator MRI<br/>GPU 0 · metrics :9101"]
        wbr["worker-brats<br/>MONAI BraTS<br/>GPU 1 · metrics :9101"]
        prom["prometheus (profile monitoring)<br/>:9091"]
        dcgm["dcgm-exporter (profile monitoring)<br/>:9400"]
        bb["blackbox-exporter (profile monitoring)<br/>:9115"]
        graf["grafana (profile monitoring)<br/>:3300"]
    end

    subgraph stores["Persistent state"]
        db[("SQLite WAL<br/>data/platform.db")]
        art[("artifacts/jobs/")]
        studies[("data/studies/ (NIfTI)")]
        weights[("data/weights/")]
        odb[("volume orthanc-db")]
    end

    user -- "HTTP: viewer UI" --> ohif
    user -- "REST: upload, jobs, reviews" --> api
    user -- "DICOM C-STORE (optional)" --> orthanc
    ohif -- "QIDO/WADO/STOW-RS<br/>(auth injected by proxy)" --> orthanc
    api -- "REST: store instances, lookup,<br/>download series, store corrected SEG" --> orthanc
    api --- db
    api --- studies
    api --- art
    wts & wbr -- "claim / heartbeat / transitions" --- db
    wts & wbr -- "REST: download series,<br/>upload SEG + SR" --> orthanc
    wts & wbr --- art
    wts & wbr -- "read-only" --- weights
    wts & wbr --- studies
    orthanc --- odb
    prom -- "scrape /metrics" --> api & wts & wbr & dcgm & bb
    bb -- "health probes" --> api & ohif & orthanc & wts & wbr
    graf -- "PromQL" --> prom
    user -- "dashboards" --> graf
```

### Services

| Service | Responsibility | Talks to | Protocol |
|---|---|---|---|
| **orthanc** | PACS of record: stores source DICOM, AI SEG/SR, corrected SEGs; DICOMweb server | — (passive) | REST, DICOMweb, DICOM |
| **ohif** | Web viewer; nginx serves the app and proxies `/dicom-web` and `/wado` to Orthanc, adding Basic auth server-side | orthanc | HTTP → DICOMweb |
| **api** | Ingestion, job submission and status, results, reviews, readiness, metrics; runs stale-job recovery every 30 s | orthanc, SQLite, file stores | REST (in), REST to Orthanc (out) |
| **worker-totalseg** | Holds TotalSegmentator on GPU 0; executes `totalsegmentator_mri` jobs | SQLite, orthanc, file stores | SQL, REST |
| **worker-brats** | Holds MONAI BraTS on GPU 1; executes `monai_brats_mri` jobs | SQLite, orthanc, file stores | SQL, REST |
| **prometheus** | Metrics collection, alert rule evaluation | api, workers, dcgm-exporter, blackbox-exporter | HTTP scrape |
| **blackbox-exporter** | External health probes of every service (HTTP, TCP) | api, ohif, orthanc, workers, grafana | HTTP/TCP |
| **grafana** | Dashboards (provisioned datasource + dashboard from files) | prometheus | PromQL over HTTP |
| **dcgm-exporter** | GPU telemetry | GPUs | NVML/DCGM |

The API and workers never call each other directly: **the job store is the only coupling**. Either side can
restart independently without losing work.

## 2.2 Code modules (platform image)

```mermaid
flowchart LR
    subgraph entry["Entry points"]
        API["services/api/main.py"]
        WRK["services/workers/worker.py"]
    end
    subgraph modelpkg["Model layer"]
        REG["models/registry.py"]
        BASE["models/base.py"]
        TS["models/totalsegmentator/adapter.py"]
        BR["models/brats/adapter.py"]
    end
    subgraph core["Domain services"]
        ING["services/ingestion/volume.py"]
        MEAS["services/measurements/measure.py"]
        SEG["services/dicom_export/seg.py"]
        SR["services/dicom_export/sr.py"]
    end
    subgraph common["Infrastructure"]
        DB["services/common/db.py"]
        ORT["services/common/orthanc.py"]
        PROV["services/common/provenance.py"]
        LOG["services/common/logging_setup.py"]
    end
    CFG[/"configs/models.yaml"/]

    API --> REG & ING & MEAS & SEG & DB & ORT & LOG
    WRK --> REG & BASE & ING & MEAS & SEG & SR & DB & ORT & PROV & LOG
    REG --> CFG
    REG -. "instantiates" .-> TS & BR
    TS & BR --> BASE
    TS & BR --> ING
    BASE --> ING & MEAS
```

Dependencies only point downward (entry points → model layer → domain services; infrastructure is used by entry
points only). Domain modules have no internal dependencies and are unit-tested in isolation.

| Module | Responsibility | Key functions / classes |
|---|---|---|
| `services/api/main.py` | REST API, upload handling, job submission + dedup, review processing, readiness, metrics, recovery loop | `upload`, `submit`, `review`, `_dicom_seg_to_nifti`, `_recovery_loop` |
| `services/workers/worker.py` | Model lifecycle, queue polling, stage execution, retries/timeouts/cancellation, exports, provenance | `Worker.start`, `run_forever`, `process`, `_export`, `_provenance` |
| `models/base.py` | Adapter contract, standard `run()` (stage timing, OOM mapping), default measure/export | `BaseMRIModel`, `SegmentationResult`, `GPUOutOfMemory` |
| `models/registry.py` | Load/expand `models.yaml`, config hashing, model instantiation | `load_config`, `config_hash`, `create_model` |
| `models/totalsegmentator/adapter.py` | TotalSegmentator integration with cached nnU-Net predictors | `TotalSegmentatorMRI`, `_cached_nnunetv2_predict` |
| `models/brats/adapter.py` | BraTS bundle: name-based channel assembly, validation, sliding window | `BratsSegResNet` |
| `services/ingestion/volume.py` | DICOM/NIfTI → `Volume` with geometry validation; hashing; sequence heuristics | `dicom_series_to_volume`, `load_nifti`, `Study`, `Volume` |
| `services/measurements/measure.py` | Physical measurements per label | `measure_labelmap`, `measure_label` |
| `services/dicom_export/seg.py` | DICOM SEG writer with SNOMED codes | `labelmap_to_dicom_seg` |
| `services/dicom_export/sr.py` | DICOM SR TID 1500 writer | `measurements_to_sr` |
| `services/common/db.py` | Schema, transactions, job state machine, claims, recovery, reviews, worker liveness | `create_job`, `claim_job`, `transition`, `recover_stale`, `add_review` |
| `services/common/orthanc.py` | Orthanc REST / STOW client | `Orthanc` |
| `services/common/provenance.py` | Environment, package, GPU and code identity capture | `environment`, `gpu_info` |

Preprocessing and inference are deliberately **not** separate services: preprocessing is model-specific and lives
in each adapter, and inference orchestration lives in the worker ([ADR-004](12-decisions.md#adr-004)).

## 2.3 Data stores and ownership

| Store | Owner (writes) | Readers | Content |
|---|---|---|---|
| `data/platform.db` — `studies` | api | api, workers | study ID, UIDs, series list, file hashes, Orthanc IDs |
| `data/platform.db` — `jobs`, `job_events` | api (create, cancel, recovery), workers (claim, transitions, results) | api | job state, params, attempts, errors, results, provenance, audit trail |
| `data/platform.db` — `reviews` | workers (PENDING_REVIEW), api (decisions) | api | versioned review history |
| `data/platform.db` — `workers` | workers | api (`/ready`) | worker liveness |
| `data/studies/` | api | workers | uploaded NIfTI volumes |
| `artifacts/jobs/<job>/` | workers (outputs), api (`reviews/v<N>/`) | api | NIfTI, JSON, DICOM SEG/SR, provenance |
| Orthanc (`orthanc-db`) | api (uploads, corrected SEG), workers (SEG/SR) | ohif, api, workers | all DICOM objects |
| `data/weights/` | `make weights` | workers (read-only) | checksummed model weights |

## 2.4 Key runtime interactions

| Interaction | Mechanism |
|---|---|
| Job hand-off api → worker | row inserted as `QUEUED`; worker claims with `BEGIN IMMEDIATE` + conditional `UPDATE` (exactly-once claim) |
| Progress reporting | worker `transition()` per stage, each appended to `job_events` |
| Liveness | worker heartbeat thread every 5 s (job `heartbeat_at` + `workers.last_seen`) |
| Failure detection | api and workers run `recover_stale()`: no heartbeat for 90 s → requeue or fail |
| Cancellation | api sets `cancel_requested`; worker checks before every stage |
| Results to viewer | worker uploads SEG/SR to Orthanc in the source study; OHIF discovers them via QIDO-RS |
| Corrections | api stores a new version, recomputes measurements, writes a new SEG series to Orthanc |

## 2.5 GPU and process model

* One worker process per model per GPU; each loads its model **once** and keeps it resident (no per-request loading).
* Each container sees exactly one GPU (`NVIDIA_VISIBLE_DEVICES`), always addressed as `cuda:0` inside.
* No tensor or pipeline parallelism; scaling = more independent workers.
* GPU access uses `runtime: nvidia` because `--gpus` does not inject driver libraries on this LXC host ([ADR-002](12-decisions.md#adr-002)).

## 2.6 Security posture

* All ports bind to `127.0.0.1` by default (`BIND_ADDR`).
* Orthanc requires authentication; the password is generated into `.env` (git-ignored, mode 600).
  The browser never receives it — the OHIF proxy adds the header server-side.
* The API has **no authentication** — do not expose it beyond a trusted network.
* Model weights are verified against recorded SHA-256 checksums; uploaded NIfTI files are re-hashed before use.
