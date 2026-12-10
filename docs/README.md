# MRI Inference & Review Platform — Documentation

Start with the [stakeholder overview](../README.md) for a plain-language tour, or the [technical setup and API guide](technical-guide.md) for hands-on use.

> **Research and engineering platform. Not a clinically validated diagnostic product.
> Outputs must not be used for patient care.**

This folder is the complete technical documentation for the platform: what it does, how it is
built, how data flows through it, how to operate it, and how it was validated.

## Document map

| # | Document | Read it when you want to… |
|---|---|---|
| 01 | [Overview](01-overview.md) | understand the purpose, scope, capabilities and system boundaries |
| 02 | [Architecture](02-architecture.md) | see services, code modules, data stores and how they connect |
| 03 | [Inference pipeline](03-pipeline.md) | follow a study step by step from upload to reviewed result |
| 04 | [Models](04-models.md) | know exactly how each model is loaded, fed, run and post-processed |
| 05 | [Data handling & geometry](05-data-and-geometry.md) | understand DICOM/NIfTI ingestion, coordinate systems, measurements and DICOM export |
| 06 | [API reference](06-api-reference.md) | call the REST API (endpoints, payloads, job states, errors) |
| 07 | [Review workflow](07-review-workflow.md) | review, approve or correct segmentations (OHIF, 3D Slicer) |
| 08 | [Operations guide](08-operations.md) | install, run, configure, monitor and troubleshoot the stack |
| 09 | [Validation, testing & benchmarks](09-validation-and-benchmarks.md) | see how correctness and performance were verified, with results |
| 10 | [Implementation status](10-implementation-status.md) | see the verified status log, decisions, limitations and next steps |
| 11 | [Provenance, data & licenses](11-provenance-and-licenses.md) | trace a result to model, data and code; check licenses |
| 12 | [Architecture decision records](12-decisions.md) | understand why each design choice was made and its consequences |
| 13 | [Findings log & results summary](13-findings.md) | see what was discovered (upstream behaviour, defects, performance) and the headline results |

**Learning guide: [`learn/`](learn/README.md)** — system design taught through this platform (24 chapters, L00–L23, with ASCII
diagrams), starting with [the story from model to deployment](learn/L00-the-story.md): fundamentals, big picture, life of a request, APIs and service communication, queues and Kafka,
GPU compute and inference, ONNX/TensorRT/Triton, data and metadata, observability, front end, reliability
and scaling, learning path and exercises, containers, storage, security, testing ML systems, MLOps,
codebase tour, microservices, Prometheus + Grafana monitoring, technology choices (e.g. why Kafka can't replace
Prometheus), reading deployment/YAML files, and DevOps/DataOps/MLOps.

Supporting material:

* [`screenshots/`](screenshots/) — OHIF rendering of the AI DICOM SEG over the source MRI.
* [`../benchmarks/RESULTS.md`](../benchmarks/RESULTS.md) — full benchmark tables (generated from `benchmarks/results/*.json`).

## Platform at a glance

```mermaid
flowchart LR
    U[User / PACS] -->|DICOM or NIfTI| API[FastAPI]
    API -->|DICOM store| O[(Orthanc PACS)]
    API -->|job| Q[(SQLite job queue)]
    Q --> W0[Worker GPU 0<br/>TotalSegmentator MRI]
    Q --> W1[Worker GPU 1<br/>MONAI BraTS]
    W0 & W1 -->|SEG + SR| O
    W0 & W1 -->|NIfTI, JSON, provenance| A[(Artifacts)]
    O -->|DICOMweb| V[OHIF viewer]
    V -->|review / correction| API
```

## Suggested reading paths

* **Learning system design:** start with [`learn/`](learn/README.md) (L01 → L02 → L03 → L12)
* **New engineer:** 01 → 02 → 03 → 08
* **Reviewer / auditor:** 01 → 13 → 12 → 09 → 11
* **API consumer / integrator:** 03 → 06 → 07
* **Clinician-researcher reviewing outputs:** 01 → 07 → 09 (limitations in 10)

## Maintaining these documents

* Update [10 — Implementation status](10-implementation-status.md) whenever a component's verified status changes.
* Record every significant design choice as a new ADR in [12](12-decisions.md) (never rewrite an accepted ADR; supersede it).
* Add discoveries to [13 — Findings](13-findings.md) with evidence and the action taken.
* Regenerate `benchmarks/RESULTS.md` with `make bench` after model, configuration or hardware changes, and update chapter 09.
* Keep numbers traceable: every figure in these documents comes from a test, benchmark JSON or provenance record.

## Conventions used in these documents

* **Verified** means executed on the reference host (2 × NVIDIA RTX PRO 4000 Blackwell, 24 GB) during implementation.
  Numbers are copied from measured outputs, never estimated.
* Paths are relative to the repository root unless stated otherwise.
* "Study" = one uploaded study (DICOM study or set of NIfTI volumes); "job" = one model run on one study.
