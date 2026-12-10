# MRI Evidence Platform

### From MRI study to traceable, review-ready evidence

![Conceptual MRI evidence workflow](docs/assets/mri-platform-hero.png)

The MRI Evidence Platform is a research prototype that connects medical imaging intake, GPU inference, quantitative results, human review, and reproducibility evidence in one workflow.

It is designed to answer a practical question: **can an imaging-AI result be produced, inspected, traced to its exact inputs and software, and safely handed back to the clinical imaging environment?**

> **Research use only.** This prototype is not a medical device, is not clinically validated, and must not be used for diagnosis or patient-care decisions.

## What the demonstration shows

1. **Receive an MRI study** — upload a four-volume brain MRI folder or accept a DICOM study through the hospital-imaging path.
2. **Run the appropriate model** — a dedicated GPU worker validates the input, performs segmentation, and calculates measurements.
3. **Return reviewable evidence** — results, checksums, model and dataset lineage, validation status, and downloadable artifacts are presented together.

Two complementary paths share the same operational foundation:

| Demonstration | Input | Output |
| --- | --- | --- |
| Brain-tumor segmentation | T1, post-contrast T1, T2, and FLAIR NIfTI volumes | Tumor-region segmentation, volumes, engineering validation, and evidence package |
| Hospital imaging integration | DICOM MRI study received through Orthanc | TotalSegmentator MRI output, quantitative measurements, DICOM SEG/SR, and viewer handoff |

## Why it matters

### For an executive

- Demonstrates an end-to-end imaging-AI workflow rather than an isolated notebook.
- Keeps human review as the release boundary.
- Makes governance, operational health, and reproducibility visible.
- Integrates with familiar imaging standards instead of requiring a replacement PACS workflow.

### For a lead developer or ML engineer

- Separates API, inference, validation, tracking, and presentation responsibilities.
- Records exact source commit, container image, model release, configuration, checksums, and dataset evidence.
- Uses automated tests and a gated GPU deployment workflow.
- Supports independent inference tracking and reference-based engineering validation in MLflow.

### For a systems engineer

- Runs as containerized services with isolated GPU workers.
- Uses Orthanc and OHIF for DICOM storage and viewing.
- Exposes Prometheus metrics and a Grafana operations dashboard.
- Places Caddy at the external boundary for TLS, authentication, request limits, and security headers.

## Evidence, not just predictions

Every completed governed run can include:

- input and output SHA-256 checksums;
- model release and configuration identifiers;
- platform Git commit and immutable container image ID;
- GPU and execution-time details;
- MLflow run and artifact references;
- DVC dataset hash and dataset Git commit for governed evaluation cases;
- automatic engineering-validation metrics;
- a separate human-review status.

This distinction is deliberate: an engineering gate can confirm that the pipeline behaved as expected, but it does **not** replace clinical review.

## Current verified state

| Capability | Status |
| --- | --- |
| Folder-based BraTS upload and automatic sequence resolution | Verified |
| GPU inference and quantitative results | Verified |
| Automatic governed-reference validation | Verified |
| MLflow experiment tracking and artifact lineage | Verified |
| DVC-backed evaluation data evidence | Verified |
| Prometheus, Grafana, host, container, and GPU monitoring | Verified |
| DICOM intake, Orthanc integration, and DICOM SEG/SR path | Implemented and covered by integration contracts |
| CI and gated deployment to the GPU server | Verified |
| Caddy authentication and security boundary | Application-level acceptance verified |
| Public domain and trusted TLS certificate | Pending DNS/network handoff |

The public release will be tagged only after the final hostname routes directly to Caddy and the trusted certificate is verified from outside the server network.

## Platform at a glance

```text
Browser / hospital imaging system
              |
      Caddy security boundary
              |
       API and job database
          /             \
 BraTS GPU worker   TotalSegmentator worker
          \             /
       evidence + measurements
          |       |       |
       MLflow   Orthanc   Results workspace
          |
   Prometheus and Grafana
```

## Explore the implementation

- [Technical setup and API guide](docs/technical-guide.md)
- [Architecture](docs/02-architecture.md)
- [Pipeline design](docs/03-pipeline.md)
- [Models and release policy](docs/04-models.md)
- [Data, geometry, and provenance](docs/05-data-and-geometry.md)
- [Operations and secure gateway handoff](docs/08-operations.md)
- [Validation and benchmarks](docs/09-validation-and-benchmarks.md)
- [Implementation status](docs/10-implementation-status.md)
- [Provenance and licenses](docs/11-provenance-and-licenses.md)

## Responsible positioning

The platform demonstrates engineering readiness: traceable data flow, repeatable deployment, observable services, and explicit review boundaries. Clinical validation, site-specific integration, security review, regulatory work, and production operating procedures remain separate future work.

---

Built as an MRI inference and MLOps research demonstration for conversations with healthcare, engineering, and AI-platform teams.
