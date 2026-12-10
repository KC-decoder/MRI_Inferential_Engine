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

The starting point is deliberately familiar: a researcher can select a BraTS subject folder, while a hospital system can send DICOM through Orthanc. The platform checks what arrived, resolves the MRI sequences, and routes the study to the appropriate GPU worker instead of asking the user to understand the services behind it.

*[Screenshot placeholder — subject-folder upload and DICOM intake]*

---

The result is more than a colored mask. The workspace brings the segmentation, measured tumor volumes, processing time, validation scores, and review status onto one page. The model can finish its work automatically, but a person still owns the decision to accept or correct the result.

*[Screenshot placeholder — inference results and quantitative measurements]*

---

Each result carries its own receipt. The platform records the source-code revision, container image, model configuration, input and output checksums, dataset version, GPU, and MLflow run that produced it. That makes it possible to investigate a result later and distinguish a repeatable engineering test from clinical approval.

*[Screenshot placeholder — MLflow run and provenance evidence]*

---

The same workflow is operated like a real service rather than a one-off notebook. CI checks every proposed change, deployment is gated to the GPU server, and Grafana shows the health of the API, workers, containers, host, and GPUs. Caddy provides the authenticated security boundary; the final public hostname and trusted certificate remain part of the network handoff.

*[Screenshot placeholder — Grafana operations dashboard and deployment check]*

| Working-demo statistic | Observed result |
| --- | ---: |
| MRI volumes resolved from one BraTS subject folder | 4 |
| BRATS_002 end-to-end processing time | 1.47 s |
| BRATS_002 whole-tumor Dice score | 0.9203 |
| BRATS_002 tumor-core Dice score | 0.8497 |
| BRATS_002 enhancing-tumor Dice score | 0.8729 |
| Output regions measured automatically | 6 |

These figures are from the governed BRATS_002 engineering smoke test on the current GPU demonstration environment. They describe a reproducibility test, not clinical performance or a clinical-validation claim.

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
