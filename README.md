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

The starting point is deliberately familiar: a researcher selects one BraTS subject folder, while a hospital system can send DICOM through Orthanc. The workspace identifies the four required MRI sequences—T1, post-contrast T1, T2, and FLAIR—and presents the resolved inputs before inference begins. The same screen also exposes the separate TotalSegmentator route for a 3D NIfTI volume or DICOM series.

![MRI study upload workspace with BraTS and TotalSegmentator routes](docs/assets/upload-workspace.png)

*One subject folder becomes one governed analysis request; sequence names are resolved by the platform rather than by file order.*

---

The result is more than a colored mask. The evidence workspace brings measured tumor volumes, processing time, engineering-validation scores, tracking status, and review state onto one page. It also preserves the identifiers needed to reproduce the output: model release, configuration hash, platform commit, container image, dataset evidence, checksums, and MLflow run. The model can complete inference and validation automatically, while the visible `PENDING_REVIEW` state keeps human review as a separate release decision.

![BraTS inference results with measurements, validation scores, and review status](docs/assets/inference-results.png)

*This run passed its engineering smoke gate and produced quantitative evidence, but it remains explicitly awaiting human review.*

---

The same workflow is operated like a service rather than a one-off notebook. Grafana makes GPU utilization, memory consumption, temperature, power, and API activity visible during the demonstration, while Prometheus watches the API, workers, containers, and host. CI checks proposed changes, deployment is gated to the GPU server, and Caddy provides the authenticated security boundary; the final public hostname and trusted certificate remain part of the network handoff.

![Grafana dashboard showing live GPU and API telemetry](docs/assets/operations-dashboard.png)

*Live telemetry shows that inference is running on the intended GPU infrastructure and that the surrounding service remains observable.*

| Working-demo statistic | Observed result |
| --- | ---: |
| MRI volumes resolved from one BraTS subject folder | 4 |
| BRATS_003 end-to-end processing time | 1.72 s |
| BRATS_003 whole-tumor Dice score | 0.9154 |
| BRATS_003 tumor-core Dice score | 0.9311 |
| BRATS_003 enhancing-tumor Dice score | 0.9219 |
| Output regions measured automatically | 6 |

These figures are visible in the governed BRATS_003 website run shown above. They describe one engineering smoke test in the current GPU demonstration environment, not clinical performance or a clinical-validation claim.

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
