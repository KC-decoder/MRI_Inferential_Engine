# 09 — Validation, Testing and Benchmarks

All results in this chapter were measured on the reference host (2 × NVIDIA RTX PRO 4000 Blackwell 24 GB,
driver 580.105.08, 16 CPUs). Raw data: `benchmarks/results/*.json`; full tables: `benchmarks/RESULTS.md`.

## 9.1 Test suites

| Suite | Command | Scope | Result |
|---|---|---|---|
| Unit | `make test-unit` | measurement phantoms, DICOM geometry (4 orientations, shuffled order, rescale, missing/duplicate slices, missing tags), NIfTI rejection, sequence labelling, job queue (claim, dedup, cancel, recovery), review versioning | 27 passed |
| GPU regression | `make test` | Dice vs ground truth for both models, agreement with stock TotalSegmentator, deterministic reruns, BraTS channel-order independence | 8 passed |
| Integration | `make test-integration` (stack running) | upload → job → measurements → SEG/SR in Orthanc via DICOMweb, dedup, review correction (original untouched), grid-mismatch rejection, BraTS end-to-end, missing-sequence rejection, cancellation | 12 passed |
| Smoke | `make smoke` | upload, inference, SEG visible via OHIF proxy, persistence across API restart | SMOKE OK |

Additional one-off verifications: OHIF rendering (headless browser screenshot, `docs/screenshots/`),
worker crash recovery (SIGKILL mid-inference → restart → completed on attempt 2), Prometheus scraping all targets.

## 9.2 Accuracy against ground truth

**TotalSegmentator MRI** (held-out test-split subjects from the TotalSegmentator MRI dataset):

| Subject | liver | spleen | kidney L / R | aorta |
|---|---|---|---|---|
| s0016 | 0.970 | 0.891 | 0.791 / 0.883 | 0.946 |
| s0002 | 0.942 | 0.932 | 0.960 / 0.956 | 0.790 |
| s0038 | 0.917 | — | — / 0.940 | — |

**MONAI BraTS** (MSD Task01 cases; likely overlap with the model's training data → optimistic):

| Case | TC | WT | ET |
|---|---|---|---|
| BRATS_001 | 0.960 | 0.890 | 0.884 |
| BRATS_002 | 0.849 | 0.920 | 0.873 |
| BRATS_003 | 0.931 | 0.915 | 0.922 |

## 9.3 Correctness of the integration

| Check | Result |
|---|---|
| Adapter vs stock `TotalSegmentator -ta total_mr` | identical up to cuDNN autotuning noise (≤ 151 / 6.3 M voxels) |
| Deterministic mode: repeated runs, GPU 0 vs GPU 1 | bit-identical (0 voxels differ) |
| Host venv vs container (same GPU) | bit-identical |
| DICOM conversion vs SimpleITK | identical affine and pixels |
| DICOM SEG decode vs NIfTI label map | identical |
| Measurements vs analytic phantoms / SimpleITK | volume within 3 %, surface within 4 %; exact vs SimpleITK |

## 9.4 Performance (warm, persistent models)

| Model / mode | p50 end-to-end | GPU network time | Throughput / GPU | Peak GPU mem | Cold start* |
|---|---|---|---|---|---|
| TotalSegmentator default, fp16 | 8.96–10.93 s (3.30 s small FOV) | 6.0–7.2 s | 7.4 studies/min | 2.0 GiB | 19.2 s |
| TotalSegmentator default, fp32 | 9.85–11.82 s | 6.7–8.1 s | 6.8 /min | 3.2 GiB | — |
| TotalSegmentator fast, fp16 | 2.84–3.00 s | 1.1 s | 24.2 /min | 0.9 GiB | 9.2 s |
| BraTS, fp16 | 1.33–1.42 s | 0.22 s | 43.8 /min | 2.9 GiB | 6.9 s |
| BraTS, fp32 | 1.24–1.28 s | 0.24 s | 47.4 /min | 3.8 GiB | — |

\* process start → first result, including imports, CUDA initialisation, weight loading and warmup.
For comparison, the stock TotalSegmentator CLI (which reloads weights each call) took 24–36 s per study.

Other stage timings: DICOM SEG export 1.4–1.8 s (30 segments × 88 frames); a complete platform job
(Orthanc download, inference, measurement, SEG + SR export and upload) ≈ 19 s for the IDC study.

**Precision.** fp16 vs fp32: BraTS 8–16 voxels differ (Dice ≥ 0.999); TotalSegmentator large organs Dice ≥ 0.997,
worst single structure Dice 0.98 / 1.2 % volume. fp16 is the default.

**Dual-GPU scaling** (independent workers, same model on both GPUs; measured before the determinism change):

| Model | 1 GPU | 2 GPUs | Scaling |
|---|---|---|---|
| TotalSegmentator | 8.0 studies/min | 13.8 | ×1.73 |
| BraTS | 55.4 | 78.8 | ×1.42 (CPU-bound) |

**Bottleneck analysis.** GPU time is ~70 % of TotalSegmentator and only ~15 % of BraTS end-to-end time; the
rest is CPU pre/post-processing. Profiling found per-structure measurement took 8–10 s; bounding-box cropping
made it 12× faster with identical results.

## 9.5 ONNX, TensorRT, Triton

| Runtime (BraTS SegResNet) | p50 (sliding window) | vs PyTorch fp32 |
|---|---|---|
| PyTorch fp32 | 0.24 s | — |
| ONNX Runtime CUDA fp32 | 0.50 s | 2–6 voxels differ, Dice ≥ 0.99997, HD95 0 mm |
| ONNX Runtime TensorRT fp16 (TRT 10.16, 17 s engine build) | 0.35 s | 16–36 voxels, Dice ≥ 0.9997, HD95 0 mm |

Conversions are numerically equivalent, but none is faster in this harness (it copies each window through
host memory; I/O binding would help). Since GPU time is a small share of BraTS latency, TensorRT and a separate
Triton server are **not adopted**. TotalSegmentator (nnU-Net with variable tile counts) was not converted.

## 9.6 Reproducing the results

```bash
docker compose stop worker-totalseg worker-brats   # free the GPUs
make bench                                          # writes benchmarks/results/*.json and benchmarks/RESULTS.md
.venv/bin/python benchmarks/onnx_brats.py --device cuda:1 --out benchmarks/results/onnx_brats.json
```
