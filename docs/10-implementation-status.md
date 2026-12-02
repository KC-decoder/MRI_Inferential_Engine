# 10 — Implementation Status

Research/engineering platform — **not a clinically validated diagnostic product.**
Last updated: 2026-11-30. Everything marked ✅ was executed and verified on this host in this session.

## Acceptance criteria

| # | Criterion | Status | Evidence |
|---|---|---|---|
| 1 | Both pretrained models execute on the GPUs | ✅ | TotalSegmentator `total_mr` on GPU 0, MONAI BraTS on GPU 1 (containers `worker-totalseg`, `worker-brats`); Dice vs ground truth below |
| 2 | Models loaded persistently, not per request | ✅ | Loaded + warmed once per worker (`model_loaded` log). TotalSegmentator: cached nnU-Net predictors; warm p50 9–11 s vs 24–36 s for the stock CLI (which reloads weights every call) |
| 3 | Studies submitted through an API | ✅ | `POST /studies/upload` (DICOM zip → Orthanc, NIfTI + sequence names), `POST /inference/jobs` |
| 4 | Jobs tracked and recoverable | ✅ | SQLite WAL job store, event log; API restart keeps jobs; **worker SIGKILL mid-inference → container restarted, job requeued and completed on attempt 2** |
| 5 | Segmentations preserve spatial geometry | ✅ | Output shape + affine == input (asserted in code and tests); DICOM converter == SimpleITK (affine & pixels) on real and synthetic axial/sagittal/coronal/oblique series; SEG round-trip voxel-identical |
| 6 | Measurements in physical units | ✅ | mm³/mL, mm extents, RAS-mm centroids, mm² surface; validated against analytic ellipsoids (incl. oblique anisotropic grids) and SimpleITK |
| 7 | DICOM SEG displayed in OHIF against source MRI | ✅ | Headless Chromium screenshot [`screenshots/ohif_2_seg_overlay.png`](screenshots/ohif_2_seg_overlay.png) (OHIF v3.13.16, overlay anatomically aligned) |
| 8 | Human review persisted | ✅ | `POST /reviews` versioned rows; corrected mask stored as new version + new SEG series (SEMIAUTOMATIC); original prediction checksum unchanged (integration test) |
| 9 | Outputs traceable to model, data, code | ✅ | `provenance.json` per job (see below) |
| 10 | Automated tests and benchmarks | ✅ | 27 unit, 8 GPU regression, 12 integration tests passing; [`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md) |
| — | Monitoring (Prometheus + DCGM + blackbox + Grafana) | ✅ | 14 scrape targets `up`; 9 black-box probes `probe_success=1`; `mri_workers_live=1` per model; 8 alert rules loaded; Grafana 13.0.13 dashboard renders live data ([`screenshots/grafana_service_health.png`](screenshots/grafana_service_health.png)) |
| 11 | Reproducible from documented commands | ✅ (on this host) | `make check venv weights data build up smoke test-integration bench`; not yet re-run on a clean machine |

## Environment (verified)

- 2 × NVIDIA RTX PRO 4000 Blackwell (CC 12.0 / sm_120, 24,467 MiB), driver 580.105.08 (CUDA 13.0).
- Proxmox LXC (CT 102): 16 CPUs, 32 GiB RAM, ~85 GB free disk at start.
- Docker 29.1.5, Compose v5.0.2. **`--gpus all` does not inject driver libs in this LXC**; `runtime: nvidia` + `NVIDIA_VISIBLE_DEVICES` (used) and CDI work.
- torch 2.11.0+cu128 (sm_120 kernels), TotalSegmentator 2.18.0, nnunetv2 2.8.1, MONAI 1.6.2, highdicom 0.29.0, pydicom 3.0.2 (full lock: `requirements.lock.txt`).
- Ports used: 8042/4242 Orthanc, 3030 OHIF, 8100 API, 9091 Prometheus (bound to 127.0.0.1). Pre-existing services on 3002/4000/5000/8000/8081/8090 untouched.

## Upstream sources pinned (`configs/upstream.lock.json`)

| Component | Version | License |
|---|---|---|
| TotalSegmentator | PyPI 2.18.0; repo inspected at `88060518cc3d` | Apache-2.0 incl. `total_mr` weights (no license key needed) |
| MONAI model-zoo | `c1f50fb80be8` | Apache-2.0 |
| MONAI/brats_mri_segmentation | bundle 0.5.4, HF rev `370f7f9d0627`, model.pt sha256 `860ccb3f…a750ae` | Apache-2.0; training data BraTS 2018 DUA |
| Orthanc | `orthancteam/orthanc:26.11.1` (Orthanc 1.13.1) | GPL/AGPL (separate service) |
| OHIF | `ohif/app:v3.13.16` | MIT |
| MONAI Label (inspected only) | `005c58fcb5dc`, PyPI 0.8.8 | Apache-2.0 |

## Model facts established from source

**TotalSegmentator total_mr**: default = tasks 850+851 @1.5 mm, fast = 852 @3 mm, fastest = 853 @6 mm; trainer
`nnUNetTrainer_2000epochs_NoMirroring`; 50 classes; upstream uses tile step **0.8** for total_mr; upstream sends usage
statistics by default (**disabled** here); upstream rebuilds `nnUNetPredictor` per call; nnU-Net enables
`cudnn.benchmark` (non-deterministic).

**MONAI BraTS**: SegResNet (blocks_down 1,2,2,4; init 16; 4.70 M params); input channel order **T1c, T1, T2, FLAIR**;
only channel-wise nonzero z-normalisation (no reorientation/resampling → requires co-registered, skull-stripped,
1 mm input); sliding window 240×240×160, overlap 0.5; sigmoid TC/WT/ET → labels 1/2/4.

## Sample data (public, de-identified research data; not in Git)

| Purpose | Source | License | Items |
|---|---|---|---|
| total_mr accuracy | Zenodo 14710732 TotalSegmentator MRI v2.0.0 | CC BY-NC-SA 2.0 | **test split** s0002, s0016, s0038 + GT (HTTP range reads of the 5.1 GB zip) |
| BraTS | MSD Task01_BrainTumour | CC BY-SA 4.0 | BRATS_001–003 + labels (HTTP range reads of the 7.6 GB tar) |
| PACS / DICOM SEG | NCI IDC, CMB-CRC MSB-01262, "AX T1 3D FS PRE (BH)_W", 88 instances | CC BY 4.0 | via `idc-index` |

MSD channel order is FLAIR, T1w, T1gd, T2w → split into named files (`scripts/tools/split_msd_brats.py`).
Caveat: MSD BraTS cases derive from BraTS 2016/17, overlapping the bundle's BraTS 2018 training data → BraTS Dice is likely optimistic.
Synthetic phantoms/DICOM in `tests/synthetic.py` are labelled SYNTHETIC and used only for unit tests.

## Accuracy results

TotalSegmentator total_mr (adapter, fp16) vs ground truth:

| Subject | liver | spleen | kidney L / R | aorta | mean Dice (all structures in GT or pred) |
|---|---|---|---|---|---|
| s0016 | 0.970 | 0.891 | 0.791 / 0.883 | 0.946 | 0.794 |
| s0002 | 0.942 | 0.932 | 0.960 / 0.956 | 0.790 | 0.653 |
| s0038 | 0.917 | — | — / 0.940 | — | 0.277 (small false-positive structures outside this FOV's GT) |

MONAI BraTS (fp16) vs MSD labels: BRATS_001 TC 0.960 / WT 0.890 / ET 0.884; BRATS_002 0.849 / 0.920 / 0.873; BRATS_003 0.931 / 0.915 / 0.922.
Feeding channels in stored (wrong) order drops TC/ET to 0.23–0.68 → sequences are mapped by name and missing ones rejected.

## Reproducibility findings

- Adapter vs stock `TotalSegmentator -ta total_mr` CLI: identical except for cuDNN autotuning effects (≤151 voxels / 6.3 M, ≤ 1e-4 fraction; regression-tested).
- Upstream default (`cudnn.benchmark=True`) is **not** bit-reproducible: 144 voxels differed between separate processes on the same GPU, 125–163 between the two GPUs.
- Platform default `deterministic: true` (cuDNN deterministic, no autotune): **bit-identical across 3 processes and across GPU 0 vs GPU 1**, no measured speed loss. Recorded in provenance (`deterministic_cudnn`).
- Host venv vs container on the same GPU: bit-identical.

## Benchmarks (full tables: [`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md), raw JSON: `benchmarks/results/`)

| Model / mode | p50 end-to-end (warm) | GPU network | throughput / GPU | peak GPU mem | cold start |
|---|---|---|---|---|---|
| total_mr default fp16 | 8.96–10.93 s (3.30 s small FOV) | 6.0–7.2 s | 7.4 studies/min | 2.0 GiB | 19.2 s |
| total_mr default fp32 | 9.85–11.82 s | 6.7–8.1 s | 6.8 /min | 3.2 GiB | — |
| total_mr fast fp16 | 2.84–3.00 s | 1.1 s | 24.2 /min | 0.9 GiB | 9.2 s |
| BraTS fp16 | 1.33–1.42 s | 0.22 s | 43.8 /min | 2.9 GiB | 6.9 s |
| BraTS fp32 | 1.24–1.28 s | 0.24 s | 47.4 /min | 3.8 GiB | — |

- DICOM SEG export: 1.4–1.8 s (30 segments, 88 frames). Platform job end-to-end incl. Orthanc download, SEG+SR export and upload: ~20 s.
- FP16 vs FP32: BraTS 8–16 voxels differ, Dice ≥ 0.999; total_mr large organs Dice ≥ 0.997, worst structure Dice 0.98 / 1.2 % volume.
- Dual-GPU (independent workers, measured before the determinism change): total_mr ×1.73 (8.0 → 13.8 studies/min), BraTS ×1.42 (55 → 79/min; CPU-bound).
- ONNX / TensorRT (BraTS): export OK (18.9 MB). ORT-CUDA fp32 vs PyTorch: 2–6 voxels differ, Dice ≥ 0.99997, HD95 0 mm, but 0.50 s vs 0.24 s p50. ORT-TensorRT fp16 (TRT 10.16, sm_120): 16–36 voxels, Dice ≥ 0.9997, HD95 0 mm, 0.35 s p50, 17 s engine build. **Not adopted**: GPU is ~15 % of BraTS end-to-end time; harness copies tensors via host memory (no IO binding), so ORT numbers are pessimistic.
- Triton: **not deployed** — with ≤0.25 s GPU time per study and CPU-bound pre/post-processing, a separate inference server adds a hop without throughput benefit at this scale. CUDA graphs: not attempted (nnU-Net sliding window with variable tile counts).
- Profiling found measurement was the bottleneck (8–10 s of 17–19 s for total_mr); per-label bounding-box cropping made it 12× faster with identical results (≤0.001 mm²).

## Bugs found and fixed during verification

1. Wrong tile step (0.5 vs upstream 0.8) → 17k voxel mismatch vs stock; fixed (`tile_step_size: upstream`).
2. nnU-Net `spawn` workers inside a long-lived worker crashed; switched to sequential prediction.
3. Surface area biased +9–21 % (binary marching cubes); now Gaussian-smoothed, within 3 % on phantoms (algorithm v1.1.0).
4. Orthanc healthcheck used curl (absent in image); now python.
5. Stale-job recovery only ran inside workers → jobs stuck if a model's worker was down; API now runs recovery every 30 s and `/ready` reports live workers per model.
6. Image carried the uv download cache (21 GB); `--no-cache` added.
7. Build-script commit capture wrote "HEAD" when the repo has no commits; fixed (`--verify`), falls back to a source-tree hash.
8. Non-deterministic cuDNN autotuning (see Reproducibility).

## Architecture decisions

See [02 — Architecture](02-architecture.md) and the [decision records](12-decisions.md). Highlights: independent per-GPU workers; SQLite WAL queue; upstream TotalSegmentator
pipeline reused unchanged except for a cached predictor; model-specific preprocessing; geometry never guessed; predictions never
overwritten; same-origin nginx proxy for OHIF → Orthanc with server-side auth.

## Provenance recorded per job

Study/series UIDs, Orthanc IDs, input file sha256 / instance-hash digest, model architecture + versions, per-checkpoint weight
sha256, upstream lock, model config + hash + config_version, adapter version, job params, package versions, platform source
commit/hash, container image + image ID, GPU name/CC/driver/CUDA/cuDNN/UUID, device, timings per stage, peak GPU memory,
output geometry, segmentation sha256, measurement algorithm version, warnings. Review history: `reviews` table (versioned).

## Human review / correction

- Implemented: `PENDING_REVIEW` auto-created; `APPROVED`, `CORRECTION_REQUIRED`, `CORRECTED`, `REJECTED`; corrected masks as NIfTI
  upload **or** `corrected_seg_sop_uid` = a DICOM SEG edited in OHIF and stored to Orthanc (converted by segment label).
- MONAI Label: investigated, **not integrated**. Its OHIF plugin (0.8.8, `plugins/ohifv3/build.sh`) is a patched custom build pinned
  to OHIF v3.11.0 (`522531cc`); it does not plug into the deployed v3.13.16 image.
- The SEG-from-OHIF path (`corrected_seg_sop_uid`) is implemented, but has **not** been exercised with a SEG actually edited in the OHIF UI.

## Commands executed (key)

```bash
bash scripts/check_environment.sh            # (equivalent manual inspection at start)
uv venv --python 3.12 .venv && uv pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision && uv pip install -r ...
TotalSegmentator -i data/samples/totalseg_mri/<s>/mri.nii.gz -o artifacts/baseline/<s>_total_mr.nii.gz --ml -ta total_mr -d gpu:0
python scripts/tools/fetch_tar_members.py <MSD tar> data/samples/msd <patterns>
bash scripts/build.sh && bash scripts/compose.sh up -d
bash scripts/smoke_test.sh                                     # SMOKE OK
.venv/bin/python -m pytest tests/unit tests/regression tests/integration   # 27 + 8 + 12 passed
python benchmarks/bench_models.py ...; python benchmarks/bench_dual_gpu.py ...; python benchmarks/onnx_brats.py ...
python scripts/tools/ohif_screenshot.py <StudyUID> docs/screenshots
```

## Known limitations

- Not clinically validated; small validation set (3 + 3 cases + 1 DICOM study); BraTS Dice likely optimistic (training overlap).
- BraTS requires BraTS-preprocessed input (co-registration, skull-stripping, 1 mm) — no registration/skull-stripping pipeline; multi-sequence DICOM BraTS input requires the caller to supply `sequence_map` and pre-registered series.
- DICOM converter supports single-frame series only (enhanced multi-frame MR rejected explicitly).
- Sequence identification is a SeriesDescription heuristic; BraTS never relies on it.
- 3D Slicer independent verification **not executed** (headless host, no display). Independent checks done instead: SimpleITK (geometry, volumes), highdicom round-trip, OHIF rendering.
- Hard timeout kills the worker process (in-flight CUDA work cannot be interrupted); cancellation takes effect at stage boundaries.
- SQLite limits the queue to a single host.
- Host OS change: `playwright install-deps` installed Chromium runtime libraries via apt (only for screenshots). Everything else is in `.venv` or containers.
- Running containers were built before the first commit; their provenance carries a source-tree hash. Rebuild (`make build up`) to record the Git commit.

## Next steps

1. Re-run `make build up smoke` on a clean clone to prove reproducibility and record the Git commit in provenance.
3. 3D Slicer verification on a workstation (QuantitativeReporting) and an OHIF-edited SEG through `corrected_seg_sop_uid`.
4. Larger validation set (TotalSegmentator MRI test split; BraTS 2021+ cases not in 2018 training).
5. If throughput matters: parallelise CPU pre/post-processing (the bottleneck), then revisit TensorRT with IO binding.
