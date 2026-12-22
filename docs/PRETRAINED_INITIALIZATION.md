# Verified pretrained initialization

The centralized trainer now requires verified initialization from MONAI BraTS
SegResNet bundle 0.5.4, revision
`370f7f9d062745fbac445e7fe6d6616d35df04ec`.

The expected checkpoint SHA-256 is:

```text
860ccb3f1c21c99d0410ad8a1ac4ef6b8fab60cec0a503b0ba42675741a750ae
```

It was copied from the already pinned inference-platform
`configs/upstream.lock.json`, not derived as an expectation from a user-supplied
file. Both existing local checkpoint copies matched that pin before development.
The versioned specification is `configs/pretrained-monai-brats-0.5.4.json`.
Neither model weights nor local checkpoint paths are committed to Git.

## Loader behavior

`federated/training/pretrained.py`:

1. Checks that the specification identifies the contract's source revision.
2. Requires an explicit checkpoint path, or `BRATS_PRETRAINED_CHECKPOINT`.
3. Verifies its bytes before `torch.load(weights_only=True, map_location="cpu")`.
4. Re-hashes the same open file after deserialization to detect changes.
5. Requires a plain tensor state dictionary; wrapped training checkpoints fail.
6. Checks exact keys, shapes, dtypes, and finite values before loading.
7. Calls `load_state_dict(..., strict=True)` and checks every resulting tensor
   for exact equality, including any buffers.
8. Returns checkpoint identity, source revision, strict-load result, specification
   hash, state fingerprint, tensor count, and parameter count.

The trainer initializes before creating an optimizer. There is no random fallback,
key-prefix rewriting, partial load, automatic download, or implicit resume. The
initialization receipt is stored in training checkpoints and run evidence.
Full-mode evidence remains `scientific_result: false`: other training recipe and
formal baseline decisions are still pending.

## Run the no-training verification

From `/root/exp/mri/koushani/mri-federated-learning` on `mri-gpu`:

```bash
bash scripts/verify_pretrained_initialization.sh
cat artifacts/pretrained-initialization/verification.json
```

The shell wrapper uses the existing `mri-platform:8d6c230cc6e6` image, resolved to
its immutable local image ID, an isolated read-only container with no network,
and the host's existing NVIDIA runtime. Only the evidence directory is writable.
It does not rebuild images or restart running services. The default GPU is host
GPU 0, presented as `cuda:0` inside the container.

Optional environment settings:

```bash
MRI_PLATFORM_ROOT=/path/to/mri-inference-platform \
BRATS_BUNDLE_ROOT=/path/to/brats_mri_segmentation \
MRI_VERIFICATION_IMAGE=mri-platform:8d6c230cc6e6 \
MRI_VERIFICATION_GPU=0 \
bash scripts/verify_pretrained_initialization.sh --precision both
```

`MRI_VERIFICATION_OUTPUT_DIR` can select a different host receipt directory.
The image must have the platform's PyTorch/MONAI/CUDA dependencies. Bundle files
and platform source are mounted separately from the federated repository.

The Python entry point is also available in an appropriately provisioned CUDA
environment; all paths below are examples to replace with actual mounted paths:

```bash
python scripts/verify_pretrained_initialization.py \
  --platform-root /platform --bundle-root /bundle --data-root /review \
  --device cuda:0 --precision both --output /evidence/verification.json
```

## What the verifier establishes

- Specification and inference-platform lock agree on checkpoint identity.
- Actual inference-bundle settings match the pinned contract.
- An exclusively training-partition subject is selected; MRI hashes are verified.
- Reference masks are never opened for prediction verification.
- Both paths create exactly equal float32 normalized input tensors.
- Both paths load identical model state, using their respective real loaders.
- Training evaluation's shared `predict_full_volume` path and the actual
  inference adapter produce matching full-volume outputs in FP32 and FP16.
- Logits must be all-close (FP32 atol/rtol 1e-5; FP16 1e-3); thresholded channels
  and exported integer labelmaps must match exactly regardless of that tolerance.
- Model state remains unchanged and no gradients accumulate. No optimizer is
  constructed or stepped by the verifier.

Receipts include exact source/configuration hashes and Git dirty-state information,
so an uncommitted source tree is not represented as identical to HEAD. A failed
verification exits nonzero and atomically replaces any stale success receipt with
`status: failed`. The result establishes initialization/prediction equivalence on
the checked case and execution environment, not segmentation accuracy, clinical
validity, or equivalence across every possible input or hardware platform.

## Using initialization in a future training run

The training CLI accepts `--pretrained-checkpoint /path/to/model.pt`, which takes
precedence over `BRATS_PRETRAINED_CHECKPOINT`. The existing CLI still requires
configuration, manifest, splits, output directory, and a valid
`FEDERATED_GIT_COMMIT`. The input/output contract is enforced before initialization,
and checkpoint identity is checked before optimizer construction. No training run
is part of this initialization implementation or verification.

Resume support and finalized centralized fine-tuning baselines remain separate work.

## Verification performed on 2026-12-22

- Complete CPU suite: **58 passed**.
- Actual pinned checkpoint: **83 state tensors / 4,702,227 parameters** loaded
  strictly, with every tensor exactly equal to the checkpoint.
- Training case `BraTS-GLI-01037-000`, full MRI input `[1,4,240,240,155]`.
- FP32 and FP16 comparisons both produced **exactly equal logits** (maximum
  absolute difference 0.0), zero differing channel voxels, and zero differing
  exported labelmap voxels. Exported values were 0/1/2/4.
- Model state remained unchanged, no reference mask was used, and optimizer
  steps were zero.
- Execution image ID and host Git HEAD/dirty state are recorded in
  `artifacts/pretrained-initialization/verification.json` along with code,
  configuration, checkpoint, and data hashes.
- The full-volume predictor explicitly preserves cuDNN enablement and TF32
  settings while matching the adapter's deterministic mode. Regression tests
  guard against the cuDNN context's default of disabling that backend.
- Dataset manifests/splits and pinned upstream configurations are unchanged.
  No training, service restart, deployment, staging, or commit was performed.
