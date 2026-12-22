# Centralized MRI input/output contract

Contract: `configs/brats-pipeline-contract-v1.json`, ID
`monai-brats-segresnet-0.5.4-io-v1`. The training configuration references it
explicitly. Semantic changes require a new version and new compatibility evidence.

## Authority and scope

The authority is MONAI BraTS bundle 0.5.4, revision
`370f7f9d062745fbac445e7fe6d6616d35df04ec`. Its inference configuration is
checksum-verified when the contract is loaded. Architecture and sliding-window
settings are checked against that file; tests additionally compare sequence names
and normalization against the bundle metadata and preprocessing definition.

The December 21 contract-alignment step established input/output compatibility
without loading weights. On December 22, verified pretrained initialization and a
separate prediction-equivalence verifier were added; see
`docs/PRETRAINED_INITIALIZATION.md`. All training runs remain marked
`scientific_result: false` because the fine-tuning recipe and scientific baseline
have not yet been finalized. Earlier smoke artifacts used the old order and
cropped evaluation and are not comparable to new evaluation.

## Sequence and geometry contract

| Channel | Dataset key | Inference name |
|---|---|---|
| 0 | t1c | T1c |
| 1 | t1n | T1 |
| 2 | t2w | T2 |
| 3 | t2f | FLAIR |

The loader uses the configuration's ordered names, never manifest/directory order.
Missing, duplicate, unsupported, and reordered configuration entries fail before
loading. Every MRI must be 3D, finite, and spatially defined. Four inputs must have
matching shapes and affines; the reference mask must share that grid. Spacing is
measured from affine columns and must be within 0.05 mm of 1 mm. Affine comparison
uses atol=0.001, rtol=0.00001, matching the current inference adapter. No automatic
registration, resampling, skull stripping, or orientation guessing is performed.
Inputs must already be BraTS-preprocessed. Shared geometry does not establish
anatomical registration or skull stripping; these remain acquisition requirements.

Normalization is the same MONAI `NormalizeIntensity(nonzero=True,
channel_wise=True)` operation as the inference adapter, applied after float32
conversion and before training patch extraction. Zero background is preserved;
empty and constant foregrounds follow MONAI's own behavior.

## Label semantics

| Internal channel | BraTS 2023 reference labels | Exported labels belonging to region |
|---|---|---|
| TC | 1, 3 | 1, 4 |
| WT | 1, 2, 3 | 1, 2, 4 |
| ET | 3 | 4 |

Reference values are checked before conversion: fractional values, non-finite
values, negative values, and the older label 4 are rejected. The reference is
never blindly cast to uint8. The export helper resolves channel overlap using
ET > TC > WT priority, matching the inference platform: enhancing tumor becomes
4, remaining core becomes 1, remaining whole tumor becomes 2, background stays 0.
No additional anatomical consistency correction is applied to predictions.

## Training and evaluation separation

`load_image_case` returns a complete normalized MRI tensor and geometry without
opening or requiring a reference mask. Only `load_training_case` uses the label
to choose a training crop. Validation generates full-volume logits first, then
opens the reference for scoring. Reference masks cannot select evaluation inputs.

Validation uses the pinned sliding window: ROI 240x240x160, overlap 0.5, constant
blending, one window per network batch. Full-volume input and stitched output
remain on CPU; the requested device executes each window. Logits are converted
to float32 before sigmoid and thresholded at >=0.5. Regional Dice is averaged
per subject and then across the evaluated subjects. A region empty in both
prediction and reference scores 1.0, explicitly declared in the contract.

The development configuration still limits validation to eight subjects (one in
smoke mode). This controls cost, not image extent: each evaluated subject is
scored over its entire volume. Full-cohort checkpoint selection, empty-region
policy review, and final test evaluation remain part of the subsequent scientific
baseline work. The held-out test partition is not used for compatibility checks.

## Audit of the existing inference adapter

Audited platform source baseline: `c8bc801b728c2fb3777d8d2d550f089d140540da`.

| Item | Audit outcome |
|---|---|
| Named input order | Matches pinned MONAI |
| Float32, per-channel nonzero normalization | Matches |
| SegResNet blocks/channels | Matches; now explicit in training configuration |
| Default 1 mm/common-grid checks | Matches supported training contract |
| Sliding window and label export precedence | Matches |
| Threshold boundary | Adapter previously used >0.5; source changed to >=0.5 to match MONAI |
| Optional platform resampling | Outside this contract; remains disabled |

The threshold source change bumps the platform adapter to 1.0.1 and model config
version to 2026-12-21.1. No running service is restarted or redeployed as part of
this work. Compatibility checks use the updated source, not an old running image.

## Known recipe differences, intentionally retained at this stage

These are explicit development deviations, not validated scientific choices:

- Initialization now requires the pinned pretrained checkpoint; there is no
  automatic random fallback. A successful initialization check does not finalize
  the remaining fine-tuning recipe.
- Tumor-centered training patches (128 cubed, or 64 cubed for smoke execution),
  rather than upstream random 224x224x144 crops.
- No upstream random flips or intensity scale/shift augmentation yet.
- Current DiceLoss defaults instead of upstream squared predictions/smoothing.
- Adam without upstream weight decay or cosine schedule; fixed subject order.
- Eight-case development validation rather than full-cohort checkpoint selection.

No upstream recipe-reproduction claim should be made from the current tests.

## Verification

Run tests with the federated repository as working directory in the platform
Python environment. Set the platform path to exercise its actual adapter:

```bash
MRI_PLATFORM_ROOT=/platform python -m pytest tests -q -p no:cacheprovider
python scripts/verify_pipeline_contract.py --platform-root /platform \
  --data-root /review --output artifacts/contract-alignment/compatibility.json
```

The verifier selects only a training-partition subject, checks its file hashes,
compares complete float32 normalized tensors exactly, compares reference-derived
region interpretations and exported masks, and exercises the actual adapter's
exact-0.5 threshold. It loads no weights and trains no model. Receipt hashes
identify the contract, configuration, dataset manifests, adapter source, and case.

Unit tests cover missing/invalid sequences, mismatched geometry, non-finite
images, normalization edge cases, label translation, threshold ties, and full-volume
evaluation whose predictions are unchanged when the reference mask changes.

## Verification performed on 2026-12-21

- Federated contract suite: 36 passed, including the actual platform adapter.
- Adjacent inference platform CPU unit suite: 93 passed; existing dependency
  deprecation warnings only.
- Known training case `BraTS-GLI-01037-000`: normalized tensor
  `[1, 4, 240, 240, 155]`, float32, exact equality (maximum absolute difference
  0.0), matching region interpretation and exported labels 0/1/2/4.
- That case's five file checksums matched the governed manifest.
- All 1,251 subjects / 6,255 NIfTI headers passed the common-grid contract.
  This is a geometry-header audit, not a new whole-dataset voxel/hash audit.
- Evidence receipts remain outside Git under
  `artifacts/contract-alignment/compatibility.json` and `geometry-audit.json`.
- No pretrained initialization, long training run, deployment, or commit was
  performed. The separate inference source edits are not active in running images.
