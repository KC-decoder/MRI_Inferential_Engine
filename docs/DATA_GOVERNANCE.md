# BraTS 2023 GLI data governance

The governed source is the ASNR-MICCAI BraTS 2023 Adult Glioma training archive obtained from Synapse under the applicable post-challenge terms. Raw archives, extracted NIfTI volumes, credentials, checkpoints, and derived private artifacts remain outside Git. Git contains only configuration, code, aggregate metadata, deterministic split assignments, and cryptographic evidence needed to reproduce the preparation process.

The source archive SHA-256 is `e1f6b0ff1320dcf2fc1d472cdf823190446783701f2dd705ac3b4c14a2a97d3f`. The lineage workbook SHA-256 is `abbd36ad733e66dfc4c4ba036f12ba8b6e2b554bcca80cc7574863cf61482ba4`. Preparation must stop if either digest differs from the values in `configs/brats2023-gli-v1.json`.

Each manifest record identifies one subject, its originating-site group, five required modalities, per-file SHA-256 digests, NIfTI geometry, label values, and historical BraTS identifiers. The manifest intentionally contains no direct patient identifiers. Dataset access remains governed by the source terms even though the challenge identifiers are de-identified.

All subjects mapped to BraTS 2018 are excluded from model-development partitions. This prevents an older cohort that may have influenced the upstream model from being presented as unseen evaluation evidence. Remaining subjects are partitioned by originating site: one site may appear in exactly one of train, validation, or held-out test. This is stricter than a random subject split and tests cross-site generalization without leaking institutional acquisition patterns.

The raw and extracted datasets should later be registered with DVC or an equivalent access-controlled object store. Git versions the DVC pointer, manifest, split policy, and split assignment; the protected remote stores the actual medical images.
