# Verification provenance

`verification-2026-12-22.dvc` tracks a frozen snapshot of the input/output, geometry, and pretrained-initialization verification receipts plus their source/hash index. The original receipts remain under ignored `artifacts/` paths.

The receipts record their original execution-time source identities, including uncommitted changes. Their runtime source hashes were checked against the code being committed. No training results are included. The corresponding inference-adapter commit is `aa7078b099734cbd042f149ab67c70fff2740184`.

Restore with `dvc checkout provenance/verification-2026-12-22.dvc` from the local cache. A DVC remote is not yet configured; remote backup and `dvc push` remain pending.
