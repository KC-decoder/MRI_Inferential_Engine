# Federated BraTS 2023 experiment protocol

The study trains the governed MONAI SegResNet contract using four MRI inputs (`t1n`, `t1c`, `t2w`, and `t2f`) and the BraTS segmentation target. The initial experiment simulates hospitals with the originating-site identifier supplied by the official lineage workbook. No image or segmentation volume crosses a client boundary; only approved model updates and explicitly defined operational metrics may reach the aggregator.

Dataset preparation is deterministic. The source digests, expected NIfTI geometry, accepted labels, split seed, historical exclusion rule, and partition targets are recorded in `configs/brats2023-gli-v1.json`. `scripts/build_brats2023_manifest.py` validates every subject and records file evidence. `scripts/create_brats2023_splits.py` produces site-disjoint assignments from that manifest.

Subjects mapped to BraTS 2018 are reserved outside the train, validation, and held-out test partitions because the upstream model lineage may overlap that cohort. The remaining subjects are assigned as whole site groups. The held-out test partition is immutable during model development; threshold selection and early stopping use only train and validation evidence.

Every federated run must record the dataset manifest digest, split-file digest, source commit, container image, training configuration, random seeds, client participation, aggregation rule, round-level metrics, checkpoint digests, and failure/retry events. Results must distinguish engineering validation from clinical claims. This repository supports research evaluation only.
