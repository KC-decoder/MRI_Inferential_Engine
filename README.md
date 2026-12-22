# Governed federated learning for BraTS SegResNet

This project studies federated fine-tuning of the MONAI BraTS SegResNet model across simulated clinical sites. Each site retains its MRI volumes and reference labels locally while an aggregator coordinates model updates and produces governed global checkpoints.

The starting model is the pinned MONAI BraTS MRI Segmentation bundle version 0.5.4 at revision `370f7f9d062745fbac445e7fe6d6616d35df04ec`. Its original centralized training recipe uses four registered MRI modalities—T1c, T1, T2 and FLAIR—and predicts tumor core, whole tumor and enhancing tumor regions.

The first experiment will compare three conditions: the immutable pretrained model, centralized fine-tuning and three-site federated fine-tuning using FedAvg. Dataset partitions will be fixed before training, governed through DVC and audited for overlap with the upstream model’s BraTS 2018 training data.

Every experiment will record source code, container identity, starting and resulting checkpoint checksums, training configuration, dataset manifests, participating sites, federated-round events, per-site metrics and global evaluation results in MLflow.

Medical images, labels, credentials, private keys, checkpoints and local experiment outputs are excluded from Git. See `docs/DATA_GOVERNANCE.md` and `docs/EXPERIMENT_PROTOCOL.md` before adding data or training code.

## Current foundation

The official MONAI training, evaluation and inference configurations have been downloaded from their pinned upstream revision and verified against the recorded SHA-256 checksums. The centralized training scaffold and a versioned input/output contract are implemented. MRI inputs now follow the pinned MONAI sequence order and normalization; validation uses full-volume sliding-window inference without reference-guided crops. Verified pretrained initialization is implemented and required by the trainer; it verifies the pinned checkpoint digest and strictly checks every loaded state tensor. Federated orchestration is not yet implemented. Existing saved checkpoints are smoke-test artifacts from the earlier contract and must not be reused as fine-tuning baselines.

See `docs/PIPELINE_CONTRACT.md` for the contract, inference-adapter audit, label conversion, verification commands, and remaining recipe differences.

## Verify pretrained initialization (no training)

On `mri-gpu`, from this repository:

```bash
bash scripts/verify_pretrained_initialization.sh
cat artifacts/pretrained-initialization/verification.json
```

This uses an isolated container, the existing local bundle, and a training-partition
case. It checks FP32 and FP16 full-volume prediction agreement with the actual
inference adapter, verifies unchanged model state, and records zero optimizer steps.
It does not restart services, download weights, or evaluate the held-out test set.
See `docs/PRETRAINED_INITIALIZATION.md` for prerequisites and overrides.

## Planned execution path

1. Acquire and verify licensed BraTS data.
2. Build a governed subject and modality inventory.
3. Audit overlap and create immutable experiment splits.
4. Reproduce the upstream single-site training contract.
5. Establish the centralized fine-tuning baseline.
6. Simulate three hospital sites.
7. Run federated training and per-site evaluation.
8. Approve and promote a governed checkpoint into the inference platform.

This is an engineering and research system. Its validation results do not constitute clinical validation.
