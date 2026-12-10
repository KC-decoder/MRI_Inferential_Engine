# Federated SegResNet experiment protocol

The study compares the pinned MONAI BraTS SegResNet model with a centralized fine-tuning baseline and a federated fine-tuning experiment.

The upstream model is treated as an immutable baseline. Its source revision, configuration checksums and initial weight checksum must be recorded before training.

BraTS data will be inventoried, overlap-audited and divided into fixed train, validation and test subject sets before simulated hospital assignment. The held-out test set will not participate in local training, aggregation, checkpoint selection or hyperparameter selection.

The first federated experiment will use three simulated hospitals and FedAvg. Each hospital will run the same approved training container while retaining its images and labels locally. The aggregator will receive model updates, sample counts and approved aggregate metrics.

Every experiment will record its Git commit, container digest, starting checkpoint, configuration, seeds, site manifests, DVC revisions, participating clients, round events, local metrics, global metrics and resulting checkpoint checksum.

Promotion into the inference platform requires successful integrity checks, predefined engineering gates, per-site regression review and explicit approval.
