# Data governance

This repository contains code, configuration, manifests and aggregate experiment evidence. It must not contain patient images, research-image volumes, segmentation labels, credentials, private keys or model checkpoints.

Downloaded datasets remain under `data/incoming/` until their license, archive checksum and structure are verified. Verified datasets are registered with DVC. Git records only DVC pointer files, governed manifests and non-sensitive aggregate metadata.

Every governed subject must have a stable pseudonymous identifier, source-dataset identifier, modality inventory, file checksums and an assigned experiment split. A subject may belong to exactly one of training, validation or testing. Federated site assignment must not change this split.

Before BraTS 2021 is described as unseen evaluation data, its subject identifiers and documented lineage must be audited against the earlier BraTS data used to train the upstream model.

Site-local images and labels must not leave their assigned site during a federated experiment. Only approved model parameters, aggregate metrics and operational metadata may be transmitted to the aggregator.

No trained checkpoint may be promoted into the inference platform without reproducible evaluation evidence, complete provenance and explicit human approval. This project is for engineering and research evaluation and does not establish clinical validity.
