#!/usr/bin/env python3
"""Create deterministic subject- and site-isolated BraTS 2023 partitions."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "validation", "test")
TARGETS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def stable_key(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def assign_sites(site_subjects: dict[str, list[str]], seed: int) -> dict[str, str]:
    total = sum(map(len, site_subjects.values()))
    ordered = sorted(site_subjects, key=lambda site: (-len(site_subjects[site]), stable_key(seed, site)))
    # A beam search finds the closest achievable ratios while preserving whole sites.
    states = [((0, 0, 0), ())]
    for site in ordered:
        size = len(site_subjects[site])
        candidates = []
        for counts, choices in states:
            for index in range(3):
                updated = list(counts); updated[index] += size
                candidates.append((tuple(updated), choices + (index,)))
        def score(state):
            counts = state[0]
            error = sum(((counts[i] / total) - TARGETS[SPLITS[i]]) ** 2 for i in range(3))
            empty_penalty = sum(1 for count in counts if count == 0)
            return (empty_penalty, error, state[1])
        states = sorted(candidates, key=score)[:5000]
    _, choices = min(states, key=lambda state: (
        sum(1 for count in state[0] if count == 0),
        sum(((state[0][i] / total) - TARGETS[SPLITS[i]]) ** 2 for i in range(3)), state[1]))
    return {site: SPLITS[choice] for site, choice in zip(ordered, choices)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20231211)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.subjects.read_text().splitlines() if line]
    excluded, eligible = [], []
    for record in records:
        if record["historical_lineage"].get("BraTS2018"):
            excluded.append(record)
        else:
            eligible.append(record)
    sites: dict[str, list[str]] = defaultdict(list)
    for record in eligible:
        sites[record["site_id"]].append(record["subject_id"])
    assignments = assign_sites(sites, args.seed)
    partitions = {split: [] for split in SPLITS}
    for record in eligible:
        partitions[assignments[record["site_id"]]].append(record["subject_id"])
    for split in partitions:
        partitions[split].sort(key=lambda value: stable_key(args.seed, value))
    partition_sites = {split: sorted(site for site, assigned in assignments.items() if assigned == split) for split in SPLITS}
    assert not (set(partition_sites["train"]) & set(partition_sites["validation"]))
    assert not (set(partition_sites["train"]) & set(partition_sites["test"]))
    assert not (set(partition_sites["validation"]) & set(partition_sites["test"]))
    all_partitioned = [subject for split in SPLITS for subject in partitions[split]]
    assert len(all_partitioned) == len(set(all_partitioned)) == len(eligible)
    output = {
        "schema_version": "1.0", "dataset_id": "brats2023-gli-training-v1",
        "seed": args.seed, "policy": {
            "grouping": "originating_site", "historical_holdout": "exclude any BraTS2018 overlap",
            "target_ratios": TARGETS, "optimizer": "deterministic beam search",
        },
        "counts": {split: len(partitions[split]) for split in SPLITS},
        "achieved_ratios": {split: len(partitions[split]) / len(eligible) for split in SPLITS},
        "sites": partition_sites, "subjects": partitions,
        "historical_holdout": sorted(record["subject_id"] for record in excluded),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"counts": output["counts"], "sites": {k: len(v) for k, v in partition_sites.items()},
                      "historical_holdout": len(excluded), "ratios": output["achieved_ratios"]}, indent=2))
    print("LEAKAGE-SAFE SITE-GROUPED SPLITS: PASSED")


if __name__ == "__main__":
    main()
