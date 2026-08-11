"""Read-only preflight audit for journal scalability experiments."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from scripts.journal_extension.common import (
    JOURNAL_PROTOCOL_VERSION,
    POPULATIONS,
    hardware_metadata,
    write_json,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.seeds import load_seed_file

LEARNING_CONFIGS = (
    "configs/journal_extension/learning_mixed_distance.yaml",
    "configs/journal_extension/learning_mixed_relation_full.yaml",
    "configs/journal_extension/learning_mixed_deepsets.yaml",
    "configs/journal_extension/learning_mixed_reachability_topk.yaml",
    "configs/journal_extension/learning_mixed_m2.yaml",
    "configs/journal_extension/learning_mixed_flat_ippo.yaml",
)
SEED_FILES = (
    "configs/evaluation/journal_dev_seeds.json",
    "configs/evaluation/journal_validation_seeds.json",
    "configs/evaluation/journal_test_seeds.json",
    "configs/evaluation/journal_ood_seeds.json",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="reports/journal_extension_v2/preflight.json")
    args = parser.parse_args()
    partitions = {path: load_seed_file(path) for path in SEED_FILES}
    all_existing = []
    journal_names = {Path(path).name for path in SEED_FILES}
    for path in Path("configs/evaluation").glob("*.json"):
        if path.name not in journal_names:
            all_existing.extend(load_seed_file(path))
    for left_index, (left_name, left) in enumerate(partitions.items()):
        if set(left) & set(all_existing):
            raise ValueError(f"journal seeds overlap prior partitions: {left_name}")
        for right_name, right in list(partitions.items())[left_index + 1 :]:
            if set(left) & set(right):
                raise ValueError(f"journal seed overlap: {left_name}, {right_name}")

    populations = {name: load_config(path) for name, path in POPULATIONS.items()}
    capacities = {
        (config.defenders.max_count, config.attackers.max_count) for config in populations.values()
    }
    if capacities != {(8, 40)}:
        raise ValueError(f"journal populations do not share 8/40 capacity: {capacities}")
    for path in LEARNING_CONFIGS:
        learning = load_training_config(path)
        if learning.final_test_seed_file is not None:
            raise ValueError(f"trainer config exposes protected seeds: {path}")
        if Path(str(learning.validation_seed_file)).name != "journal_validation_seeds.json":
            raise ValueError(f"trainer config uses the wrong validation partition: {path}")
        if learning.experiment_protocol != JOURNAL_PROTOCOL_VERSION:
            raise ValueError(f"trainer config uses the wrong journal protocol: {path}")
    tag = subprocess.run(
        ["git", "rev-parse", "stage3-v0.3.0^{}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    result = {
        "status": "PASS",
        "journal_protocol_version": JOURNAL_PROTOCOL_VERSION,
        "stage3_tag_peeled_commit": tag,
        "stage3_tag_expected_commit": "dd5873fe36a3f61fa0f42f1d4ffb8f26c3ccc5f5",
        "stage3_tag_unchanged": tag == "dd5873fe36a3f61fa0f42f1d4ffb8f26c3ccc5f5",
        "seed_partition_sizes": {path: len(values) for path, values in partitions.items()},
        "population_capacities": sorted(capacities),
        "learning_configs": list(LEARNING_CONFIGS),
        "hardware": hardware_metadata(),
    }
    if not result["stage3_tag_unchanged"]:
        raise ValueError("stage3-v0.3.0 does not resolve to the expected frozen commit")
    write_json(args.output, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
