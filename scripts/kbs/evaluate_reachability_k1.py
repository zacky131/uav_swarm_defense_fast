"""Evaluate frozen Reachability-k1 checkpoints on common or precommitted-bank seeds."""

from __future__ import annotations

import argparse
import json
from typing import Any

from scripts.kbs.common import load_seeds
from scripts.kbs.final_completion_common import (
    OUTPUT_ROOT,
    ROOT,
    TRAINING_SEEDS,
    checkpoint,
    complete_or_absent,
    decode_row,
    partition,
    require_checkpoint_freeze,
    require_protocol_freeze,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.evaluation.paired_evaluation import write_paired_policy_outputs
from uav_swarm_defense.learning.device import select_device


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=("common", "bank"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    require_protocol_freeze()
    require_checkpoint_freeze()
    environment_path, seeds_path, label = partition(args.partition)
    environment = load_config(ROOT / environment_path)
    episode_seeds = load_seeds(seeds_path)
    device = select_device(args.device)
    output = OUTPUT_ROOT / label
    combined: list[dict[str, Any]] = []
    for training_seed in TRAINING_SEEDS:
        policy = f"reachability_k1_seed{training_seed}"
        target = output / policy
        rows = complete_or_absent(target, episode_seeds)
        if rows is None:
            print(f"EVALUATE {label}: Reachability-k1 seed {training_seed}", flush=True)
            rows, _ = evaluate_checkpoint(
                checkpoint(training_seed), environment, episode_seeds, target, device
            )
        else:
            print(f"SKIP complete: {target.name}", flush=True)
            rows = [decode_row(row) for row in rows]
        combined.extend(
            {
                "policy": policy,
                "method": "Reachability-k1",
                "training_seed": training_seed,
                "partition": label,
                **row,
            }
            for row in rows
        )
    write_paired_policy_outputs(combined, output)
    print(
        json.dumps(
            {
                "status": "complete",
                "partition": label,
                "training_seeds": list(TRAINING_SEEDS),
                "episodes_per_seed": len(episode_seeds),
                "output": str(output.relative_to(ROOT)),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
