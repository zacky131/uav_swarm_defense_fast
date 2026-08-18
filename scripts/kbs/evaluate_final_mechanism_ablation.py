"""Evaluate one frozen mechanism ablation on the common test or bank."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from scripts.kbs.common import ROOT, load_seeds
from scripts.kbs.final_mechanism_ablations_common import (
    METHODS,
    OUTPUT_ROOT,
    TRAINING_SEEDS,
    checkpoint,
    complete_or_absent,
    decode_row,
    partition_definition,
    require_checkpoint_freeze,
    require_protocol_freeze,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.evaluation.paired_evaluation import write_paired_policy_outputs
from uav_swarm_defense.learning.device import select_device


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=tuple(METHODS))
    parser.add_argument("partition", choices=("common", "bank"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.chdir(ROOT)
    require_protocol_freeze()
    require_checkpoint_freeze()
    environment_path, seed_path, label = partition_definition(args.partition)
    environment = load_config(ROOT / environment_path)
    episode_seeds = load_seeds(seed_path)
    device = select_device(args.device)
    output = OUTPUT_ROOT / label
    combined: list[dict[str, Any]] = []
    for training_seed in TRAINING_SEEDS:
        policy = f"{args.method}_seed{training_seed}"
        target = output / policy
        rows = complete_or_absent(target, episode_seeds)
        if rows is None:
            print(f"EVALUATE {args.method} {label}: training seed {training_seed}", flush=True)
            rows, _ = evaluate_checkpoint(
                checkpoint(args.method, training_seed),
                environment,
                episode_seeds,
                target,
                device,
            )
        else:
            print(f"SKIP complete {args.method} {label}: seed {training_seed}", flush=True)
            rows = [decode_row(row) for row in rows]
        combined.extend(
            {
                "policy": policy,
                "method": args.method,
                "training_seed": training_seed,
                "partition": label,
                **row,
            }
            for row in rows
        )
    method_output = output / f"{args.method}_combined"
    write_paired_policy_outputs(combined, method_output)
    print(
        json.dumps(
            {
                "status": "complete",
                "method": args.method,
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
