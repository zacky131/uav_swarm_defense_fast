"""Evaluate one frozen method exactly once on the prospective final bank."""

from __future__ import annotations

import argparse
import json
from typing import Any

from scripts.kbs.final_bank_common import (
    FINAL_ENV,
    METHODS,
    OUTPUT_ROOT,
    ROOT,
    TRAINING_SEEDS,
    complete_or_absent,
    require_final_bank_freeze,
)
from scripts.kbs.final_completion_common import decode_row
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.evaluation.paired_evaluation import write_paired_policy_outputs
from uav_swarm_defense.learning.device import select_device


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=tuple(METHODS))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    episode_seeds, _ = require_final_bank_freeze()
    method = METHODS[args.method]
    environment = load_config(ROOT / FINAL_ENV)
    device = select_device(args.device)
    combined: list[dict[str, Any]] = []
    method_root = OUTPUT_ROOT / method.slug
    for training_seed in TRAINING_SEEDS:
        policy = f"{method.slug}_seed{training_seed}"
        target = method_root / policy
        rows = complete_or_absent(target, episode_seeds)
        if rows is None:
            print(
                f"EVALUATE final untouched bank: {method.label}, training seed {training_seed}",
                flush=True,
            )
            rows, _ = evaluate_checkpoint(
                method.checkpoint(training_seed), environment, episode_seeds, target, device
            )
        else:
            print(f"SKIP complete: {policy}", flush=True)
            rows = [decode_row(row) for row in rows]
        combined.extend(
            {
                "policy": policy,
                "method": method.label,
                "method_slug": method.slug,
                "training_seed": training_seed,
                "partition": "final_untouched_bank_500",
                **row,
            }
            for row in rows
        )
    write_paired_policy_outputs(combined, method_root / "combined")
    print(
        json.dumps(
            {
                "status": "complete",
                "method": method.slug,
                "training_seeds": list(TRAINING_SEEDS),
                "episodes_per_seed": len(episode_seeds),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
