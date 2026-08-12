"""Evaluate the five frozen k=1 checkpoints on the exact Stage 3 OOD matrix."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from scripts.kbs.common import OOD_SEEDS, ROOT, load_seeds
from scripts.kbs.final_two_issues_common import (
    K1_FREEZE_JSON,
    OUTPUT_ROOT,
    all_ood_configs,
    complete_or_absent,
    decode_row,
    k1_checkpoint,
    require_hash_freeze,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.evaluation.paired_evaluation import write_paired_policy_outputs
from uav_swarm_defense.learning.device import select_device


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.chdir(ROOT)
    require_hash_freeze(K1_FREEZE_JSON, {"relation_budget": 1, "training_seeds": list(range(5))})
    episode_seeds = load_seeds(OOD_SEEDS)
    device = select_device(args.device)
    completed = 0
    for config_name in all_ood_configs():
        environment = load_config(Path("configs/stage3") / f"{config_name}.yaml")
        output = OUTPUT_ROOT / "k1_ood" / config_name
        combined: list[dict[str, Any]] = []
        for training_seed in range(5):
            target = output / f"k1_seed{training_seed}"
            rows = complete_or_absent(target, episode_seeds)
            if rows is None:
                print(f"EVALUATE k=1 {config_name}: seed {training_seed}", flush=True)
                rows, _ = evaluate_checkpoint(
                    k1_checkpoint(training_seed), environment, episode_seeds, target, device
                )
            else:
                print(f"SKIP complete k=1 {config_name}: seed {training_seed}", flush=True)
                rows = [decode_row(row) for row in rows]
            combined.extend(
                {
                    "policy": f"k1_seed{training_seed}",
                    "training_seed": training_seed,
                    "condition": config_name,
                    **row,
                }
                for row in rows
            )
            completed += 1
        write_paired_policy_outputs(combined, output)
    print(json.dumps({"status": "complete", "evaluation_units": completed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
