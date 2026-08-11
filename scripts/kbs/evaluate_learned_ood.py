"""Evaluate frozen MAGAT/CASEC checkpoints on the canonical Stage 3 OOD suite."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from scripts.kbs.common import OOD_CONFIGS, OOD_SEEDS, ROOT, complete_evaluation, load_seeds

sys.path.insert(0, str(ROOT / "src"))

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.evaluation.paired_evaluation import (
    checkpoint_output_identifier,
    write_paired_policy_outputs,
)
from uav_swarm_defense.learning.device import select_device


def _decode(row: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in row.items():
        if value in {"True", "False"}:
            result[key] = value == "True"
        else:
            try:
                result[key] = float(value)
            except (TypeError, ValueError):
                result[key] = value
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("magat", "casec"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.chdir(ROOT)
    seeds = load_seeds(OOD_SEEDS)
    device = select_device(args.device)
    completed = 0
    for config_name in OOD_CONFIGS:
        environment = load_config(Path("configs/stage3") / f"{config_name}.yaml")
        output = ROOT / "outputs/kbs/ood" / config_name / args.method
        combined: list[dict[str, Any]] = []
        for training_seed in range(5):
            checkpoint = (
                ROOT
                / "runs"
                / f"stage3_{args.method}_inspired_final_seed{training_seed}"
                / "checkpoints/best_mission.pt"
            )
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            identifier = checkpoint_output_identifier(checkpoint)
            target = output / identifier
            rows = complete_evaluation(target, seeds)
            if rows is None:
                print(f"EVALUATE {config_name}: {identifier}", flush=True)
                rows, _ = evaluate_checkpoint(checkpoint, environment, seeds, target, device)
            else:
                print(f"SKIP complete {config_name}: {identifier}", flush=True)
                rows = [_decode(row) for row in rows]
            combined.extend({"policy": identifier, **row} for row in rows)
            completed += 1
        write_paired_policy_outputs(combined, output)
    print(json.dumps({"status": "complete", "evaluation_units": completed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
