"""Evaluate completed missing-link checkpoints on the frozen common test."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from scripts.kbs.common import (
    COMMON_TEST_SEEDS,
    CONDITIONS,
    FINAL_ENV,
    ROOT,
    complete_evaluation,
    load_seeds,
    run_name,
)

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
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.chdir(ROOT)
    seeds = load_seeds(COMMON_TEST_SEEDS)
    environment = load_config(FINAL_ENV)
    device = select_device(args.device)
    output = ROOT / "outputs/kbs/common_test"
    combined: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        for seed in range(5):
            checkpoint = (
                ROOT / "runs" / run_name(condition, "final", seed) / "checkpoints/best_mission.pt"
            )
            if not checkpoint.is_file():
                raise FileNotFoundError(f"missing required checkpoint: {checkpoint}")
            identifier = checkpoint_output_identifier(checkpoint)
            target = output / identifier
            rows = complete_evaluation(target, seeds)
            if rows is None:
                rows, _ = evaluate_checkpoint(checkpoint, environment, seeds, target, device)
            else:
                rows = [_decode(row) for row in rows]
            combined.extend({"policy": identifier, **row} for row in rows)
    write_paired_policy_outputs(combined, output)
    print(json.dumps({"status": "complete", "policies": 15, "output": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
