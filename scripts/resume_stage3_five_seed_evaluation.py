#!/usr/bin/env python
"""Resume the six-checkpoint Stage 3 five-seed evaluation without repeating completed work."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from uav_swarm_defense.config.loader import load_config  # noqa: E402
from uav_swarm_defense.evaluation.checkpoint_evaluator import (  # noqa: E402
    evaluate_checkpoint,
)
from uav_swarm_defense.evaluation.paired_evaluation import (  # noqa: E402
    checkpoint_output_identifier,
    write_paired_policy_outputs,
)
from uav_swarm_defense.learning.device import select_device  # noqa: E402

ENVIRONMENT_CONFIG = Path("configs/stage2/fixed_team_multi_wave.yaml")
SEED_FILE = Path("configs/evaluation/stage3_sealed_test_seeds.json")
OUTPUT = Path("outputs/stage3/five_seed_extension")
CHECKPOINTS = (
    Path("runs/mappo_fixed_seed3/checkpoints/best.pt"),
    Path("runs/mappo_fixed_seed4/checkpoints/best.pt"),
    Path("runs/stage3_flat_graph_critic_final_seed3/checkpoints/best_mission.pt"),
    Path("runs/stage3_flat_graph_critic_final_seed4/checkpoints/best_mission.pt"),
    Path("runs/stage3_reachability_graph_critic_final_seed3/checkpoints/best_mission.pt"),
    Path("runs/stage3_reachability_graph_critic_final_seed4/checkpoints/best_mission.pt"),
)


def _decode(value: str) -> Any:
    """Restore scalar and list values serialized by csv.DictWriter."""
    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return value


def _completed_rows(directory: Path, seeds: list[int]) -> list[dict[str, Any]] | None:
    metrics = directory / "episode_metrics.csv"
    aggregate = directory / "aggregate_metrics.json"
    if not metrics.is_file() or not aggregate.is_file():
        return None
    try:
        with metrics.open(newline="", encoding="utf-8") as stream:
            rows = [
                {key: _decode(value) for key, value in row.items()}
                for row in csv.DictReader(stream)
            ]
        summary = json.loads(aggregate.read_text(encoding="utf-8"))
        episode_seeds = [int(row["episode_seed"]) for row in rows]
        episodes = int(summary["episodes"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if episode_seeds != seeds or len(set(episode_seeds)) != len(seeds):
        return None
    if episodes != len(seeds):
        return None
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    os.chdir(REPOSITORY_ROOT)
    seeds = [int(seed) for seed in json.loads(SEED_FILE.read_text(encoding="utf-8"))]
    environment = load_config(ENVIRONMENT_CONFIG)
    device = select_device(args.device)
    combined: list[dict[str, Any]] = []

    for checkpoint in CHECKPOINTS:
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise FileNotFoundError(f"missing retained checkpoint: {checkpoint}")
        identifier = checkpoint_output_identifier(checkpoint)
        checkpoint_output = OUTPUT / identifier
        rows = _completed_rows(checkpoint_output, seeds)
        if rows is None:
            print(f"EVALUATE missing or incomplete: {identifier}", flush=True)
            rows, _summary = evaluate_checkpoint(
                checkpoint,
                environment,
                seeds,
                checkpoint_output,
                device,
            )
        else:
            print(f"SKIP complete: {identifier}", flush=True)
        combined.extend(
            {
                "policy": identifier,
                **row,
                "collisions": row["collision_count"],
                "energy_consumption": row["total_energy_consumed"],
            }
            for row in rows
        )

    summaries = write_paired_policy_outputs(combined, OUTPUT)
    print(
        json.dumps(
            {
                "status": "complete",
                "policies": len(summaries),
                "episodes_per_policy": len(seeds),
                "paired_metrics": str(OUTPUT / "paired_episode_metrics.csv"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
