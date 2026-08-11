#!/usr/bin/env python
"""Evaluate only the ten new checkpoints on the frozen common Stage 3 test."""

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
    restore_algorithm,
)
from uav_swarm_defense.evaluation.paired_evaluation import (  # noqa: E402
    checkpoint_output_identifier,
    write_paired_policy_outputs,
)
from uav_swarm_defense.learning.device import select_device  # noqa: E402

ENVIRONMENT = Path("configs/stage2/fixed_team_multi_wave.yaml")
SEEDS = Path("configs/evaluation/stage3_sealed_test_seeds.json")
OUTPUT = Path("outputs/stage3/magat_casec_extension")


def _checkpoints() -> list[Path]:
    return [
        Path(f"runs/stage3_{method}_inspired_final_seed{seed}/checkpoints/best_mission.pt")
        for method in ("magat", "casec")
        for seed in range(5)
    ]


def _decode(value: str) -> Any:
    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return value


def _completed(directory: Path, seeds: list[int]) -> list[dict[str, Any]] | None:
    metrics = directory / "episode_metrics.csv"
    aggregate = directory / "aggregate_metrics.json"
    if not metrics.is_file() or not aggregate.is_file():
        return None
    with metrics.open(newline="", encoding="utf-8") as stream:
        rows = [
            {key: _decode(value) for key, value in row.items()} for row in csv.DictReader(stream)
        ]
    summary = json.loads(aggregate.read_text(encoding="utf-8"))
    if [int(row["episode_seed"]) for row in rows] != seeds or int(summary["episodes"]) != len(
        seeds
    ):
        return None
    return rows


def _save_diagnostics(checkpoint: Path, environment: object, device: object, output: Path) -> None:
    import torch

    from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
    from uav_swarm_defense.learning.observation_adapter import ObservationAdapter

    algorithm, data = restore_algorithm(checkpoint, device, environment, actor_only=True)
    env = UAVSwarmDefenseParallelEnv(environment)
    observations, _ = env.reset(seed=6200)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents)).to(device)
    algorithm.actor.deterministic(flat)
    encoder = algorithm.actor.encoder
    payload: dict[str, Any] = {
        "actor_parameter_count": sum(
            parameter.numel() for parameter in algorithm.actor.parameters()
        ),
        "diagnostics": encoder.diagnostics(),
        "actor_encoder": data["learning_config"]["actor_encoder"],
    }
    for name in (
        "last_attention_weights",
        "last_attention_mask",
        "last_relation_types",
        "last_zeta",
        "last_selected_mask",
        "last_distance_mask",
    ):
        value = getattr(encoder, name, None)
        if value is not None:
            payload[name] = value.detach().cpu().tolist()
    output.mkdir(parents=True, exist_ok=True)
    (output / "relation_diagnostics.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.chdir(REPOSITORY_ROOT)
    seeds = [int(seed) for seed in json.loads(SEEDS.read_text(encoding="utf-8"))]
    environment = load_config(ENVIRONMENT)
    device = select_device(args.device)
    combined: list[dict[str, Any]] = []
    for checkpoint in _checkpoints():
        if not checkpoint.is_file() or not checkpoint.stat().st_size:
            raise FileNotFoundError(f"missing new baseline checkpoint: {checkpoint}")
        identifier = checkpoint_output_identifier(checkpoint)
        target = OUTPUT / identifier
        rows = _completed(target, seeds)
        if rows is None:
            print(f"EVALUATE missing or incomplete: {identifier}", flush=True)
            rows, _ = evaluate_checkpoint(checkpoint, environment, seeds, target, device)
        else:
            print(f"SKIP complete: {identifier}", flush=True)
        _save_diagnostics(checkpoint, environment, device, target)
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
    print(json.dumps({"status": "complete", "policies": len(summaries)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
