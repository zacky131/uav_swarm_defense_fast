"""Evaluate raw and reward-penalty policies on paired unmodified mission scenarios."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from uav_swarm_defense.cli.evaluate_with_safety_filter import _episode, _mean
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.seeds import load_seed_file, stage4_partition_role


def main() -> int:
    """Compare policies without carrying the modified training reward into evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-checkpoint", required=True)
    parser.add_argument("--penalty-checkpoint", required=True)
    parser.add_argument("--penalty-config", required=True)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hyperparameters-frozen", action="store_true")
    args = parser.parse_args()
    role = stage4_partition_role(args.seed_file)
    if role == "safety_test" and not args.hyperparameters_frozen:
        raise ValueError("sealed Stage 4 safety test requires --hyperparameters-frozen")
    if role in {"confirmation_test", "ood_test"}:
        raise ValueError(f"reward-penalty evaluator cannot consume the {role} partition")
    seeds = load_seed_file(args.seed_file)
    if args.episodes is not None:
        seeds = seeds[: args.episodes]
    environment = load_config(args.env_config)
    device = select_device(args.device)
    raw_algorithm, _ = restore_algorithm(
        args.raw_checkpoint,
        device,
        environment,
        actor_only=True,
    )
    penalty_algorithm, checkpoint = restore_algorithm(
        args.penalty_checkpoint,
        device,
        environment,
        actor_only=True,
    )
    training_environment = checkpoint["environment_config"]
    configured_reward = training_environment["reward"]
    declared_penalty = load_config(args.penalty_config)
    if declared_penalty.reward.model_dump(mode="json") != configured_reward:
        raise ValueError("declared penalty config does not match the checkpoint training reward")
    raw_rows: list[dict[str, Any]] = []
    intervention_rows: list[dict[str, Any]] = []
    for seed in seeds:
        raw, _ = _episode(raw_algorithm, environment, seed, device, None)
        intervention, _ = _episode(
            penalty_algorithm,
            environment,
            seed,
            device,
            None,
        )
        raw_rows.append(raw)
        intervention_rows.append(intervention)
    keys = (
        "interception_rate",
        "unique_collision_events",
        "collision_pair_steps",
        "collision_contact_time_seconds",
        "episodes_with_collision",
        "minimum_defender_defender_separation",
        "boundary_entry_events",
        "boundary_violation_steps",
        "boundary_contact_time_seconds",
        "total_energy_consumed",
    )
    summary: dict[str, Any] = {
        "filter": "reward_penalty",
        "episodes": len(seeds),
        "seed_partition_role": role,
        "hyperparameters_frozen": bool(args.hyperparameters_frozen),
        "safety_config": {
            "path": args.penalty_config,
            "training_reward": configured_reward,
        },
        "evaluation_reward_modified": False,
        "formal_guarantee": False,
        "shield_activation_fraction": 0.0,
        "mean_action_correction_norm": 0.0,
        "p95_action_correction_norm": 0.0,
        "infeasibility_rate": 0.0,
        "fallback_activation_rate": 0.0,
        "mean_shield_latency_seconds": 0.0,
        "p95_shield_latency_seconds": 0.0,
    }
    for key in keys:
        summary[f"raw_mean_{key}"] = _mean(raw_rows, key)
        summary[f"filtered_mean_{key}"] = _mean(intervention_rows, key)
        summary[f"delta_{key}"] = summary[f"filtered_mean_{key}"] - summary[f"raw_mean_{key}"]
    raw_interception = summary["raw_mean_interception_rate"]
    summary["relative_interception_loss"] = (
        raw_interception - summary["filtered_mean_interception_rate"]
    ) / max(raw_interception, 1e-12)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "paired_episode_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        fields = [
            "episode_seed",
            *[f"raw_{key}" for key in keys],
            *[f"filtered_{key}" for key in keys],
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for raw, intervention in zip(raw_rows, intervention_rows, strict=True):
            writer.writerow(
                {
                    "episode_seed": raw["episode_seed"],
                    **{f"raw_{key}": raw[key] for key in keys},
                    **{f"filtered_{key}": intervention[key] for key in keys},
                }
            )
    (output / "aggregate_metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
