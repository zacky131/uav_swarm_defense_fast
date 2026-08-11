"""Paired raw-versus-filtered checkpoint evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.seeds import load_seed_file, stage4_partition_role
from uav_swarm_defense.safety import (
    CBFConfig,
    CBFSafetyFilter,
    MPCConfig,
    MPCSafetyFilter,
    SafetyState,
)
from uav_swarm_defense.safety.metrics import ShieldMetrics


def _state(env: UAVSwarmDefenseParallelEnv) -> SafetyState:
    defenders = env._state.defenders
    return SafetyState(
        defenders.positions.astype(np.float64),
        defenders.headings.astype(np.float64),
        defenders.speeds.astype(np.float64),
        (defenders.active_mask & defenders.alive_mask).copy(),
        env.config.defenders,
        env.config.arena,
        env.config.simulation.dt,
    )


@torch.no_grad()
def _episode(
    algorithm: Any,
    environment: Any,
    seed: int,
    device: torch.device,
    safety_filter: Any | None,
) -> tuple[dict[str, Any], ShieldMetrics]:
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    observations, _ = env.reset(seed=seed)
    shield = ShieldMetrics()
    episode_return = 0.0
    while env.agents:
        flat = adapter.flatten_agents(observations, env.possible_agents)
        commands = algorithm.actor.deterministic(torch.from_numpy(flat).to(device)).cpu().numpy()
        active = env.active_defender_mask()
        commands[~active] = 0.0
        if safety_filter is not None:
            result = safety_filter.filter(commands, _state(env))
            shield.observe(result, int(np.count_nonzero(active)))
            commands = result.commands
        observations, rewards, _, _, _ = env.step(
            {
                agent: commands[index].astype(np.float32)
                for index, agent in enumerate(env.possible_agents)
            }
        )
        episode_return += float(np.mean(list(rewards.values())))
    metrics = env.get_metrics()
    metrics["episode_seed"] = seed
    metrics["deterministic_policy_return"] = episode_return
    env.close()
    return metrics, shield


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows]))


def main() -> int:
    """Evaluate a frozen actor and one filter on paired scenario seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--safety-filter", choices=("cbf", "mpc"), required=True)
    parser.add_argument("--safety-config", required=True)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--hyperparameters-frozen",
        action="store_true",
        help="required before the sealed Stage 4 safety partition can be opened",
    )
    args = parser.parse_args()
    role = stage4_partition_role(args.seed_file)
    if role == "safety_test" and not args.hyperparameters_frozen:
        raise ValueError("sealed Stage 4 safety test requires --hyperparameters-frozen")
    if role in {"confirmation_test", "ood_test"}:
        raise ValueError(f"safety evaluator cannot consume the {role} partition")
    seeds = load_seed_file(args.seed_file)
    if args.episodes is not None:
        seeds = seeds[: args.episodes]
    environment = load_config(args.env_config)
    device = select_device(args.device)
    algorithm, _checkpoint = restore_algorithm(
        args.checkpoint,
        device,
        environment,
        actor_only=True,
    )
    raw_config = yaml.safe_load(Path(args.safety_config).read_text(encoding="utf-8"))
    safety_filter = (
        CBFSafetyFilter(CBFConfig(**raw_config))
        if args.safety_filter == "cbf"
        else MPCSafetyFilter(MPCConfig(**raw_config))
    )
    raw_rows: list[dict[str, Any]] = []
    filtered_rows: list[dict[str, Any]] = []
    total_shield = ShieldMetrics()
    for seed in seeds:
        raw, _unused = _episode(algorithm, environment, seed, device, None)
        filtered, shield = _episode(
            algorithm,
            environment,
            seed,
            device,
            safety_filter,
        )
        raw_rows.append(raw)
        filtered_rows.append(filtered)
        total_shield.calls += shield.calls
        total_shield.active_commands += shield.active_commands
        total_shield.activated_commands += shield.activated_commands
        total_shield.infeasible_calls += shield.infeasible_calls
        total_shield.fallback_calls += shield.fallback_calls
        total_shield.correction_norms.extend(shield.correction_norms)
        total_shield.latencies.extend(shield.latencies)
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
        "filter": args.safety_filter,
        "episodes": len(seeds),
        "seed_partition_role": role,
        "hyperparameters_frozen": bool(args.hyperparameters_frozen),
        "safety_config": raw_config,
        "formal_guarantee": False,
        **total_shield.to_dict(),
    }
    for key in keys:
        summary[f"raw_mean_{key}"] = _mean(raw_rows, key)
        summary[f"filtered_mean_{key}"] = _mean(filtered_rows, key)
        summary[f"delta_{key}"] = summary[f"filtered_mean_{key}"] - summary[f"raw_mean_{key}"]
    raw_interception = summary["raw_mean_interception_rate"]
    summary["relative_interception_loss"] = (
        raw_interception - summary["filtered_mean_interception_rate"]
    ) / max(raw_interception, 1e-12)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "paired_episode_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "episode_seed",
            *[f"raw_{key}" for key in keys],
            *[f"filtered_{key}" for key in keys],
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for raw, filtered in zip(raw_rows, filtered_rows, strict=True):
            writer.writerow(
                {
                    "episode_seed": raw["episode_seed"],
                    **{f"raw_{key}": raw[key] for key in keys},
                    **{f"filtered_{key}": filtered[key] for key in keys},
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
