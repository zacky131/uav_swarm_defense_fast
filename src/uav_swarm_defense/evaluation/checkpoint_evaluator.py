"""Checkpoint reconstruction and per-episode deterministic evaluation."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from uav_swarm_defense.algorithms.ippo import IPPO
from uav_swarm_defense.algorithms.mappo import MAPPO
from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph_learning.oracle_features import (
    inject_oracle_reachability_features,
)
from uav_swarm_defense.learning.checkpointing import load_checkpoint
from uav_swarm_defense.learning.compatibility import validate_checkpoint_environment
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def restore_algorithm(
    checkpoint_path: str | Path,
    device: torch.device,
    environment_override: EnvironmentConfig | None = None,
    *,
    actor_only: bool = False,
) -> tuple[IPPO, dict[str, Any]]:
    """Rebuild an algorithm, optionally restoring only its deployed actor."""
    checkpoint = load_checkpoint(checkpoint_path, device)
    config = TrainingConfig.model_validate(checkpoint["learning_config"])
    checkpoint_environment = EnvironmentConfig.model_validate(checkpoint["environment_config"])
    environment = environment_override or checkpoint_environment
    dimension_env = UAVSwarmDefenseParallelEnv(environment)
    dimension_adapter = ObservationAdapter(
        dimension_env.observation_space(dimension_env.possible_agents[0])
    )
    validate_checkpoint_environment(
        checkpoint,
        environment,
        dimension_adapter,
        dimension_env.action_space(dimension_env.possible_agents[0]),
    )
    state_dim = dimension_env.state().shape[0]
    observation_dim = dimension_adapter.flat_dim
    ego_dim = dimension_adapter.layout.ego_dim
    dimension_env.close()
    if checkpoint["algorithm"] == "ippo":
        algorithm: IPPO = IPPO(observation_dim, 2, config, device, environment)
    elif checkpoint["algorithm"] == "mappo":
        algorithm = MAPPO(
            observation_dim,
            2,
            state_dim,
            ego_dim,
            config,
            device,
            environment.defenders.max_count,
            environment.attackers.max_count,
            environment,
        )
    else:
        raise ValueError(f"unknown checkpoint algorithm {checkpoint['algorithm']!r}")
    if actor_only:
        algorithm.actor.load_state_dict(checkpoint["actor_state_dict"])
    else:
        algorithm.load_state_dicts(checkpoint, optimizers=False)
    algorithm.actor.eval()
    algorithm.critic.eval()
    return algorithm, checkpoint


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: str | Path,
    environment_config: EnvironmentConfig,
    seeds: list[int],
    output: str | Path,
    device: torch.device,
    actor_top_k: int | None = None,
    *,
    allow_oracle_diagnostic: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Evaluate a learned actor and save paired per-episode metrics."""
    algorithm, checkpoint = restore_algorithm(
        checkpoint_path,
        device,
        environment_config,
        actor_only=True,
    )
    oracle = bool(checkpoint["learning_config"].get("oracle_reachability_features", False))
    if oracle and not allow_oracle_diagnostic:
        raise ValueError(
            "oracle checkpoint is blocked from ordinary evaluation; "
            "explicit diagnostic authorization is required"
        )
    if actor_top_k is not None:
        encoder = getattr(algorithm.actor, "encoder", None)
        if encoder is None or not hasattr(encoder, "top_k"):
            raise ValueError("actor top-k override requires a relation actor")
        encoder.top_k = actor_top_k if actor_top_k > 0 else None
    env = UAVSwarmDefenseParallelEnv(environment_config)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    validate_checkpoint_environment(
        checkpoint,
        environment_config,
        adapter,
        env.action_space(env.possible_agents[0]),
    )
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        observations, _ = env.reset(seed=seed)
        episode_return = 0.0
        inference_seconds = 0.0
        inference_calls = 0
        while env.agents:
            flat = adapter.flatten_agents(observations, env.possible_agents)
            if oracle:
                flat = inject_oracle_reachability_features(flat, env, adapter)
            inference_start = time.perf_counter()
            actions = algorithm.actor.deterministic(torch.from_numpy(flat).to(device)).cpu().numpy()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_seconds += time.perf_counter() - inference_start
            inference_calls += 1
            actions[~env.active_defender_mask()] = 0
            observations, rewards, _, _, _ = env.step(
                {
                    agent: actions[index].astype(np.float32)
                    for index, agent in enumerate(env.possible_agents)
                }
            )
            episode_return += float(np.mean(list(rewards.values())))
        metrics = env.get_metrics()
        metrics["episode_seed"] = seed
        metrics["deterministic_policy_return"] = episode_return
        metrics["mean_actor_inference_seconds"] = inference_seconds / max(inference_calls, 1)
        rows.append(metrics)
    env.close()
    rates = np.asarray([row["interception_rate"] for row in rows], dtype=float)
    standard_error = rates.std(ddof=1) / np.sqrt(len(rates)) if len(rates) > 1 else 0.0
    summary = {
        "episodes": float(len(rows)),
        "mean_interception_rate": float(rates.mean()),
        "std_interception_rate": float(rates.std()),
        "interception_rate_ci95_half_width": float(1.96 * standard_error),
        "perfect_defense_rate": float(np.mean([row["perfect_defense"] for row in rows])),
        "mean_penetrations": float(np.mean([row["penetrations"] for row in rows])),
        "mean_episode_duration": float(np.mean([row["episode_duration"] for row in rows])),
        "mean_collisions": float(np.mean([row["collision_count"] for row in rows])),
        "mean_unique_collision_events": float(
            np.mean([row["unique_collision_events"] for row in rows])
        ),
        "mean_collision_pair_steps": float(np.mean([row["collision_pair_steps"] for row in rows])),
        "mean_collision_contact_time_seconds": float(
            np.mean([row["collision_contact_time_seconds"] for row in rows])
        ),
        "episodes_with_collision_rate": float(
            np.mean([row["episodes_with_collision"] for row in rows])
        ),
        "mean_collision_contact_fraction": float(
            np.mean([row["collision_contact_fraction"] for row in rows])
        ),
        "mean_boundary_entry_events": float(
            np.mean([row["boundary_entry_events"] for row in rows])
        ),
        "mean_boundary_violation_steps": float(
            np.mean([row["boundary_violation_steps"] for row in rows])
        ),
        "mean_boundary_contact_time_seconds": float(
            np.mean([row["boundary_contact_time_seconds"] for row in rows])
        ),
        "mean_boundary_contact_fraction": float(
            np.mean([row["boundary_contact_fraction"] for row in rows])
        ),
        "mean_energy_consumption": float(np.mean([row["total_energy_consumed"] for row in rows])),
        "mean_active_defender_time": float(np.mean([row["active_defender_time"] for row in rows])),
        "mean_target_conflicts": float(
            np.mean([row["target_assignment_conflicts"] for row in rows])
        ),
        "mean_deterministic_policy_return": float(
            np.mean([row["deterministic_policy_return"] for row in rows])
        ),
        "mean_actor_inference_seconds": float(
            np.mean([row["mean_actor_inference_seconds"] for row in rows])
        ),
        "mean_minimum_defender_separation": float(
            np.mean([row["minimum_defender_defender_separation"] for row in rows])
        ),
        "mean_boundary_violations": float(np.mean([row["boundary_violations"] for row in rows])),
        "mean_energy_exhaustion_events": float(
            np.mean([row["energy_exhaustion_events"] for row in rows])
        ),
        "mean_total_distance_traveled": float(
            np.mean([row["total_distance_traveled"] for row in rows])
        ),
        "mean_interception_time": float(np.mean([row["mean_interception_time"] for row in rows])),
        "mean_target_switches": float(np.mean([row["target_switch_count"] for row in rows])),
        "mean_redundant_pursuit_time": float(
            np.mean([row["redundant_pursuit_time"] for row in rows])
        ),
        "actor_top_k_override": float(actor_top_k) if actor_top_k is not None else -1.0,
        "oracle_features": oracle,
        "deployment_allowed": not oracle,
    }
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (target / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (target / "aggregate_metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    return rows, summary
