"""Deterministic local-observation execution for learned policies."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from uav_swarm_defense.algorithms.ippo import IPPO
from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph_learning.oracle_features import (
    inject_oracle_reachability_features,
)
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


@torch.no_grad()
def evaluate_algorithm(
    algorithm: IPPO,
    config: EnvironmentConfig,
    seeds: list[int],
    device: torch.device,
    *,
    oracle_reachability_features: bool = False,
) -> dict[str, float]:
    """Evaluate deterministic actor actions on identical explicit seeds."""
    env = UAVSwarmDefenseParallelEnv(config)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    rows: list[dict[str, Any]] = []
    returns: list[float] = []
    for seed in seeds:
        observations, _ = env.reset(seed=seed)
        episode_return = 0.0
        while env.agents:
            flat = adapter.flatten_agents(observations, env.possible_agents)
            if oracle_reachability_features:
                flat = inject_oracle_reachability_features(flat, env, adapter)
            actions = algorithm.actor.deterministic(torch.from_numpy(flat).to(device)).cpu().numpy()
            actions[~env.active_defender_mask()] = 0.0
            observations, rewards, _, _, _ = env.step(
                {
                    agent: actions[index].astype(np.float32)
                    for index, agent in enumerate(env.possible_agents)
                }
            )
            episode_return += float(np.mean(list(rewards.values())))
        metrics = env.get_metrics()
        metrics["episode_seed"] = seed
        rows.append(metrics)
        returns.append(episode_return)
    env.close()
    rates = np.asarray([row["interception_rate"] for row in rows], dtype=float)
    penetrations = np.asarray([row["penetrations"] for row in rows], dtype=float)
    lengths = np.asarray([row["episode_duration"] for row in rows], dtype=float)
    collisions = np.asarray([row["collision_count"] for row in rows], dtype=float)
    energy = np.asarray([row["total_energy_consumed"] for row in rows], dtype=float)
    active_time = np.asarray([row["active_defender_time"] for row in rows], dtype=float)
    conflicts = np.asarray([row["target_assignment_conflicts"] for row in rows], dtype=float)
    unique_collisions = np.asarray([row["unique_collision_events"] for row in rows], dtype=float)
    collision_fractions = np.asarray(
        [row["collision_contact_fraction"] for row in rows], dtype=float
    )
    boundary_entries = np.asarray([row["boundary_entry_events"] for row in rows], dtype=float)
    boundary_fractions = np.asarray([row["boundary_contact_fraction"] for row in rows], dtype=float)
    standard_error = rates.std(ddof=1) / np.sqrt(len(rates)) if len(rates) > 1 else 0.0
    return {
        "episodes": float(len(rows)),
        "mean_interception_rate": float(rates.mean()),
        "std_interception_rate": float(rates.std()),
        "interception_rate_ci95_half_width": float(1.96 * standard_error),
        "perfect_defense_rate": float(np.mean([row["perfect_defense"] for row in rows])),
        "mean_penetrations": float(penetrations.mean()),
        "mean_episode_duration": float(lengths.mean()),
        "mean_collisions": float(collisions.mean()),
        "mean_unique_collision_events": float(unique_collisions.mean()),
        "mean_collision_pair_steps": float(collisions.mean()),
        "mean_collision_contact_fraction": float(collision_fractions.mean()),
        "episodes_with_collision_rate": float(
            np.mean([row["episodes_with_collision"] for row in rows])
        ),
        "mean_boundary_entry_events": float(boundary_entries.mean()),
        "mean_boundary_violation_steps": float(
            np.mean([row["boundary_violation_steps"] for row in rows])
        ),
        "mean_boundary_contact_fraction": float(boundary_fractions.mean()),
        "mean_energy_consumption": float(energy.mean()),
        "mean_active_defender_time": float(active_time.mean()),
        "mean_target_conflicts": float(conflicts.mean()),
        "mean_deterministic_policy_return": float(np.mean(returns)),
    }
