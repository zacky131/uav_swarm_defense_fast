"""Evaluate explicit hierarchy and receding assignment baselines."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from uav_swarm_defense.algorithms.hierarchical_ppo import (
    HierarchicalPPO,
    HierarchicalPPOConfig,
)
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.hierarchy.assignment_metrics import AssignmentMetrics
from uav_swarm_defense.hierarchy.controller import (
    AssignmentConditionedController,
    local_target_masks,
    role_masks,
)
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.policies.assignment_policy import AssignmentPolicy
from uav_swarm_defense.policies.switching_assignment import (
    SwitchingAwareAssignmentPolicy,
)
from uav_swarm_defense.safety.interfaces import SafetyState


def restore_hierarchy(
    path: str | Path,
    device: torch.device,
) -> tuple[HierarchicalPPO, dict[str, Any]]:
    """Restore an explicitly trusted project hierarchy checkpoint."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    environment = payload["environment_config"]
    hierarchy = HierarchicalPPO(
        int(environment["defenders"]["max_count"]),
        int(environment["attackers"]["max_count"]),
        HierarchicalPPOConfig(**payload["config"]),
        device,
    )
    hierarchy.load_checkpoint(payload, optimizers=False)
    hierarchy.actor.eval()
    hierarchy.critic.eval()
    return hierarchy, payload


def _safety_state(env: UAVSwarmDefenseParallelEnv) -> SafetyState:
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


def _apply_filter(
    actions: dict[str, Any],
    env: UAVSwarmDefenseParallelEnv,
    safety_filter: Any,
) -> None:
    commands = np.stack([actions[agent]["motion"] for agent in env.possible_agents])
    filtered = safety_filter.filter(commands, _safety_state(env))
    for index, agent in enumerate(env.possible_agents):
        actions[agent]["motion"] = filtered.commands[index]


@torch.no_grad()
def evaluate_hierarchy(
    hierarchy: HierarchicalPPO,
    controller: AssignmentConditionedController,
    environment: Any,
    seeds: list[int],
    method: str,
    option_interval: int,
    output: str | Path,
    device: torch.device,
    safety_filter: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate one frozen allocator without future or hidden actor inputs."""
    if method not in {"h0", "hungarian", "learned", "switching"}:
        raise ValueError(f"unknown hierarchy evaluation method {method!r}")
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    teacher = AssignmentPolicy()
    switching = SwitchingAwareAssignmentPolicy()
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        observations, _ = env.reset(seed=seed)
        episode_return = 0.0
        assignments = AssignmentMetrics()
        targets = np.full(environment.defenders.max_count, -1, np.int32)
        roles = np.ones(environment.defenders.max_count, np.int32)
        option_age = option_interval
        while env.agents:
            active = env.active_defender_mask()
            if option_age >= option_interval:
                if method == "h0":
                    targets.fill(-1)
                    roles = np.where(active, 1, 0).astype(np.int32)
                elif method in {"hungarian", "switching"}:
                    policy = teacher if method == "hungarian" else switching
                    targets = policy.select_targets(env)
                    roles = np.where(active, 1, 0).astype(np.int32)
                else:
                    flat = adapter.flatten_agents(
                        observations,
                        env.possible_agents,
                    )
                    selected = hierarchy.actor.act(
                        torch.from_numpy(flat).to(device),
                        torch.from_numpy(local_target_masks(observations, env.possible_agents)).to(
                            device
                        ),
                        torch.from_numpy(role_masks(active)).to(device),
                        deterministic=True,
                    )
                    target_actions = selected.targets.cpu().numpy()
                    targets = np.where(
                        target_actions < environment.attackers.max_count,
                        target_actions,
                        -1,
                    ).astype(np.int32)
                    roles = selected.roles.cpu().numpy().astype(np.int32)
                option_age = 0
            actions = controller.actions(env, observations, targets, roles)
            if safety_filter is not None:
                _apply_filter(actions, env, safety_filter)
            observations, rewards, _, _, _ = env.step(actions)
            attackers = env._state.attackers
            urgent = attackers.active_mask & (
                attackers.positions[:, 0]
                <= 0.5 * (environment.arena.x_max + environment.arena.defense_line_x)
            )
            assignments.observe(
                targets,
                roles,
                active,
                urgent,
                environment.simulation.dt,
            )
            episode_return += float(np.mean(list(rewards.values())))
            option_age += 1
        row = env.get_metrics()
        row.update(assignments.to_dict(environment.simulation.dt))
        row["episode_seed"] = seed
        row["deterministic_policy_return"] = episode_return
        rows.append(row)
    env.close()
    numeric_keys = [
        key
        for key, value in rows[0].items()
        if isinstance(value, (int, float, np.integer, np.floating)) and key != "episode_seed"
    ]
    summary: dict[str, Any] = {
        "method": method,
        "episodes": len(rows),
        "option_interval": option_interval,
        "actor_information_boundary": "local structured observation masks only",
        "safety_filter": safety_filter.__class__.__name__ if safety_filter else None,
        **{
            f"mean_{key}": float(np.mean([float(row[key]) for row in rows])) for key in numeric_keys
        },
    }
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "episode_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (destination / "aggregate_metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return rows, summary
