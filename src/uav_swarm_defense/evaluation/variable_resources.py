"""Capacity-masked resource and exogenous defender-event evaluation."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.hierarchy.controller import AssignmentConditionedController
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.policies.switching_assignment import (
    SwitchingAwareAssignmentPolicy,
)


@dataclass(frozen=True)
class ResourceEvent:
    """One deterministic resource change at an environment step boundary."""

    step: int
    kind: Literal["failure", "reserve_activation"]
    defender_index: int


def environment_for_resource_case(
    base: EnvironmentConfig,
    *,
    maximum_defenders: int,
    maximum_attackers: int,
    active_defenders: int,
    scheduled_attackers: int,
    name: str,
) -> EnvironmentConfig:
    """Create one fixed-capacity masked scenario without mutating the base."""
    values = base.model_dump(mode="python")
    values["defenders"]["max_count"] = maximum_defenders
    values["defenders"]["initial_active_count"] = active_defenders
    values["attackers"]["max_count"] = maximum_attackers
    values["attackers"]["episode_total"] = scheduled_attackers
    values["communication"]["top_k"] = min(
        int(values["communication"]["top_k"]),
        maximum_defenders - 1,
    )
    values["spawn"].update(
        {
            "mode": "uniform",
            "start_time": 0.0,
            "end_time": min(
                float(values["simulation"]["max_steps"]) * float(values["simulation"]["dt"]) * 0.7,
                60.0,
            ),
            "fixed": [],
            "waves": [],
        }
    )
    values["action"].update(
        {
            "profile": "motion",
            "allow_activation": False,
            "allow_return_to_reserve": False,
        }
    )
    values["scenario"]["name"] = name
    return EnvironmentConfig.model_validate(values)


def apply_resource_event(
    env: UAVSwarmDefenseParallelEnv,
    event: ResourceEvent,
) -> bool:
    """Apply a typed failure or reserve activation event."""
    if event.kind == "failure":
        return env.fail_defender(event.defender_index)
    return env.activate_reserve_for_scenario(event.defender_index)


@torch.no_grad()
def evaluate_variable_resources(
    checkpoint_path: str | Path,
    environment: EnvironmentConfig,
    seeds: list[int],
    events: tuple[ResourceEvent, ...],
    method: Literal["h0", "switching"],
    option_interval: int,
    output: str | Path,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate a frozen actor under masks and deterministic resource events."""
    algorithm, _ = restore_algorithm(
        checkpoint_path,
        device,
        environment,
        actor_only=True,
    )
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    controller = AssignmentConditionedController(algorithm, device)
    assignment = SwitchingAwareAssignmentPolicy()
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        observations, _ = env.reset(seed=seed)
        targets = np.full(environment.defenders.max_count, -1, np.int32)
        roles = np.ones(environment.defenders.max_count, np.int32)
        option_age = option_interval
        failed_target_by_step: dict[int, int] = {}
        reassigned_at: dict[int, int] = {}
        reserve_time = 0.0
        uncovered_threat_time = 0.0
        initial_active = environment.defenders.initial_active_count
        event_count = 0
        while env.agents:
            current_step = env.current_step()
            applied = False
            for event in events:
                if event.step != current_step:
                    continue
                if event.kind == "failure":
                    failed_target_by_step[current_step] = int(targets[event.defender_index])
                if apply_resource_event(env, event):
                    event_count += 1
                    applied = True
            if applied:
                observations = env.observe()
                option_age = option_interval
            active = env.active_defender_mask()
            if method == "switching" and option_age >= option_interval:
                targets = assignment.select_targets(env)
                option_age = 0
            elif method == "h0":
                targets.fill(-1)
            for failure_step, failed_target in failed_target_by_step.items():
                if (
                    failure_step not in reassigned_at
                    and failed_target >= 0
                    and np.any(targets[active] == failed_target)
                ):
                    reassigned_at[failure_step] = current_step
            if method == "h0":
                flat = adapter.flatten_agents(observations, env.possible_agents)
                commands = (
                    algorithm.actor.deterministic(torch.from_numpy(flat).to(device)).cpu().numpy()
                )
                commands[~active] = 0.0
                actions = {
                    agent: commands[index].astype(np.float32)
                    for index, agent in enumerate(env.possible_agents)
                }
            else:
                actions = controller.actions(env, observations, targets, roles)
            observations, _, _, _, _ = env.step(actions)
            active_attackers = env._state.attackers.active_mask
            urgent = active_attackers & (
                env._state.attackers.positions[:, 0]
                <= 0.5 * (environment.arena.x_max + environment.arena.defense_line_x)
            )
            covered = np.zeros(environment.attackers.max_count, bool)
            valid_targets = targets[
                active & (targets >= 0) & (targets < environment.attackers.max_count)
            ]
            covered[valid_targets] = True
            uncovered_threat_time += (
                int(np.count_nonzero(urgent & ~covered)) * environment.simulation.dt
            )
            if initial_active < environment.defenders.max_count:
                reserve_time += (
                    int(np.count_nonzero(active[initial_active:])) * environment.simulation.dt
                )
            option_age += 1
        metrics = env.get_metrics()
        duration = max(float(metrics["episode_duration"]), 1e-8)
        mean_active = float(metrics["active_defender_time"]) / duration
        interceptions = int(metrics["interceptions"])
        latencies = [
            (reassigned_at[step] - step) * environment.simulation.dt
            for step, target in failed_target_by_step.items()
            if target >= 0 and step in reassigned_at
        ]
        metrics.update(
            {
                "episode_seed": seed,
                "method": method,
                "resource_event_count": event_count,
                "initial_active_defenders": initial_active,
                "maximum_defender_capacity": environment.defenders.max_count,
                "maximum_attacker_capacity": environment.attackers.max_count,
                "interception_per_active_defender": interceptions / max(mean_active, 1e-8),
                "energy_per_interception": float(metrics["total_energy_consumed"])
                / max(interceptions, 1),
                "reserve_usage_time": reserve_time,
                "uncovered_threat_time": uncovered_threat_time,
                "reassignment_opportunities": sum(
                    target >= 0 for target in failed_target_by_step.values()
                ),
                "successful_reassignments": len(latencies),
                "mean_reassignment_latency": (float(np.mean(latencies)) if latencies else None),
            }
        )
        rows.append(metrics)
    env.close()
    numeric = (
        "interception_rate",
        "interception_per_active_defender",
        "energy_per_interception",
        "active_defender_time",
        "reserve_usage_time",
        "uncovered_threat_time",
        "resource_event_count",
        "reassignment_opportunities",
        "successful_reassignments",
    )
    summary: dict[str, Any] = {
        "method": method,
        "episodes": len(rows),
        "active_defenders": environment.defenders.initial_active_count,
        "scheduled_attackers": environment.attackers.episode_total,
        "maximum_defender_capacity": environment.defenders.max_count,
        "maximum_attacker_capacity": environment.attackers.max_count,
        "events": [
            {
                "step": event.step,
                "kind": event.kind,
                "defender_index": event.defender_index,
            }
            for event in events
        ],
        **{f"mean_{key}": float(np.mean([float(row[key]) for row in rows])) for key in numeric},
    }
    latency_values = [
        float(row["mean_reassignment_latency"])
        for row in rows
        if row["mean_reassignment_latency"] is not None
    ]
    summary["mean_reassignment_latency"] = (
        float(np.mean(latency_values)) if latency_values else None
    )
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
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
