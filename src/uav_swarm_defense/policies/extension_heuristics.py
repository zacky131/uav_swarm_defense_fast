"""Auditable deterministic interception baselines for the extension review."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from uav_swarm_defense.controllers.guidance import KinematicGuidanceController
from uav_swarm_defense.controllers.interception import LeadInterceptionController
from uav_swarm_defense.policies.base import pack_action


def observable_assignment_cost(env: Any) -> np.ndarray:
    """Build an urgency-adjusted intercept-time cost from currently visible tracks."""
    state, config = env._state, env.config
    relative = state.attackers.positions[None, :, :] - state.defenders.positions[:, None, :]
    distance = np.linalg.norm(relative, axis=-1)
    closing_capacity = config.defenders.max_speed + np.linalg.norm(
        state.attackers.velocities[None, :, :] - state.defenders.velocities[:, None, :],
        axis=-1,
    )
    intercept_time = distance / np.maximum(closing_capacity, 1e-6)
    toward_line = np.maximum(-state.attackers.velocities[:, 0], 1e-6)
    penetration_time = np.where(
        state.attackers.velocities[:, 0] < 0,
        np.maximum(
            state.attackers.positions[:, 0] - config.arena.defense_line_x,
            0.0,
        )
        / toward_line,
        config.graph.max_time,
    )
    urgency = 1.0 - np.clip(penetration_time / config.graph.max_time, 0.0, 1.0)
    cost = intercept_time - 0.5 * config.graph.max_time * urgency[None, :]
    valid = (
        env._last_sensing.visibility
        & state.defenders.active_mask[:, None]
        & state.attackers.active_mask[None, :]
    )
    return np.where(valid, cost, np.inf)


def hungarian_targets(cost: np.ndarray) -> np.ndarray:
    """Return unique finite assignments for a rectangular defender-attacker matrix."""
    if cost.ndim != 2:
        raise ValueError("assignment cost must be a matrix")
    targets = np.full(cost.shape[0], -1, np.int32)
    if not cost.size or not np.isfinite(cost).any():
        return targets
    finite = np.isfinite(cost)
    replacement = max(float(np.max(np.abs(cost[finite]))), 1.0) * 1_000.0
    rows, columns = linear_sum_assignment(np.where(finite, cost, replacement))
    for row, column in zip(rows, columns, strict=True):
        if finite[row, column]:
            targets[row] = column
    return targets


@dataclass
class ExtensionHeuristicPolicy:
    """Nearest or periodically refreshed Hungarian pursuit with bounded guidance."""

    method: str
    assignment_interval_steps: int = 10
    pursuit_turn_gain: float = 2.0
    pursuit_speed_gain: float = 0.5
    lead_turn_gain: float = 1.8
    navigation_gain: float = 2.5
    maximum_lookahead_seconds: float = 8.0

    def __post_init__(self) -> None:
        if self.method not in {"nearest_pursuit", "hungarian_pursuit", "hungarian_lead"}:
            raise ValueError(f"unknown extension heuristic {self.method!r}")
        if self.assignment_interval_steps <= 0:
            raise ValueError("assignment interval must be positive")
        self._targets = np.empty(0, np.int32)
        self._last_assignment_step = -1

    def _select_targets(self, env: Any) -> np.ndarray:
        cost = observable_assignment_cost(env)
        if self.method == "nearest_pursuit":
            targets = np.argmin(cost, axis=1).astype(np.int32)
            targets[~np.isfinite(np.min(cost, axis=1))] = -1
            return targets
        return hungarian_targets(cost)

    def act(
        self,
        env: Any,
        observations: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Return deterministic bounded actions; randomness and observations are unused."""
        del observations, rng
        step = int(env._state.current_step)
        reset = step == 0 or self._targets.shape != (env.config.defenders.max_count,)
        invalid = False
        if not reset and self._targets.size:
            assigned = self._targets >= 0
            invalid = bool(
                np.any(assigned & ~env._state.attackers.active_mask[self._targets.clip(min=0)])
            )
        refresh = (
            reset
            or invalid
            or self.method == "nearest_pursuit"
            or step - self._last_assignment_step >= self.assignment_interval_steps
        )
        if refresh:
            self._targets = self._select_targets(env)
            self._last_assignment_step = step
        defenders, attackers = env._state.defenders, env._state.attackers
        pursuit = KinematicGuidanceController(
            env.config.defenders,
            turn_gain=self.pursuit_turn_gain,
            speed_gain=self.pursuit_speed_gain,
            lookahead=0.0,
        )
        lead = LeadInterceptionController(
            env.config.defenders,
            turn_gain=self.lead_turn_gain,
            navigation_gain=self.navigation_gain,
            maximum_lookahead_seconds=self.maximum_lookahead_seconds,
        )
        actions: dict[str, Any] = {}
        for index, agent in enumerate(env.agents):
            target = int(self._targets[index])
            if target < 0 or not attackers.active_mask[target] or not defenders.active_mask[index]:
                command = np.zeros(2, np.float32)
            elif self.method == "hungarian_lead":
                command = lead.command(
                    defenders.positions[index],
                    float(defenders.headings[index]),
                    float(defenders.speeds[index]),
                    attackers.positions[target],
                    attackers.velocities[target],
                    defenders.velocities[index],
                )
            else:
                command = pursuit.command(
                    defenders.positions[index],
                    float(defenders.headings[index]),
                    float(defenders.speeds[index]),
                    attackers.positions[target],
                    attackers.velocities[target],
                )
            actions[agent] = pack_action(env, command, target)
        return actions


@dataclass
class LocalObservationLeadPolicy:
    """Information-matched scripted controller using only each defender's observation.

    Every step, each defender selects a target from its own visible attacker records
    (nearest, or the doctrine rule: most urgent engageable, else nearest), steers with
    lead guidance toward the *observed* target state, and turns away from observed
    teammates closer than ``avoid_factor`` collision radii. It reads no simulator state of
    other vehicles, no central assignment, and no mission-service fields.
    """

    rule: str = "nearest"
    avoid_factor: float = 4.0
    avoid_gain: float = 1.5
    lead_turn_gain: float = 1.8
    navigation_gain: float = 2.5
    maximum_lookahead_seconds: float = 8.0

    def __post_init__(self) -> None:
        if self.rule not in {"nearest", "doctrine"}:
            raise ValueError(f"unknown local scripted rule {self.rule!r}")

    def act(self, env: Any, observations: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        del rng
        config = env.config
        x_span = config.arena.x_max - config.arena.x_min
        y_span = config.arena.y_max - config.arena.y_min
        diagonal = float(np.hypot(x_span, y_span))
        lead = LeadInterceptionController(
            config.defenders,
            turn_gain=self.lead_turn_gain,
            navigation_gain=self.navigation_gain,
            maximum_lookahead_seconds=self.maximum_lookahead_seconds,
        )
        defenders = env._state.defenders
        avoid_radius = self.avoid_factor * config.defenders.collision_radius
        actions: dict[str, Any] = {}
        for agent in env.agents:
            index = int(agent.split("_")[-1])
            obs = observations[agent]
            visible = obs["attacker_mask"].astype(bool)
            if not defenders.active_mask[index] or not visible.any():
                actions[agent] = pack_action(env, np.zeros(2, np.float32), -1)
                continue
            records = obs["attackers"]
            if self.rule == "nearest":
                score = -records[:, 4]
            else:
                engageable = records[:, 9] >= 0
                score = np.where(engageable, 1.0 + records[:, 8], -records[:, 4])
            score = np.where(visible, score, -np.inf)
            target = int(np.argmax(score))
            relative = records[target, :2] * np.array([x_span, y_span])
            relative_velocity = records[target, 2:4] * config.attackers.max_speed
            own_position = defenders.positions[index]
            own_velocity = defenders.velocities[index]
            command = lead.command(
                own_position,
                float(defenders.headings[index]),
                float(defenders.speeds[index]),
                own_position + relative,
                own_velocity + relative_velocity,
                own_velocity,
            ).astype(np.float32)
            teammates = obs["defender_mask"].astype(bool)
            for slot in np.flatnonzero(teammates):
                distance = float(obs["defenders"][slot, 4]) * diagonal
                if distance < avoid_radius:
                    bearing_sin = float(obs["defenders"][slot, 5])
                    away = -np.sign(bearing_sin) if bearing_sin != 0 else 1.0
                    command[1] += self.avoid_gain * away * (1.0 - distance / avoid_radius)
            actions[agent] = pack_action(env, np.clip(command, -1.0, 1.0), -1)
        return actions
