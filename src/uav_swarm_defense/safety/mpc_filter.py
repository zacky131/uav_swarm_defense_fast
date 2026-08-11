"""Short-horizon receding safety filter around a learned command."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from uav_swarm_defense.safety.fallback import emergency_brake_toward_center
from uav_swarm_defense.safety.interfaces import SafetyResult, SafetyState


@dataclass(frozen=True)
class MPCConfig:
    """Small deterministic MPC safety-filter configuration."""

    horizon: int = 4
    minimum_separation: float = 1.6
    boundary_margin: float = 0.25
    collision_weight: float = 100.0
    boundary_weight: float = 100.0
    max_iterations: int = 50


def rollout_unicycle(
    initial: SafetyState,
    commands: NDArray[np.floating],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Roll out `[horizon, defenders, 2]` using environment-consistent dynamics."""
    control = np.asarray(commands, dtype=np.float64)
    if control.ndim != 3 or control.shape[1:] != (initial.positions.shape[0], 2):
        raise ValueError("MPC commands must have shape [horizon, defenders, 2]")
    positions = [initial.positions.copy()]
    headings = initial.headings.copy()
    speeds = initial.speeds.copy()
    for action in np.clip(control, -1.0, 1.0):
        speeds[initial.active_mask] = np.clip(
            speeds[initial.active_mask]
            + action[initial.active_mask, 0] * initial.defender.max_acceleration * initial.dt,
            initial.defender.min_speed,
            initial.defender.max_speed,
        )
        headings[initial.active_mask] += (
            action[initial.active_mask, 1] * initial.defender.max_turn_rate * initial.dt
        )
        velocity = np.column_stack((speeds * np.cos(headings), speeds * np.sin(headings)))
        next_positions = positions[-1].copy()
        next_positions[initial.active_mask] += velocity[initial.active_mask] * initial.dt
        positions.append(next_positions)
    return np.asarray(positions), headings, speeds


class MPCSafetyFilter:
    """Optimize a short command sequence and execute its first command."""

    def __init__(self, config: MPCConfig | None = None) -> None:
        self.config = config or MPCConfig()
        if self.config.horizon < 1:
            raise ValueError("MPC horizon must be positive")

    def _objective(
        self,
        flat: NDArray[np.float64],
        raw: NDArray[np.float64],
        state: SafetyState,
    ) -> float:
        sequence = flat.reshape((self.config.horizon, *raw.shape))
        positions, _headings, _speeds = rollout_unicycle(state, sequence)
        cost = float(np.sum((sequence - raw[None, ...]) ** 2))
        active = np.flatnonzero(state.active_mask)
        for step_positions in positions[1:]:
            for row, first in enumerate(active):
                for second in active[row + 1 :]:
                    shortfall = max(
                        0.0,
                        self.config.minimum_separation
                        - float(np.linalg.norm(step_positions[first] - step_positions[second])),
                    )
                    cost += self.config.collision_weight * shortfall**2
            x = step_positions[active, 0]
            y = step_positions[active, 1]
            violations = np.concatenate(
                (
                    np.maximum(0.0, state.arena.x_min + self.config.boundary_margin - x),
                    np.maximum(0.0, x - state.arena.x_max + self.config.boundary_margin),
                    np.maximum(0.0, state.arena.y_min + self.config.boundary_margin - y),
                    np.maximum(0.0, y - state.arena.y_max + self.config.boundary_margin),
                )
            )
            cost += self.config.boundary_weight * float(violations @ violations)
        return cost

    def _trajectory_is_safe(
        self,
        sequence: NDArray[np.float64],
        state: SafetyState,
    ) -> bool:
        """Check hard engineering margins along a candidate trajectory."""
        positions, _headings, _speeds = rollout_unicycle(state, sequence)
        active = np.flatnonzero(state.active_mask)
        for step_positions in positions[1:]:
            for row, first in enumerate(active):
                for second in active[row + 1 :]:
                    if (
                        np.linalg.norm(step_positions[first] - step_positions[second])
                        < self.config.minimum_separation
                    ):
                        return False
            x = step_positions[active, 0]
            y = step_positions[active, 1]
            if (
                np.any(x < state.arena.x_min + self.config.boundary_margin)
                or np.any(x > state.arena.x_max - self.config.boundary_margin)
                or np.any(y < state.arena.y_min + self.config.boundary_margin)
                or np.any(y > state.arena.y_max - self.config.boundary_margin)
            ):
                return False
        return True

    def filter(
        self,
        commands: NDArray[np.floating],
        state: SafetyState,
    ) -> SafetyResult:
        """Solve bounded receding optimization with deterministic fallback."""
        started = time.perf_counter()
        raw = np.clip(np.asarray(commands, dtype=np.float64), -1.0, 1.0)
        if raw.shape != (state.positions.shape[0], 2) or not np.isfinite(raw).all():
            raise ValueError("commands must be finite [defenders, 2]")
        initial = np.repeat(raw[None, ...], self.config.horizon, axis=0)
        if self._trajectory_is_safe(initial, state):
            return SafetyResult(
                raw.astype(np.float32),
                np.zeros(raw.shape[0], bool),
                np.zeros(raw.shape[0]),
                False,
                False,
                time.perf_counter() - started,
                "already_safe",
            )
        result = minimize(
            self._objective,
            initial.ravel(),
            args=(raw, state),
            method="L-BFGS-B",
            bounds=[(-1.0, 1.0)] * initial.size,
            options={"maxiter": self.config.max_iterations, "ftol": 1e-9},
        )
        candidate = (
            result.x.reshape(initial.shape)
            if np.asarray(result.x).shape == initial.ravel().shape
            else initial
        )
        valid = (
            result.success
            and np.isfinite(candidate).all()
            and self._trajectory_is_safe(candidate, state)
        )
        if valid:
            projected = candidate[0]
            status = "optimized"
            fallback = False
        else:
            projected = emergency_brake_toward_center(state).astype(np.float64)
            status = f"fallback:{result.message}"
            fallback = True
        correction = np.linalg.norm(projected - raw, axis=1)
        activated = state.active_mask & (correction > 1e-7)
        return SafetyResult(
            projected.astype(np.float32),
            activated,
            correction,
            not valid,
            fallback,
            time.perf_counter() - started,
            status,
        )
