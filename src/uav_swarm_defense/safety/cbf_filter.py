"""Discrete CBF-inspired joint command projection.

The unicycle action does not make position relative-degree one. We therefore
enforce the barrier on the exact next-step semi-implicit model using a small
nonlinear projection. This is an engineering safety intervention, not a proof
of forward invariance.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from uav_swarm_defense.safety.fallback import emergency_brake_toward_center
from uav_swarm_defense.safety.interfaces import (
    SafetyResult,
    SafetyState,
    predict_one_step,
)


@dataclass(frozen=True)
class CBFConfig:
    """Numerical parameters for the discrete projection."""

    minimum_separation: float = 1.6
    boundary_margin: float = 0.25
    alpha: float = 2.0
    max_iterations: int = 40
    tolerance: float = 1e-7


@dataclass(frozen=True)
class CBFConstraint:
    """One inspectable continuous-time barrier residual."""

    kind: str
    first: int
    second: int
    h: float
    residual: float


def construct_cbf_constraints(
    state: SafetyState,
    config: CBFConfig,
) -> list[CBFConstraint]:
    """Build pair and boundary barrier residuals at the current state."""
    active = np.flatnonzero(state.active_mask)
    velocity = np.column_stack(
        (state.speeds * np.cos(state.headings), state.speeds * np.sin(state.headings))
    )
    constraints: list[CBFConstraint] = []
    for row, first in enumerate(active):
        for second in active[row + 1 :]:
            delta = state.positions[first] - state.positions[second]
            relative_velocity = velocity[first] - velocity[second]
            h = float(delta @ delta - config.minimum_separation**2)
            residual = float(2.0 * delta @ relative_velocity + config.alpha * h)
            constraints.append(CBFConstraint("pair", int(first), int(second), h, residual))
    for index in active:
        x, y = state.positions[index]
        margins = (
            x - state.arena.x_min - config.boundary_margin,
            state.arena.x_max - config.boundary_margin - x,
            y - state.arena.y_min - config.boundary_margin,
            state.arena.y_max - config.boundary_margin - y,
        )
        for side, h in enumerate(margins):
            constraints.append(
                CBFConstraint("boundary", int(index), side, float(h), float(config.alpha * h))
            )
    return constraints


class CBFSafetyFilter:
    """Minimize joint action correction subject to one-step safety margins."""

    def __init__(self, config: CBFConfig | None = None) -> None:
        self.config = config or CBFConfig()

    def _residuals(
        self,
        flat: NDArray[np.float64],
        state: SafetyState,
    ) -> NDArray[np.float64]:
        commands = flat.reshape((-1, 2))
        positions, _headings, _speeds = predict_one_step(commands, state)
        active = np.flatnonzero(state.active_mask)
        residuals: list[float] = []
        for row, first in enumerate(active):
            for second in active[row + 1 :]:
                residuals.append(
                    float(
                        np.sum((positions[first] - positions[second]) ** 2)
                        - self.config.minimum_separation**2
                    )
                )
        for index in active:
            x, y = positions[index]
            residuals.extend(
                (
                    float(x - state.arena.x_min - self.config.boundary_margin),
                    float(state.arena.x_max - self.config.boundary_margin - x),
                    float(y - state.arena.y_min - self.config.boundary_margin),
                    float(state.arena.y_max - self.config.boundary_margin - y),
                )
            )
        return np.asarray(residuals, dtype=np.float64)

    def filter(
        self,
        commands: NDArray[np.floating],
        state: SafetyState,
    ) -> SafetyResult:
        """Return the closest feasible bounded command or a logged fallback."""
        started = time.perf_counter()
        raw = np.clip(np.asarray(commands, dtype=np.float64), -1.0, 1.0)
        if raw.shape != (state.positions.shape[0], 2) or not np.isfinite(raw).all():
            raise ValueError("commands must be finite [defenders, 2]")
        if np.all(self._residuals(raw.ravel(), state) >= -self.config.tolerance):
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
            lambda value: float(np.sum((value - raw.ravel()) ** 2)),
            raw.ravel(),
            method="SLSQP",
            bounds=[(-1.0, 1.0)] * raw.size,
            constraints={"type": "ineq", "fun": lambda value: self._residuals(value, state)},
            options={
                "maxiter": self.config.max_iterations,
                "ftol": self.config.tolerance,
                "disp": False,
            },
        )
        feasible = (
            result.success
            and np.isfinite(result.x).all()
            and np.all(self._residuals(result.x, state) >= -1e-5)
        )
        if feasible:
            projected = np.clip(result.x.reshape(raw.shape), -1.0, 1.0)
            fallback = False
            status = "projected"
        else:
            projected = emergency_brake_toward_center(state).astype(np.float64)
            fallback = True
            status = f"fallback:{result.message}"
        corrections = np.linalg.norm(projected - raw, axis=1)
        activated = state.active_mask & (corrections > 1e-7)
        return SafetyResult(
            projected.astype(np.float32),
            activated,
            corrections,
            not feasible,
            fallback,
            time.perf_counter() - started,
            status,
        )
