"""Observable receding-horizon Hungarian target teacher."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class HungarianTeacherConfig:
    """Weights for a geometric, switching-aware assignment teacher."""

    distance_weight: float = 1.0
    relative_velocity_weight: float = 0.15
    urgency_weight: float = 0.75
    switching_weight: float = 0.15
    conflict_weight: float = 0.05
    minimum_dwell_steps: int = 10
    target_blend: float = 0.02


class ObservableHungarianTeacher:
    """Assign only currently visible targets using no analytical reachability."""

    def __init__(self, config: HungarianTeacherConfig) -> None:
        self.config = config

    def cost_matrix(
        self,
        env: Any,
        defender_indexes: NDArray[np.int64],
        attacker_indexes: NDArray[np.int64],
        previous: NDArray[np.int32],
    ) -> NDArray[np.float64]:
        """Build normalized costs from observed relative tracks."""
        environment = env.config
        sensing = env._last_sensing
        diagonal = float(
            np.hypot(
                environment.arena.x_max - environment.arena.x_min,
                environment.arena.y_max - environment.arena.y_min,
            )
        )
        relative = sensing.relative_position[np.ix_(defender_indexes, attacker_indexes)]
        relative_velocity = sensing.relative_velocity[np.ix_(defender_indexes, attacker_indexes)]
        distance = np.linalg.norm(relative, axis=-1) / diagonal
        velocity = np.linalg.norm(relative_velocity, axis=-1) / (
            environment.defenders.max_speed + environment.attackers.max_speed
        )
        defender_x = env._state.defenders.positions[defender_indexes, 0, None]
        observed_x = defender_x + relative[..., 0]
        urgency_cost = np.clip(
            (observed_x - environment.arena.defense_line_x)
            / (environment.arena.x_max - environment.arena.x_min),
            0.0,
            1.0,
        )
        switching = (previous[defender_indexes, None] >= 0) & (
            previous[defender_indexes, None] != attacker_indexes[None, :]
        )
        positions = env._state.defenders.positions[defender_indexes]
        pairwise = np.linalg.norm(
            positions[:, None, :] - positions[None, :, :],
            axis=-1,
        )
        np.fill_diagonal(pairwise, np.inf)
        conflict = np.exp(
            -pairwise.min(axis=1) / max(4.0 * environment.defenders.collision_radius, 1e-6)
        )
        cost = (
            self.config.distance_weight * distance
            + self.config.relative_velocity_weight * velocity
            + self.config.urgency_weight * urgency_cost
            + self.config.switching_weight * switching
            + self.config.conflict_weight * conflict[:, None]
        )
        visibility = sensing.visibility[np.ix_(defender_indexes, attacker_indexes)]
        return np.where(visibility, cost, 1e6).astype(np.float64)

    def select_targets(
        self,
        env: Any,
        previous: NDArray[np.int32] | None = None,
        dwell_steps: NDArray[np.int32] | None = None,
    ) -> NDArray[np.int32]:
        """Return unique stable-slot assignments and explicit no-target values."""
        count = env.config.defenders.max_count
        result = np.full(count, -1, np.int32)
        old = np.full(count, -1, np.int32) if previous is None else previous
        dwell = np.zeros(count, np.int32) if dwell_steps is None else dwell_steps
        active_defenders = np.flatnonzero(
            env._state.defenders.active_mask & env._state.defenders.alive_mask
        ).astype(np.int64)
        active_attackers = np.flatnonzero(env._state.attackers.active_mask).astype(np.int64)
        if not active_defenders.size or not active_attackers.size:
            return result
        locked_attackers: set[int] = set()
        remaining_defenders: list[int] = []
        for defender in active_defenders:
            target = int(old[defender])
            locked = (
                dwell[defender] < self.config.minimum_dwell_steps
                and target >= 0
                and env._state.attackers.active_mask[target]
                and env._last_sensing.visibility[defender, target]
                and target not in locked_attackers
            )
            if locked:
                result[defender] = target
                locked_attackers.add(target)
            else:
                remaining_defenders.append(int(defender))
        remaining_attackers = [
            int(attacker) for attacker in active_attackers if int(attacker) not in locked_attackers
        ]
        if remaining_defenders and remaining_attackers:
            defenders_array = np.asarray(remaining_defenders, np.int64)
            attackers_array = np.asarray(remaining_attackers, np.int64)
            cost = self.cost_matrix(env, defenders_array, attackers_array, old)
            rows, columns = linear_sum_assignment(cost)
            for row, column in zip(rows, columns, strict=True):
                if cost[row, column] < 1e6:
                    result[defenders_array[row]] = attackers_array[column]
        # Early target curriculum forbids no-target while an observable threat
        # exists. When defenders outnumber threats, assign the remaining
        # defenders their lowest-cost visible target and expose the duplicates
        # through metrics rather than silently selecting no-target.
        for defender in active_defenders[result[active_defenders] < 0]:
            visible = active_attackers[env._last_sensing.visibility[defender, active_attackers]]
            if not visible.size:
                continue
            row_cost = self.cost_matrix(
                env,
                np.asarray([defender], np.int64),
                visible,
                old,
            )[0]
            result[defender] = int(visible[int(np.argmin(row_cost))])
        return result
