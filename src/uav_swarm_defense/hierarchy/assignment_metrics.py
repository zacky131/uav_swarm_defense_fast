"""Auditable target, role, and resource coordination metrics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass
class AssignmentMetrics:
    """Accumulate explicit hierarchy behavior without hidden labels."""

    duplicate_assignment_steps: int = 0
    duplicate_assignments: int = 0
    unassigned_urgent_attacker_steps: int = 0
    target_changes: int = 0
    role_changes: int = 0
    target_dwell_steps: int = 0
    redundant_pursuit_time: float = 0.0
    support_duration: float = 0.0
    defender_idle_time: float = 0.0
    active_defender_time: float = 0.0
    samples: int = 0
    _previous_targets: NDArray[np.int32] | None = field(default=None, repr=False)
    _previous_roles: NDArray[np.int32] | None = field(default=None, repr=False)

    def observe(
        self,
        targets: NDArray[np.integer],
        roles: NDArray[np.integer],
        active_defenders: NDArray[np.bool_],
        urgent_attackers: NDArray[np.bool_],
        dt: float,
    ) -> None:
        """Observe one low-level step of stable-slot assignments."""
        target_values = np.asarray(targets, np.int32)
        role_values = np.asarray(roles, np.int32)
        active = np.asarray(active_defenders, bool)
        urgent = np.asarray(urgent_attackers, bool)
        assigned = target_values[active & (target_values >= 0)]
        counts = np.bincount(
            assigned,
            minlength=urgent.size,
        )
        duplicates = int(np.sum(np.maximum(counts - 1, 0)))
        self.duplicate_assignments += duplicates
        self.duplicate_assignment_steps += int(duplicates > 0)
        self.unassigned_urgent_attacker_steps += int(np.count_nonzero(urgent & (counts == 0)))
        self.redundant_pursuit_time += duplicates * dt
        self.support_duration += int(np.count_nonzero(active & (role_values == 2))) * dt
        idle = active & (target_values < 0)
        self.defender_idle_time += int(np.count_nonzero(idle)) * dt
        self.active_defender_time += int(np.count_nonzero(active)) * dt
        if self._previous_targets is not None:
            comparable = active & (self._previous_targets >= 0)
            self.target_changes += int(
                np.count_nonzero(comparable & (target_values != self._previous_targets))
            )
            self.target_dwell_steps += int(
                np.count_nonzero(active & (target_values == self._previous_targets))
            )
            self.role_changes += int(
                np.count_nonzero(active & (role_values != self._previous_roles))
            )
        self._previous_targets = target_values.copy()
        self._previous_roles = role_values.copy()
        self.samples += 1

    def to_dict(self, dt: float) -> dict[str, float | int]:
        """Return serializable option and resource diagnostics."""
        return {
            "duplicate_assignment_steps": self.duplicate_assignment_steps,
            "duplicate_assignments": self.duplicate_assignments,
            "unassigned_urgent_attacker_steps": self.unassigned_urgent_attacker_steps,
            "target_changes": self.target_changes,
            "role_changes": self.role_changes,
            "mean_target_dwell_time": self.target_dwell_steps * dt / max(self.target_changes, 1),
            "redundant_pursuit_time": self.redundant_pursuit_time,
            "support_duration": self.support_duration,
            "defender_idle_time": self.defender_idle_time,
            "active_defender_time": self.active_defender_time,
        }
