"""Serializable episode metrics and inexpensive accumulator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from uav_swarm_defense.envs.communication import CommunicationStats
from uav_swarm_defense.envs.state import EpisodeState


@dataclass
class EpisodeMetrics:
    """Mission, resource, coordination, communication, safety, and timing metrics."""

    total_attackers_scheduled: int = 0
    total_attackers_spawned: int = 0
    interceptions: int = 0
    penetrations: int = 0
    episode_duration: float = 0.0
    max_simultaneous_attackers: int = 0
    active_defender_time: float = 0.0
    peak_active_defenders: int = 0
    total_distance_traveled: float = 0.0
    total_energy_consumed: float = 0.0
    interception_time_sum: float = 0.0
    minimum_defender_separation: float = float("inf")
    redundant_pursuit_time: float = 0.0
    activation_events: int = 0
    reserve_return_events: int = 0
    target_assignment_conflicts: int = 0
    target_switch_count: int = 0
    unique_collision_events: int = 0
    collision_pair_steps: int = 0
    collision_contact_time_seconds: float = 0.0
    episodes_with_collision: int = 0
    boundary_entry_events: int = 0
    boundary_violation_steps: int = 0
    boundary_contact_time_seconds: float = 0.0
    collision_count: int = 0
    boundary_violations: int = 0
    energy_exhaustion_events: int = 0
    interceptions_by_defender: list[int] = field(default_factory=list)
    support_events_by_defender: list[int] = field(default_factory=list)
    coalition_capture_count: int = 0
    graph_edge_density_sum: float = 0.0
    graph_samples: int = 0
    step_time_sum: float = 0.0
    maximum_step_time: float = 0.0
    step_samples: int = 0

    def to_dict(self, communication: CommunicationStats | None = None) -> dict[str, Any]:
        """Return finite JSON-serializable raw and derived metrics."""
        values: dict[str, Any] = asdict(self)
        scheduled = max(self.total_attackers_scheduled, 1)
        steps = max(self.step_samples, 1)
        defender_capacity = max(len(self.interceptions_by_defender), 1)
        pair_capacity = max(defender_capacity * (defender_capacity - 1) // 2, 1)
        values.update(
            {
                "interception_rate": self.interceptions / scheduled,
                "perfect_defense": self.penetrations == 0
                and self.interceptions == self.total_attackers_scheduled,
                "mean_active_defenders": self.active_defender_time
                / max(self.episode_duration, 1e-8),
                "mean_graph_edge_density": self.graph_edge_density_sum / max(self.graph_samples, 1),
                "mean_environment_step_time": self.step_time_sum / steps,
                "mean_interception_time": self.interception_time_sum / max(self.interceptions, 1),
                "minimum_defender_defender_separation": (
                    self.minimum_defender_separation
                    if np.isfinite(self.minimum_defender_separation)
                    else 0.0
                ),
                "collision_contact_fraction": self.collision_contact_time_seconds
                / max(self.episode_duration * pair_capacity, 1e-8),
                "boundary_contact_fraction": self.boundary_contact_time_seconds
                / max(self.episode_duration * defender_capacity, 1e-8),
                "collision_count_semantics": "defender-pair contact steps (deprecated alias)",
                "boundary_violations_semantics": (
                    "defender boundary-contact steps (deprecated alias)"
                ),
            }
        )
        values["minimum_defender_separation"] = values["minimum_defender_defender_separation"]
        if communication is not None:
            values.update(
                {
                    "messages_attempted": communication.attempted,
                    "messages_delivered": communication.delivered,
                    "messages_dropped": communication.dropped,
                    "communication_delivery_ratio": communication.delivered
                    / max(communication.attempted, 1),
                    "transmitted_float_count": communication.floats_transmitted,
                    "mean_communication_degree": communication.degree_sum
                    / max(communication.samples, 1),
                }
            )
        return values

    def observe_step(
        self,
        dt: float,
        active_defenders: int,
        active_attackers: int,
        distance: float,
        energy: float,
        minimum_defender_separation: float | None = None,
    ) -> None:
        """Accumulate continuous resource and concurrency values."""
        self.episode_duration += dt
        self.active_defender_time += active_defenders * dt
        self.peak_active_defenders = max(self.peak_active_defenders, active_defenders)
        self.max_simultaneous_attackers = max(self.max_simultaneous_attackers, active_attackers)
        self.total_distance_traveled += float(distance)
        self.total_energy_consumed += float(energy)
        if minimum_defender_separation is not None:
            self.minimum_defender_separation = min(
                self.minimum_defender_separation, minimum_defender_separation
            )


def count_target_conflicts(state: EpisodeState) -> int:
    """Count duplicate valid targets among active defenders only."""
    defenders, attackers = state.defenders, state.attackers
    assigned = defenders.assigned_target
    valid_slot = (assigned >= 0) & (assigned < attackers.active_mask.size)
    valid = defenders.active_mask & defenders.alive_mask & valid_slot
    safe_targets = assigned[valid]
    if safe_targets.size == 0:
        return 0
    active_target = attackers.active_mask[safe_targets]
    targets = safe_targets[active_target]
    if targets.size == 0:
        return 0
    _unique, counts = np.unique(targets, return_counts=True)
    return int(np.sum(np.maximum(counts - 1, 0)))
