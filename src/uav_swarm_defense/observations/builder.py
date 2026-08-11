"""Structured fixed-size partial observation builder."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.core.angles import wrap_angle
from uav_swarm_defense.core.normalization import clip_unit
from uav_swarm_defense.envs.sensing import SensingResult
from uav_swarm_defense.envs.state import EpisodeState
from uav_swarm_defense.graph.reachability import (
    estimate_time_to_intercept,
    estimate_time_to_penetration,
)
from uav_swarm_defense.observations.masks import target_action_mask


class ObservationBuilder:
    """Build local observations without exposing unseen ground truth."""

    def __init__(self, config: EnvironmentConfig) -> None:
        self.config = config
        self.diagonal = float(
            np.hypot(
                config.arena.x_max - config.arena.x_min,
                config.arena.y_max - config.arena.y_min,
            )
        )

    def build_all(
        self,
        state: EpisodeState,
        sensing: SensingResult,
        adjacency: NDArray[np.bool_],
    ) -> dict[str, dict[str, NDArray[np.float32] | NDArray[np.int8]]]:
        """Build observations keyed by every possible defender."""
        return {
            f"defender_{index}": self.build(index, state, sensing, adjacency)
            for index in range(self.config.defenders.max_count)
        }

    def build(
        self,
        index: int,
        state: EpisodeState,
        sensing: SensingResult,
        adjacency: NDArray[np.bool_],
    ) -> dict[str, NDArray[np.float32] | NDArray[np.int8]]:
        """Build one defender's structured float32 local observation."""
        config, defenders, attackers = self.config, state.defenders, state.attackers
        ego = np.zeros(14, np.float32)
        x_span = config.arena.x_max - config.arena.x_min
        y_span = config.arena.y_max - config.arena.y_min
        ego[0] = 2 * (defenders.positions[index, 0] - config.arena.x_min) / x_span - 1
        ego[1] = 2 * (defenders.positions[index, 1] - config.arena.y_min) / y_span - 1
        ego[2:4] = defenders.velocities[index] / config.defenders.max_speed
        ego[4:6] = np.sin(defenders.headings[index]), np.cos(defenders.headings[index])
        ego[6] = defenders.speeds[index] / config.defenders.max_speed
        ego[7] = defenders.energy[index] / config.defenders.initial_energy
        ego[8] = float(defenders.active_mask[index])
        ego[9] = abs(defenders.positions[index, 0] - config.arena.defense_line_x) / x_span
        ego[10] = 1.0 - state.current_step / config.simulation.max_steps
        ego[11] = float(defenders.active_mask[index])
        assigned = defenders.assigned_target[index]
        if not config.observation.strict_local_actor:
            ego[12] = float(assigned >= 0 and attackers.active_mask[assigned])
            ego[13] = defenders.role[index]

        defender_features = np.zeros((config.defenders.max_count, 12), np.float32)
        defender_mask = np.zeros(config.defenders.max_count, np.int8)
        rel = defenders.positions - defenders.positions[index]
        rel_vel = defenders.velocities - defenders.velocities[index]
        distance = np.linalg.norm(rel, axis=1)
        visible_defenders = (distance <= config.sensor.range) & defenders.alive_mask
        if not config.observation.strict_local_actor:
            visible_defenders |= (adjacency[index] | adjacency[:, index]) & defenders.alive_mask
        if not config.observation.include_ego_in_defenders:
            visible_defenders[index] = False
        locally_known_defenders = np.flatnonzero(visible_defenders)
        ego[11] = (
            float(defenders.active_mask[index])
            + float(np.sum(defenders.active_mask[locally_known_defenders]))
        ) / max(1 + locally_known_defenders.size, 1)
        for other in np.flatnonzero(visible_defenders):
            bearing = float(
                wrap_angle(np.arctan2(rel[other, 1], rel[other, 0]) - defenders.headings[index])
            )
            same = (
                not config.observation.strict_local_actor
                and assigned >= 0
                and assigned == defenders.assigned_target[other]
            )
            defender_features[other] = (
                rel[other, 0] / x_span,
                rel[other, 1] / y_span,
                rel_vel[other, 0] / config.defenders.max_speed,
                rel_vel[other, 1] / config.defenders.max_speed,
                distance[other] / self.diagonal,
                np.sin(bearing),
                np.cos(bearing),
                defenders.active_mask[other],
                defenders.energy[other] / config.defenders.initial_energy,
                (
                    False
                    if config.observation.strict_local_actor
                    else adjacency[index, other] or adjacency[other, index]
                ),
                same,
                max(0.0, 1.0 - distance[other] / (4 * config.defenders.collision_radius)),
            )
            defender_mask[other] = 1

        attacker_features = np.zeros((config.attackers.max_count, 14), np.float32)
        attacker_mask = sensing.visibility[index].astype(np.int8)
        visible_indexes = np.flatnonzero(sensing.visibility[index])
        for attacker in visible_indexes:
            relative = sensing.relative_position[index, attacker]
            velocity = sensing.relative_velocity[index, attacker]
            observed_position = defenders.positions[index] + relative
            observed_velocity = defenders.velocities[index] + velocity
            time_pen = estimate_time_to_penetration(
                observed_position[None, :],
                observed_velocity[None, :],
                config.arena.defense_line_x,
                config.graph.max_time,
            )[0]
            distance_value = float(np.linalg.norm(relative))
            bearing = float(
                wrap_angle(np.arctan2(relative[1], relative[0]) - defenders.headings[index])
            )
            intercept = estimate_time_to_intercept(
                defenders.positions[index : index + 1],
                defenders.headings[index : index + 1],
                defenders.active_mask[index : index + 1],
                defenders.energy[index : index + 1],
                observed_position[None, :],
                observed_velocity[None, :],
                config.defenders.max_speed,
                config.defenders.capture_radius,
                config.defenders.max_turn_rate,
                config.graph.turn_delay_weight,
                config.graph.max_time,
            )[0, 0]
            rho = time_pen - intercept
            attacker_features[attacker] = (
                relative[0] / x_span,
                relative[1] / y_span,
                velocity[0] / config.attackers.max_speed,
                velocity[1] / config.attackers.max_speed,
                distance_value / self.diagonal,
                np.sin(bearing),
                np.cos(bearing),
                time_pen / config.graph.max_time,
                1.0 - time_pen / config.graph.max_time,
                rho / config.graph.max_time,
                sensing.confidence[index, attacker],
                sensing.age[index, attacker] / max(config.sensor.max_track_age, 1),
                (
                    0.0
                    if config.observation.strict_local_actor
                    else attackers.group_id[attacker] / 10.0
                ),
                1.0,
            )
        active_count = int(visible_indexes.size)
        nearest_line = (
            np.min(
                np.abs(
                    defenders.positions[index, 0]
                    + sensing.relative_position[index, visible_indexes, 0]
                    - config.arena.defense_line_x
                )
            )
            if active_count
            else x_span
        )
        base = np.asarray(
            [
                active_count / config.attackers.max_count,
                state.next_spawn_index / config.attackers.episode_total,
                state.total_interceptions / config.attackers.episode_total,
                state.total_penetrations / config.attackers.episode_total,
                nearest_line / x_span,
                1.0 - state.current_step / config.simulation.max_steps,
            ],
            np.float32,
        )
        if config.observation.strict_local_actor:
            # Remove simulator-global mission counters while preserving sensed count,
            # locally inferred nearest-line distance, and fixed-horizon progress.
            base[1:4] = 0.0
        if not config.observation.reserve_base_summary and not defenders.active_mask[index]:
            base[:] = 0
        return {
            "ego": clip_unit(ego),
            "defenders": clip_unit(defender_features),
            "defender_mask": defender_mask,
            "attackers": clip_unit(attacker_features),
            "attacker_mask": attacker_mask,
            "target_action_mask": target_action_mask(attackers.active_mask),
            "base_summary": clip_unit(base),
        }
