"""Attacker strategy dispatch and bounded-turn kinematics."""

from __future__ import annotations

import numpy as np

from uav_swarm_defense.attackers.registry import create_attacker_strategy
from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.core.angles import wrap_angle
from uav_swarm_defense.core.enums import AttackerStrategyId
from uav_swarm_defense.core.types import WorldView
from uav_swarm_defense.envs.state import EpisodeState

STRATEGY_NAMES = {
    int(AttackerStrategyId.DIRECT): "direct",
    int(AttackerStrategyId.REACTIVE): "reactive",
    int(AttackerStrategyId.APOLLONIUS_APPROX): "apollonius_approx",
    int(AttackerStrategyId.COORDINATED_SPLIT): "coordinated_split",
}


def update_attackers(state: EpisodeState, config: EnvironmentConfig) -> None:
    """Advance every active attacker with a strategy and bounded angular rate."""
    attackers, defenders = state.attackers, state.defenders
    world = WorldView(
        defenders.positions,
        defenders.active_mask,
        attackers.positions,
        attackers.velocities,
        attackers.headings,
        attackers.group_id,
        config.arena.defense_line_x,
        config.arena.y_min,
        config.arena.y_max,
    )
    for strategy_id, name in STRATEGY_NAMES.items():
        indexes = np.flatnonzero(attackers.active_mask & (attackers.strategy_id == strategy_id))
        if not indexes.size:
            continue
        desired = create_attacker_strategy(name, config.attackers).desired_headings(world, indexes)
        error = wrap_angle(desired - attackers.headings[indexes])
        max_delta = config.attackers.max_turn_rate * config.simulation.dt
        attackers.headings[indexes] = wrap_angle(
            attackers.headings[indexes] + np.clip(error, -max_delta, max_delta)
        )
        attackers.velocities[indexes, 0] = attackers.speeds[indexes] * np.cos(
            attackers.headings[indexes]
        )
        attackers.velocities[indexes, 1] = attackers.speeds[indexes] * np.sin(
            attackers.headings[indexes]
        )
        attackers.positions[indexes] += attackers.velocities[indexes] * config.simulation.dt
        attackers.positions[indexes, 1] = np.clip(
            attackers.positions[indexes, 1], config.arena.y_min, config.arena.y_max
        )
