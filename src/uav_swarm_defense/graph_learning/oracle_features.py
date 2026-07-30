"""Truth-derived reachability injection for the isolated Stage 4.2 diagnostic."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.graph.reachability import reachability_margin

if TYPE_CHECKING:
    from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
    from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def inject_oracle_reachability_features(
    flattened: NDArray[np.float32],
    env: UAVSwarmDefenseParallelEnv,
    adapter: ObservationAdapter,
) -> NDArray[np.float32]:
    """Replace only visible-track analytical slots with simulator-truth values.

    Geometry, visibility masks, track confidence, and track age are untouched.
    Consequently the diagnostic isolates analytical reachability accuracy
    without granting actor access to hidden attackers or arbitrary global state.
    """
    layout = adapter.layout
    expected = (env.config.defenders.max_count, layout.flat_dim)
    if flattened.shape != expected:
        raise ValueError(
            f"oracle diagnostic observation has {flattened.shape}, expected {expected}"
        )
    attacker_shape = layout.attacker_entity_shape
    if attacker_shape != (env.config.attackers.max_count, 14):
        raise ValueError(f"unsupported attacker feature layout: {attacker_shape}")
    state = env._state
    penetration, interception, margin = reachability_margin(
        state.defenders.positions,
        state.defenders.headings,
        state.defenders.active_mask,
        state.defenders.energy,
        state.attackers.positions,
        state.attackers.velocities,
        env.config.arena.defense_line_x,
        env.config.defenders.max_speed,
        env.config.defenders.capture_radius,
        env.config.defenders.max_turn_rate,
        env.config.graph.turn_delay_weight,
        env.config.graph.max_time,
    )
    result = flattened.copy()
    attacker_offset = (
        layout.ego_dim + int(np.prod(layout.defender_entity_shape)) + layout.defender_mask_dim
    )
    attacker_size = int(np.prod(attacker_shape))
    mask_offset = attacker_offset + attacker_size
    features = result[:, attacker_offset:mask_offset].reshape(
        env.config.defenders.max_count,
        env.config.attackers.max_count,
        14,
    )
    masks = (
        result[
            :,
            mask_offset : mask_offset + env.config.attackers.max_count,
        ]
        > 0.5
    )
    scale = env.config.graph.max_time
    oracle = (
        np.stack(
            (
                np.broadcast_to(penetration[None, :], interception.shape),
                interception,
                margin,
            ),
            axis=-1,
        )
        / scale
    )
    features[..., 7:10] = np.where(
        masks[..., None],
        np.clip(oracle, -1.0, 1.0),
        features[..., 7:10],
    )
    return result
