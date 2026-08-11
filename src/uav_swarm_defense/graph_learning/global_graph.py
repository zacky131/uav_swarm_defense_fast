"""Centralized graph construction reserved for the training-time critic."""

from __future__ import annotations

import torch
from torch import Tensor

from uav_swarm_defense.graph_learning.schema import GlobalCriticGraphBatch


def global_critic_graph_from_state(
    states: Tensor,
    max_defenders: int,
    max_attackers: int,
) -> GlobalCriticGraphBatch:
    """Parse global CTDE state into masked entities and defender-attacker relations."""
    expected = max_defenders * 10 + max_attackers * 10 + 8
    if states.shape[-1] != expected:
        raise ValueError(f"global state has {states.shape[-1]} features, expected {expected}")
    defender_end = max_defenders * 10
    attacker_end = defender_end + max_attackers * 10
    defenders = states[..., :defender_end].reshape(*states.shape[:-1], max_defenders, 10)
    attackers = states[..., defender_end:attacker_end].reshape(
        *states.shape[:-1], max_attackers, 10
    )
    asset = states[..., attacker_end:]
    defender_mask = (defenders[..., 8] > 0.5) & (defenders[..., 9] > 0.5)
    attacker_mask = attackers[..., 7] > 0.5
    relative_position = attackers[..., None, :, 0:2] - defenders[..., :, None, 0:2]
    relative_velocity = attackers[..., None, :, 2:4] - defenders[..., :, None, 2:4]
    distance = torch.linalg.vector_norm(relative_position, dim=-1, keepdim=True)
    da_features = torch.cat((relative_position, relative_velocity, distance), dim=-1)
    da_mask = defender_mask[..., :, None] & attacker_mask[..., None, :]
    return GlobalCriticGraphBatch(
        defenders,
        defender_mask,
        attackers,
        attacker_mask,
        asset,
        {"defender_attacker": da_features},
        {"defender_attacker": da_mask},
    )
