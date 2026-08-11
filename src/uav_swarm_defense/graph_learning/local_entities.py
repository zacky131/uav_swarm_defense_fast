"""Convert only flattened local observations into masked actor entities."""

from __future__ import annotations

import torch
from torch import Tensor

from uav_swarm_defense.graph_learning.schema import StructuredActorBatch


def structured_actor_batch_from_flat(
    observations: Tensor,
    max_defenders: int,
    max_attackers: int,
) -> StructuredActorBatch:
    """Parse the documented local layout without accessing environment state."""
    if observations.ndim != 2:
        raise ValueError("structured actor observations must have shape [batch, features]")
    expected = 14 + max_defenders * 12 + max_defenders + max_attackers * 14 + max_attackers + 6
    if observations.shape[-1] != expected:
        raise ValueError(
            f"flat structured observation has {observations.shape[-1]} features, expected {expected}"
        )
    offset = 0
    ego = observations[:, offset : offset + 14]
    offset += 14
    defenders = observations[:, offset : offset + max_defenders * 12].reshape(-1, max_defenders, 12)
    offset += max_defenders * 12
    defender_mask = observations[:, offset : offset + max_defenders] > 0.5
    offset += max_defenders
    attackers = observations[:, offset : offset + max_attackers * 14].reshape(-1, max_attackers, 14)
    offset += max_attackers * 14
    attacker_mask = observations[:, offset : offset + max_attackers] > 0.5
    offset += max_attackers
    asset = observations[:, offset : offset + 6]
    return StructuredActorBatch(
        ego,
        defenders,
        defender_mask,
        attackers,
        attacker_mask,
        asset,
    )


def masked_values(values: Tensor, mask: Tensor) -> Tensor:
    """Zero masked slots so arbitrary hidden values cannot affect downstream actors."""
    return torch.where(mask.unsqueeze(-1), values, torch.zeros_like(values))
