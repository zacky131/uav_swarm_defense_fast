"""Local target-option value function using only actor-available entities."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.graph_learning.local_entities import (
    structured_actor_batch_from_flat,
)
from uav_swarm_defense.networks.entity_encoders import (
    EntityEncoder,
    finite_masked_mean,
)
from uav_swarm_defense.networks.mlp import build_mlp


class TargetValueCritic(nn.Module):
    """Capacity-compatible local value baseline for target-only PPO."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        embedding_dim: int = 64,
    ) -> None:
        super().__init__()
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.ego_encoder = EntityEncoder(14, embedding_dim, "tanh", True)
        self.defender_encoder = EntityEncoder(12, embedding_dim, "tanh", True)
        self.attacker_encoder = EntityEncoder(14, embedding_dim, "tanh", True)
        self.value_head = build_mlp(
            3 * embedding_dim + 2,
            [128, 128],
            1,
            "tanh",
            1.0,
            True,
        )

    def forward(
        self,
        observations: Tensor,
        previous_targets: Tensor,
        assignment_age: Tensor,
    ) -> Tensor:
        """Estimate value from local observations and assignment history."""
        structured = structured_actor_batch_from_flat(
            observations,
            self.max_defenders,
            self.max_attackers,
        )
        ego = self.ego_encoder(structured.ego_features)
        defenders = finite_masked_mean(
            self.defender_encoder(
                structured.defender_features,
                structured.defender_mask.bool(),
            ),
            structured.defender_mask.bool(),
        )
        attackers = finite_masked_mean(
            self.attacker_encoder(
                structured.attacker_features,
                structured.attacker_mask.bool(),
            ),
            structured.attacker_mask.bool(),
        )
        previous_none = (previous_targets == self.max_attackers).to(observations.dtype)
        features = torch.cat(
            (ego, defenders, attackers, previous_none[:, None], assignment_age[:, None]),
            dim=-1,
        )
        return self.value_head(features).squeeze(-1)
