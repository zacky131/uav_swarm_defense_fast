"""Permutation-invariant masked DeepSets actor encoder."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.graph_learning.local_entities import (
    structured_actor_batch_from_flat,
)
from uav_swarm_defense.networks.entity_encoders import EntityEncoder, finite_masked_mean


class DeepSetsActorEncoder(nn.Module):
    """Encode ego, teammate set, attacker set, and asset summary independently."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        embedding_dim: int = 64,
        activation: str = "tanh",
        orthogonal: bool = True,
    ) -> None:
        super().__init__()
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.output_dim = embedding_dim * 4
        self.ego_encoder = EntityEncoder(14, embedding_dim, activation, orthogonal)
        self.defender_encoder = EntityEncoder(12, embedding_dim, activation, orthogonal)
        self.attacker_encoder = EntityEncoder(14, embedding_dim, activation, orthogonal)
        self.asset_encoder = EntityEncoder(6, embedding_dim, activation, orthogonal)

    def forward(self, observations: Tensor) -> Tensor:
        """Return a permutation-invariant representation from local information."""
        batch = structured_actor_batch_from_flat(
            observations, self.max_defenders, self.max_attackers
        )
        defenders = self.defender_encoder(batch.defender_features, batch.defender_mask)
        attackers = self.attacker_encoder(batch.attacker_features, batch.attacker_mask)
        return nn.functional.tanh(
            nn.functional.layer_norm(
                torch.cat(
                    (
                        self.ego_encoder(batch.ego_features),
                        finite_masked_mean(defenders, batch.defender_mask),
                        finite_masked_mean(attackers, batch.attacker_mask),
                        self.asset_encoder(batch.asset_features),
                    ),
                    dim=-1,
                ),
                (self.output_dim,),
            )
        )
