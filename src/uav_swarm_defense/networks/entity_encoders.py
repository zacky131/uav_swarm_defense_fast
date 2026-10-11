"""Shared entity encoders and finite masked reductions."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.networks.mlp import build_mlp


def finite_masked_mean(values: Tensor, mask: Tensor, dimension: int = -2) -> Tensor:
    """Mean over valid entities, returning zero for empty sets."""
    weights = mask.to(values.dtype).unsqueeze(-1)
    return (values * weights).sum(dim=dimension) / weights.sum(dim=dimension).clamp_min(1.0)


def finite_masked_sum(values: Tensor, mask: Tensor, dimension: int = -2) -> Tensor:
    """Sum over valid entities, returning zero for empty sets."""
    return (values * mask.to(values.dtype).unsqueeze(-1)).sum(dim=dimension)


def finite_masked_max(values: Tensor, mask: Tensor, dimension: int = -2) -> Tensor:
    """Elementwise maximum over valid entities, returning zero for empty sets."""
    valid = mask.bool().unsqueeze(-1)
    filled = values.masked_fill(~valid, float("-inf")).amax(dim=dimension)
    return torch.where(valid.any(dim=dimension), filled, torch.zeros_like(filled))


def masked_aggregate(values: Tensor, mask: Tensor, aggregation: str, dimension: int = -2) -> Tensor:
    """Aggregate valid entity messages with the configured permutation-invariant rule."""
    if aggregation == "masked_mean":
        return finite_masked_mean(values, mask, dimension)
    if aggregation == "masked_sum":
        return finite_masked_sum(values, mask, dimension)
    if aggregation == "masked_max":
        return finite_masked_max(values, mask, dimension)
    raise ValueError(f"unknown graph aggregation {aggregation!r}")


class EntityEncoder(nn.Module):
    """Capacity-independent shared MLP for one entity type."""

    def __init__(
        self,
        input_dim: int,
        embedding_dim: int,
        activation: str,
        orthogonal: bool,
    ) -> None:
        super().__init__()
        self.network = build_mlp(
            input_dim,
            [embedding_dim],
            embedding_dim,
            activation,
            1.0,
            orthogonal,
        )

    def forward(self, values: Tensor, mask: Tensor | None = None) -> Tensor:
        """Encode slots and explicitly zero masked outputs."""
        encoded = self.network(values)
        if mask is not None:
            encoded = torch.where(mask.unsqueeze(-1), encoded, torch.zeros_like(encoded))
        return encoded
