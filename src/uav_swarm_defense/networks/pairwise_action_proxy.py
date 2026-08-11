"""CASEC-inspired continuous-action probes and pairwise payoff proxy."""

from __future__ import annotations

import itertools

import torch
from torch import Tensor, nn

from uav_swarm_defense.networks.mlp import build_mlp


def normalized_action_probes(action_dim: int, *, device: torch.device | None = None) -> Tensor:
    """Create zero, axial, and normalized diagonal continuous-action probes."""
    if action_dim < 1:
        raise ValueError("action_dim must be positive")
    probes = [torch.zeros(action_dim, device=device)]
    for dimension in range(action_dim):
        for sign in (-1.0, 1.0):
            probe = torch.zeros(action_dim, device=device)
            probe[dimension] = sign
            probes.append(probe)
    if action_dim > 1:
        scale = action_dim**-0.5
        probes.extend(
            torch.tensor(signs, dtype=torch.float32, device=device) * scale
            for signs in itertools.product((-1.0, 1.0), repeat=action_dim)
        )
    return torch.unique(torch.stack(probes), dim=0)


class PairwiseActionProxy(nn.Module):
    """Shared scalar action proxy evaluated on one relation embedding."""

    def __init__(
        self,
        pair_dim: int,
        action_dim: int,
        activation: str,
        orthogonal: bool,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.network = build_mlp(
            pair_dim + action_dim,
            [pair_dim],
            1,
            activation,
            1.0,
            orthogonal,
        )
        self.register_buffer("action_probes", normalized_action_probes(action_dim))

    def forward(self, pairs: Tensor, actions: Tensor) -> Tensor:
        actions = actions.expand(*pairs.shape[:-1], self.action_dim)
        return self.network(torch.cat((pairs, actions), dim=-1)).squeeze(-1)

    def importance(self, pairs: Tensor) -> Tensor:
        """Return population variance of proxy values over fixed action probes."""
        probes_buffer = self.get_buffer("action_probes")
        pair_probes = pairs.unsqueeze(-2).expand(*pairs.shape[:-1], len(probes_buffer), -1)
        probes = probes_buffer.view(*((1,) * (pairs.ndim - 1)), len(probes_buffer), -1)
        values = self.forward(pair_probes, probes)
        return values.var(dim=-1, unbiased=False)


def topk_importance_mask(scores: Tensor, mask: Tensor, k: int) -> Tensor:
    """Select exactly min(k, valid) entries with stable slot-index tie breaking."""
    slots = torch.arange(scores.shape[-1], device=scores.device, dtype=torch.float64)
    adjusted = scores.to(torch.float64) - slots * torch.finfo(torch.float64).eps
    adjusted = adjusted.masked_fill(~mask, float("-inf"))
    count = min(k, scores.shape[-1])
    indexes = adjusted.topk(count, dim=-1).indices
    selected = torch.zeros_like(mask, dtype=torch.bool)
    selected.scatter_(-1, indexes, True)
    return selected & mask
