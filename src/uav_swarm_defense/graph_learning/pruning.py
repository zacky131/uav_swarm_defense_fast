"""Deterministic capacity-independent graph-edge pruning."""

from __future__ import annotations

import torch
from torch import Tensor


def deterministic_topk_mask(
    scores: Tensor,
    valid_mask: Tensor,
    top_k: int | None,
) -> Tensor:
    """Retain highest scores, breaking exact ties by lower entity slot."""
    if scores.shape != valid_mask.shape:
        raise ValueError("scores and valid mask must have identical shapes")
    if top_k is None or top_k >= scores.shape[-1]:
        return valid_mask.bool()
    if top_k <= 0:
        return torch.zeros_like(valid_mask, dtype=torch.bool)
    slots = torch.arange(scores.shape[-1], device=scores.device, dtype=torch.float64)
    adjusted = scores.to(torch.float64) - slots * torch.finfo(torch.float64).eps
    adjusted = adjusted.masked_fill(~valid_mask.bool(), float("-inf"))
    indexes = torch.topk(adjusted, k=top_k, dim=-1, largest=True, sorted=True).indices
    retained = torch.zeros_like(valid_mask, dtype=torch.bool)
    retained.scatter_(-1, indexes, True)
    return retained & valid_mask.bool()
