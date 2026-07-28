"""Deterministic minibatch index generation."""

from __future__ import annotations

import torch
from torch import Tensor


def shuffled_minibatches(valid_indices: Tensor, num_minibatches: int, seed: int) -> list[Tensor]:
    """Shuffle valid flat indexes reproducibly and split without dropping data."""
    if valid_indices.ndim != 1 or valid_indices.numel() == 0:
        raise ValueError("valid_indices must be a non-empty vector")
    if num_minibatches <= 0 or num_minibatches > valid_indices.numel():
        raise ValueError("num_minibatches must be within the valid sample count")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    order = torch.randperm(valid_indices.numel(), generator=generator)
    return list(torch.tensor_split(valid_indices[order], num_minibatches))
