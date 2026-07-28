"""Generalized Advantage Estimation with time-limit bootstrapping."""

from __future__ import annotations

import torch
from torch import Tensor


def compute_gae(
    rewards: Tensor,
    values: Tensor,
    terminations: Tensor,
    truncations: Tensor,
    active_masks: Tensor,
    final_values: Tensor,
    gamma: float,
    gae_lambda: float,
    truncation_values: Tensor | None = None,
    normalize: bool = False,
) -> tuple[Tensor, Tensor]:
    """Compute vectorized GAE over ``[T, E, N]``.

    True terminations use zero bootstrap. Time-limit truncations use
    ``truncation_values[t]`` when provided, while both kinds of episode
    boundary stop the recursive GAE trace to prevent reset-episode leakage.
    """
    if not (
        rewards.shape
        == values.shape
        == terminations.shape
        == truncations.shape
        == active_masks.shape
    ):
        raise ValueError("GAE inputs must share shape [T, E, N]")
    advantages = torch.zeros_like(rewards)
    next_advantage = torch.zeros_like(final_values)
    steps = rewards.shape[0]
    for step in range(steps - 1, -1, -1):
        ordinary_next = final_values if step == steps - 1 else values[step + 1]
        if truncation_values is not None:
            next_value = torch.where(
                truncations[step].bool(), truncation_values[step], ordinary_next
            )
        else:
            next_value = ordinary_next
        bootstrap_mask = 1.0 - terminations[step]
        delta = rewards[step] + gamma * bootstrap_mask * next_value - values[step]
        trace_mask = 1.0 - torch.maximum(terminations[step], truncations[step])
        next_advantage = delta + gamma * gae_lambda * trace_mask * next_advantage
        next_advantage = next_advantage * active_masks[step]
        advantages[step] = next_advantage
    returns = (advantages + values) * active_masks
    if normalize:
        selected = active_masks.bool()
        valid = advantages[selected]
        if valid.numel() > 1:
            advantages[selected] = (valid - valid.mean()) / (valid.std(unbiased=False) + 1e-8)
    return advantages, returns
