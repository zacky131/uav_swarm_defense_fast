"""Option-interval reward accumulation and GAE."""

from __future__ import annotations

import torch
from torch import Tensor


def discounted_option_reward(
    rewards: Tensor,
    gamma: float,
    valid_steps: Tensor | None = None,
) -> Tensor:
    """Aggregate low-level rewards over ``[K, ...]`` with exact discounting."""
    if rewards.ndim < 1:
        raise ValueError("low-level rewards require an option-time dimension")
    weights = torch.pow(
        torch.as_tensor(gamma, dtype=rewards.dtype, device=rewards.device),
        torch.arange(rewards.shape[0], dtype=rewards.dtype, device=rewards.device),
    )
    view = (rewards.shape[0],) + (1,) * (rewards.ndim - 1)
    values = rewards
    if valid_steps is not None:
        if valid_steps.shape != rewards.shape:
            raise ValueError("valid step mask must match low-level rewards")
        values = values * valid_steps
    return (values * weights.reshape(view)).sum(dim=0)


def compute_option_gae(
    rewards: Tensor,
    values: Tensor,
    terminations: Tensor,
    truncations: Tensor,
    active_masks: Tensor,
    durations: Tensor,
    final_values: Tensor,
    gamma: float,
    gae_lambda: float,
    truncation_values: Tensor | None = None,
    normalize: bool = False,
) -> tuple[Tensor, Tensor]:
    """Compute GAE where each transition spans a variable option duration."""
    if not (
        rewards.shape
        == values.shape
        == terminations.shape
        == truncations.shape
        == active_masks.shape
        == durations.shape
    ):
        raise ValueError("option GAE inputs must share shape [O, E, N]")
    if torch.any(durations < 1):
        raise ValueError("option durations must be positive")
    advantages = torch.zeros_like(rewards)
    next_advantage = torch.zeros_like(final_values)
    for option in range(rewards.shape[0] - 1, -1, -1):
        ordinary_next = final_values if option == rewards.shape[0] - 1 else values[option + 1]
        if truncation_values is not None:
            next_value = torch.where(
                truncations[option].bool(),
                truncation_values[option],
                ordinary_next,
            )
        else:
            next_value = ordinary_next
        discount = torch.pow(
            torch.as_tensor(gamma, dtype=rewards.dtype, device=rewards.device),
            durations[option],
        )
        trace_discount = torch.pow(
            torch.as_tensor(
                gamma * gae_lambda,
                dtype=rewards.dtype,
                device=rewards.device,
            ),
            durations[option],
        )
        bootstrap = 1.0 - terminations[option]
        delta = rewards[option] + discount * bootstrap * next_value - values[option]
        trace = 1.0 - torch.maximum(terminations[option], truncations[option])
        next_advantage = (delta + trace_discount * trace * next_advantage) * active_masks[option]
        advantages[option] = next_advantage
    returns = (advantages + values) * active_masks
    if normalize:
        selected = active_masks.bool()
        valid = advantages[selected]
        if valid.numel() > 1:
            advantages[selected] = (valid - valid.mean()) / (valid.std(unbiased=False) + 1e-8)
    return advantages, returns
