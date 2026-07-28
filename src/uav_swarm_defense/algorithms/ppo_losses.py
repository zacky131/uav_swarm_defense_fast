"""Masked PPO actor and value objectives."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PPOLosses:
    """PPO loss values and diagnostics."""

    policy_loss: Tensor
    value_loss: Tensor
    entropy: Tensor
    approx_kl: Tensor
    old_approx_kl: Tensor
    clip_fraction: Tensor


def masked_mean(values: Tensor, masks: Tensor) -> Tensor:
    """Average only active entries, failing on an empty batch."""
    selected = masks.bool()
    if not torch.any(selected):
        raise ValueError("PPO minibatch contains no active samples")
    return values[selected].mean()


def policy_loss(
    new_log_probs: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    active_masks: Tensor,
    clip_coefficient: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return clipped actor loss, KL diagnostics, and clip fraction."""
    log_ratio = new_log_probs - old_log_probs
    ratio = log_ratio.exp()
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - clip_coefficient, 1.0 + clip_coefficient) * advantages
    loss = -masked_mean(torch.minimum(unclipped, clipped), active_masks)
    approx_kl = masked_mean((ratio - 1.0) - log_ratio, active_masks)
    old_approx_kl = masked_mean(-log_ratio, active_masks)
    clip_fraction = masked_mean(((ratio - 1.0).abs() > clip_coefficient).float(), active_masks)
    return loss, approx_kl, old_approx_kl, clip_fraction


def clipped_value_loss(
    new_values: Tensor,
    old_values: Tensor,
    returns: Tensor,
    active_masks: Tensor,
    clip_coefficient: float | None,
) -> Tensor:
    """Return optional PPO-clipped squared value loss."""
    plain = (new_values - returns).square()
    if clip_coefficient is None:
        return 0.5 * masked_mean(plain, active_masks)
    clipped_values = old_values + (new_values - old_values).clamp(
        -clip_coefficient, clip_coefficient
    )
    clipped = (clipped_values - returns).square()
    return 0.5 * masked_mean(torch.maximum(plain, clipped), active_masks)


def explained_variance(predictions: Tensor, targets: Tensor) -> Tensor:
    """Return value-function explained variance."""
    variance = torch.var(targets, unbiased=False)
    if variance < 1e-8:
        return torch.zeros((), device=targets.device)
    return 1.0 - torch.var(targets - predictions, unbiased=False) / variance
