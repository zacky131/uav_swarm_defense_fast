"""Masked rectangular Sinkhorn normalization with private dummy columns."""

from __future__ import annotations

import torch
from torch import Tensor


def masked_sinkhorn(
    scores: Tensor,
    mask: Tensor,
    real_target_count: int,
    *,
    temperature: float = 0.5,
    iterations: int = 30,
    log_domain: bool = True,
) -> Tensor:
    """Project active rows toward unit mass and real columns toward capacity one.

    Private dummy columns are exclusive in ``mask`` and have no shared column
    capacity. Rows containing only their private dummy become exactly one-hot.
    """
    if scores.shape != mask.shape or scores.ndim != 2:
        raise ValueError("Sinkhorn scores and mask must be equal rank-two matrices")
    if temperature <= 0 or iterations < 1:
        raise ValueError("temperature and iterations must be positive")
    valid_rows = mask.any(dim=-1)
    if not torch.all(valid_rows):
        raise ValueError("every row requires at least its private dummy")
    if log_domain:
        log_values = (scores / temperature).masked_fill(~mask, -torch.inf)
        for _ in range(iterations):
            log_values = log_values - torch.logsumexp(log_values, dim=-1, keepdim=True)
            if real_target_count:
                column_log_mass = torch.logsumexp(
                    log_values[:, :real_target_count],
                    dim=0,
                    keepdim=True,
                )
                excess = torch.clamp_min(column_log_mass, 0.0)
                log_values = torch.cat(
                    (
                        log_values[:, :real_target_count] - excess,
                        log_values[:, real_target_count:],
                    ),
                    dim=-1,
                )
        values = torch.exp(log_values).masked_fill(~mask, 0.0)
    else:
        shifted = scores / temperature
        shifted = shifted - torch.where(mask, shifted, -torch.inf).amax(
            dim=-1,
            keepdim=True,
        )
        values = torch.exp(shifted).masked_fill(~mask, 0.0)
        for _ in range(iterations):
            values = values / values.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            if real_target_count:
                column_mass = values[:, :real_target_count].sum(dim=0, keepdim=True)
                values = torch.cat(
                    (
                        values[:, :real_target_count] / column_mass.clamp_min(1.0),
                        values[:, real_target_count:],
                    ),
                    dim=-1,
                )
            values = values.masked_fill(~mask, 0.0)
    # Extra alternating projections make residuals negligible at evaluation.
    for _ in range(5):
        values = values / values.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        if real_target_count:
            real = values[:, :real_target_count]
            values = torch.cat(
                (
                    real / real.sum(dim=0, keepdim=True).clamp_min(1.0),
                    values[:, real_target_count:],
                ),
                dim=-1,
            )
    return values.masked_fill(~mask, 0.0)


def temperature_at_step(
    step: int,
    start: float,
    end: float,
    anneal_steps: int,
) -> float:
    """Linear high-to-low temperature schedule."""
    if start <= 0 or end <= 0 or anneal_steps < 1:
        raise ValueError("temperature schedule parameters must be positive")
    fraction = min(max(step, 0) / anneal_steps, 1.0)
    return start + fraction * (end - start)
