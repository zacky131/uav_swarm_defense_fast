"""Masked hard one-to-one projection with private defender dummies."""

from __future__ import annotations

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from uav_swarm_defense.allocation.schema import (
    HardAssignment,
    ObservableAllocationState,
)


def allocation_mask(state: ObservableAllocationState) -> Tensor:
    """Return real-target and private-dummy feasibility."""
    defenders = state.defenders.active_mask.numel()
    available = state.defenders.active_mask.bool() & state.defenders.communication_mask.bool()
    real = (
        available[:, None]
        & state.threats.valid_mask.bool()[None, :]
        & state.threats.source_mask.bool().T
    )
    dummy = torch.zeros(defenders, defenders, dtype=torch.bool)
    dummy[torch.arange(defenders), torch.arange(defenders)] = True
    return torch.cat((real, dummy), dim=-1)


def hard_project(
    scores: Tensor,
    mask: Tensor,
    real_target_count: int,
    *,
    soft_assignment: Tensor | None = None,
) -> HardAssignment:
    """Project scores into a feasible rectangular Hungarian assignment."""
    if scores.ndim != 2 or scores.shape != mask.shape:
        raise ValueError("scores and assignment mask must share matrix shape")
    defenders, columns = scores.shape
    if columns != real_target_count + defenders:
        raise ValueError("matching needs one private dummy per defender")
    if not torch.all(mask.bool().any(dim=-1)):
        raise ValueError("each defender row needs one feasible action")
    finite_scores = torch.where(
        mask.bool(),
        scores,
        torch.full_like(scores, -1e9),
    )
    rows, chosen = linear_sum_assignment(-finite_scores.detach().cpu().numpy())
    matrix = torch.zeros_like(mask, dtype=torch.bool)
    matrix[torch.from_numpy(rows), torch.from_numpy(chosen)] = True
    if not torch.all(mask[matrix]):
        raise RuntimeError("Hungarian projection selected an invalid edge")
    targets = torch.full((defenders,), -1, dtype=torch.long)
    for row, column in zip(rows, chosen, strict=True):
        if column < real_target_count:
            targets[row] = int(column)
        elif column != real_target_count + row:
            raise RuntimeError("projection selected another defender's dummy")
    soft_hard = 0.0
    duplicate_preferences = 0
    if soft_assignment is not None:
        if soft_assignment.shape != scores.shape:
            raise ValueError("soft assignment shape mismatch")
        preferences = soft_assignment.argmax(dim=-1)
        real = preferences[preferences < real_target_count]
        if real.numel():
            counts = torch.bincount(real, minlength=real_target_count)
            duplicate_preferences = int(torch.clamp(counts - 1, min=0).sum())
        soft_hard = float((preferences != matrix.float().argmax(dim=-1)).float().mean())
    return HardAssignment(
        targets=targets,
        matrix=matrix,
        projection_cost=float(-finite_scores[matrix].sum().detach().cpu()),
        soft_hard_disagreement=soft_hard,
        duplicate_soft_preferences=duplicate_preferences,
        hard_target_coverage=int(torch.unique(targets[targets >= 0]).numel()),
    )
