"""Conservative failure-aware partial repair for hard assignments."""

from __future__ import annotations

import torch
from torch import Tensor

from uav_swarm_defense.allocation.projection import hard_project
from uav_swarm_defense.allocation.schema import HardAssignment


def partial_repair(
    scores: Tensor,
    mask: Tensor,
    previous: Tensor,
    real_target_count: int,
    *,
    switching_penalty: float = 1.0,
) -> HardAssignment:
    """Preserve valid unaffected assignments and repair only invalid rows."""
    defenders = previous.numel()
    rows = torch.arange(defenders)
    valid_previous = (
        (previous >= 0)
        & (previous < real_target_count)
        & mask[rows, previous.clamp(0, max(real_target_count - 1, 0))]
    )
    locked_targets = set(previous[valid_previous].tolist())
    repair_mask = mask.clone()
    repair_scores = scores.clone()
    for defender in torch.nonzero(valid_previous).flatten().tolist():
        target = int(previous[defender])
        repair_mask[defender] = False
        repair_mask[defender, target] = True
    repair_rows = ~valid_previous
    for target in locked_targets:
        repair_mask[repair_rows, target] = False
    for defender in torch.nonzero(repair_rows).flatten().tolist():
        old = int(previous[defender])
        if 0 <= old < real_target_count and repair_mask[defender, old]:
            repair_scores[defender, old] += switching_penalty
    return hard_project(repair_scores, repair_mask, real_target_count)
