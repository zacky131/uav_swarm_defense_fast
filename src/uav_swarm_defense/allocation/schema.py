"""Typed observable allocation state and hard matching outputs."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class ObservableDefenderSet:
    """Observable defender summaries and allocator availability."""

    features: Tensor
    active_mask: Tensor
    communication_mask: Tensor


@dataclass(frozen=True)
class ObservableThreatSet:
    """Deterministically fused stable-slot threat tracks."""

    features: Tensor
    valid_mask: Tensor
    source_mask: Tensor
    confidence: Tensor
    age: Tensor


@dataclass(frozen=True)
class ObservableAllocationState:
    """Centralized-observable state without simulator-truth fields."""

    defenders: ObservableDefenderSet
    threats: ObservableThreatSet
    previous_assignment: Tensor
    assignment_age: Tensor


@dataclass(frozen=True)
class HardAssignment:
    """One target or private dummy per defender."""

    targets: Tensor
    matrix: Tensor
    projection_cost: float
    soft_hard_disagreement: float
    duplicate_soft_preferences: int
    hard_target_coverage: int
