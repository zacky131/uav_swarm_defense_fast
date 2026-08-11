"""Auditable target curriculum, teacher mixing, and dwell controls."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def target_curriculum_masks(
    visible_attackers: NDArray[np.bool_],
    active_defenders: NDArray[np.bool_],
    *,
    allow_no_target_with_visible: bool,
) -> NDArray[np.bool_]:
    """Mask hidden targets and control no-target without hidden actor features."""
    visible = np.asarray(visible_attackers, bool)
    active = np.asarray(active_defenders, bool)
    if visible.ndim != 2 or active.shape != visible.shape[:1]:
        raise ValueError("target curriculum mask shapes are inconsistent")
    result = np.zeros((visible.shape[0], visible.shape[1] + 1), bool)
    result[:, :-1] = visible & active[:, None]
    has_visible = result[:, :-1].any(axis=-1)
    result[:, -1] = ~active | ~has_visible | allow_no_target_with_visible
    return result


def mix_teacher_targets(
    policy_targets: NDArray[np.integer],
    teacher_targets: NDArray[np.integer],
    teacher_probability: float,
    rng: np.random.Generator,
    active_defenders: NDArray[np.bool_],
) -> tuple[NDArray[np.int32], NDArray[np.int8]]:
    """Mix decisions per active defender and record exact provenance."""
    if not 0.0 <= teacher_probability <= 1.0:
        raise ValueError("teacher probability must lie within [0, 1]")
    policy = np.asarray(policy_targets, np.int32)
    teacher = np.asarray(teacher_targets, np.int32)
    active = np.asarray(active_defenders, bool)
    if policy.shape != teacher.shape or active.shape != policy.shape:
        raise ValueError("teacher mixing arrays must share shape")
    use_teacher = (rng.random(policy.shape) < teacher_probability) & active
    selected = np.where(use_teacher, teacher, policy).astype(np.int32)
    provenance = use_teacher.astype(np.int8)
    return selected, provenance


def enforce_minimum_dwell(
    proposed: NDArray[np.integer],
    previous: NDArray[np.integer],
    dwell_steps: NDArray[np.integer],
    target_masks: NDArray[np.bool_],
    minimum_dwell_steps: int,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Hold a still-valid target until dwell expires, then update counters."""
    selected = np.asarray(proposed, np.int32).copy()
    old = np.asarray(previous, np.int32)
    dwell = np.asarray(dwell_steps, np.int32)
    masks = np.asarray(target_masks, bool)
    if selected.shape != old.shape or dwell.shape != old.shape:
        raise ValueError("dwell arrays must share shape")
    if masks.ndim != 2 or masks.shape[0] != old.size:
        raise ValueError("target masks must have one row per defender")
    if not np.all(masks.any(axis=-1)):
        raise ValueError("every defender needs one valid target action")
    rows = np.arange(old.size)
    safe_old = old.clip(0, masks.shape[1] - 1)
    old_valid = (old >= 0) & (old < masks.shape[1]) & masks[rows, safe_old]
    locked = old_valid & (dwell < minimum_dwell_steps)
    selected[locked] = old[locked]
    safe_selected = selected.clip(0, masks.shape[1] - 1)
    proposed_valid = (selected >= 0) & (selected < masks.shape[1]) & masks[rows, safe_selected]
    selected[~proposed_valid] = masks[~proposed_valid].argmax(axis=-1)
    changed = selected != old
    updated_dwell = np.where(changed, 0, dwell).astype(np.int32)
    return selected, updated_dwell
