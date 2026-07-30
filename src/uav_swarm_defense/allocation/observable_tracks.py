"""Deterministic fusion of only communicated local threat tracks."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from uav_swarm_defense.allocation.schema import (
    ObservableAllocationState,
    ObservableDefenderSet,
    ObservableThreatSet,
)
from uav_swarm_defense.config.models import EnvironmentConfig


def fuse_observable_tracks(
    observations: dict[str, dict[str, Any]],
    agents: list[str],
    config: EnvironmentConfig,
    *,
    communication_mask: NDArray[np.bool_] | None = None,
    previous_assignment: NDArray[np.integer] | None = None,
    assignment_age: NDArray[np.floating] | None = None,
) -> ObservableAllocationState:
    """Merge stable-slot tracks without consulting environment state."""
    defenders = config.defenders.max_count
    threats = config.attackers.max_count
    if len(agents) != defenders:
        raise ValueError("agent count must match defender capacity")
    ego = np.stack([np.asarray(observations[agent]["ego"], np.float32) for agent in agents])
    summaries = np.stack(
        [np.asarray(observations[agent]["base_summary"], np.float32) for agent in agents]
    )
    active = ego[:, 8] > 0.5
    communicating = (
        np.ones(defenders, bool)
        if communication_mask is None
        else np.asarray(communication_mask, bool)
    )
    if communicating.shape != (defenders,):
        raise ValueError("communication mask must have one entry per defender")
    communicating &= active
    source_mask = np.zeros((threats, defenders), bool)
    source_features = np.zeros((defenders, threats, 8), np.float32)
    source_confidence = np.zeros((defenders, threats), np.float32)
    source_age = np.ones((defenders, threats), np.float32)
    for defender, agent in enumerate(agents):
        local_mask = np.asarray(observations[agent]["attacker_mask"], bool)
        if local_mask.shape != (threats,):
            raise ValueError("attacker mask capacity mismatch")
        usable = local_mask & communicating[defender]
        source_mask[:, defender] = usable
        local = np.asarray(observations[agent]["attackers"], np.float32)
        if local.shape != (threats, 14):
            raise ValueError("attacker feature capacity mismatch")
        # Convert ego-relative features into a shared normalized arena frame.
        source_features[defender, :, 0] = ego[defender, 0] + 2.0 * local[:, 0]
        source_features[defender, :, 1] = ego[defender, 1] + 2.0 * local[:, 1]
        source_features[defender, :, 2:4] = (
            ego[defender, 2:4] * config.defenders.max_speed
            + local[:, 2:4] * config.attackers.max_speed
        ) / config.attackers.max_speed
        source_features[defender, :, 4] = np.clip(local[:, 8], 0.0, 1.0)
        source_features[defender, :, 5] = np.clip(local[:, 7], 0.0, 1.0)
        source_features[defender, :, 6] = np.clip(local[:, 10], 0.0, 1.0)
        source_features[defender, :, 7] = np.clip(local[:, 11], 0.0, 1.0)
        source_confidence[defender] = np.where(
            usable,
            np.clip(local[:, 10], 0.0, 1.0),
            0.0,
        )
        source_age[defender] = np.where(
            usable,
            np.clip(local[:, 11], 0.0, 1.0),
            1.0,
        )
    weights = source_confidence.T
    weight_sum = weights.sum(axis=1, keepdims=True)
    valid = source_mask.any(axis=1)
    fused = (source_features.transpose(1, 0, 2) * weights[:, :, None]).sum(axis=1) / np.maximum(
        weight_sum, 1e-8
    )
    confidence = 1.0 - np.prod(1.0 - weights, axis=1)
    confidence = np.where(valid, np.clip(confidence, 0.0, 1.0), 0.0)
    age = np.where(
        valid,
        np.min(np.where(source_mask, source_age.T, 1.0), axis=1),
        1.0,
    )
    fused[:, 6] = confidence
    fused[:, 7] = age
    fused[~valid] = 0.0
    previous = (
        np.full(defenders, -1, np.int64)
        if previous_assignment is None
        else np.asarray(previous_assignment, np.int64)
    )
    ages = (
        np.zeros(defenders, np.float32)
        if assignment_age is None
        else np.asarray(assignment_age, np.float32)
    )
    if previous.shape != (defenders,) or ages.shape != (defenders,):
        raise ValueError("assignment history must match defender capacity")
    return ObservableAllocationState(
        defenders=ObservableDefenderSet(
            features=torch.from_numpy(np.concatenate((ego, summaries), axis=-1)),
            active_mask=torch.from_numpy(active),
            communication_mask=torch.from_numpy(communicating),
        ),
        threats=ObservableThreatSet(
            features=torch.from_numpy(fused.astype(np.float32)),
            valid_mask=torch.from_numpy(valid),
            source_mask=torch.from_numpy(source_mask),
            confidence=torch.from_numpy(confidence.astype(np.float32)),
            age=torch.from_numpy(age.astype(np.float32)),
        ),
        previous_assignment=torch.from_numpy(previous),
        assignment_age=torch.from_numpy(ages),
    )
