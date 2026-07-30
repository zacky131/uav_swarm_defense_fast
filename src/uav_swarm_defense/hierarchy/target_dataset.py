"""Torch access and episode-disjoint splitting for assignment demonstrations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from uav_swarm_defense.hierarchy.demonstrations import AssignmentDemonstrations


@dataclass(frozen=True)
class TargetExample:
    """One local target-allocation imitation example."""

    observation: Tensor
    target_mask: Tensor
    teacher_target: Tensor
    previous_target: Tensor
    assignment_age: Tensor


class TargetDataset(Dataset[TargetExample]):
    """Read-only indexed view over demonstration columns."""

    def __init__(
        self,
        demonstrations: AssignmentDemonstrations,
        indices: NDArray[np.int64] | None = None,
    ) -> None:
        demonstrations.validate()
        self.demonstrations = demonstrations
        self.indices = (
            np.arange(demonstrations.observations.shape[0], dtype=np.int64)
            if indices is None
            else np.asarray(indices, np.int64)
        )

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, index: int) -> TargetExample:
        row = int(self.indices[index])
        values = self.demonstrations
        return TargetExample(
            torch.from_numpy(values.observations[row]),
            torch.from_numpy(values.target_masks[row]),
            torch.tensor(values.teacher_targets[row], dtype=torch.long),
            torch.tensor(values.previous_targets[row], dtype=torch.long),
            torch.tensor(values.assignment_age[row], dtype=torch.float32),
        )


def episode_disjoint_split(
    demonstrations: AssignmentDemonstrations,
    validation_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Split complete episode seeds so validation cannot share trajectories."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation fraction must lie strictly between zero and one")
    episode_seeds = np.unique(demonstrations.episode_seeds)
    if episode_seeds.size < 2:
        raise ValueError("at least two episodes are required for a split")
    shuffled = np.random.default_rng(seed).permutation(episode_seeds)
    validation_count = max(1, round(validation_fraction * episode_seeds.size))
    validation_seeds = shuffled[:validation_count]
    validation = np.flatnonzero(np.isin(demonstrations.episode_seeds, validation_seeds)).astype(
        np.int64
    )
    training = np.flatnonzero(~np.isin(demonstrations.episode_seeds, validation_seeds)).astype(
        np.int64
    )
    return training, validation


def collate_target_examples(examples: list[TargetExample]) -> TargetExample:
    """Stack target examples without exposing additional dataset fields."""
    return TargetExample(
        torch.stack([value.observation for value in examples]),
        torch.stack([value.target_mask for value in examples]),
        torch.stack([value.teacher_target for value in examples]),
        torch.stack([value.previous_target for value in examples]),
        torch.stack([value.assignment_age for value in examples]),
    )
