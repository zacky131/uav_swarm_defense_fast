"""Reproducible local-observation assignment demonstrations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class AssignmentDemonstrations:
    """Columnar high-level decisions with no hidden actor feature columns."""

    observations: NDArray[np.float32]
    target_masks: NDArray[np.bool_]
    teacher_targets: NDArray[np.int64]
    previous_targets: NDArray[np.int64]
    assignment_age: NDArray[np.float32]
    teacher_costs: NDArray[np.float32]
    episode_seeds: NDArray[np.int64]
    scenario_ids: NDArray[np.str_]
    defender_ids: NDArray[np.int64]

    def validate(self) -> None:
        """Require aligned, finite columns and valid masked labels."""
        rows = self.observations.shape[0]
        arrays = (
            self.target_masks,
            self.teacher_targets,
            self.previous_targets,
            self.assignment_age,
            self.teacher_costs,
            self.episode_seeds,
            self.scenario_ids,
            self.defender_ids,
        )
        if any(value.shape[0] != rows for value in arrays):
            raise ValueError("demonstration columns must have the same row count")
        if self.target_masks.shape != self.teacher_costs.shape:
            raise ValueError("target masks and teacher costs must share shape")
        if not np.isfinite(self.observations).all() or not np.isfinite(
            self.teacher_costs
        ).all():
            raise ValueError("demonstration features and costs must be finite")
        selected = self.target_masks[
            np.arange(rows),
            self.teacher_targets,
        ]
        if not np.all(selected):
            raise ValueError("every teacher label must be valid under its actor mask")

    def digest(self) -> str:
        """Return a deterministic content digest independent of NPZ metadata."""
        digest = hashlib.sha256()
        for value in (
            self.observations,
            self.target_masks,
            self.teacher_targets,
            self.previous_targets,
            self.assignment_age,
            self.teacher_costs,
            self.episode_seeds,
            self.scenario_ids,
            self.defender_ids,
        ):
            contiguous = np.ascontiguousarray(value)
            digest.update(str(contiguous.dtype).encode())
            digest.update(json.dumps(contiguous.shape).encode())
            digest.update(contiguous.tobytes())
        return digest.hexdigest()

    def save(self, path: str | Path) -> None:
        """Validate and save a compressed NPZ dataset."""
        self.validate()
        np.savez_compressed(
            Path(path),
            observations=self.observations,
            target_masks=self.target_masks,
            teacher_targets=self.teacher_targets,
            previous_targets=self.previous_targets,
            assignment_age=self.assignment_age,
            teacher_costs=self.teacher_costs,
            episode_seeds=self.episode_seeds,
            scenario_ids=self.scenario_ids,
            defender_ids=self.defender_ids,
        )

    @classmethod
    def load(cls, path: str | Path) -> AssignmentDemonstrations:
        """Load and validate a dataset without pickle."""
        with np.load(Path(path), allow_pickle=False) as values:
            result = cls(
                observations=values["observations"],
                target_masks=values["target_masks"],
                teacher_targets=values["teacher_targets"],
                previous_targets=values["previous_targets"],
                assignment_age=values["assignment_age"],
                teacher_costs=values["teacher_costs"],
                episode_seeds=values["episode_seeds"],
                scenario_ids=values["scenario_ids"],
                defender_ids=values["defender_ids"],
            )
        result.validate()
        return result
