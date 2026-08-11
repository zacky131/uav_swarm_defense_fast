"""Deterministic hierarchy statistics tests."""

from __future__ import annotations

import numpy as np
import pytest

from uav_swarm_defense.evaluation.hierarchy_statistics import (
    descriptive_statistics,
    paired_differences,
)


def test_descriptive_statistics_are_deterministic() -> None:
    values = np.asarray([0.8, 0.9, 1.0])
    first = descriptive_statistics(values, bootstrap_samples=1000, seed=2)
    second = descriptive_statistics(values, bootstrap_samples=1000, seed=2)
    assert first == second
    assert first.mean == pytest.approx(0.9)
    assert first.median == pytest.approx(0.9)
    assert first.interquartile_range == pytest.approx(0.1)


def test_paired_difference_direction_is_candidate_minus_baseline() -> None:
    result = paired_differences(
        np.asarray([0.9, 0.8]),
        np.asarray([1.0, 0.7]),
    )
    assert result.tolist() == pytest.approx([0.1, -0.1])
