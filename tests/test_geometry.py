"""Geometry and angular convention tests."""

import numpy as np

from uav_swarm_defense.core.angles import relative_bearing, wrap_angle
from uav_swarm_defense.core.geometry import collision_pairs, pairwise_distances


def test_angle_wrapping_half_open_interval() -> None:
    values = wrap_angle(np.asarray([-3 * np.pi, -np.pi, np.pi, 3 * np.pi]))
    assert np.all(values >= -np.pi)
    assert np.all(values < np.pi)
    assert np.allclose(values, -np.pi)


def test_relative_bearing() -> None:
    assert np.isclose(relative_bearing(np.zeros(2), np.asarray([0.0, 1.0]), 0.0), np.pi / 2)


def test_pairwise_distances() -> None:
    result = pairwise_distances(np.asarray([[0.0, 0.0]]), np.asarray([[3.0, 4.0]]))
    assert result.shape == (1, 1)
    assert result[0, 0] == 5


def test_collision_pairs_not_double_counted() -> None:
    positions = np.asarray([[0.0, 0.0], [0.5, 0.0], [4.0, 0.0]])
    pairs = collision_pairs(positions, np.ones(3, bool), 0.5)
    assert pairs.tolist() == [[0, 1]]
