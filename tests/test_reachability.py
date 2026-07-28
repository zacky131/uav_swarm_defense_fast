"""Analytically understandable reachability cases."""

import numpy as np

from uav_swarm_defense.graph.reachability import (
    estimate_time_to_intercept,
    estimate_time_to_penetration,
)


def intercept(
    attacker_position: tuple[float, float],
    attacker_velocity: tuple[float, float],
    active: bool = True,
) -> float:
    return float(
        estimate_time_to_intercept(
            np.asarray([[0.0, 0.0]]),
            np.asarray([0.0]),
            np.asarray([active]),
            np.asarray([1.0]),
            np.asarray([attacker_position]),
            np.asarray([attacker_velocity]),
            5.0,
            1.0,
            1.0,
            0.0,
            120.0,
        )[0, 0]
    )


def test_stationary_attacker_directly_ahead() -> None:
    assert np.isclose(intercept((11, 0), (0, 0)), 2.0)


def test_attacker_moving_toward_defender_is_faster() -> None:
    assert intercept((11, 0), (-1, 0)) < 2.0


def test_attacker_moving_away_too_fast_is_impossible() -> None:
    assert intercept((11, 0), (6, 0)) == 120.0


def test_already_within_capture_radius() -> None:
    assert intercept((0.5, 0), (3, 0)) == 0


def test_inactive_defender_is_impossible() -> None:
    assert intercept((2, 0), (0, 0), active=False) == 120


def test_penetration_projection_cases() -> None:
    positions = np.asarray([[10, 0], [10, 0], [0, 0]], dtype=float)
    velocity = np.asarray([[-5, 0], [0, 4], [-2, 0]], dtype=float)
    assert np.allclose(estimate_time_to_penetration(positions, velocity, 0), [2, 120, 0])
