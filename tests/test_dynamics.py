"""Constrained defender dynamics."""

import numpy as np

from uav_swarm_defense.config.models import ArenaConfig, DefenderConfig
from uav_swarm_defense.envs.dynamics import update_defenders
from uav_swarm_defense.envs.state import DefenderState


def make_state() -> DefenderState:
    state = DefenderState.allocate(2)
    state.active_mask[0] = True
    state.energy[:] = 1.0
    state.speeds[0] = 7.9
    return state


def test_speed_and_acceleration_constraints() -> None:
    state = make_state()
    update_defenders(
        state, np.asarray([[1, 0], [1, 1]], np.float32), DefenderConfig(), ArenaConfig(), 1
    )
    assert state.speeds[0] == 8
    assert state.speeds[1] == 0


def test_turn_rate_constraint_and_wrapping() -> None:
    state = make_state()
    update_defenders(
        state, np.asarray([[0, 1], [0, 0]], np.float32), DefenderConfig(), ArenaConfig(), 0.2
    )
    assert np.isclose(state.headings[0], 0.24)
    assert -np.pi <= state.headings[0] < np.pi


def test_energy_nonnegative() -> None:
    state = make_state()
    state.energy[0] = 1e-8
    update_defenders(
        state, np.asarray([[1, 0], [0, 0]], np.float32), DefenderConfig(), ArenaConfig(), 100
    )
    assert state.energy[0] == 0
    assert not state.active_mask[0]


def test_inactive_defender_does_not_move() -> None:
    state = make_state()
    before = state.positions[1].copy()
    update_defenders(state, np.ones((2, 2), np.float32), DefenderConfig(), ArenaConfig(), 1)
    assert np.array_equal(state.positions[1], before)
