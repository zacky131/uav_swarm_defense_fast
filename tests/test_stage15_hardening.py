"""Regression tests for the Stage 1.5 environment hardening pass."""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest

from uav_swarm_defense.actions.parser import ParsedActions
from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.events import process_events
from uav_swarm_defense.envs.metrics import count_target_conflicts
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph.reachability import estimate_time_to_intercept


def _intercept(
    distance: float,
    attacker_speed: float,
    capture_radius: float,
    *,
    active: bool = True,
    energy: float = 1.0,
    defender_speed: float = 5.0,
) -> float:
    return float(
        estimate_time_to_intercept(
            np.asarray([[0.0, 0.0]]),
            np.asarray([0.0]),
            np.asarray([active]),
            np.asarray([energy]),
            np.asarray([[distance, 0.0]]),
            np.asarray([[attacker_speed, 0.0]]),
            defender_speed,
            capture_radius,
            1.0,
            0.0,
            120.0,
        )[0, 0]
    )


@pytest.mark.parametrize(
    ("distance", "attacker_speed", "radius", "expected"),
    [
        (10.0, 0.0, 0.0, 2.0),
        (10.0, 0.0, 2.0, 1.6),
        (10.0, -1.0, 1.0, 1.5),
        (10.0, 2.0, 1.0, 3.0),
        (10.0, 5.0, 1.0, 120.0),
        (0.5, 10.0, 1.0, 0.0),
    ],
)
def test_capture_radius_quadratic_cases(
    distance: float, attacker_speed: float, radius: float, expected: float
) -> None:
    assert np.isclose(_intercept(distance, attacker_speed, radius), expected)


def test_larger_capture_radius_never_increases_time() -> None:
    times = [_intercept(15.0, -0.5, radius) for radius in (0.0, 1.0, 3.0)]
    assert times[0] >= times[1] >= times[2]


def test_reachability_masks_and_near_linear_cases() -> None:
    assert _intercept(10.0, 0.0, 1.0, active=False) == 120.0
    assert _intercept(10.0, 0.0, 1.0, energy=0.0) == 120.0
    assert np.isclose(_intercept(10.0, -5.0, 1.0), 0.9)
    tangent = estimate_time_to_intercept(
        np.asarray([[0.0, 0.0]]),
        np.asarray([0.0]),
        np.asarray([True]),
        np.asarray([1.0]),
        np.asarray([[10.0, 1.0]]),
        np.asarray([[-1.0, 0.0]]),
        0.0,
        1.0,
        1.0,
        0.0,
        120.0,
    )
    assert np.isfinite(tangent).all()
    assert np.isclose(tangent[0, 0], 10.0)


def _deployment_env(
    easy_config: EnvironmentConfig, delay: int, energy: float = 1.0
) -> UAVSwarmDefenseParallelEnv:
    config = easy_config.model_copy(deep=True)
    config.defenders.initial_active_count = 0
    config.defenders.activation_delay_steps = delay
    config.defenders.initial_energy = energy
    config.defenders.activation_energy_cost = 0.25
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        config.action.profile = "hybrid"
    env = UAVSwarmDefenseParallelEnv(config)
    env.reset(seed=1)
    return env


def _deployment(count: int, first_command: int) -> ParsedActions:
    commands = np.zeros(count, np.int32)
    commands[0] = first_command
    return ParsedActions(
        motion=np.zeros((count, 2), np.float32),
        deployment=commands,
        target=np.full(count, -1, np.int32),
        role=np.full(count, -1, np.int32),
        corrected=np.zeros(count, bool),
    )


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_activation_delay_exact_complete_transitions(
    easy_config: EnvironmentConfig, delay: int
) -> None:
    env = _deployment_env(easy_config, delay)
    count = len(env.possible_agents)
    env._apply_deployment(_deployment(count, 1))
    assert bool(env._state.defenders.active_mask[0]) is (delay == 0)
    for _ in range(delay):
        env._apply_deployment(_deployment(count, 1))
        assert not env._state.defenders.active_mask[0]
    if delay:
        env._apply_deployment(_deployment(count, 0))
        assert env._state.defenders.active_mask[0]
    assert env._metrics.activation_events == 1
    assert np.isclose(env._state.defenders.energy[0], 0.75)


def test_activation_rechecks_energy_and_repeated_requests_do_not_reset(
    easy_config: EnvironmentConfig,
) -> None:
    env = _deployment_env(easy_config, 1)
    count = len(env.possible_agents)
    env._apply_deployment(_deployment(count, 1))
    assert env._state.defenders.activation_timer[0] == 2
    env._apply_deployment(_deployment(count, 1))
    assert env._state.defenders.activation_timer[0] == 1
    env._state.defenders.energy[0] = 0.1
    env._apply_deployment(_deployment(count, 0))
    assert not env._state.defenders.active_mask[0]
    assert env._metrics.activation_events == 0
    assert env._state.defenders.energy[0] == pytest.approx(0.1)


def test_event_attribution_and_deterministic_tie_break(
    easy_config: EnvironmentConfig,
) -> None:
    env = UAVSwarmDefenseParallelEnv(easy_config)
    env.reset(seed=3)
    state = env._state
    state.defenders.positions[:] = [[0.0, -0.5], [0.0, 0.5]]
    state.attackers.positions[0] = [0.0, 0.0]
    state.attackers.active_mask[:] = False
    state.attackers.active_mask[0] = True
    result = process_events(state, 1.0, 0.1, -2.0, 2.0)
    assert result.captured_attacker_indices.tolist() == [0]
    assert result.capturing_defender_indices.tolist() == [0]
    assert result.capture_supporters[0].tolist() == [0, 1]
    assert result.coalition_supporters[0].tolist() == [0, 1]


def test_target_conflicts_exclude_inactive_resolved_and_invalid(
    easy_config: EnvironmentConfig,
) -> None:
    env = UAVSwarmDefenseParallelEnv(easy_config)
    env.reset(seed=4)
    state = env._state
    state.attackers.active_mask[:] = False
    state.attackers.active_mask[0] = True
    state.defenders.assigned_target[:] = 0
    assert count_target_conflicts(state) == 1
    state.defenders.active_mask[1] = False
    assert count_target_conflicts(state) == 0
    state.defenders.active_mask[1] = True
    state.attackers.active_mask[0] = False
    assert count_target_conflicts(state) == 0
    state.defenders.assigned_target[:] = -1
    assert count_target_conflicts(state) == 0
    state.defenders.assigned_target[:] = easy_config.attackers.max_count + 5
    assert count_target_conflicts(state) == 0


def test_initial_scenario_snapshot_is_immutable(easy_config: EnvironmentConfig) -> None:
    env = UAVSwarmDefenseParallelEnv(easy_config)
    env.reset(seed=5)
    initial = copy.deepcopy(env.export_scenario()["initial_state"])
    for _ in range(3):
        env.step({agent: np.asarray([0.5, -0.25], np.float32) for agent in env.agents})
    exported = env.export_scenario()
    assert exported["initial_state"] == initial
    assert exported["current_state"]["current_step"] == 3
