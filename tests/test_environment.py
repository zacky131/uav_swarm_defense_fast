"""Parallel environment integration, events, determinism, spaces, and termination."""

from __future__ import annotations

import json

import numpy as np
import pytest

from uav_swarm_defense.actions.parser import parse_actions
from uav_swarm_defense.envs.events import process_events
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv


def zero_actions(env: UAVSwarmDefenseParallelEnv) -> dict[str, np.ndarray]:
    return {agent: np.zeros(2, np.float32) for agent in env.agents}


def test_observations_and_actions_inside_spaces(easy_config: object) -> None:
    env = UAVSwarmDefenseParallelEnv(easy_config)
    observations, _ = env.reset(seed=2)
    for agent in env.agents:
        assert env.observation_space(agent).contains(observations[agent])
        assert env.action_space(agent).contains(np.zeros(2, np.float32))


def test_reset_and_state_determinism(easy_config: object) -> None:
    env = UAVSwarmDefenseParallelEnv(easy_config)
    first, _ = env.reset(seed=2)
    first_state = env.state()
    second, _ = env.reset(seed=2)
    assert np.array_equal(first_state, env.state())
    assert all(np.array_equal(first[a]["ego"], second[a]["ego"]) for a in env.agents)


def test_action_parser_rejects_nan(easy_config: object) -> None:
    env = UAVSwarmDefenseParallelEnv(easy_config)
    env.reset()
    actions = zero_actions(env)
    actions["defender_0"][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        parse_actions(actions, env.agents, env.config, env._state)


def test_capture_and_penetration_are_exclusive(easy_config: object) -> None:
    env = UAVSwarmDefenseParallelEnv(easy_config)
    env.reset()
    state = env._state
    state.attackers.active_mask[0] = True
    state.defenders.positions[0, 0] = env.config.arena.defense_line_x
    state.attackers.positions[0] = state.defenders.positions[0]
    captured, penetrated, _ = process_events(
        state,
        env.config.defenders.capture_radius,
        env.config.defenders.collision_radius,
        env.config.arena.defense_line_x,
    )
    assert captured.tolist() == [0]
    assert penetrated.size == 0


def test_penetration_removes_attacker(easy_config: object) -> None:
    env = UAVSwarmDefenseParallelEnv(easy_config)
    env.reset()
    state = env._state
    state.defenders.active_mask[:] = False
    state.attackers.active_mask[0] = True
    state.defenders.positions[0, 0] = env.config.arena.defense_line_x
    state.attackers.positions[0, 0] = -0.1
    _, penetrated, _ = process_events(state, 1.0, 0.5, 0.0)
    assert penetrated.tolist() == [0]
    assert not state.attackers.active_mask[0]


def test_truncation_exactly_at_max_steps(easy_config: object) -> None:
    config = easy_config.model_copy(deep=True)
    config.simulation.max_steps = 2
    env = UAVSwarmDefenseParallelEnv(config)
    env.reset()
    env.step(zero_actions(env))
    _, _, _, truncations, _ = env.step(zero_actions(env))
    assert all(truncations.values())
    assert not env.agents


def test_metrics_serialize_to_json(easy_config: object) -> None:
    env = UAVSwarmDefenseParallelEnv(easy_config)
    env.reset()
    env.step(zero_actions(env))
    json.dumps(env.get_metrics(), allow_nan=False)


def test_thousand_random_steps_are_finite(easy_config: object) -> None:
    env = UAVSwarmDefenseParallelEnv(easy_config)
    _observations, _ = env.reset(seed=8)
    rng = np.random.default_rng(8)
    completed = 0
    while completed < 1000:
        if not env.agents:
            _observations, _ = env.reset(seed=8 + completed)
        actions = {agent: rng.uniform(-1, 1, 2).astype(np.float32) for agent in env.agents}
        _observations, rewards, _, _, _ = env.step(actions)
        assert all(np.isfinite(value) for value in rewards.values())
        assert np.isfinite(env.state()).all()
        completed += 1
