"""Environment-level invariants against hidden global actor information."""

from __future__ import annotations

import numpy as np

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.envs.sensing import SensingResult
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def _hidden_sensing(env: UAVSwarmDefenseParallelEnv) -> SensingResult:
    defenders = env.config.defenders.max_count
    attackers = env.config.attackers.max_count
    return SensingResult(
        np.zeros((defenders, attackers), bool),
        np.zeros((defenders, attackers, 2), np.float32),
        np.zeros((defenders, attackers, 2), np.float32),
        np.zeros((defenders, attackers), np.float32),
        np.zeros((defenders, attackers), np.float32),
    )


def test_hidden_attacker_global_state_cannot_change_local_actor_input() -> None:
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    env.reset(seed=12)
    sensing = _hidden_sensing(env)
    adjacency = np.zeros((4, 4), bool)
    before = env._observation_builder.build(0, env._state, sensing, adjacency)
    env._state.attackers.positions[0] = (99.0, -39.0)
    env._state.attackers.velocities[0] = (-5.0, 4.0)
    env._state.attackers.active_mask[0] = ~env._state.attackers.active_mask[0]
    after = env._observation_builder.build(0, env._state, sensing, adjacency)
    adapter = ObservationAdapter(env.observation_space("defender_0"))
    assert np.array_equal(adapter.flatten(before), adapter.flatten(after))
    env.close()


def test_hidden_or_packet_dropped_teammate_cannot_change_local_actor_input() -> None:
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    env.reset(seed=13)
    sensing = _hidden_sensing(env)
    adjacency = np.zeros((4, 4), bool)
    env._state.defenders.positions[1] = (
        environment.arena.x_max,
        environment.arena.y_max,
    )
    before = env._observation_builder.build(0, env._state, sensing, adjacency)
    env._state.defenders.positions[1] = (
        environment.arena.x_max,
        environment.arena.y_min,
    )
    env._state.defenders.velocities[1] = (-7.0, 2.0)
    env._state.defenders.energy[1] = 0.01
    env._state.defenders.active_mask[1] = False
    after = env._observation_builder.build(0, env._state, sensing, adjacency)
    adapter = ObservationAdapter(env.observation_space("defender_0"))
    assert np.array_equal(adapter.flatten(before), adapter.flatten(after))
    env.close()
