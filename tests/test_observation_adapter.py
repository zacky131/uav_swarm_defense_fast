"""Observation adapter layout and batching tests."""

from pathlib import Path

import numpy as np
import pytest

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def test_observation_adapter_exact_layout_and_batch() -> None:
    config = load_config(Path("configs/stage2/easy_motion.yaml"))
    env = UAVSwarmDefenseParallelEnv(config)
    observations, _ = env.reset(seed=7)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    assert adapter.layout.order == (
        "ego",
        "defenders",
        "defender_mask",
        "attackers",
        "attacker_mask",
        "base_summary",
    )
    assert adapter.flat_dim == 106
    flat = adapter.flatten_agents(observations, env.possible_agents)
    batched = adapter.flatten_environments([observations, observations], env.possible_agents)
    assert flat.shape == (2, 106)
    assert batched.shape == (2, 2, 106)
    assert flat.dtype == np.float32


def test_observation_adapter_rejects_nan_and_shape() -> None:
    config = load_config(Path("configs/stage2/easy_motion.yaml"))
    env = UAVSwarmDefenseParallelEnv(config)
    observations, _ = env.reset(seed=7)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    broken = dict(observations["defender_0"])
    broken["ego"] = broken["ego"].copy()
    broken["ego"][0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        adapter.flatten(broken)
    broken["ego"] = np.zeros(2)
    with pytest.raises(ValueError, match="shape"):
        adapter.flatten(broken)


def test_fixed_layout_curriculum_is_transfer_compatible() -> None:
    curriculum = UAVSwarmDefenseParallelEnv(
        load_config("configs/stage2/fixed_layout_curriculum.yaml")
    )
    fixed_team = UAVSwarmDefenseParallelEnv(
        load_config("configs/stage2/fixed_team_multi_wave.yaml")
    )
    curriculum_layout = ObservationAdapter(
        curriculum.observation_space(curriculum.possible_agents[0])
    ).layout
    fixed_layout = ObservationAdapter(
        fixed_team.observation_space(fixed_team.possible_agents[0])
    ).layout
    assert curriculum_layout == fixed_layout
    assert curriculum.state().shape == fixed_team.state().shape
