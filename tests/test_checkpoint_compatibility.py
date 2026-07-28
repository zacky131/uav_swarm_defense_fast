"""Full checkpoint layout and action compatibility checks."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from uav_swarm_defense.algorithms.ippo import IPPO
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.learning.checkpointing import make_checkpoint
from uav_swarm_defense.learning.compatibility import validate_checkpoint_environment
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def test_full_layout_is_checked_even_when_flat_dimension_matches() -> None:
    environment = load_config("configs/stage2/easy_motion.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    config = TrainingConfig(
        algorithm="ippo",
        num_envs=1,
        rollout_steps=1,
        num_minibatches=1,
        hidden_sizes=[8],
    )
    algorithm = IPPO(adapter.flat_dim, 2, config, torch.device("cpu"))
    checkpoint = make_checkpoint(algorithm, 1, config, environment, adapter.layout.to_dict(), 0.0)
    validate_checkpoint_environment(
        checkpoint,
        environment,
        adapter,
        env.action_space(env.possible_agents[0]),
    )
    incompatible = deepcopy(checkpoint)
    incompatible["observation_layout"]["order"] = list(
        reversed(incompatible["observation_layout"]["order"])
    )
    assert (
        incompatible["observation_layout"]["flat_dim"]
        == checkpoint["observation_layout"]["flat_dim"]
    )
    with pytest.raises(ValueError, match="layout is checkpoint-incompatible"):
        validate_checkpoint_environment(
            incompatible,
            environment,
            adapter,
            env.action_space(env.possible_agents[0]),
        )
