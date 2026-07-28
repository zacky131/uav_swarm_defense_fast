"""Deterministic checkpoint evaluation regression."""

from pathlib import Path

import torch

from uav_swarm_defense.algorithms.ippo import IPPO
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.learned_policy import evaluate_algorithm
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def test_repeated_deterministic_evaluation_is_exact() -> None:
    environment = load_config(Path("configs/stage2/easy_motion.yaml"))
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    config = TrainingConfig(
        algorithm="ippo",
        num_envs=1,
        rollout_steps=2,
        num_minibatches=1,
        hidden_sizes=[8],
    )
    algorithm = IPPO(adapter.flat_dim, 2, config, torch.device("cpu"))
    first = evaluate_algorithm(algorithm, environment, [21, 22], torch.device("cpu"))
    second = evaluate_algorithm(algorithm, environment, [21, 22], torch.device("cpu"))
    assert first == second
