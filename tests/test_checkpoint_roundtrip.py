"""Checkpoint architecture and deterministic actor round-trip."""

from pathlib import Path

import torch

from uav_swarm_defense.algorithms.ippo import IPPO
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.learning.checkpointing import make_checkpoint, save_checkpoint
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def test_checkpoint_roundtrip_exact_actor_output(tmp_path: Path) -> None:
    environment = load_config("configs/stage2/easy_motion.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    config = TrainingConfig(
        algorithm="ippo",
        num_envs=1,
        rollout_steps=2,
        num_minibatches=1,
        hidden_sizes=[16],
    )
    original = IPPO(adapter.flat_dim, 2, config, torch.device("cpu"))
    observations = torch.randn(5, adapter.flat_dim)
    expected = original.actor.deterministic(observations)
    checkpoint = make_checkpoint(original, 17, config, environment, adapter.layout.to_dict(), 0.5)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, checkpoint)
    restored, metadata = restore_algorithm(path, torch.device("cpu"))
    actual = restored.actor.deterministic(observations)
    assert metadata["global_step"] == 17
    assert torch.equal(expected, actual)
