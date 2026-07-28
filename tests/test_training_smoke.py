"""Finite IPPO/MAPPO update and tiny end-to-end trainer tests."""

from pathlib import Path

import pytest
import torch

from uav_swarm_defense.algorithms.ippo import IPPO
from uav_swarm_defense.algorithms.mappo import MAPPO
from uav_swarm_defense.buffers.rollout_buffer import RolloutBuffer
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.learning.trainer import Trainer


def _filled_buffer(algorithm: IPPO, state_dim: int, ego_dim: int) -> RolloutBuffer:
    buffer = RolloutBuffer(2, 1, 2, 6, ego_dim, state_dim, 2)
    for _ in range(2):
        observations = torch.randn(1, 2, 6)
        states = torch.randn(1, state_dim)
        ego = observations[..., :ego_dim]
        active = torch.ones(1, 2)
        actions, log_probs, latent, values = algorithm.act(observations, states, ego, active)
        buffer.add(
            observations,
            ego,
            states,
            actions,
            latent,
            log_probs,
            values,
            torch.randn(1, 2),
            torch.zeros(1, 2),
            torch.zeros(1, 2),
            active,
        )
    buffer.finish(torch.zeros(1, 2), 0.99, 0.95, True)
    return buffer


@pytest.mark.parametrize("algorithm_name", ["ippo", "mappo"])
def test_complete_ppo_update_has_finite_losses(algorithm_name: str) -> None:
    config = TrainingConfig(
        algorithm=algorithm_name,
        num_envs=1,
        rollout_steps=2,
        num_minibatches=1,
        update_epochs=1,
        hidden_sizes=[8],
    )
    if algorithm_name == "ippo":
        algorithm: IPPO = IPPO(6, 2, config, torch.device("cpu"))
    else:
        algorithm = MAPPO(6, 2, 5, 2, config, torch.device("cpu"))
    metrics = algorithm.update(_filled_buffer(algorithm, 5, 2), 0)
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())


def test_tiny_end_to_end_training_creates_checkpoints(tmp_path: Path) -> None:
    config = TrainingConfig(
        algorithm="ippo",
        seed=2,
        total_environment_steps=2,
        num_envs=1,
        rollout_steps=2,
        num_minibatches=1,
        update_epochs=1,
        hidden_sizes=[8],
        evaluation_interval=2,
        evaluation_episodes=1,
        checkpoint_interval=2,
        run_root=str(tmp_path),
        tensorboard=False,
        device="cpu",
    )
    environment = load_config("configs/stage2/easy_motion.yaml")
    result = Trainer(config, environment, "tiny").train()
    assert result["global_step"] == 2
    assert (tmp_path / "tiny" / "checkpoints" / "latest.pt").exists()
    assert (tmp_path / "tiny" / "checkpoints" / "best.pt").exists()
