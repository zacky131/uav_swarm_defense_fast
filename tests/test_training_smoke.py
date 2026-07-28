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


def _write_seed_partitions(tmp_path: Path) -> tuple[str, str]:
    validation = tmp_path / "validation.json"
    final_test = tmp_path / "test.json"
    validation.write_text("[101, 102, 103]", encoding="utf-8")
    final_test.write_text("[201, 202, 203]", encoding="utf-8")
    return str(validation), str(final_test)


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


def test_ppo_update_requests_fresh_current_policy_entropy(monkeypatch) -> None:
    config = TrainingConfig(
        algorithm="ippo",
        num_envs=1,
        rollout_steps=2,
        num_minibatches=1,
        update_epochs=1,
        hidden_sizes=[8],
    )
    algorithm = IPPO(6, 2, config, torch.device("cpu"))
    calls = 0
    original = algorithm.actor.current_policy_entropy

    def counted_entropy(observations):
        nonlocal calls
        calls += 1
        return original(observations)

    monkeypatch.setattr(algorithm.actor, "current_policy_entropy", counted_entropy)
    algorithm.update(_filled_buffer(algorithm, 5, 2), 0)
    assert calls == 1


def test_tiny_end_to_end_training_creates_checkpoints(tmp_path: Path) -> None:
    validation_seeds, test_seeds = _write_seed_partitions(tmp_path)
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
        validation_seed_file=validation_seeds,
        final_test_seed_file=test_seeds,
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
    assert (tmp_path / "tiny" / "checkpoints" / "best_mission.pt").exists()
    assert (tmp_path / "tiny" / "checkpoints" / "best_interception.pt").exists()


def test_existing_run_directory_is_rejected(tmp_path: Path) -> None:
    validation_seeds, test_seeds = _write_seed_partitions(tmp_path)
    config = TrainingConfig(
        algorithm="ippo",
        total_environment_steps=1,
        num_envs=1,
        rollout_steps=1,
        num_minibatches=1,
        update_epochs=1,
        hidden_sizes=[8],
        evaluation_interval=1,
        evaluation_episodes=1,
        validation_seed_file=validation_seeds,
        final_test_seed_file=test_seeds,
        checkpoint_interval=1,
        run_root=str(tmp_path),
        tensorboard=False,
        device="cpu",
    )
    environment = load_config("configs/stage2/easy_motion.yaml")
    Trainer(config, environment, "safe").train()
    with pytest.raises(FileExistsError, match="already contains artifacts"):
        Trainer(config, environment, "safe")
