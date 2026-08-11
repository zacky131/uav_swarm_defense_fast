"""Curriculum initialization is distinct from resume and resets training state."""

import csv
import json
from pathlib import Path

import pytest
import torch

import uav_swarm_defense.learning.trainer as trainer_module
from uav_swarm_defense.algorithms.ippo import IPPO
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.learning.checkpointing import make_checkpoint, save_checkpoint
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.trainer import (
    Trainer,
    constrained_selection_rank,
    validation_mission_score,
)
from uav_swarm_defense.learning.transfer import initialize_algorithm, sha256_file


def _algorithm(hidden_sizes: list[int] | None = None) -> IPPO:
    config = TrainingConfig(
        algorithm="ippo",
        hidden_sizes=hidden_sizes or [8],
        num_envs=1,
        rollout_steps=1,
        num_minibatches=1,
        update_epochs=1,
    )
    return IPPO(106, 2, config, torch.device("cpu"))


def _parent_checkpoint(path: Path) -> Path:
    environment = load_config("configs/stage2/easy_motion.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    parent = _algorithm()
    for parameter in parent.actor.parameters():
        parameter.data.fill_(0.125)
    for parameter in parent.critic.parameters():
        parameter.data.fill_(0.25)
    checkpoint = make_checkpoint(
        parent, 123, parent.config, environment, adapter.layout.to_dict(), 0.5
    )
    checkpoint["actor_optimizer_state_dict"]["state"] = {"source": "must not transfer"}
    checkpoint["critic_optimizer_state_dict"]["state"] = {"source": "must not transfer"}
    save_checkpoint(path, checkpoint)
    env.close()
    return path


def test_transfer_mode_none_is_a_noop_without_parent() -> None:
    algorithm = _algorithm()
    before = {key: value.clone() for key, value in algorithm.actor.state_dict().items()}
    assert all(
        torch.equal(before[key], value) for key, value in algorithm.actor.state_dict().items()
    )


def test_actor_only_reinitializes_critic_and_optimizers(tmp_path: Path) -> None:
    parent_path = _parent_checkpoint(tmp_path / "parent.pt")
    checkpoint = torch.load(parent_path, weights_only=False)
    target = _algorithm()
    critic_before = {key: value.clone() for key, value in target.critic.state_dict().items()}
    metadata = initialize_algorithm(target, checkpoint, "actor_only")
    assert all(
        torch.equal(value, checkpoint["actor_state_dict"][key])
        for key, value in target.actor.state_dict().items()
    )
    assert all(
        torch.equal(value, critic_before[key]) for key, value in target.critic.state_dict().items()
    )
    assert not target.actor_optimizer.state
    assert not target.critic_optimizer.state
    assert metadata["reinitialized_components"] == [
        "actor_optimizer",
        "critic_optimizer",
        "critic",
    ]


def test_actor_and_critic_transfer_but_optimizer_reset(tmp_path: Path) -> None:
    checkpoint = torch.load(_parent_checkpoint(tmp_path / "parent.pt"), weights_only=False)
    target = _algorithm()
    metadata = initialize_algorithm(target, checkpoint, "actor_and_critic")
    assert all(
        torch.equal(value, checkpoint["critic_state_dict"][key])
        for key, value in target.critic.state_dict().items()
    )
    assert metadata["transferred_components"] == ["actor", "critic"]
    assert not target.actor_optimizer.state
    assert not target.critic_optimizer.state


def test_transfer_rejects_algorithm_and_architecture_mismatch(tmp_path: Path) -> None:
    checkpoint = torch.load(_parent_checkpoint(tmp_path / "parent.pt"), weights_only=False)
    checkpoint["algorithm"] = "mappo"
    with pytest.raises(ValueError, match="algorithm mismatch"):
        initialize_algorithm(_algorithm(), checkpoint, "actor_only")
    checkpoint["algorithm"] = "ippo"
    with pytest.raises(ValueError, match="architecture"):
        initialize_algorithm(_algorithm([9]), checkpoint, "actor_only")


def test_transfer_manifest_hash_lr_restart_and_selection_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_path = _parent_checkpoint(tmp_path / "parent.pt")
    validation = tmp_path / "validation.json"
    final_test = tmp_path / "test.json"
    validation.write_text("[101]", encoding="utf-8")
    final_test.write_text("[201]", encoding="utf-8")
    config = TrainingConfig(
        algorithm="ippo",
        seed=7,
        total_environment_steps=1,
        num_envs=1,
        rollout_steps=1,
        num_minibatches=1,
        update_epochs=1,
        hidden_sizes=[8],
        evaluation_interval=1,
        evaluation_episodes=1,
        validation_seed_file=str(validation),
        final_test_seed_file=str(final_test),
        checkpoint_interval=1,
        run_root=str(tmp_path),
        tensorboard=False,
        device="cpu",
        actor_learning_rate=2e-4,
        critic_learning_rate=3e-4,
        restart_schedule_on_transfer=True,
    )
    evaluated_seeds: list[int] = []
    original_evaluate = trainer_module.evaluate_algorithm

    def record_evaluation(
        algorithm,
        environment_config,
        seeds,
        device,
        *,
        oracle_reachability_features=False,
    ):
        evaluated_seeds.extend(seeds)
        return original_evaluate(
            algorithm,
            environment_config,
            seeds,
            device,
            oracle_reachability_features=oracle_reachability_features,
        )

    monkeypatch.setattr(trainer_module, "evaluate_algorithm", record_evaluation)
    result = Trainer(
        config,
        load_config("configs/stage2/easy_motion.yaml"),
        "transfer",
        initialize_from=parent_path,
        transfer_mode="actor_only",
    ).train()
    assert evaluated_seeds == [101]
    assert 201 not in evaluated_seeds
    manifest = json.loads((tmp_path / "transfer" / "manifest.json").read_text())
    transfer = manifest["transfer"]
    assert transfer["mode"] == "actor_only"
    assert transfer["parent_checkpoint_sha256"] == sha256_file(parent_path)
    assert transfer["parent_global_step"] == 123
    assert transfer["learning_rate_schedule_restarted"]
    with (tmp_path / "transfer" / "training_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        row = next(csv.DictReader(stream))
    assert float(row["actor_learning_rate"]) == pytest.approx(2e-4)
    assert float(row["critic_learning_rate"]) == pytest.approx(3e-4)
    assert result["ppo_updates"] == 1
    checkpoints = tmp_path / "transfer" / "checkpoints"
    assert (checkpoints / "best_mission.pt").exists()
    assert (checkpoints / "best_interception.pt").exists()
    assert (checkpoints / "latest.pt").exists()
    first, _ = evaluate_checkpoint(
        checkpoints / "best_mission.pt",
        load_config("configs/stage2/easy_motion.yaml"),
        [201],
        tmp_path / "evaluation_first",
        torch.device("cpu"),
    )
    second, _ = evaluate_checkpoint(
        checkpoints / "best_mission.pt",
        load_config("configs/stage2/easy_motion.yaml"),
        [201],
        tmp_path / "evaluation_second",
        torch.device("cpu"),
    )
    for row in (first[0], second[0]):
        row.pop("step_time_sum")
        row.pop("mean_environment_step_time")
        row.pop("maximum_step_time")
        row.pop("mean_actor_inference_seconds")
    assert first == second


def test_collision_aware_mission_score() -> None:
    config = TrainingConfig()
    score = validation_mission_score(
        {
            "mean_interception_rate": 0.8,
            "mean_penetrations": 2.0,
            "mean_collisions": 3.0,
        },
        config,
    )
    assert score == pytest.approx(0.64)


def test_constrained_selection_prioritizes_feasibility_and_tie_breakers() -> None:
    config = TrainingConfig.model_validate(
        {
            "checkpoint_selection": {
                "mode": "constrained",
                "maximum_collision_contact_fraction": 0.02,
                "maximum_boundary_contact_fraction": 0.05,
            }
        }
    )
    safe = {
        "mean_interception_rate": 0.6,
        "mean_collision_contact_fraction": 0.01,
        "mean_boundary_contact_fraction": 0.04,
        "mean_unique_collision_events": 2.0,
        "mean_boundary_entry_events": 1.0,
    }
    unsafe = {
        **safe,
        "mean_interception_rate": 0.9,
        "mean_collision_contact_fraction": 0.03,
    }
    assert constrained_selection_rank(safe, config, 100) > constrained_selection_rank(
        unsafe, config, 100
    )
    safer_tie = {**safe, "mean_unique_collision_events": 1.0}
    assert constrained_selection_rank(safer_tie, config, 100) > constrained_selection_rank(
        safe, config, 100
    )
