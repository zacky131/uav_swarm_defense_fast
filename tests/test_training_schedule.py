"""Threshold-crossing evaluation and checkpoint scheduling."""

from __future__ import annotations

import csv
from pathlib import Path

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.learning.scheduling import TrainingSchedule
from uav_swarm_defense.learning.trainer import Trainer


def test_threshold_schedule_crosses_non_divisible_intervals() -> None:
    schedule = TrainingSchedule.fresh(10_000, 25_000)
    evaluations = []
    checkpoints = []
    for step in range(2_048, 51_201, 2_048):
        if schedule.evaluation_due(step, 10_000):
            evaluations.append(step)
        if schedule.checkpoint_due(step, 25_000):
            checkpoints.append(step)
    assert evaluations == [10_240, 20_480, 30_720, 40_960, 51_200]
    assert checkpoints == [26_624, 51_200]


def test_trainer_emits_crossed_schedules_and_shortens_final_rollout(
    tmp_path: Path,
) -> None:
    validation = tmp_path / "validation.json"
    final_test = tmp_path / "test.json"
    validation.write_text("[31]", encoding="utf-8")
    final_test.write_text("[41]", encoding="utf-8")
    config = TrainingConfig(
        algorithm="ippo",
        total_environment_steps=20,
        num_envs=2,
        rollout_steps=3,
        num_minibatches=1,
        update_epochs=1,
        hidden_sizes=[8],
        evaluation_interval=5,
        evaluation_episodes=1,
        validation_seed_file=str(validation),
        final_test_seed_file=str(final_test),
        checkpoint_interval=7,
        run_root=str(tmp_path),
        tensorboard=False,
        device="cpu",
    )
    environment = load_config("configs/stage2/easy_motion.yaml")
    environment.simulation.max_steps = 1
    result = Trainer(config, environment, "schedule").train()
    assert result["requested_environment_steps"] == 20
    assert result["global_step"] == 20
    with (tmp_path / "schedule" / "evaluation_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        steps = [int(row["global_step"]) for row in csv.DictReader(stream)]
    assert steps == [6, 12, 18, 20]
    checkpoint_names = {
        path.name for path in (tmp_path / "schedule" / "checkpoints").glob("step_*.pt")
    }
    assert checkpoint_names == {"step_12.pt", "step_18.pt"}
