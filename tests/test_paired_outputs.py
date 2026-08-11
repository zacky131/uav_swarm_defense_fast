"""Traceable unique output identifiers for learned checkpoints."""

import pytest
import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.paired_evaluation import (
    checkpoint_output_identifier,
    compare_policies,
    write_paired_policy_outputs,
)


def test_checkpoint_identifier_includes_run_and_checkpoint() -> None:
    assert checkpoint_output_identifier("runs/ippo_seed0/checkpoints/best.pt") == "ippo_seed0__best"
    assert (
        checkpoint_output_identifier("runs/mappo_seed0/checkpoints/best.pt") == "mappo_seed0__best"
    )


def test_duplicate_checkpoint_output_identifiers_are_rejected(tmp_path) -> None:
    checkpoint = "runs/ippo_seed0/checkpoints/best.pt"
    with pytest.raises(ValueError, match="duplicate output identifiers"):
        compare_policies(
            load_config("configs/stage2/easy_motion.yaml"),
            [1],
            [],
            [checkpoint, checkpoint],
            tmp_path,
            torch.device("cpu"),
        )


def test_paired_outputs_normalize_resumed_checkpoint_csv_rows(tmp_path) -> None:
    row = {
        "policy": "checkpoint_seed0__best_mission",
        "episode_seed": "6200",
        "interception_rate": "0.75",
        "penetrations": "3",
        "perfect_defense": "False",
        "collision_count": "4",
        "unique_collision_events": "1",
        "collision_pair_steps": "4",
        "collision_contact_time_seconds": "0.8",
        "episodes_with_collision": "1",
        "collision_contact_fraction": "0.1",
        "boundary_entry_events": "0",
        "boundary_violation_steps": "0",
        "boundary_contact_time_seconds": "0.0",
        "boundary_contact_fraction": "0.0",
        "total_energy_consumed": "0.25",
        "deterministic_policy_return": "1.5",
        "minimum_defender_defender_separation": "0.6",
        "boundary_violations": "0",
        "energy_exhaustion_events": "0",
        "total_distance_traveled": "12.0",
        "mean_interception_time": "2.5",
        "target_assignment_conflicts": "2",
        "target_switch_count": "3",
        "redundant_pursuit_time": "0.4",
        "support_events_by_defender": "[1, 2, 0, 0]",
        "coalition_capture_count": "1",
    }

    summaries = write_paired_policy_outputs([row], tmp_path)

    assert summaries[0]["mean_collisions"] == 4.0
    assert summaries[0]["mean_energy_consumption"] == 0.25
    assert summaries[0]["mean_support_events"] == 3.0
    output = (tmp_path / "paired_episode_metrics.csv").read_text(encoding="utf-8")
    assert "collisions" in output.splitlines()[0]
    assert "energy_consumption" in output.splitlines()[0]
