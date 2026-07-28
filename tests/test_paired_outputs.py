"""Traceable unique output identifiers for learned checkpoints."""

import pytest
import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.paired_evaluation import (
    checkpoint_output_identifier,
    compare_policies,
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
