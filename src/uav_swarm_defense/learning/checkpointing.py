"""Auditable Stage 2 checkpoint creation and loading."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from uav_swarm_defense.algorithms.ippo import IPPO
from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.graph_learning.checkpoint_schema import (
    graph_checkpoint_schema,
    uses_graph_schema,
)
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.version import __version__


def make_checkpoint(
    algorithm: IPPO,
    global_step: int,
    learning_config: TrainingConfig,
    environment_config: EnvironmentConfig,
    observation_layout: dict[str, Any],
    best_evaluation_metric: float,
    training_state: dict[str, int] | None = None,
    best_evaluation_metrics: dict[str, Any] | None = None,
    transfer_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the complete portable checkpoint mapping."""
    result: dict[str, Any] = {
        "schema_version": "3.0" if uses_graph_schema(learning_config) else "2.2",
        "package_version": __version__,
        "algorithm": algorithm.algorithm,
        "global_step": global_step,
        "learning_config": learning_config.model_dump(mode="json"),
        "environment_config": environment_config.model_dump(mode="json"),
        "observation_layout": observation_layout,
        "action_space_description": {"type": "Box", "shape": [2], "low": -1, "high": 1},
        "rng_states": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        "normalization_state": {
            key: value.detach().cpu()
            for key, value in algorithm.critic.state_dict().items()
            if "normalizer." in key
        },
        "best_evaluation_metric": best_evaluation_metric,
        "best_evaluation_metrics": best_evaluation_metrics
        or {"interception_rate": best_evaluation_metric},
        "training_state": training_state,
        "transfer_metadata": transfer_metadata,
    }
    if uses_graph_schema(learning_config):
        result["graph_schema"] = graph_checkpoint_schema(learning_config, environment_config)
    result.update(algorithm.state_dicts())
    return result


def save_checkpoint(path: str | Path, checkpoint: dict[str, Any]) -> None:
    """Atomically save a checkpoint through a sibling temporary file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(destination)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Load a trusted project checkpoint with a clear schema check."""
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") not in {
        "2.0",
        "2.1",
        "2.2",
        "3.0",
    }:
        raise ValueError("unsupported or malformed Stage 2/3 checkpoint")
    return checkpoint
