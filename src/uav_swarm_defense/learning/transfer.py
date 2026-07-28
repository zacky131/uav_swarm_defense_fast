"""Checkpoint initialization distinct from exact training resume."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

from uav_swarm_defense.algorithms.ippo import IPPO

TransferMode = Literal["none", "actor_only", "actor_and_critic"]


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def initialize_algorithm(
    algorithm: IPPO,
    checkpoint: dict[str, Any],
    mode: TransferMode,
) -> dict[str, Any]:
    """Transfer selected network components while leaving optimizers fresh."""
    if mode == "none":
        raise ValueError("transfer mode 'none' cannot initialize from a checkpoint")
    if checkpoint.get("algorithm") != algorithm.algorithm:
        raise ValueError(
            f"transfer algorithm mismatch: checkpoint={checkpoint.get('algorithm')!r}, "
            f"target={algorithm.algorithm!r}"
        )
    checkpoint_learning = checkpoint.get("learning_config", {})
    if mode == "actor_and_critic":
        source_variant = checkpoint_learning.get("critic_variant", "agent_conditioned")
        target_variant = algorithm.config.critic_variant
        if source_variant != target_variant:
            raise ValueError(
                "full transfer requires the same critic variant: "
                f"checkpoint={source_variant!r}, target={target_variant!r}"
            )
    try:
        algorithm.actor.load_state_dict(checkpoint["actor_state_dict"])
        transferred = ["actor"]
        reinitialized = ["actor_optimizer", "critic_optimizer"]
        if mode == "actor_and_critic":
            algorithm.critic.load_state_dict(checkpoint["critic_state_dict"])
            transferred.append("critic")
        else:
            reinitialized.append("critic")
    except (KeyError, RuntimeError) as error:
        raise ValueError(
            f"checkpoint network architecture is transfer-incompatible: {error}"
        ) from error
    return {
        "mode": mode,
        "transferred_components": transferred,
        "reinitialized_components": reinitialized,
        "optimizer_states_reset": True,
        "ppo_update_counter_reset": True,
        "schedule_thresholds_reset": True,
    }
