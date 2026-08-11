"""Balanced supervised training for the target-only pointer actor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from uav_swarm_defense.hierarchy.demonstrations import AssignmentDemonstrations
from uav_swarm_defense.hierarchy.target_actor import TargetOnlyActor


@dataclass(frozen=True)
class BehaviorCloningConfig:
    """Explicit target behavior-cloning hyperparameters."""

    epochs: int = 80
    batch_size: int = 256
    learning_rate: float = 3e-4
    entropy_coefficient: float = 1e-3
    max_gradient_norm: float = 1.0
    embedding_dim: int = 64
    no_target_bias: float = -2.0
    class_balance: bool = True


def balanced_class_weights(
    targets: Tensor,
    class_count: int,
    *,
    maximum: float = 10.0,
) -> Tensor:
    """Return mean-one inverse-frequency weights, including rare no-target."""
    counts = torch.bincount(targets, minlength=class_count).to(torch.float32)
    present = counts > 0
    weights = torch.zeros_like(counts)
    weights[present] = counts[present].sum() / counts[present]
    if present.any():
        weights[present] /= weights[present].mean()
    return weights.clamp(max=maximum)


def _tensor_columns(
    values: AssignmentDemonstrations,
    indices: np.ndarray,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    return (
        torch.from_numpy(values.observations[indices]).to(device),
        torch.from_numpy(values.target_masks[indices]).to(device),
        torch.from_numpy(values.teacher_targets[indices]).to(device),
        torch.from_numpy(values.previous_targets[indices]).to(device),
        torch.from_numpy(values.assignment_age[indices]).to(device),
    )


@torch.no_grad()
def evaluate_behavior_clone(
    actor: TargetOnlyActor,
    demonstrations: AssignmentDemonstrations,
    indices: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    """Compute held-out categorical and collapse diagnostics."""
    actor.eval()
    observations, masks, targets, previous, ages = _tensor_columns(
        demonstrations,
        indices,
        device,
    )
    distribution = actor.distribution(observations, masks, previous, ages)
    predictions = distribution.logits.argmax(dim=-1)
    log_probs = distribution.log_prob(targets)
    probabilities = distribution.probs
    top_k = min(3, probabilities.shape[-1])
    top = probabilities.topk(top_k, dim=-1).indices
    no_target = actor.max_attackers
    predicted_none = predictions == no_target
    actual_none = targets == no_target
    true_none = (predicted_none & actual_none).sum().float()
    predicted_none_count = predicted_none.sum().float()
    actual_none_count = actual_none.sum().float()
    selected_valid = masks[
        torch.arange(targets.shape[0], device=device),
        predictions,
    ]
    valid_probability_mass = (probabilities * masks).sum(dim=-1)
    return {
        "top1_agreement": float((predictions == targets).float().mean()),
        "top3_agreement": float((top == targets[:, None]).any(dim=-1).float().mean()),
        "valid_action_rate": float(selected_valid.float().mean()),
        "no_target_precision": float(true_none / predicted_none_count.clamp_min(1.0)),
        "no_target_recall": float(true_none / actual_none_count.clamp_min(1.0)),
        "no_target_frequency": float(predicted_none.float().mean()),
        "teacher_no_target_frequency": float(actual_none.float().mean()),
        "cross_entropy": float(-log_probs.mean()),
        "entropy": float(distribution.entropy().mean()),
        "valid_target_probability_mass": float(valid_probability_mass.mean()),
    }


def train_behavior_clone(
    actor: TargetOnlyActor,
    demonstrations: AssignmentDemonstrations,
    training_indices: np.ndarray,
    validation_indices: np.ndarray,
    config: BehaviorCloningConfig,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Tensor], list[dict[str, float]], dict[str, float]]:
    """Train deterministically and retain the lowest validation cross-entropy."""
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    actor.to(device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=config.learning_rate)
    all_targets = torch.from_numpy(demonstrations.teacher_targets[training_indices])
    weights = (
        balanced_class_weights(all_targets, actor.max_attackers + 1).to(device)
        if config.class_balance
        else torch.ones(actor.max_attackers + 1, device=device)
    )
    best_loss = float("inf")
    best_state = {key: value.detach().cpu().clone() for key, value in actor.state_dict().items()}
    history: list[dict[str, float]] = []
    for epoch in range(config.epochs):
        actor.train()
        permutation = torch.randperm(training_indices.size, generator=generator).numpy()
        epoch_loss = 0.0
        epoch_gradient = 0.0
        batches = 0
        for start in range(0, training_indices.size, config.batch_size):
            indexes = training_indices[permutation[start : start + config.batch_size]]
            observations, masks, targets, previous, ages = _tensor_columns(
                demonstrations,
                indexes,
                device,
            )
            distribution = actor.distribution(observations, masks, previous, ages)
            sample_weights = weights[targets]
            imitation = -(sample_weights * distribution.log_prob(targets)).sum()
            imitation /= sample_weights.sum().clamp_min(1.0)
            entropy = distribution.entropy().mean()
            loss = imitation - config.entropy_coefficient * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite behavior-cloning loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                actor.parameters(),
                config.max_gradient_norm,
            )
            optimizer.step()
            epoch_loss += float(loss.detach())
            epoch_gradient += float(gradient.detach())
            batches += 1
        metrics = evaluate_behavior_clone(
            actor,
            demonstrations,
            validation_indices,
            device,
        )
        metrics.update(
            {
                "epoch": float(epoch),
                "training_loss": epoch_loss / max(batches, 1),
                "gradient_norm": epoch_gradient / max(batches, 1),
            }
        )
        history.append(metrics)
        if metrics["cross_entropy"] < best_loss:
            best_loss = metrics["cross_entropy"]
            best_state = {
                key: value.detach().cpu().clone() for key, value in actor.state_dict().items()
            }
    actor.load_state_dict(best_state)
    final = evaluate_behavior_clone(
        actor,
        demonstrations,
        validation_indices,
        device,
    )
    return best_state, history, final


def behavior_clone_checkpoint(
    actor: TargetOnlyActor,
    config: BehaviorCloningConfig,
    seed: int,
    dataset_digest: str,
    metrics: dict[str, float],
) -> dict[str, Any]:
    """Build a deterministic reloadable target-only checkpoint."""
    return {
        "stage4b_target_bc_schema_version": 1,
        "max_defenders": actor.max_defenders,
        "max_attackers": actor.max_attackers,
        "embedding_dim": actor.embedding_dim,
        "no_target_bias": actor.no_target_bias,
        "config": asdict(config),
        "seed": seed,
        "dataset_content_sha256": dataset_digest,
        "metrics": metrics,
        "actor_state_dict": actor.state_dict(),
    }


def restore_behavior_clone(
    path: str | Path,
    device: torch.device,
) -> tuple[TargetOnlyActor, dict[str, Any]]:
    """Restore a target-only actor with strict schema and weights."""
    payload: dict[str, Any] = torch.load(
        Path(path),
        map_location=device,
        weights_only=False,
    )
    if payload.get("stage4b_target_bc_schema_version") != 1:
        raise ValueError("unsupported Stage4B behavior-cloning checkpoint")
    actor = TargetOnlyActor(
        int(payload["max_defenders"]),
        int(payload["max_attackers"]),
        int(payload["embedding_dim"]),
        float(payload["no_target_bias"]),
    ).to(device)
    actor.load_state_dict(payload["actor_state_dict"])
    actor.eval()
    return actor, payload
