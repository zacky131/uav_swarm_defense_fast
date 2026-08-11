#!/usr/bin/env python
"""Freeze and report the Stage 4.4 development decision."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    comparison_path = Path(
        "outputs/stage4/hierarchy_balanced_development_seed0/comparison_summary.json"
    )
    cbf_path = Path(
        "outputs/stage4/hierarchy_balanced_cbf_development_seed0/comparison_summary.json"
    )
    checkpoint = Path("runs/stage4_hierarchical_balanced_seed0/checkpoints/best_mission.pt")
    if not comparison_path.is_file() or not cbf_path.is_file() or not checkpoint.is_file():
        raise FileNotFoundError("balanced hierarchy development evidence is incomplete")
    rows = json.loads(comparison_path.read_text(encoding="utf-8"))
    rows.extend(json.loads(cbf_path.read_text(encoding="utf-8")))
    by_label = {row["label"]: row for row in rows}
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor_parameters = sum(
        tensor.numel() for tensor in payload["high_level_actor_state_dict"].values()
    )
    critic_parameters = sum(
        tensor.numel() for tensor in payload["high_level_critic_state_dict"].values()
    )
    result = {
        "partition": "stage4_development_seeds",
        "training_seed_count": 1,
        "exploratory_only": True,
        "option_interval": 10,
        "actor_information_boundary": "local structured observation masks only",
        "high_level_actor_parameters": actor_parameters,
        "high_level_critic_parameters": critic_parameters,
        "methods": by_label,
        "decision": {
            "hierarchy_retained": False,
            "selected_controller": "H0 reward-low distance graph controller",
            "reason": (
                "The deterministic learned allocator collapsed to the no-target "
                "option and did not improve interception or resource use. Classical "
                "assignment produced nontrivial decisions but reduced interception."
            ),
        },
    }
    statistics = Path("outputs/stage4/stage44_statistics.json")
    statistics.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    freeze = Path("reports/stage44_architecture_freeze.json")
    if freeze.exists():
        raise FileExistsError(f"refusing to replace hierarchy freeze: {freeze}")
    freeze.write_text(
        json.dumps(
            {
                "status": "hierarchy_rejected_on_development_before_test_access",
                "selection_partition": "stage4_development_seeds",
                "hierarchy_retained": False,
                "selected_controller": "H0_reward_low_distance_graph",
                "hierarchy_checkpoint": checkpoint.as_posix(),
                "hierarchy_checkpoint_sha256": _sha256(checkpoint),
                "comparison_path": comparison_path.as_posix(),
                "comparison_sha256": _sha256(comparison_path),
                "test_partitions_opened": False,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Stage 4.4 Hierarchical Tactical Allocator",
        "",
        "This is a one-training-seed development result. No confirmation, safety, "
        "or OOD test partition was opened for hierarchy selection. The actor consumes "
        "only local structured observations and explicit visibility masks; the "
        "centralized graph state is restricted to the training critic.",
        "",
        f"High-level parameters: {actor_parameters} actor and {critic_parameters} critic. "
        "The factorized target/role policy acts every 10 low-level steps.",
        "",
        "| Method | Interception | Duplicate assignments | Target changes | "
        "Role changes | Unassigned urgent steps | Idle time | Support duration | "
        "Collision contact (s) | Boundary contact (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("h0", "hungarian", "learned", "learned_cbf", "switching"):
        row = by_label[label]
        lines.append(
            f"| {label} | {row['mean_interception_rate']:.3f} | "
            f"{row['mean_duplicate_assignments']:.1f} | "
            f"{row['mean_target_changes']:.1f} | {row['mean_role_changes']:.1f} | "
            f"{row['mean_unassigned_urgent_attacker_steps']:.1f} | "
            f"{row['mean_defender_idle_time']:.1f} | "
            f"{row['mean_support_duration']:.1f} | "
            f"{row['mean_collision_contact_time_seconds']:.3f} | "
            f"{row['mean_boundary_contact_time_seconds']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "The learned allocator is not retained. It converged deterministically to "
            "the explicit no-target action, so its motion and interception match H0. "
            "It did learn nontrivial role changes, but those roles had no target-conditioned "
            "effect. CBF reduced collision contact for this degenerate policy while "
            "slightly reducing interception.",
            "",
            "Hungarian and switching-aware Hungarian expose nontrivial target decisions "
            "and eliminate duplicates, validating the assignment metrics, but both reduce "
            "interception substantially because target-guidance residuals interfere with "
            "the strong learned motion controller. The switching-aware baseline is the "
            "stronger classical allocator but still does not beat H0.",
            "",
            "The selected controller therefore remains H0: the reward-low distance graph "
            "motion policy. This is a negative hierarchy result, not evidence that explicit "
            "allocation is generally ineffective. Likely limitations are short high-level "
            "training, fixed guidance blending, and target conditioning that was not "
            "jointly pretrained with the motion actor.",
        ]
    )
    Path("reports/stage44_hierarchical_allocator.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(statistics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
