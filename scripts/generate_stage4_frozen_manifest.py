#!/usr/bin/env python
"""Seal Stage 3 checkpoint provenance for Stage 4 without modifying artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

STAGE3_TAG = "stage3-v0.3.0"
STAGE3_COMMIT = "dd5873fe36a3f61fa0f42f1d4ffb8f26c3ccc5f5"

LEARNED: dict[str, tuple[str, int, str]] = {
    "F0 flat IPPO": ("stage27_ippo_fixed_phaseb_full_seed{seed}", 5, "best_mission.pt"),
    "C0 M1 agent-conditioned MAPPO": ("mappo_fixed_seed{seed}", 3, "best.pt"),
    "C1 M2 team-value MAPPO": (
        "stage27_mappo_fixed_full_transfer_seed{seed}",
        5,
        "best_mission.pt",
    ),
    "S1 DeepSets": ("stage3_deepsets_final_seed{seed}", 5, "best_mission.pt"),
    "G2 distance relation actor + M2 critic": (
        "stage3_relation_distance_final_seed{seed}",
        5,
        "best_mission.pt",
    ),
    "G4 reachability relation actor + M2 critic": (
        "stage3_reachability_final_seed{seed}",
        5,
        "best_mission.pt",
    ),
    "G5 reachability top-k actor + M2 critic": (
        "stage3_reachability_topk_final_seed{seed}",
        5,
        "best_mission.pt",
    ),
    "GAC reachability actor + graph critic": (
        "stage3_reachability_graph_critic_final_seed{seed}",
        3,
        "best_mission.pt",
    ),
}

HEURISTICS = {
    "Hungarian assignment": "uav_swarm_defense.policies.assignment_policy.AssignmentPolicy",
    "earliest penetration": (
        "uav_swarm_defense.policies.earliest_penetration.EarliestPenetrationPolicy"
    ),
    "reachability greedy": (
        "uav_swarm_defense.policies.reachability_greedy.ReachabilityGreedyPolicy"
    ),
    "random": "uav_swarm_defense.policies.random_policy.RandomPolicy",
}


def sha256(path: Path) -> str:
    """Hash a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    """Write a JSON manifest and a sha256sum-compatible checkpoint inventory."""
    learned: list[dict[str, Any]] = []
    hash_lines: list[str] = []
    for method, (pattern, count, checkpoint_name) in LEARNED.items():
        for seed in range(count):
            run = Path("runs") / pattern.format(seed=seed)
            checkpoint = run / "checkpoints" / checkpoint_name
            manifest_path = run / "manifest.json"
            if not checkpoint.is_file() or not manifest_path.is_file():
                raise FileNotFoundError(f"missing frozen artifact: {checkpoint}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            environment = yaml.safe_load(
                (run / "resolved_environment_config.yaml").read_text(encoding="utf-8")
            )
            checksum = sha256(checkpoint)
            hash_lines.append(f"{checksum}  {checkpoint.as_posix()}")
            learned.append(
                {
                    "method": method,
                    "checkpoint_path": checkpoint.as_posix(),
                    "sha256": checksum,
                    "training_seed": seed,
                    "source_git_commit": manifest.get("git_commit"),
                    "frozen_by_tag": STAGE3_TAG,
                    "checkpoint_schema": manifest.get("schema_version"),
                    "environment_schema": environment.get("schema_version"),
                    "observation_layout_path": (run / "observation_layout.json").as_posix(),
                    "graph_schema": manifest.get("graph_schema"),
                }
            )
    result = {
        "manifest_schema": "stage4-frozen-baseline-v1",
        "stage3_source_tag": STAGE3_TAG,
        "stage3_source_commit": STAGE3_COMMIT,
        "checkpoint_count": len(learned),
        "learned_baselines": learned,
        "checkpoint_free_baselines": [
            {
                "method": method,
                "implementation": implementation,
                "source_tag": STAGE3_TAG,
                "source_commit": STAGE3_COMMIT,
            }
            for method, implementation in HEURISTICS.items()
        ],
        "immutability_rule": (
            "Every listed checkpoint must retain this SHA-256 value throughout Stage 4."
        ),
    }
    Path("reports/stage4_frozen_baseline_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    Path("reports/stage4_frozen_checkpoint_hashes.sha256").write_text(
        "\n".join(sorted(hash_lines)) + "\n",
        encoding="utf-8",
    )
    print(f"sealed {len(learned)} frozen checkpoints")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
