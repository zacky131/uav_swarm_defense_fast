"""Recover budget-specific curriculum lineage from local historical artifacts."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import yaml

from scripts.kbs.common import ROOT
from scripts.kbs.final_strengthening_common import sha256


def audit() -> dict:
    records = []
    for budget in ("k1", "k2", "k4", "all_valid"):
        for seed in range(5):
            final = (
                ROOT
                / "runs"
                / (
                    f"stage3_relation_distance_final_seed{seed}"
                    if budget == "k2"
                    else f"kbs_topk_{budget}_final_seed{seed}"
                )
            )
            manifest = json.loads((final / "manifest.json").read_text())
            # Historical absolute paths may move; resolve the recorded run basename.
            parent_recorded = Path(manifest["transfer"]["parent_checkpoint"])
            bridge = ROOT / "runs" / parent_recorded.parents[1].name
            parent = bridge / "checkpoints" / parent_recorded.name
            configs = [
                yaml.safe_load((p / "resolved_learning_config.yaml").read_text())
                for p in (bridge, final)
            ]
            observed_steps = []
            for directory in (bridge, final):
                with (directory / "training_metrics.csv").open(newline="") as stream:
                    observed_steps.append(int(list(csv.DictReader(stream))[-1]["global_step"]))
            expected_actor = "relation_full" if budget == "all_valid" else "relation_distance"
            expected_k = 2 if budget == "all_valid" else int(budget[1:])
            assert all(c["actor_encoder"] == expected_actor for c in configs)
            assert all(c["graph_top_k"] == expected_k for c in configs)
            assert [c["total_environment_steps"] for c in configs] == [200000, 500000]
            assert observed_steps == [200000, 500000]
            assert all(c["seed"] == seed for c in configs)
            assert sha256(parent) == manifest["transfer"]["parent_checkpoint_sha256"]
            bridge_manifest = json.loads((bridge / "manifest.json").read_text())
            records.append(
                {
                    "budget": budget,
                    "seed": seed,
                    "bridge_run": str(bridge.relative_to(ROOT)),
                    "bridge_transitions": observed_steps[0],
                    "bridge_selected_step": manifest["transfer"].get("parent_global_step"),
                    "bridge_checkpoint": str(parent.relative_to(ROOT)),
                    "bridge_sha256": sha256(parent),
                    "bridge_recorded_commit": bridge_manifest.get("git_commit"),
                    "final_run": str(final.relative_to(ROOT)),
                    "final_transitions": observed_steps[1],
                    "final_checkpoint": str(
                        (final / "checkpoints/best_mission.pt").relative_to(ROOT)
                    ),
                    "final_sha256": sha256(final / "checkpoints/best_mission.pt"),
                    "final_recorded_commit": manifest.get("git_commit"),
                    "actor_encoder": expected_actor,
                    "effective_budget": "all valid (top_k config ignored)"
                    if budget == "all_valid"
                    else expected_k,
                    "parent_hash_matches": True,
                    "actor_parameters": manifest.get("actor_parameter_count"),
                    "bridge_config_sha256": sha256(bridge / "resolved_learning_config.yaml"),
                    "final_config_sha256": sha256(final / "resolved_learning_config.yaml"),
                }
            )
    result = {
        "current_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "lineage_verdict": "20/20 same-budget bridge/final chains and parent hashes verified",
        "source_history_limit": "Recorded commits identify HEAD metadata, not proof of a clean historical working tree; historical source snapshot remains partly unresolved.",
        "records": records,
    }
    destination = ROOT / "paper/reproducibility/checkpoint_hashes"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "budget_lineage.json").write_text(json.dumps(result, indent=2) + "\n")
    with (destination / "budget_lineage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))
    return result


if __name__ == "__main__":
    audit()
