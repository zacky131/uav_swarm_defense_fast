"""Audit and freeze the Reachability-k1 protocol and selected checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Any

from scripts.kbs.final_completion_common import (
    BRIDGE_ENV,
    CHECKPOINT_FREEZE,
    COMMON_TEST_SEEDS,
    CONFIRMATORY_SEEDS,
    FINAL_ENV,
    OUTPUT_ROOT,
    PROTOCOL_FREEZE,
    REACHABILITY_K1_CONFIG,
    REACHABILITY_K2_CONFIG,
    ROOT,
    SMOKE_SEED,
    TRAINING_SEEDS,
    VALIDATION_SEEDS,
    checkpoint,
)
from scripts.kbs.final_strengthening_common import sha256
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph_learning.local_edges import build_local_actor_graph
from uav_swarm_defense.learning.checkpointing import load_checkpoint
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.networks.actor_factory import build_actor

REPORT_DIR = Path("reports/kbs_final_completion")
FREEZE_MD = REPORT_DIR / "reachability_k1_freeze.md"
DEFINITION_MD = REPORT_DIR / "reachability_k1_definition.md"
CHECKPOINT_MD = REPORT_DIR / "reachability_k1_selected_checkpoints.md"
IMPLEMENTATION_FILES = (
    Path("scripts/kbs/final_completion_common.py"),
    Path("scripts/kbs/train_reachability_k1.py"),
    Path("scripts/kbs/freeze_reachability_k1.py"),
    Path("scripts/kbs/evaluate_reachability_k1.py"),
    Path("src/uav_swarm_defense/graph_learning/local_edges.py"),
    Path("src/uav_swarm_defense/graph_learning/pruning.py"),
    Path("src/uav_swarm_defense/networks/relation_actor.py"),
    Path("src/uav_swarm_defense/networks/actor_factory.py"),
    Path("src/uav_swarm_defense/learning/trainer.py"),
)


def git(*arguments: str) -> str:
    """Return one Git query."""
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def record(path: Path) -> dict[str, str]:
    """Return a repository-relative content record."""
    source = ROOT / path
    if not source.is_file():
        raise FileNotFoundError(source)
    return {"path": path.as_posix(), "sha256": sha256(source)}


def actor_parameters(config_path: Path) -> int:
    """Construct the actor and count trainable parameters."""
    environment = load_config(ROOT / FINAL_ENV)
    env = UAVSwarmDefenseParallelEnv(environment)
    try:
        adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
        actor = build_actor(
            adapter.flat_dim, 2, load_training_config(ROOT / config_path), environment
        )
        return sum(parameter.numel() for parameter in actor.parameters() if parameter.requires_grad)
    finally:
        env.close()


def assert_only_budget_changed() -> dict[str, Any]:
    """Prove that the new condition differs from Reachability top-2 only by k."""
    k1 = load_training_config(ROOT / REACHABILITY_K1_CONFIG)
    k2 = load_training_config(ROOT / REACHABILITY_K2_CONFIG)
    expected = k2.model_copy(update={"graph_top_k": 1})
    if k1 != expected:
        changed = sorted(
            key for key in k1.model_dump() if k1.model_dump()[key] != expected.model_dump()[key]
        )
        raise RuntimeError(f"Reachability-k1 has non-budget differences: {changed}")
    counts = {
        "reachability_k1": actor_parameters(REACHABILITY_K1_CONFIG),
        "reachability_k2": actor_parameters(REACHABILITY_K2_CONFIG),
    }
    if counts["reachability_k1"] != counts["reachability_k2"]:
        raise RuntimeError("Reachability actor parameter count changed with k")
    return {"actor_parameter_counts": counts, "critic_encoder": k1.critic_encoder}


def freeze_protocol() -> dict[str, Any]:
    """Create the immutable pre-training method record."""
    if OUTPUT_ROOT.exists():
        raise RuntimeError(f"refusing to revise protocol after evaluation access: {OUTPUT_ROOT}")
    matched = assert_only_budget_changed()
    files = [
        record(REACHABILITY_K1_CONFIG),
        record(REACHABILITY_K2_CONFIG),
        record(BRIDGE_ENV),
        record(FINAL_ENV),
        record(VALIDATION_SEEDS),
        record(COMMON_TEST_SEEDS),
        record(CONFIRMATORY_SEEDS),
        *(record(path) for path in IMPLEMENTATION_FILES),
    ]
    payload: dict[str, Any] = {
        "branch": git("branch", "--show-current"),
        "git_commit_before_freeze_commit": git("rev-parse", "HEAD"),
        "worktree_dirty_at_generation": bool(git("status", "--porcelain")),
        "generated_utc": subprocess.run(
            ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], check=True, capture_output=True, text=True
        ).stdout.strip(),
        "training_seeds": list(TRAINING_SEEDS),
        "smoke_seed": SMOKE_SEED,
        "transition_budget": {"bridge": 200_000, "final": 500_000},
        "method_difference": {
            "reference": REACHABILITY_K2_CONFIG.as_posix(),
            "only_change": {"graph_top_k": {"from": 2, "to": 1}},
        },
        "selector": {
            "teammate": "all valid teammate relations (historical Reachability semantics)",
            "attacker": "highest observed reachability margin + penetration urgency - normalized distance",
            "attacker_budget": 1,
            "teammate_budget": "not pruned by graph_top_k in the historical implementation",
            "zero_valid": "finite zero masked aggregate",
            "tie_break": "float64 score minus stable slot index times float64 epsilon",
            "function": f"{build_local_actor_graph.__module__}.{build_local_actor_graph.__name__}",
            "source_sha256": sha256(ROOT / "src/uav_swarm_defense/graph_learning/local_edges.py"),
        },
        "optimization": load_training_config(ROOT / REACHABILITY_K1_CONFIG).model_dump(mode="json"),
        "checkpoint_rule": {
            "selection_data": "validation only",
            "feasible_if": {
                "collision_contact_fraction_max": 0.02,
                "boundary_contact_fraction_max": 0.05,
            },
            "ranking": [
                "feasible",
                "mean_interception_rate",
                "mean_unique_collision_events",
                "mean_boundary_entry_events",
                "earlier_global_step",
            ],
        },
        **matched,
        "files": files,
    }
    target = ROOT / PROTOCOL_FREEZE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    definition = [
        "# Reachability-k1 definition",
        "",
        "This is the existing observed Reachability top-k actor with the per-type relation budget changed from `2` to `1`. No selector, feature, network, critic, PPO, curriculum, reward, or checkpoint rule is changed.",
        "",
        "- Teammates: all valid teammate relations are retained, exactly as in the historical Reachability top-2 implementation; `graph_top_k` does not prune DD edges for this actor.",
        "- Attackers: highest `observed reachability margin + penetration urgency - normalized distance` score.",
        "- Consequently, the only changed bandwidth is the analytically ranked attacker channel (`2 -> 1`). The control is not falsely described as a fully matched DD+AD budget.",
        "- Exact ties use the stable padded slot index in float64; zero-valid neighborhoods retain no relation and aggregate to zero.",
        f"- Selector function: `{payload['selector']['function']}`.",
        f"- Actor parameters: {matched['actor_parameter_counts']['reachability_k1']:,}; M2 critic unchanged.",
    ]
    (ROOT / DEFINITION_MD).write_text("\n".join(definition) + "\n", encoding="utf-8")
    lines = [
        "# Reachability-k1 protocol freeze",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Commit before freeze commit: `{payload['git_commit_before_freeze_commit']}`",
        f"- Generated UTC: `{payload['generated_utc']}`",
        "- Training seeds: 0, 1, 2, 3, 4",
        "- Smoke seed: 9911 (excluded from paper)",
        "- Bridge/final transitions: 200,000 / 500,000",
        "- Only intended difference from historical Reachability top-2: `graph_top_k: 2 -> 1`",
        "",
        "## Frozen files",
        "",
        "| Path | SHA-256 |",
        "|---|---|",
        *(f"| `{row['path']}` | `{row['sha256']}` |" for row in files),
    ]
    (ROOT / FREEZE_MD).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def freeze_checkpoints() -> dict[str, Any]:
    """Freeze validation-selected checkpoints before any test/bank access."""
    from scripts.kbs.final_completion_common import require_protocol_freeze

    require_protocol_freeze()
    records: list[dict[str, Any]] = []
    for seed in TRAINING_SEEDS:
        source = checkpoint(seed)
        if not source.is_file():
            raise FileNotFoundError(f"full training is incomplete: {source}")
        payload = load_checkpoint(source, "cpu")
        learning = payload["learning_config"]
        if (
            learning["actor_encoder"] != "relation_reachability_topk"
            or learning["graph_top_k"] != 1
        ):
            raise RuntimeError(f"checkpoint violates the frozen method: {source}")
        step = int(payload["global_step"])
        with (source.parents[1] / "evaluation_metrics.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            evaluation = next(
                row for row in csv.DictReader(stream) if int(row["global_step"]) == step
            )
        actor_count = sum(int(value.numel()) for value in payload["actor_state_dict"].values())
        critic_count = sum(int(value.numel()) for value in payload["critic_state_dict"].values())
        records.append(
            {
                "training_seed": seed,
                "path": source.relative_to(ROOT).as_posix(),
                "checkpoint_step": step,
                "validation_interception": float(evaluation["mean_interception_rate"]),
                "collision_contact_fraction": float(evaluation["mean_collision_contact_fraction"]),
                "boundary_contact_fraction": float(evaluation["mean_boundary_contact_fraction"]),
                "feasible": bool(float(evaluation["selection_feasible"])),
                "actor_parameter_count": actor_count,
                "critic_parameter_count": critic_count,
                "sha256": sha256(source),
            }
        )
    result = {
        "protocol_freeze_sha256": sha256(ROOT / PROTOCOL_FREEZE),
        "selection_data": "validation only",
        "checkpoints": records,
    }
    target = ROOT / CHECKPOINT_FREEZE
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# Reachability-k1 validation-selected checkpoints",
        "",
        "Frozen before common-test or precommitted-bank access. Selection used validation only.",
        "",
        "| Seed | Step | Validation interception | Collision fraction | Boundary fraction | Feasible | Actor | Critic | SHA-256 | Path |",
        "|---:|---:|---:|---:|---:|---|---:|---:|---|---|",
        *(
            f"| {row['training_seed']} | {row['checkpoint_step']} | {row['validation_interception']:.6f} | {row['collision_contact_fraction']:.6f} | {row['boundary_contact_fraction']:.6f} | {row['feasible']} | {row['actor_parameter_count']} | {row['critic_parameter_count']} | `{row['sha256']}` | `{row['path']}` |"
            for row in records
        ),
    ]
    (ROOT / CHECKPOINT_MD).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("protocol", "checkpoints", "audit"))
    args = parser.parse_args()
    if args.action == "audit":
        print(json.dumps(assert_only_budget_changed(), indent=2))
        return 0
    payload = freeze_protocol() if args.action == "protocol" else freeze_checkpoints()
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
