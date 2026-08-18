"""Audit and freeze the bounded final KBS mechanism-ablation protocol."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from scripts.kbs.common import BRIDGE_ENV, COMMON_TEST_SEEDS, FINAL_ENV, ROOT, VALIDATION_SEEDS
from scripts.kbs.final_mechanism_ablations_common import (
    CANONICAL_CONFIG,
    CHECKPOINT_FREEZE_JSON,
    METHODS,
    OUTPUT_ROOT,
    PROTOCOL_FREEZE_JSON,
    TRAINING_SEEDS,
    canonical_checkpoint,
    checkpoint,
)
from scripts.kbs.final_strengthening_common import CONFIRMATORY_SEEDS, sha256
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.learning.checkpointing import load_checkpoint
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.networks.actor_factory import build_actor

FREEZE_REPORT = Path("reports/kbs_final_mechanism_ablations_freeze.md")
CHECKPOINT_REPORT = Path("reports/kbs_final_mechanism_selected_checkpoints.md")
IMPLEMENTATION_FILES = (
    Path("scripts/kbs/final_mechanism_ablations_common.py"),
    Path("scripts/kbs/train_final_mechanism_ablation.py"),
    Path("scripts/kbs/evaluate_final_mechanism_ablation.py"),
    Path("src/uav_swarm_defense/learning/config.py"),
    Path("src/uav_swarm_defense/cli/train.py"),
    Path("src/uav_swarm_defense/graph_learning/checkpoint_schema.py"),
    Path("src/uav_swarm_defense/graph_learning/local_edges.py"),
    Path("src/uav_swarm_defense/networks/actor_factory.py"),
    Path("src/uav_swarm_defense/networks/graph_blocks.py"),
    Path("src/uav_swarm_defense/networks/relation_actor.py"),
)


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def _record(path: Path) -> dict[str, str]:
    source = ROOT / path
    if not source.is_file():
        raise FileNotFoundError(source)
    return {"path": path.as_posix(), "sha256": sha256(source)}


def _actor_parameters(config_path: Path) -> int:
    environment = load_config(ROOT / FINAL_ENV)
    env = UAVSwarmDefenseParallelEnv(environment)
    try:
        adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
        actor = build_actor(
            adapter.flat_dim,
            2,
            load_training_config(ROOT / config_path),
            environment,
        )
        return sum(parameter.numel() for parameter in actor.parameters() if parameter.requires_grad)
    finally:
        env.close()


def _assert_matched_configs() -> dict[str, int]:
    canonical = load_training_config(ROOT / CANONICAL_CONFIG)
    counts = {"canonical_k1": _actor_parameters(CANONICAL_CONFIG)}
    for slug, method in METHODS.items():
        candidate = load_training_config(ROOT / method.config)
        expected = canonical.model_copy(update={"actor_encoder": method.actor_encoder})
        if candidate != expected:
            raise RuntimeError(f"{method.config} differs from canonical beyond actor_encoder")
        if candidate.graph_top_k != 1 or candidate.critic_encoder != "m2_team_value":
            raise RuntimeError(f"{method.config} lost the canonical k1/M2 protocol")
        counts[slug] = _actor_parameters(method.config)
    if counts["random_k1"] != counts["canonical_k1"]:
        raise RuntimeError("random-k1 must match the canonical actor parameter count")
    return counts


def freeze_protocol() -> dict[str, Any]:
    """Freeze definitions before any new common-test or bank evaluation."""
    if OUTPUT_ROOT.exists():
        raise RuntimeError(
            f"refusing to create or revise the protocol after output access: {OUTPUT_ROOT}"
        )
    counts = _assert_matched_configs()
    files = [
        _record(CANONICAL_CONFIG),
        *(_record(method.config) for method in METHODS.values()),
        _record(BRIDGE_ENV),
        _record(FINAL_ENV),
        _record(VALIDATION_SEEDS),
        _record(COMMON_TEST_SEEDS),
        _record(CONFIRMATORY_SEEDS),
        *(_record(path) for path in IMPLEMENTATION_FILES),
    ]
    canonical = []
    for seed in TRAINING_SEEDS:
        source = canonical_checkpoint(seed)
        if not source.is_file():
            raise FileNotFoundError(source)
        canonical.append(
            {
                "training_seed": seed,
                "path": source.relative_to(ROOT).as_posix(),
                "sha256": sha256(source),
            }
        )
    payload: dict[str, Any] = {
        "branch": _git("branch", "--show-current"),
        "git_commit": _git("rev-parse", "HEAD"),
        "worktree_dirty_at_freeze": bool(_git("status", "--porcelain")),
        "training_seeds": list(TRAINING_SEEDS),
        "smoke_seed": 9911,
        "transition_budget": {"bridge": 200_000, "final": 500_000},
        "validation": {
            "interval": 50_000,
            "episodes": 50,
            "collision_contact_fraction_maximum": 0.02,
            "boundary_contact_fraction_maximum": 0.05,
            "ranking": [
                "feasibility",
                "mean_interception_rate",
                "mean_unique_collision_events",
                "mean_boundary_entry_events",
                "earlier_global_step",
            ],
        },
        "random_selection": {
            "budget": "exactly one valid relation independently per DD and AD type",
            "distribution": "uniform pseudo-random rank over valid candidates",
            "replay_key": (
                "training seed, semantic relation stream, quantized ego observation, "
                "quantized candidate relation, stable entity slot"
            ),
            "global_rng_consumed": False,
        },
        "shared_message": {
            "selection": "canonical nearest k=1 independently per DD and AD type",
            "edge_map": "one trainable map shared by DD and AD",
            "message_map": "one trainable map shared by DD and AD",
            "relation_type_token": False,
            "node_encoders_and_context_path": "unchanged",
        },
        "actor_parameter_counts": counts,
        "canonical_checkpoints": canonical,
        "files": files,
    }
    target = ROOT / PROTOCOL_FREEZE_JSON
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# Final KBS mechanism-ablation protocol freeze",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Git commit before implementation commit: `{payload['git_commit']}`",
        f"- Worktree dirty at freeze: `{str(payload['worktree_dirty_at_freeze']).lower()}`",
        "- Training seeds: 0, 1, 2, 3, 4",
        "- Diagnostic smoke seed: 9911",
        "- Long jobs launched by this freeze: no",
        "",
        "## Frozen mechanisms",
        "",
        "Random-k1 selects exactly one uniformly pseudo-random valid teammate and one uniformly pseudo-random valid visible attacker independently. The deterministic rank key is the frozen training seed, semantic stream, quantized ego/candidate observation, and stable entity slot. It consumes no global RNG state.",
        "",
        "Untyped/shared-message k1 retains canonical nearest-per-type selection and shares one edge encoder and one message MLP between DD and AD. It adds no type token; node encoders, masked aggregation, context path, residual update, and action head remain unchanged.",
        "",
        "## Actor parameter counts",
        "",
        f"- Canonical k1: {counts['canonical_k1']:,}",
        f"- Random-k1: {counts['random_k1']:,}",
        f"- Untyped/shared-message k1: {counts['untyped_k1']:,}",
        "",
        "The shared condition has lower capacity as an unavoidable consequence of weight sharing; inference is restricted to typed versus shared processing under these implemented architectures.",
        "",
        "## Frozen files",
        "",
        "| Path | SHA-256 |",
        "|---|---|",
        *(f"| `{row['path']}` | `{row['sha256']}` |" for row in files),
        "",
        "## Evaluation language",
        "",
        "The 400-scenario result is a frozen-checkpoint evaluation on the precommitted bank. It is not a new researcher-blind confirmation. No method definition may change after full training or evaluation starts.",
    ]
    (ROOT / FREEZE_REPORT).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def freeze_checkpoints() -> dict[str, Any]:
    """Freeze all validation-selected checkpoints before final evaluation."""
    from scripts.kbs.final_mechanism_ablations_common import require_protocol_freeze

    protocol = require_protocol_freeze()
    expected_counts = protocol["actor_parameter_counts"]
    records = []
    for slug, method in METHODS.items():
        for seed in TRAINING_SEEDS:
            source = checkpoint(slug, seed)
            if not source.is_file():
                raise FileNotFoundError(f"full training is incomplete: {source}")
            payload = load_checkpoint(source, "cpu")
            learning = payload["learning_config"]
            if learning["actor_encoder"] != method.actor_encoder or learning["graph_top_k"] != 1:
                raise RuntimeError(f"checkpoint does not match frozen method: {source}")
            actor_parameters = sum(
                int(value.numel()) for value in payload["actor_state_dict"].values()
            )
            if actor_parameters != expected_counts[slug]:
                raise RuntimeError(f"checkpoint parameter count mismatch: {source}")
            validation = payload.get("best_evaluation_metrics", {})
            rank = validation.get("selection_rank", [])
            records.append(
                {
                    "method": slug,
                    "label": method.label,
                    "training_seed": seed,
                    "path": source.relative_to(ROOT).as_posix(),
                    "checkpoint_step": int(payload["global_step"]),
                    "validation_interception": float(validation["interception_rate"]),
                    "feasible": bool(rank and float(rank[0]) == 1.0),
                    "sha256": sha256(source),
                    "actor_parameter_count": actor_parameters,
                }
            )
    result = {
        "protocol_freeze_sha256": sha256(ROOT / PROTOCOL_FREEZE_JSON),
        "checkpoints": records,
    }
    target = ROOT / CHECKPOINT_FREEZE_JSON
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# Final mechanism-ablation selected checkpoints",
        "",
        "Selected only by the frozen validation rule and hashed before common-test or bank evaluation.",
        "",
        "| Method | Seed | Step | Validation interception | Feasible | Actor parameters | SHA-256 | Path |",
        "|---|---:|---:|---:|---|---:|---|---|",
        *(
            f"| {row['label']} | {row['training_seed']} | {row['checkpoint_step']} | "
            f"{row['validation_interception']:.6f} | {row['feasible']} | "
            f"{row['actor_parameter_count']} | `{row['sha256']}` | `{row['path']}` |"
            for row in records
        ),
    ]
    (ROOT / CHECKPOINT_REPORT).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def audit() -> None:
    """Print the committed audit without changing scientific state."""
    target = ROOT / "reports/kbs_final_mechanism_ablations_audit.md"
    if not target.is_file():
        raise FileNotFoundError(target)
    _assert_matched_configs()
    print(target.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "protocol", "checkpoints"))
    args = parser.parse_args()
    if args.action == "audit":
        audit()
        return 0
    payload = freeze_protocol() if args.action == "protocol" else freeze_checkpoints()
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
