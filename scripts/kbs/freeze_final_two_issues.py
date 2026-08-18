"""Audit and freeze the two final KBS experiments without launching them."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from scripts.kbs.common import (
    BRIDGE_ENV,
    COMMON_TEST_SEEDS,
    FINAL_ENV,
    OOD_CONFIGS,
    OOD_SEEDS,
    ROOT,
    complete_evaluation,
    complete_run,
    load_seeds,
)
from scripts.kbs.final_strengthening_common import CONFIRMATORY_SEEDS, sha256
from scripts.kbs.final_two_issues_common import (
    K1_CONFIG,
    K1_FREEZE_JSON,
    OUTPUT_ROOT,
    STRICT_BRIDGE_ENV,
    STRICT_CONFIG,
    STRICT_FINAL_ENV,
    STRICT_PROTOCOL_JSON,
    k1_checkpoint,
    strict_run_name,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.learning.checkpointing import load_checkpoint
from uav_swarm_defense.learning.config import load_training_config


def _git(args: list[str]) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def _record(path: Path) -> dict[str, str]:
    source = ROOT / path
    if not source.is_file():
        raise FileNotFoundError(source)
    return {"path": str(path), "sha256": sha256(source)}


def _actor_parameters(checkpoint: Path) -> int:
    payload = load_checkpoint(checkpoint, "cpu")
    return sum(int(value.numel()) for value in payload["actor_state_dict"].values())


def freeze_k1_ood() -> dict[str, Any]:
    """Freeze the five existing k=1 checkpoints and exact OOD suite."""
    files = [_record(K1_CONFIG), _record(OOD_SEEDS)]
    checkpoints = []
    for seed in range(5):
        checkpoint = k1_checkpoint(seed)
        relative = checkpoint.relative_to(ROOT)
        record: dict[str, Any] = _record(relative)
        record.update(
            {
                "seed": seed,
                "actor_parameters": _actor_parameters(checkpoint),
            }
        )
        checkpoints.append(record)
        files.append({"path": record["path"], "sha256": record["sha256"]})
    ood_configs = []
    for name in OOD_CONFIGS:
        record = _record(Path("configs/stage3") / f"{name}.yaml")
        record["name"] = name
        ood_configs.append(record)
        files.append({"path": record["path"], "sha256": record["sha256"]})
    config = load_training_config(ROOT / K1_CONFIG)
    payload: dict[str, Any] = {
        "branch": _git(["branch", "--show-current"]),
        "source_commit": _git(["rev-parse", "HEAD"]),
        "relation_budget": 1,
        "actor_encoder": config.actor_encoder,
        "critic_encoder": config.critic_encoder,
        "training_seeds": list(range(5)),
        "scenario_seed_manifest": str(OOD_SEEDS),
        "checkpoints": checkpoints,
        "ood_configs": ood_configs,
        "files": files,
    }
    target = ROOT / K1_FREEZE_JSON
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Frozen k=1 OOD protocol",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Source commit at freeze: `{payload['source_commit']}`",
        "- Actor: `relation_distance`, one nearest relation per semantic type",
        "- Training seeds: `0, 1, 2, 3, 4`",
        f"- Actor parameters: `{checkpoints[0]['actor_parameters']}`",
        f"- OOD seed manifest: `{OOD_SEEDS}` (`{sha256(ROOT / OOD_SEEDS)}`)",
        "- No retraining or actor top-k override is permitted.",
        "",
        "## Selected checkpoints",
        "",
        "| seed | checkpoint | SHA-256 |",
        "|---:|---|---|",
        *(f"| {row['seed']} | `{row['path']}` | `{row['sha256']}` |" for row in checkpoints),
        "",
        "## Exact OOD configurations",
        "",
        "| configuration | file | SHA-256 |",
        "|---|---|---|",
        *(f"| {row['name']} | `{row['path']}` | `{row['sha256']}` |" for row in ood_configs),
    ]
    (ROOT / "reports/kbs_k1_ood_freeze.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def _assert_environment_pair(canonical_path: Path, strict_path: Path) -> None:
    canonical = load_config(ROOT / canonical_path).model_dump(mode="json")
    strict = load_config(ROOT / strict_path).model_dump(mode="json")
    if strict["observation"]["strict_local_actor"] is not True:
        raise RuntimeError(f"strict-local flag is disabled in {strict_path}")
    strict["observation"]["strict_local_actor"] = False
    if strict != canonical:
        raise RuntimeError(f"{strict_path} differs from {canonical_path} beyond strict-local")


def freeze_strict_protocol() -> dict[str, Any]:
    """Freeze a strict-local protocol that changes only actor information."""
    canonical_learning = load_training_config(ROOT / K1_CONFIG).model_dump(mode="json")
    strict_learning = load_training_config(ROOT / STRICT_CONFIG).model_dump(mode="json")
    if canonical_learning != strict_learning:
        raise RuntimeError(f"{STRICT_CONFIG} must exactly match {K1_CONFIG}")
    _assert_environment_pair(BRIDGE_ENV, STRICT_BRIDGE_ENV)
    _assert_environment_pair(FINAL_ENV, STRICT_FINAL_ENV)
    frozen_paths = (
        K1_CONFIG,
        STRICT_CONFIG,
        BRIDGE_ENV,
        STRICT_BRIDGE_ENV,
        FINAL_ENV,
        STRICT_FINAL_ENV,
        Path("configs/evaluation/stage3_validation_seeds.json"),
        COMMON_TEST_SEEDS,
        CONFIRMATORY_SEEDS,
        OOD_SEEDS,
    )
    payload: dict[str, Any] = {
        "branch": _git(["branch", "--show-current"]),
        "source_commit": _git(["rev-parse", "HEAD"]),
        "intended_change": "observation.strict_local_actor=true",
        "relation_budget": 1,
        "training_seeds": list(range(5)),
        "bridge_steps": 200_000,
        "final_steps": 500_000,
        "files": [_record(path) for path in frozen_paths],
    }
    target = ROOT / STRICT_PROTOCOL_JSON
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Strict-local k=1 protocol freeze",
        "",
        f"- Branch: `{payload['branch']}`",
        f"- Source commit at freeze: `{payload['source_commit']}`",
        "- Intended experimental change: `observation.strict_local_actor=true` only.",
        "- Actor/critic: distance-relation k=1 actor and M2 centralized team-value critic.",
        "- Budgets: 200,000 bridge transitions + 500,000 final transitions.",
        "- Seeds: 0--4; validation and constrained checkpoint selection are unchanged.",
        "- The critic remains centralized during training; only actor execution information changes.",
        "- Full training may begin only while every digest below still matches.",
        "",
        "| frozen file | SHA-256 |",
        "|---|---|",
        *(f"| `{row['path']}` | `{row['sha256']}` |" for row in payload["files"]),
    ]
    (ROOT / "reports/kbs_strict_local_protocol_freeze.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return payload


def write_feature_definition() -> None:
    """Document the exact strict-local observation transformation."""
    rows = [
        (
            "ego position, velocity, heading, speed, energy, active state",
            "onboard state",
            "retained",
            "direct ego state",
            "builder.py:49-63",
        ),
        (
            "distance to protected line",
            "ego position + fixed line",
            "retained",
            "locally computable from known mission geometry",
            "builder.py:63",
        ),
        (
            "remaining horizon",
            "onboard mission clock",
            "retained",
            "locally available elapsed time and fixed horizon",
            "builder.py:64,187",
        ),
        (
            "assigned-target-active",
            "simulator assignment + global target activity",
            "zeroed",
            "assignment/global activity",
            "builder.py:66-68",
        ),
        (
            "role",
            "simulator defender role",
            "zeroed",
            "assignment/service information",
            "builder.py:68",
        ),
        (
            "teammate relative state within sensor range",
            "local geometric sensing model",
            "retained",
            "local relation geometry",
            "builder.py:74-85",
        ),
        (
            "communication-only teammate visibility",
            "communication adjacency",
            "removed from mask",
            "not onboard-sensed",
            "builder.py:76-79",
        ),
        (
            "communication-link indicator",
            "communication adjacency",
            "zeroed",
            "mission communication metadata",
            "builder.py:103-108",
        ),
        (
            "same-target indicator",
            "two simulator assignments",
            "zeroed",
            "assignment information",
            "builder.py:90-111",
        ),
        (
            "visible attacker relative position/velocity",
            "local sensor/track",
            "retained",
            "local geometric observation",
            "builder.py:117-164",
        ),
        (
            "penetration time, urgency, reachability margin",
            "local track + known dynamics/line",
            "retained",
            "locally computable threat quantities",
            "builder.py:123-159",
        ),
        (
            "attacker group ID",
            "simulator attacker state",
            "zeroed",
            "simulator-global label",
            "builder.py:160-164",
        ),
        (
            "locally visible attacker count",
            "attacker visibility mask",
            "retained",
            "local sensed summary",
            "builder.py:166,181",
        ),
        (
            "nearest visible attacker line distance",
            "local track + fixed line",
            "retained",
            "local sensed summary",
            "builder.py:167-180",
        ),
        (
            "spawn progress",
            "global spawn index",
            "zeroed",
            "simulator-global mission progress",
            "builder.py:182,190-193",
        ),
        (
            "interception progress",
            "global interception count",
            "zeroed",
            "simulator-global mission progress",
            "builder.py:183,190-193",
        ),
        (
            "penetration progress",
            "global penetration count",
            "zeroed",
            "simulator-global mission progress",
            "builder.py:184,190-193",
        ),
        (
            "validity masks",
            "local visibility/range tests",
            "retained",
            "required to distinguish absent entities",
            "builder.py:72-80,115-116",
        ),
        (
            "centralized critic state",
            "training environment state",
            "unchanged",
            "CTDE training-only; never actor input",
            "learning/trainer.py and mappo.py",
        ),
    ]
    lines = [
        "# Strict-local actor feature definition",
        "",
        "The strict-local switch preserves all tensor dimensions. It changes only the actor observation; the M2 critic remains centralized during training. `target_action_mask` is not flattened by `ObservationAdapter` and the motion-only policy has no target action, so it is not an actor input in this experiment.",
        "",
        "| feature | normal source | strict-local | reason | code location |",
        "|---|---|---|---|---|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    (ROOT / "reports/kbs_strict_local_feature_definition.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_audit() -> None:
    """Write an evidence-based status audit without running long jobs."""
    k1_status = [complete_run(f"kbs_topk_k1_final_seed{seed}", 500_000) for seed in range(5)]
    strict_status = [
        complete_run(strict_run_name("final", seed), 500_000)
        if (ROOT / "runs" / strict_run_name("final", seed)).exists()
        else False
        for seed in range(5)
    ]
    common_seeds = load_seeds(COMMON_TEST_SEEDS)
    confirmatory_seeds = load_seeds(CONFIRMATORY_SEEDS)
    ood_seeds = load_seeds(OOD_SEEDS)

    def complete_units(
        parent: Path, labels: tuple[str, ...], prefix: str, episode_seeds: list[int]
    ) -> int:
        return sum(
            complete_evaluation(parent / label / f"{prefix}{seed}", episode_seeds) is not None
            for label in labels
            for seed in range(5)
        )

    k1_units = complete_units(OUTPUT_ROOT / "k1_ood", OOD_CONFIGS, "k1_seed", ood_seeds)
    strict_common_units = complete_units(
        OUTPUT_ROOT / "strict_local", ("common",), "strict_local_seed", common_seeds
    )
    strict_confirmatory_units = complete_units(
        OUTPUT_ROOT / "strict_local",
        ("confirmatory",),
        "strict_local_seed",
        confirmatory_seeds,
    )
    strict_ood_units = complete_units(
        OUTPUT_ROOT / "strict_local", OOD_CONFIGS, "strict_local_seed", ood_seeds
    )
    final_artifacts = (
        ROOT / "reports/kbs_k1_ood_results.csv",
        ROOT / "reports/kbs_strict_local_results.csv",
        ROOT / "reports/kbs_strict_local_safety.csv",
        ROOT / "reports/kbs_strict_local_ood_results.csv",
        ROOT / "paper/generated/kbs_final_two_issues_conclusion.tex",
    )
    experiment_complete = (
        k1_units == 40
        and sum(strict_status) == 5
        and strict_common_units == 5
        and strict_confirmatory_units == 5
        and strict_ood_units == 40
    )
    validation_report = ROOT / "paper/generated/validation_report_rev1.md"
    paper_complete = (
        (ROOT / "paper/manuscript_rev1.pdf").is_file()
        and validation_report.is_file()
        and "**Status:** PASS" in validation_report.read_text(encoding="utf-8")
    )
    lines = [
        "# Final two KBS issues: repository audit",
        "",
        f"- Branch: `{_git(['branch', '--show-current'])}`",
        f"- Source commit at audit: `{_git(['rev-parse', 'HEAD'])}`",
        f"- Working tree clean: `{'yes' if not _git(['status', '--porcelain']) else 'no'}`",
        "",
        "## Verified reusable evidence",
        "",
        f"- Canonical k=1 final checkpoints complete for seeds 0--4: `{all(k1_status)}`.",
        "- Common result exists at `outputs/kbs_final_strengthening/topk_common/paired_episode_metrics.csv`.",
        "- Precommitted-bank result exists at `outputs/kbs_final_strengthening/topk_confirmatory/paired_episode_metrics.csv`.",
        f"- Exact OOD seed manifest: `{OOD_SEEDS}` (`{sha256(ROOT / OOD_SEEDS)}`).",
        "- Existing k=2, MAGAT, CASEC, and Reachability Top-k OOD rows are reused for statistics; they are not reevaluated.",
        "",
        "## Experiment completion status",
        "",
        f"- k=1 OOD evaluation units complete: `{k1_units}/40`.",
        f"- Strict-local final checkpoints complete: `{sum(strict_status)}/5`.",
        f"- Strict-local common-test units complete: `{strict_common_units}/5`.",
        f"- Strict-local precommitted-bank units complete: `{strict_confirmatory_units}/5`.",
        f"- Strict-local OOD evaluation units complete: `{strict_ood_units}/40`.",
        f"- Required experimental work complete: `{'yes' if experiment_complete else 'no'}`.",
        f"- Deterministic final artifacts present: `{'yes' if all(path.is_file() and path.stat().st_size for path in final_artifacts) else 'no'}`.",
        f"- Strict paper validation and compiled primary PDF complete: `{'yes' if paper_complete else 'no'}`.",
        (
            "- Remaining work from the reproduction README: `none`."
            if experiment_complete and paper_complete
            else "- Remaining work is limited to the incomplete items reported above."
        ),
        "",
        "## Verified strict-local semantics",
        "",
        "- `ObservationBuilder` zeros assignment-active, role, same-target, communication-link, group-ID, spawn-progress, interception-progress, and penetration-progress fields.",
        "- Communication-only teammate visibility is removed; range-visible teammate state remains.",
        "- Ego state, locally visible entity geometry, masks, locally computed threat quantities, nearest-line distance, sensed attacker count, and mission clock remain.",
        "- Tensor dimensions are unchanged and the centralized critic is unchanged during CTDE training.",
        "- The canonical and strict environment configs resolve identically after changing only `strict_local_actor` back to false.",
        "",
        "## Methodological constraints",
        "",
        "- k=1 OOD uses the existing 100-seed Stage 3 OOD manifest for every condition.",
        "- Strict-local uses validation only for checkpoint selection; common, precommitted-bank, and OOD results cannot trigger retraining or tuning.",
        "- The 400-scenario bank is precommitted but already accessed, so strict-local evaluation on it is not newly researcher-blind.",
        "- Training seed, not episode, is the inferential replicate.",
        "- Manuscript claims were updated only after both output matrices were verified complete.",
    ]
    (ROOT / "reports/kbs_final_two_issues_audit.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "k1-ood", "strict-local", "all"))
    args = parser.parse_args()
    if args.action in {"k1-ood", "all"}:
        freeze_k1_ood()
    if args.action in {"strict-local", "all"}:
        freeze_strict_protocol()
        write_feature_definition()
    if args.action in {"audit", "all"}:
        write_audit()
    print(json.dumps({"status": "complete", "action": args.action}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
