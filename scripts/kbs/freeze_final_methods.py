"""Freeze final KBS methods, configurations, and selected checkpoints by hash."""

from __future__ import annotations

import json
import subprocess

from scripts.kbs.final_strengthening_common import FROZEN_METHODS, REPORT_DIR, ROOT, sha256


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> int:
    branch = _git("branch", "--show-current")
    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain"))
    rows: list[dict[str, object]] = []
    lines = [
        "# KBS final method freeze",
        "",
        f"- branch: {branch}",
        f"- repository base commit: {commit}",
        f"- worktree dirty at freeze: {str(dirty).lower()}",
        "- training seeds: 0, 1, 2, 3, 4",
        "- checkpoint selection: frozen selected best_mission.pt files",
        "- policy tuning after confirmatory access: prohibited",
        "",
        "The repository contains earlier uncommitted research-stage changes. Consequently, the",
        "freeze identifies every method-defining config and checkpoint by SHA-256 rather than",
        "pretending that the base Git commit alone reconstructs the working tree.",
        "",
        "| Method | Seed | Actor parameters | Config | Config SHA-256 | Checkpoint | Checkpoint SHA-256 |",
        "|---|---:|---:|---|---|---|---|",
    ]
    for method in FROZEN_METHODS:
        config = ROOT / method.config
        if not config.is_file():
            raise FileNotFoundError(config)
        config_hash = sha256(config)
        for seed in range(5):
            checkpoint = method.checkpoint(seed)
            manifest = checkpoint.parents[1] / "manifest.json"
            if not checkpoint.is_file() or not manifest.is_file():
                raise FileNotFoundError(checkpoint)
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            checkpoint_hash = sha256(checkpoint)
            actor_parameters = int(payload["actor_parameter_count"])
            relative_checkpoint = checkpoint.relative_to(ROOT).as_posix()
            rows.append(
                {
                    "method": method.label,
                    "training_seed": seed,
                    "actor_parameters": actor_parameters,
                    "config": method.config.as_posix(),
                    "config_sha256": config_hash,
                    "checkpoint": relative_checkpoint,
                    "checkpoint_sha256": checkpoint_hash,
                }
            )
            lines.append(
                f"| {method.label} | {seed} | {actor_parameters} | {method.config} | "
                f"{config_hash} | {relative_checkpoint} | {checkpoint_hash} |"
            )
    lines.extend(
        (
            "",
            "## Scripted comparator",
            "",
            "Hungarian assignment is frozen as the repository assignment policy created by",
            "uav_swarm_defense.policies.base.create_policy; it has no learned checkpoint.",
            "",
            "## Freeze rule",
            "",
            "Confirmatory and OOD results may change the paper interpretation but must not change",
            "these configs, checkpoints, observation schemas, reward weights, or selection rules.",
            "",
        )
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "kbs_final_method_freeze.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    (REPORT_DIR / "kbs_final_method_freeze.json").write_text(
        json.dumps(
            {
                "branch": branch,
                "repository_base_commit": commit,
                "worktree_dirty": dirty,
                "training_seeds": list(range(5)),
                "methods": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"methods": len(FROZEN_METHODS), "checkpoints": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
