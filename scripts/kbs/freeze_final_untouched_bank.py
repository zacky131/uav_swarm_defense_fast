"""Prepare and seal the prospective 500-scenario final evaluation bank."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Iterator
from typing import Any

from scripts.kbs.final_bank_common import (
    FINAL_BANK_FREEZE,
    FINAL_BANK_METHOD_FREEZE,
    FINAL_BANK_SEEDS,
    METHODS,
    ROOT,
    TRAINING_SEEDS,
)
from scripts.kbs.final_completion_common import require_checkpoint_freeze
from scripts.kbs.final_strengthening_common import sha256

FIRST_FINAL_SEED = 4_200_000
FINAL_BANK_SIZE = 500


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def _seed_values(value: Any, key: str = "") -> Iterator[int]:
    if isinstance(value, dict):
        for child_key, child in value.items():
            if "seed" in child_key.lower():
                yield from _seed_values(child, child_key)
    elif isinstance(value, list):
        for child in value:
            yield from _seed_values(child, key)
    elif isinstance(value, int) and "seed" in key.lower():
        yield value


def _known_seed_sources() -> dict[str, set[int]]:
    """Collect all explicit seeds from prior configuration and run manifests."""
    paths = set((ROOT / "configs").rglob("*.json"))
    paths.update((ROOT / "runs").glob("*/manifest.json"))
    paths.update((ROOT / "reports").rglob("*manifest*.json"))
    paths.discard(ROOT / FINAL_BANK_SEEDS)
    sources: dict[str, set[int]] = {}
    for path in sorted(paths):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(payload, list) and all(isinstance(value, int) for value in payload):
            values = {int(value) for value in payload}
        else:
            values = set(_seed_values(payload))
        if values:
            sources[path.relative_to(ROOT).as_posix()] = values
    sources["frozen qualitative scenario"] = {6250}
    return sources


def _checkpoint_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for method in METHODS.values():
        config = ROOT / method.config
        if not config.is_file():
            raise FileNotFoundError(config)
        for seed in TRAINING_SEEDS:
            checkpoint = method.checkpoint(seed)
            manifest = checkpoint.parents[1] / "manifest.json"
            if not checkpoint.is_file() or not manifest.is_file():
                raise FileNotFoundError(checkpoint)
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
            records.append(
                {
                    "method": method.slug,
                    "label": method.label,
                    "training_seed": seed,
                    "config": method.config.as_posix(),
                    "config_sha256": sha256(config),
                    "path": checkpoint.relative_to(ROOT).as_posix(),
                    "sha256": sha256(checkpoint),
                    "actor_parameter_count": int(metadata["actor_parameter_count"]),
                    "selection_basis": "validation-only best_mission.pt",
                }
            )
    return records


def prepare() -> None:
    require_checkpoint_freeze()
    targets = [ROOT / FINAL_BANK_FREEZE, ROOT / FINAL_BANK_METHOD_FREEZE]
    if any(path.exists() for path in targets):
        raise RuntimeError("final-bank freeze artifacts already exist; refusing to overwrite")
    seeds = list(range(FIRST_FINAL_SEED, FIRST_FINAL_SEED + FINAL_BANK_SIZE))
    sources = _known_seed_sources()
    overlaps = {
        source: sorted(set(seeds) & values)
        for source, values in sources.items()
        if set(seeds) & values
    }
    if overlaps:
        raise RuntimeError(f"prospective seed overlap detected: {overlaps}")
    seed_path = ROOT / FINAL_BANK_SEEDS
    if seed_path.is_file():
        existing = json.loads(seed_path.read_text(encoding="utf-8"))
        if existing != seeds:
            raise RuntimeError("tracked final-bank manifest differs from the frozen seed range")
        subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", seed_path.relative_to(ROOT).as_posix()],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", seed_path.relative_to(ROOT).as_posix()],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
    else:
        seed_path.parent.mkdir(parents=True, exist_ok=True)
        seed_path.write_text(json.dumps(seeds, indent=2) + "\n", encoding="utf-8")
    method_path = ROOT / FINAL_BANK_METHOD_FREEZE
    method_path.parent.mkdir(parents=True, exist_ok=True)
    method_path.write_text(
        json.dumps(
            {
                "schema": "kbs-final-untouched-method-freeze-v1",
                "prepared_at_git_commit": _git("rev-parse", "HEAD"),
                "training_seeds": list(TRAINING_SEEDS),
                "checkpoints": _checkpoint_records(),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    audit = {
        "schema": "kbs-final-untouched-bank-v1",
        "status": "prepared-not-yet-accessible",
        "scenario_generation_protocol": (
            "fixed-team multi-wave EnvironmentConfig; each integer is passed unchanged to "
            "UAVSwarmDefenseParallelEnv.reset(seed=seed)"
        ),
        "environment_config": "configs/stage2/fixed_team_multi_wave.yaml",
        "count": len(seeds),
        "first_seed": seeds[0],
        "last_seed": seeds[-1],
        "manifest": FINAL_BANK_SEEDS.as_posix(),
        "manifest_sha256": sha256(seed_path),
        "prepared_at_git_commit": _git("rev-parse", "HEAD"),
        "manifest_git_commit": None,
        "known_seed_sources_checked": {
            source: len(values) for source, values in sorted(sources.items())
        },
        "overlaps": overlaps,
        "policy_access_permitted": False,
    }
    (ROOT / FINAL_BANK_FREEZE).write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "prepared", "seeds": len(seeds), "overlaps": overlaps}, indent=2))


def seal() -> None:
    seed_path = ROOT / FINAL_BANK_SEEDS
    freeze_path = ROOT / FINAL_BANK_FREEZE
    method_path = ROOT / FINAL_BANK_METHOD_FREEZE
    for path in (seed_path, freeze_path, method_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    # The scenario manifest is source-controlled; generated checkpoint and
    # freeze records remain local in the code-only public repository.
    for path in (seed_path,):
        subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", path.relative_to(ROOT).as_posix()],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", path.relative_to(ROOT).as_posix()],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
    manifest_commit = _git("log", "-1", "--format=%H", "--", FINAL_BANK_SEEDS.as_posix())
    payload = json.loads(freeze_path.read_text(encoding="utf-8"))
    if payload["manifest_sha256"] != sha256(seed_path) or payload["overlaps"]:
        raise RuntimeError("prepared final-bank freeze failed integrity checks")
    payload.update(
        {
            "status": "sealed-before-first-policy-access",
            "manifest_git_commit": manifest_commit,
            "sealed_from_git_commit": _git("rev-parse", "HEAD"),
            "policy_access_permitted": True,
        }
    )
    freeze_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# Final untouched-bank freeze",
        "",
        "- Status: sealed before first policy access",
        "- Scenarios: 500 fixed-team multi-wave resets",
        f"- Seed range: {payload['first_seed']}--{payload['last_seed']}",
        f"- Manifest SHA-256: `{payload['manifest_sha256']}`",
        f"- Manifest Git commit: `{manifest_commit}`",
        "- Seed overlap with known training, validation, test, OOD, and qualitative manifests: zero",
        "- Frozen learned policies: five methods x five training seeds",
        "",
        "The manifest must not be changed after this seal. Evaluation may change interpretation only;",
        "it may not trigger checkpoint reselection, hyperparameter changes, or retraining.",
        "",
    ]
    freeze_path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": "sealed", "manifest_git_commit": manifest_commit}, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "seal"))
    args = parser.parse_args()
    prepare() if args.action == "prepare" else seal()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
