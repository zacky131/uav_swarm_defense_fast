#!/usr/bin/env python
"""Merge the frozen Stage 3 matrix with only the missing seed-3/4 evaluations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

EXTENSION_POLICIES = {
    *{f"mappo_fixed_seed{seed}__best" for seed in (3, 4)},
    *{
        f"stage3_{method}_final_seed{seed}__best_mission"
        for method in ("flat_graph_critic", "reachability_graph_critic")
        for seed in (3, 4)
    },
}


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_extension(rows: list[dict[str, str]], expected_episodes: int) -> set[int]:
    counts = Counter(row["policy"] for row in rows)
    if set(counts) != EXTENSION_POLICIES:
        missing = sorted(EXTENSION_POLICIES - set(counts))
        unexpected = sorted(set(counts) - EXTENSION_POLICIES)
        raise ValueError(
            f"extension policy mismatch; missing={missing}, unexpected={unexpected}"
        )
    wrong = {policy: count for policy, count in counts.items() if count != expected_episodes}
    if wrong:
        raise ValueError(f"extension episode counts are incomplete: {wrong}")
    seed_sets = {
        policy: {int(row["episode_seed"]) for row in rows if row["policy"] == policy}
        for policy in EXTENSION_POLICIES
    }
    reference = next(iter(seed_sets.values()))
    if len(reference) != expected_episodes or any(seeds != reference for seeds in seed_sets.values()):
        raise ValueError("extension policies do not share the exact protected scenario seeds")
    return reference


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        default="outputs/stage3/sealed_primary/paired_episode_metrics.csv",
    )
    parser.add_argument(
        "--extension",
        default="outputs/stage3/five_seed_extension/paired_episode_metrics.csv",
    )
    parser.add_argument(
        "--output",
        default="outputs/stage3/five_seed_completion/paired_episode_metrics.csv",
    )
    parser.add_argument("--expected-episodes", type=int, default=100)
    args = parser.parse_args()

    base_path = Path(args.base)
    extension_path = Path(args.extension)
    output_path = Path(args.output)
    output_directory = output_path.parent
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(
            f"refusing to reuse non-empty completion directory: {output_directory}"
        )

    base_rows = _read(base_path)
    extension_rows = _read(extension_path)
    extension_seeds = _validate_extension(extension_rows, args.expected_episodes)
    base_policies = {row["policy"] for row in base_rows}
    overlap = base_policies & EXTENSION_POLICIES
    if overlap:
        raise ValueError(f"base matrix already contains extension policies: {sorted(overlap)}")
    reference_seeds = {
        int(row["episode_seed"]) for row in base_rows if row["policy"] == "random"
    }
    if reference_seeds != extension_seeds:
        raise ValueError("base and extension evaluations use different protected scenario seeds")

    merged = [*base_rows, *extension_rows]
    identifiers = [(row["policy"], int(row["episode_seed"])) for row in merged]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("duplicate policy/scenario rows found while merging")
    fields = sorted({key for row in merged for key in row})
    output_directory.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(merged)

    manifest: dict[str, Any] = {
        "base": str(base_path),
        "base_sha256": _sha256(base_path),
        "extension": str(extension_path),
        "extension_sha256": _sha256(extension_path),
        "output": str(output_path),
        "output_sha256": _sha256(output_path),
        "extension_policies": sorted(EXTENSION_POLICIES),
        "expected_episodes_per_policy": args.expected_episodes,
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        ).stdout.strip()
        or None,
        "provenance_note": (
            "post-hoc seed-count completion; the original frozen Stage 3 matrix is unchanged"
        ),
    }
    manifest_path = output_path.with_name("merge_manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"rows": len(merged), "output": str(output_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
