"""Compute training-seed-level journal statistics without episode pseudoreplication."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.journal_extension.common import (
    JOURNAL_PROTOCOL_VERSION,
    hardware_metadata,
    write_json,
)
from uav_swarm_defense.evaluation.statistics import (
    descriptive_statistics,
    paired_statistics,
)

METRICS = (
    "interception_rate",
    "penetrations",
    "perfect_defense",
    "deterministic_policy_return",
    "mean_interception_time",
    "unique_collision_events",
    "collision_pair_steps",
    "collision_contact_time_seconds",
    "episodes_with_collision",
    "minimum_defender_defender_separation",
    "boundary_entry_events",
    "boundary_contact_time_seconds",
    "total_energy_consumed",
    "energy_per_interception",
    "active_defender_time",
)


def _number(value: str) -> float:
    if value == "True":
        return 1.0
    if value == "False":
        return 0.0
    return float(value)


def _load(root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for metadata_path in sorted(root.rglob("journal_metadata.json")):
        metrics_path = metadata_path.with_name("episode_metrics.csv")
        if not metrics_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("journal_protocol_version") != JOURNAL_PROTOCOL_VERSION:
            raise ValueError(f"incompatible journal protocol in {metadata_path}")
        with metrics_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                record: dict[str, Any] = {**metadata, **row}
                interceptions = max(_number(row.get("interceptions", "0")), 1.0)
                record["energy_per_interception"] = (
                    _number(row["total_energy_consumed"]) / interceptions
                )
                records.append(record)
    if not records:
        raise ValueError(f"no journal episode metrics found under {root}")
    return records


def _group_key(row: dict[str, Any]) -> str:
    scenario = row.get("population") or row.get("ood_condition")
    top_k = row.get("actor_top_k")
    suffix = f"_topk{top_k}" if top_k is not None else ""
    return f"{row['condition']}__{row['method']}__{scenario}{suffix}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="outputs/journal_extension_v2")
    parser.add_argument("--output", default="reports/journal_extension_v2/statistics.json")
    parser.add_argument(
        "--per-seed", default="reports/journal_extension_v2/per_seed_statistics.csv"
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    args = parser.parse_args()
    rows = _load(Path(args.input))

    grouped: dict[str, dict[int | None, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        training_seed = row.get("training_seed")
        seed = None if training_seed is None else int(training_seed)
        grouped[_group_key(row)][seed].append(row)

    per_seed_rows: list[dict[str, Any]] = []
    seed_means: dict[str, dict[int | None, dict[str, float]]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for group, by_seed in sorted(grouped.items()):
        seed_means[group] = {}
        for training_seed, episode_rows in sorted(
            by_seed.items(), key=lambda item: -1 if item[0] is None else item[0]
        ):
            values = {
                metric: float(np.mean([_number(str(row[metric])) for row in episode_rows]))
                for metric in METRICS
            }
            seed_means[group][training_seed] = values
            per_seed_rows.append(
                {
                    "group": group,
                    "training_seed": "classical" if training_seed is None else training_seed,
                    "episodes": len(episode_rows),
                    **values,
                }
            )
        learned = [value for seed, value in seed_means[group].items() if seed is not None]
        source = learned or list(seed_means[group].values())
        summaries[group] = {
            metric: descriptive_statistics(
                [row[metric] for row in source],
                resamples=args.bootstrap_resamples,
                seed=9700 + index,
            )
            for index, metric in enumerate(METRICS)
        }

    comparisons = {
        "distance_vs_deepsets": ("mixed__deepsets", "mixed__distance"),
        "distance_vs_reachability_topk": (
            "mixed__reachability_topk",
            "mixed__distance",
        ),
        "distance_vs_hungarian": ("classical__hungarian", "mixed__distance"),
        "mixed_vs_fixed_distance": ("fixed__distance", "mixed__distance"),
    }
    paired: dict[str, Any] = {}
    scenarios = sorted(
        {key.rsplit("__", maxsplit=1)[-1] for key in seed_means if "topk" not in key}
    )
    for comparison, (reference_prefix, candidate_prefix) in comparisons.items():
        paired[comparison] = {}
        for scenario in scenarios:
            reference_key = f"{reference_prefix}__{scenario}"
            candidate_key = f"{candidate_prefix}__{scenario}"
            if reference_key not in seed_means or candidate_key not in seed_means:
                continue
            candidate = {
                seed: values
                for seed, values in seed_means[candidate_key].items()
                if seed is not None
            }
            reference = seed_means[reference_key]
            paired[comparison][scenario] = {}
            for index, metric in enumerate(METRICS):
                if None in reference:
                    reference_values = [reference[None][metric]] * len(candidate)
                else:
                    common = sorted(set(reference) & set(candidate))
                    reference_values = [reference[seed][metric] for seed in common]
                    candidate = {seed: candidate[seed] for seed in common}
                candidate_values = [candidate[seed][metric] for seed in sorted(candidate)]
                if not candidate_values:
                    continue
                paired[comparison][scenario][metric] = paired_statistics(
                    reference_values,
                    candidate_values,
                    resamples=args.bootstrap_resamples,
                    seed=9800 + index,
                )

    destination = Path(args.per_seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = list(per_seed_rows[0])
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_seed_rows)
    write_json(
        args.output,
        {
            "metadata": {
                **hardware_metadata(),
                "journal_protocol_version": JOURNAL_PROTOCOL_VERSION,
            },
            "independent_replicate": "training_seed",
            "bootstrap_resamples": args.bootstrap_resamples,
            "metrics": list(METRICS),
            "groups": summaries,
            "per_seed_means": seed_means,
            "paired_differences": paired,
        },
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
