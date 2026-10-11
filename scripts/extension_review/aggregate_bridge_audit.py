"""Aggregate bridge audit evaluations for extension review (Experiment A)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def load_aggregate_metrics(directory: Path) -> dict[str, Any] | None:
    path = directory / "aggregate_metrics.json"
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_condition_seed(folder_name: str) -> tuple[str, int] | None:
    # Expected formats: k1_seed0, k4_seed1, all_valid_seed2, all_seed3, etc.
    parts = folder_name.split("_seed")
    if len(parts) == 2:
        try:
            return parts[0], int(parts[1])
        except ValueError:
            return None
    return None


def aggregate_dir(input_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not input_dir.exists():
        return rows

    for sub in sorted(input_dir.iterdir()):
        if not sub.is_dir():
            continue
        parsed = parse_condition_seed(sub.name)
        if not parsed:
            continue
        cond, seed = parsed
        data = load_aggregate_metrics(sub)
        if not data:
            continue

        row: dict[str, Any] = {
            "condition": cond,
            "seed": seed,
            "mean_interception_rate": data.get("mean_interception_rate", np.nan),
            "perfect_defense_rate": data.get("perfect_defense_rate", np.nan),
            "mean_penetrations": data.get("mean_penetrations", np.nan),
            "mean_collision_contact_fraction": data.get("mean_collision_contact_fraction", np.nan),
            "mean_boundary_contact_fraction": data.get("mean_boundary_contact_fraction", np.nan),
            "mean_energy_consumption": data.get("mean_energy_consumption", np.nan),
            "mean_episode_duration": data.get("mean_episode_duration", np.nan),
            "episodes": int(data.get("episodes", 0)),
        }
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def build_summary(
    bridge_rows: list[dict[str, Any]],
    final_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    # Group by condition
    conditions = sorted({r["condition"] for r in bridge_rows} | {r["condition"] for r in final_rows})
    summary: list[dict[str, Any]] = []

    for cond in conditions:
        b_seeds = [r for r in bridge_rows if r["condition"] == cond]
        f_seeds = [r for r in final_rows if r["condition"] == cond]

        b_inter = [r["mean_interception_rate"] for r in b_seeds if not np.isnan(r["mean_interception_rate"])]
        f_inter = [r["mean_interception_rate"] for r in f_seeds if not np.isnan(r["mean_interception_rate"])]

        b_perf = [r["perfect_defense_rate"] for r in b_seeds if not np.isnan(r["perfect_defense_rate"])]
        f_perf = [r["perfect_defense_rate"] for r in f_seeds if not np.isnan(r["perfect_defense_rate"])]

        summary.append({
            "condition": cond,
            "bridge_seeds_count": len(b_seeds),
            "bridge_interception_mean": float(np.mean(b_inter)) if b_inter else np.nan,
            "bridge_interception_std": float(np.std(b_inter, ddof=1)) if len(b_inter) > 1 else 0.0,
            "bridge_perfect_defense_mean": float(np.mean(b_perf)) if b_perf else np.nan,
            "final_t0_seeds_count": len(f_seeds),
            "final_t0_interception_mean": float(np.mean(f_inter)) if f_inter else np.nan,
            "final_t0_interception_std": float(np.std(f_inter, ddof=1)) if len(f_inter) > 1 else 0.0,
            "final_t0_perfect_defense_mean": float(np.mean(f_perf)) if f_perf else np.nan,
            "transfer_gap_interception": (
                (float(np.mean(f_inter)) - float(np.mean(b_inter)))
                if (b_inter and f_inter) else np.nan
            ),
        })
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge-dir", type=Path, required=True)
    parser.add_argument("--final-t0-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    bridge_rows = aggregate_dir(args.bridge_dir)
    final_rows = aggregate_dir(args.final_t0_dir)

    write_csv(args.output / "bridge_end_per_seed.csv", bridge_rows)
    write_csv(args.output / "final_env_t0_per_seed.csv", final_rows)

    summary_rows = build_summary(bridge_rows, final_rows)
    write_csv(args.output / "bridge_to_final_summary.csv", summary_rows)

    print(f"Successfully wrote bridge audit reports to {args.output}")
    print(f"  - bridge_end_per_seed.csv: {len(bridge_rows)} rows")
    print(f"  - final_env_t0_per_seed.csv: {len(final_rows)} rows")
    print(f"  - bridge_to_final_summary.csv: {len(summary_rows)} conditions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
