"""Compare non-learning heuristic baselines against learned DRG-MARL policies (Experiment D)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def load_aggregate(directory: Path) -> dict[str, Any] | None:
    p = directory / "aggregate_metrics.json"
    if p.is_file():
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    return None


def get_metric(data: dict[str, Any], *keys: str) -> float:
    for k in keys:
        if k in data and data[k] is not None:
            try:
                return float(data[k])
            except (ValueError, TypeError):
                continue
    return np.nan


def extract_metric_row(label: str, data: dict[str, Any]) -> dict[str, Any]:
    return {
        "controller": label,
        "mean_interception_rate": get_metric(data, "mean_interception_rate", "interception_rate_mean"),
        "perfect_defense_rate": get_metric(data, "perfect_defense_rate", "perfect_defense_mean"),
        "mean_penetrations": get_metric(data, "mean_penetrations", "penetrations_mean"),
        "mean_collisions": get_metric(data, "mean_collisions", "collision_count_mean"),
        "mean_unique_collisions": get_metric(data, "mean_unique_collision_events", "unique_collision_events_mean"),
        "collision_contact_fraction": get_metric(data, "mean_collision_contact_fraction", "collision_contact_fraction_mean"),
        "boundary_contact_fraction": get_metric(data, "mean_boundary_contact_fraction", "boundary_contact_fraction_mean"),
        "mean_energy_consumption": get_metric(data, "mean_energy_consumption", "energy_consumption_mean"),
        "mean_episode_duration": get_metric(data, "mean_episode_duration", "episode_duration_mean"),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heuristic-dir", type=Path, required=True)
    parser.add_argument("--learned-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    # 1. Common test comparison
    common_rows: list[dict[str, Any]] = []

    heuristic_labels = [
        ("nearest_pursuit", "Heuristic: Nearest Pursuit"),
        ("hungarian_pursuit", "Heuristic: Hungarian Pursuit"),
        ("hungarian_lead", "Heuristic: Hungarian Lead Guidance"),
    ]
    for key, name in heuristic_labels:
        h_dir = args.heuristic_dir / f"{key}_common_test"
        data = load_aggregate(h_dir)
        if data:
            common_rows.append(extract_metric_row(name, data))

    # Learned policies from long_eval
    for cond, name in [
        ("k1", "Learned DRG-MARL (k=1)"),
        ("k2", "Learned DRG-MARL (k=2)"),
        ("k4", "Learned DRG-MARL (k=4)"),
        ("all", "Learned DRG-MARL (All-valid)"),
    ]:
        seed_datas = []
        for s in range(5):
            d = load_aggregate(args.learned_dir / f"{cond}_seed{s}")
            if d:
                seed_datas.append(d)
        if seed_datas:
            inter = [get_metric(d, "mean_interception_rate", "interception_rate_mean") for d in seed_datas]
            perf = [get_metric(d, "perfect_defense_rate", "perfect_defense_mean") for d in seed_datas]
            pen = [get_metric(d, "mean_penetrations", "penetrations_mean") for d in seed_datas]
            coll = [get_metric(d, "mean_collisions", "collision_count_mean") for d in seed_datas]
            u_coll = [get_metric(d, "mean_unique_collision_events", "unique_collision_events_mean") for d in seed_datas]
            c_frac = [get_metric(d, "mean_collision_contact_fraction", "collision_contact_fraction_mean") for d in seed_datas]
            b_frac = [get_metric(d, "mean_boundary_contact_fraction", "boundary_contact_fraction_mean") for d in seed_datas]
            energy = [get_metric(d, "mean_energy_consumption", "energy_consumption_mean") for d in seed_datas]
            dur = [get_metric(d, "mean_episode_duration", "episode_duration_mean") for d in seed_datas]

            common_rows.append({
                "controller": f"{name} (5-seed mean)",
                "mean_interception_rate": float(np.nanmean(inter)),
                "perfect_defense_rate": float(np.nanmean(perf)),
                "mean_penetrations": float(np.nanmean(pen)),
                "mean_collisions": float(np.nanmean(coll)),
                "mean_unique_collisions": float(np.nanmean(u_coll)),
                "collision_contact_fraction": float(np.nanmean(c_frac)),
                "boundary_contact_fraction": float(np.nanmean(b_frac)),
                "mean_energy_consumption": float(np.nanmean(energy)),
                "mean_episode_duration": float(np.nanmean(dur)),
            })

    write_csv(args.output / "common_test_comparison.csv", common_rows)

    # 2. Scale 8D/40A comparison
    scale_rows: list[dict[str, Any]] = []
    for key, name in heuristic_labels:
        h_dir = args.heuristic_dir / f"{key}_scale8d40a"
        data = load_aggregate(h_dir)
        if data:
            scale_rows.append(extract_metric_row(name, data))

    # Also check scale_eval if present
    scale_eval_dir = Path("results/extension_review/scale_eval")
    if scale_eval_dir.exists():
        for cond, name in [
            ("k1", "Learned Scale 8x40 (k=1)"),
            ("k2", "Learned Scale 8x40 (k=2)"),
            ("k4", "Learned Scale 8x40 (k=4)"),
            ("k8", "Learned Scale 8x40 (k=8)"),
            ("all", "Learned Scale 8x40 (All-valid)"),
        ]:
            s_data = []
            for s in range(5):
                d = load_aggregate(scale_eval_dir / f"{cond}_seed{s}_on_scale")
                if d:
                    s_data.append(d)
            if s_data:
                inter = [get_metric(d, "mean_interception_rate", "interception_rate_mean") for d in s_data]
                perf = [get_metric(d, "perfect_defense_rate", "perfect_defense_mean") for d in s_data]
                pen = [get_metric(d, "mean_penetrations", "penetrations_mean") for d in s_data]
                coll = [get_metric(d, "mean_collisions", "collision_count_mean") for d in s_data]
                scale_rows.append({
                    "controller": f"{name} (5-seed mean)",
                    "mean_interception_rate": float(np.nanmean(inter)),
                    "perfect_defense_rate": float(np.nanmean(perf)),
                    "mean_penetrations": float(np.nanmean(pen)),
                    "mean_collisions": float(np.nanmean(coll)),
                    "mean_unique_collisions": float(np.nanmean([get_metric(d, "mean_unique_collision_events", "unique_collision_events_mean") for d in s_data])),
                    "collision_contact_fraction": float(np.nanmean([get_metric(d, "mean_collision_contact_fraction", "collision_contact_fraction_mean") for d in s_data])),
                    "boundary_contact_fraction": float(np.nanmean([get_metric(d, "mean_boundary_contact_fraction", "boundary_contact_fraction_mean") for d in s_data])),
                    "mean_energy_consumption": float(np.nanmean([get_metric(d, "mean_energy_consumption", "energy_consumption_mean") for d in s_data])),
                    "mean_episode_duration": float(np.nanmean([get_metric(d, "mean_episode_duration", "episode_duration_mean") for d in s_data])),
                })

    write_csv(args.output / "scale8d40a_comparison.csv", scale_rows)

    # 3. OOD comparison
    ood_configs = [
        "ood_population_3d8a",
        "ood_population_5d16a",
        "ood_population_6d24a",
        "ood_population_8d40a",
        "ood_dynamics",
        "ood_attacker_strategies",
        "ood_sector_concentration",
        "ood_staggered_decoys_robustness",
    ]
    ood_rows: list[dict[str, Any]] = []
    for ood in ood_configs:
        for key, name in heuristic_labels:
            h_dir = args.heuristic_dir / f"{key}_{ood}"
            data = load_aggregate(h_dir)
            if data:
                row = extract_metric_row(f"{name}", data)
                row["scenario"] = ood
                ood_rows.append(row)

    write_csv(args.output / "ood_comparison.csv", ood_rows)

    print(f"Successfully generated heuristic comparisons in {args.output}")
    print(f"  - common_test_comparison.csv ({len(common_rows)} rows)")
    print(f"  - scale8d40a_comparison.csv ({len(scale_rows)} rows)")
    print(f"  - ood_comparison.csv ({len(ood_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
