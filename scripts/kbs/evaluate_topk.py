"""Freeze and evaluate the focused k={1,2,4,all-valid} sensitivity study."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.kbs.common import COMMON_TEST_SEEDS, ROOT, complete_evaluation, load_seeds
from scripts.kbs.final_strengthening_common import (
    CONFIRMATORY_SEEDS,
    FIGURE_DIR,
    FINAL_ENV,
    FINAL_OUTPUT,
    REPORT_DIR,
    five_seed_statistics,
    load_json,
    sha256,
    write_table,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.evaluation.paired_evaluation import write_paired_policy_outputs
from uav_swarm_defense.learning.checkpointing import load_checkpoint
from uav_swarm_defense.learning.device import select_device

CONFIRMATORY_HASH = "2ea15cc85f9c4387e4f0c1bbcec79eab406d21abafa5ea8da58e9cb9a19729f0"
CONDITIONS = {
    "k1": ("k=1", "kbs_topk_k1_final_seed{seed}", 3),
    "k2": ("k=2", "stage3_relation_distance_final_seed{seed}", 5),
    "k4": ("k=4", "kbs_topk_k4_final_seed{seed}", 8),
    "all_valid": ("all valid", "kbs_topk_all_valid_final_seed{seed}", "variable; at most 16"),
}


def _checkpoint(pattern: str, seed: int) -> Path:
    return ROOT / "runs" / pattern.format(seed=seed) / "checkpoints/best_mission.pt"


def _freeze() -> dict[str, Any]:
    records: dict[str, Any] = {}
    for condition, (_, pattern, retained) in CONDITIONS.items():
        checkpoints = []
        for seed in range(5):
            checkpoint = _checkpoint(pattern, seed)
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"top-k study is not ready; missing final checkpoint {checkpoint}"
                )
            payload = load_checkpoint(checkpoint, "cpu")
            checkpoints.append(
                {
                    "seed": seed,
                    "path": str(checkpoint.relative_to(ROOT)),
                    "sha256": sha256(checkpoint),
                    "actor_parameters": sum(
                        int(value.numel()) for value in payload["actor_state_dict"].values()
                    ),
                }
            )
        records[condition] = {
            "label": CONDITIONS[condition][0],
            "logical_retained_relations_including_context": retained,
            "checkpoints": checkpoints,
        }
    destination = REPORT_DIR / "kbs_topk_method_freeze.json"
    destination.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return records


def _require_confirmatory_ready() -> None:
    freeze = REPORT_DIR / "kbs_topk_method_freeze.json"
    common = FINAL_OUTPUT / "topk_common/paired_episode_metrics.csv"
    if not freeze.is_file() or not common.is_file():
        raise RuntimeError("run the frozen common-test top-k evaluation before confirmatory access")
    if sha256(ROOT / CONFIRMATORY_SEEDS) != CONFIRMATORY_HASH:
        raise RuntimeError("confirmatory seed manifest hash mismatch")
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(CONFIRMATORY_SEEDS)],
        cwd=ROOT,
        capture_output=True,
    )
    if tracked.returncode:
        raise RuntimeError("confirmatory seed manifest is not committed")


def _decode(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    decoded: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {}
        for key, value in row.items():
            if value in {"True", "False"}:
                item[key] = value == "True"
            else:
                try:
                    item[key] = float(value)
                except ValueError:
                    item[key] = value
        decoded.append(item)
    return decoded


def _summarize(combined: list[dict[str, Any]], partition: str) -> None:
    rows = []
    for index, (condition, (label, _, retained)) in enumerate(CONDITIONS.items()):
        values = []
        perfect = []
        collision = []
        for seed in range(5):
            selected = [
                row
                for row in combined
                if row["condition"] == condition and int(row["training_seed"]) == seed
            ]
            values.append(float(np.mean([float(row["interception_rate"]) for row in selected])))
            perfect.append(float(np.mean([float(row["perfect_defense"]) for row in selected])))
            collision.append(
                float(np.mean([float(row["collision_contact_time_seconds"]) for row in selected]))
            )
        stat = five_seed_statistics(values, seed=15100 + index)
        performance = load_json(
            ROOT / f"outputs/kbs_final_strengthening/topk_performance/{condition}.json"
        )
        cpu_batch4_us = (
            float(performance["devices"]["cpu"]["actor"]["4"]["p50_total_batch_latency_seconds"])
            * 1e6
        )
        rows.append(
            {
                "relation_budget": label,
                "seed_means": "; ".join(f"{value:.3f}" for value in values),
                "interception_mean": f"{stat['mean']:.3f}",
                "sample_SD": f"{stat['standard_deviation']:.3f}",
                "95%_CI": f"[{stat['ci95_lower']:.3f}, {stat['ci95_upper']:.3f}]",
                "perfect_defense": f"{np.mean(perfect):.3f}",
                "collision_contact_s": f"{np.mean(collision):.3f}",
                "CPU_batch4_us": f"{cpu_batch4_us:.1f}",
                "logical_relations": retained,
            }
        )
    stem = "kbs_topk_sensitivity" if partition == "common" else "kbs_topk_confirmatory"
    write_table(
        stem,
        rows,
        f"Focused relation-budget sensitivity on the frozen {partition} protocol.",
        f"tab:{stem.replace('_', '-')}",
    )
    common_path = REPORT_DIR / "kbs_topk_sensitivity.csv"
    confirmatory_path = REPORT_DIR / "kbs_topk_confirmatory.csv"
    if common_path.is_file() and confirmatory_path.is_file():
        figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
        for axis, title, path in zip(
            axes,
            ("Known common test (100 scenarios)", "Precommitted confirmatory (400 scenarios)"),
            (common_path, confirmatory_path),
            strict=True,
        ):
            with path.open(newline="", encoding="utf-8") as stream:
                plot_rows = list(csv.DictReader(stream))
            for x, row in enumerate(plot_rows):
                values = [float(value) for value in row["seed_means"].split("; ")]
                axis.scatter([x] * 5, values, color="#4C78A8", alpha=0.75)
                axis.scatter(x, np.mean(values), color="black", marker="D", zorder=4)
            axis.set(
                xticks=range(4),
                xticklabels=[item[0] for item in CONDITIONS.values()],
                title=title,
                ylim=(0, 1.02),
            )
            axis.grid(axis="y", alpha=0.25)
        axes[0].set_ylabel("Interception rate")
        figure.tight_layout()
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "pdf"):
            figure.savefig(FIGURE_DIR / f"kbs_topk_sensitivity.{suffix}", dpi=300)
        plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=("common", "confirmatory"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    _freeze()
    if args.partition == "confirmatory":
        _require_confirmatory_ready()
    seeds = (
        load_seeds(CONFIRMATORY_SEEDS)
        if args.partition == "confirmatory"
        else load_seeds(COMMON_TEST_SEEDS)
    )
    environment = load_config(FINAL_ENV)
    device = select_device(args.device)
    output = FINAL_OUTPUT / f"topk_{args.partition}"
    combined: list[dict[str, Any]] = []
    for condition, (label, pattern, _) in CONDITIONS.items():
        for seed in range(5):
            target = output / f"{condition}_seed{seed}"
            existing = complete_evaluation(target, seeds)
            if existing is None:
                print(f"EVALUATE {args.partition}: {label} seed {seed}", flush=True)
                episode_rows, _ = evaluate_checkpoint(
                    _checkpoint(pattern, seed), environment, seeds, target, device
                )
            else:
                print(f"SKIP complete: {target.name}", flush=True)
                episode_rows = _decode(existing)
            combined.extend(
                {
                    "policy": f"{condition}_seed{seed}",
                    "condition": condition,
                    "training_seed": seed,
                    **row,
                }
                for row in episode_rows
            )
    write_paired_policy_outputs(combined, output)
    _summarize(combined, args.partition)
    print(json.dumps({"partition": args.partition, "policies": 20, "episodes": len(seeds)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
