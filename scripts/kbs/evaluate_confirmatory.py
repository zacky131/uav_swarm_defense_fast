"""Evaluate frozen methods once on the committed untouched confirmatory scenarios."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.kbs.common import ROOT, complete_evaluation
from scripts.kbs.final_strengthening_common import (
    CONFIRMATORY_SEEDS,
    FIGURE_DIR,
    FINAL_ENV,
    FINAL_OUTPUT,
    FROZEN_METHODS,
    REPORT_DIR,
    TABLE_DIR,
    five_seed_statistics,
    latex_escape,
    load_json,
    sha256,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.evaluation.paired_evaluation import write_paired_policy_outputs
from uav_swarm_defense.evaluation.rollout import run_episode
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.policies.base import create_policy

EXPECTED_HASH = "2ea15cc85f9c4387e4f0c1bbcec79eab406d21abafa5ea8da58e9cb9a19729f0"


def _require_frozen_manifest() -> list[int]:
    manifest = ROOT / CONFIRMATORY_SEEDS
    if sha256(manifest) != EXPECTED_HASH:
        raise RuntimeError("confirmatory manifest hash differs from the committed freeze")
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(CONFIRMATORY_SEEDS)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if tracked.returncode:
        raise RuntimeError("confirmatory manifest must be committed before evaluation")
    seeds = [int(seed) for seed in load_json(CONFIRMATORY_SEEDS)]
    if len(seeds) != 400 or len(set(seeds)) != 400:
        raise RuntimeError("confirmatory manifest must contain exactly 400 unique seeds")
    return seeds


def _decode(row: dict[str, Any]) -> dict[str, Any]:
    decoded: dict[str, Any] = {}
    for key, value in row.items():
        if value in {"True", "False"}:
            decoded[key] = value == "True"
            continue
        if isinstance(value, str) and value.startswith("["):
            try:
                decoded[key] = json.loads(value)
                continue
            except json.JSONDecodeError:
                pass
        try:
            decoded[key] = float(value)
        except (TypeError, ValueError):
            decoded[key] = value
    return decoded


def _evaluate_hungarian(environment: Any, seeds: list[int], target: Path) -> list[dict[str, Any]]:
    existing = complete_evaluation(target, seeds)
    if existing is not None:
        print("SKIP complete: hungarian", flush=True)
        return [_decode(row) for row in existing]
    policy = create_policy("assignment")
    env = UAVSwarmDefenseParallelEnv(environment)
    rows = []
    for index, seed in enumerate(seeds, start=1):
        metrics, _ = run_episode(env, policy, seed)
        metrics["episode_seed"] = seed
        metrics["deterministic_policy_return"] = metrics.get("episode_return", 0.0)
        rows.append(metrics)
        if index % 25 == 0:
            print(f"Hungarian confirmatory: {index}/{len(seeds)}", flush=True)
    env.close()
    target.mkdir(parents=True, exist_ok=True)
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (target / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (target / "aggregate_metrics.json").write_text(
        json.dumps({"episodes": len(rows)}, indent=2) + "\n", encoding="utf-8"
    )
    return rows


def _write_results(rows: list[dict[str, Any]]) -> None:
    method_rows: list[dict[str, Any]] = []
    method_values: dict[str, list[float]] = {}
    for method_index, method in enumerate(FROZEN_METHODS):
        values = []
        for training_seed in range(5):
            selected = [
                row
                for row in rows
                if row["method"] == method.label and int(row["training_seed"]) == training_seed
            ]
            if len(selected) != 400:
                raise RuntimeError(
                    f"incomplete confirmatory rows for {method.label} seed {training_seed}"
                )
            values.append(float(np.mean([float(row["interception_rate"]) for row in selected])))
        stats = five_seed_statistics(values, seed=12000 + method_index)
        method_values[method.label] = values
        method_rows.append(
            {
                "method": method.label,
                "seed_0": f"{values[0]:.4f}",
                "seed_1": f"{values[1]:.4f}",
                "seed_2": f"{values[2]:.4f}",
                "seed_3": f"{values[3]:.4f}",
                "seed_4": f"{values[4]:.4f}",
                "mean": f"{stats['mean']:.4f}",
                "sample_SD": f"{stats['standard_deviation']:.4f}",
                "median": f"{stats['median']:.4f}",
                "IQR": f"{stats['iqr']:.4f}",
                "95%_CI": f"[{stats['ci95_lower']:.4f}, {stats['ci95_upper']:.4f}]",
            }
        )
    hungarian_rows = [row for row in rows if row["method"] == "Hungarian"]
    if len(hungarian_rows) != 400:
        raise RuntimeError("incomplete confirmatory rows for Hungarian")
    hungarian_values = [float(row["interception_rate"]) for row in hungarian_rows]
    method_rows.append(
        {
            "method": "Hungarian",
            "seed_0": "not applicable",
            "seed_1": "not applicable",
            "seed_2": "not applicable",
            "seed_3": "not applicable",
            "seed_4": "not applicable",
            "mean": f"{np.mean(hungarian_values):.4f}",
            "sample_SD": "not applicable",
            "median": f"{np.median(hungarian_values):.4f}",
            "IQR": f"{np.percentile(hungarian_values, 75) - np.percentile(hungarian_values, 25):.4f}",
            "95%_CI": "not applicable (scripted policy)",
        }
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for csv_path in (
        REPORT_DIR / "kbs_confirmatory_results.csv",
        TABLE_DIR / "kbs_confirmatory_results.csv",
    ):
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(method_rows[0]))
            writer.writeheader()
            writer.writerows(method_rows)
    markdown = [
        "# Untouched confirmatory results",
        "",
        "Training seed is the independent replicate; scenario-paired differences below are descriptive.",
        "",
        "| " + " | ".join(method_rows[0]) + " |",
        "|" + "|".join("---" for _ in method_rows[0]) + "|",
        *("| " + " | ".join(str(row[key]) for key in method_rows[0]) + " |" for row in method_rows),
    ]
    comparisons = (
        "DeepSets",
        "MAGAT-inspired PPO",
        "CASEC-inspired sparse PPO",
        "Reachability Top-k",
        "Flat-M2-Curriculum-Matched",
    )
    distance_by_scenario = {
        seed: float(
            np.mean(
                [
                    float(row["interception_rate"])
                    for row in rows
                    if row["method"] == "Distance Relation" and int(row["episode_seed"]) == seed
                ]
            )
        )
        for seed in sorted({int(row["episode_seed"]) for row in rows})
    }
    markdown.extend(("", "## Descriptive paired-scenario differences", ""))
    for other in comparisons:
        differences = []
        for scenario_seed, distance_value in distance_by_scenario.items():
            other_values = [
                float(row["interception_rate"])
                for row in rows
                if row["method"] == other and int(row["episode_seed"]) == scenario_seed
            ]
            differences.append(distance_value - float(np.mean(other_values)))
        stat = {
            "mean": float(np.mean(differences)),
            "lower": float(np.percentile(differences, 2.5)),
            "upper": float(np.percentile(differences, 97.5)),
        }
        markdown.append(
            f"- Distance - {other}: {stat['mean']:.4f} "
            f"[scenario-difference 2.5/97.5 percentiles {stat['lower']:.4f}, {stat['upper']:.4f}]"
        )
    (REPORT_DIR / "kbs_confirmatory_results.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    fields = list(method_rows[0])
    latex = [
        r"\begin{table*}[t]",
        r"\centering\scriptsize",
        r"\caption{Untouched 400-scenario confirmatory evaluation. Training seed is the replicate.}",
        r"\label{tab:kbs-confirmatory}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{" + "l" * len(fields) + "}",
        r"\toprule",
        " & ".join(latex_escape(field.replace("_", " ")) for field in fields) + r" \\",
        r"\midrule",
    ]
    for row in method_rows:
        latex.append(" & ".join(latex_escape(row[field]) for field in fields) + r" \\")
    latex.extend((r"\bottomrule", r"\end{tabular}}", r"\end{table*}"))
    latex_content = "\n".join(latex) + "\n"
    (REPORT_DIR / "kbs_confirmatory_results.tex").write_text(latex_content, encoding="utf-8")
    (TABLE_DIR / "kbs_confirmatory_results.tex").write_text(latex_content, encoding="utf-8")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10.5, 4.8))
    labels = [method.label for method in FROZEN_METHODS]
    for index, label in enumerate(labels):
        values = method_values[label]
        axis.scatter([index] * 5, values, alpha=0.75)
        axis.scatter(index, np.mean(values), marker="D", color="black", zorder=5)
    axis.set(
        xticks=range(len(labels)),
        xticklabels=labels,
        ylabel="Confirmatory interception",
        ylim=(0, 1.02),
    )
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(FIGURE_DIR / f"kbs_confirmatory_performance.{suffix}", dpi=300)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    seeds = _require_frozen_manifest()
    environment = load_config(FINAL_ENV)
    device = select_device(args.device)
    output = FINAL_OUTPUT / "confirmatory"
    combined: list[dict[str, Any]] = []
    for method in FROZEN_METHODS:
        for training_seed in range(5):
            checkpoint = method.checkpoint(training_seed)
            target = output / f"{method.slug}_seed{training_seed}"
            existing = complete_evaluation(target, seeds)
            if existing is None:
                if args.summarize_only:
                    raise RuntimeError(f"missing confirmatory unit: {target}")
                print(f"EVALUATE: {method.label} seed {training_seed}", flush=True)
                method_episode_rows, _ = evaluate_checkpoint(
                    checkpoint, environment, seeds, target, device
                )
            else:
                print(f"SKIP complete: {method.label} seed {training_seed}", flush=True)
                method_episode_rows = [_decode(row) for row in existing]
            combined.extend(
                {
                    "policy": f"{method.slug}_seed{training_seed}",
                    "method": method.label,
                    "training_seed": training_seed,
                    **row,
                }
                for row in method_episode_rows
            )
    hungarian_target = output / "hungarian"
    hungarian = complete_evaluation(hungarian_target, seeds)
    if hungarian is None and args.summarize_only:
        raise RuntimeError(f"missing confirmatory unit: {hungarian_target}")
    hungarian_rows = (
        _evaluate_hungarian(environment, seeds, hungarian_target)
        if hungarian is None
        else [_decode(row) for row in hungarian]
    )
    combined.extend(
        {"policy": "hungarian", "method": "Hungarian", "training_seed": -1, **row}
        for row in hungarian_rows
    )
    write_paired_policy_outputs(combined, output)
    _write_results(combined)
    print(
        json.dumps(
            {
                "status": "complete",
                "learned_checkpoints": 35,
                "episodes_per_checkpoint": len(seeds),
                "manifest_sha256": EXPECTED_HASH,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
