"""Rebuild rev16 evidence from existing artifacts, without training or rollouts.

Run from the repository root:
    conda run --no-capture-output -n zacks python scripts/extension_review/build_rev16_evidence.py

Original final_package reports remain unchanged. Checkpoint hashes below are
retrospective inventory hashes, not proof of which file an old evaluator loaded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from uav_swarm_defense.graph_learning.local_edges import deterministic_sticky_uniform_valid_mask

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ("k1", "k2", "k4", "all")
METRICS = (
    "mean_interception_rate",
    "perfect_defense_rate",
    "mean_penetrations",
    "mean_collision_contact_time_seconds",
    "mean_collision_contact_fraction",
    "mean_boundary_contact_fraction",
    "mean_energy_consumption",
)
DIAGNOSTICS = (
    "clip_fraction",
    "approx_kl",
    "entropy",
    "value_loss",
    "explained_variance",
    "actor_gradient_norm",
    "actor_gradient_clip_fraction",
    "advantage_standard_deviation",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_info(path):
    # Local author-owned training files only; no model execution or updates.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "checkpoint": str(path.relative_to(ROOT)),
        "checkpoint_sha256": digest(path),
        "selected_step": int(checkpoint["global_step"]),
        "transfer_metadata": checkpoint.get("transfer_metadata"),
    }


def evaluation(path, expected_seeds=None):
    aggregate = json.loads((path / "aggregate_metrics.json").read_text())
    rows = read_csv(path / "episode_metrics.csv")
    seeds = [int(row["episode_seed"]) for row in rows]
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"Duplicate episode seeds: {path}")
    if expected_seeds is not None and seeds != list(expected_seeds):
        raise ValueError(f"Wrong scenario manifest: {path}")
    mean = float(np.mean([float(row["interception_rate"]) for row in rows]))
    if not np.isclose(mean, aggregate["mean_interception_rate"], atol=1e-12):
        raise ValueError(f"Episode/aggregate disagreement: {path}")
    return {
        "source": str(path.relative_to(ROOT)),
        "episodes": len(rows),
        "episode_seed_min": min(seeds),
        "episode_seed_max": max(seeds),
        **{key: float(aggregate[key]) for key in METRICS},
    }


def summarize(rows):
    return {
        key: {
            "mean": float(np.mean([row[key] for row in rows])),
            "sample_sd": float(np.std([row[key] for row in rows], ddof=1)),
        }
        for key in METRICS
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def control_audit():
    """Read archived controls and reproduce the selector defect without training."""
    sticky, random = [], []
    for seed in range(5):
        sticky.append(
            json.loads(
                (
                    ROOT
                    / f"results/extension_review/sticky_eval/sticky_random_k1_seed{seed}/aggregate_metrics.json"
                ).read_text()
            )["mean_interception_rate"]
        )
        random.append(
            json.loads(
                (
                    ROOT
                    / f"outputs/kbs_final_mechanism_ablations/common/random_k1_seed{seed}/aggregate_metrics.json"
                ).read_text()
            )["mean_interception_rate"]
        )
    before = deterministic_sticky_uniform_valid_mask(
        torch.tensor([[True, True, False]]), torch.tensor([1.0]), 0, 0, 450, 13
    )
    after = deterministic_sticky_uniform_valid_mask(
        torch.tensor([[True, True, True]]), torch.tensor([449 / 450]), 0, 0, 450, 13
    )
    initial_choices = [
        int(
            deterministic_sticky_uniform_valid_mask(
                torch.ones((1, 20), dtype=torch.bool), torch.tensor([1.0]), seed, 1, 450, 13
            )
            .long()
            .argmax()
        )
        for seed in range(5)
    ]
    sensitivity = []
    for path in sorted(ROOT.glob("runs/ext_hparam*/resolved_learning_config.yaml")):
        config = yaml.safe_load(path.read_text())
        sensitivity.append(
            {
                "source": str(path.relative_to(ROOT)),
                **{
                    key: config[key]
                    for key in (
                        "actor_learning_rate",
                        "critic_learning_rate",
                        "entropy_coefficient",
                    )
                },
            }
        )
    return {
        "sticky_interception_mean": float(np.mean(sticky)),
        "sticky_interception_sample_sd": float(np.std(sticky, ddof=1)),
        "step_random_interception_mean": float(np.mean(random)),
        "step_random_interception_sample_sd": float(np.std(random, ddof=1)),
        "incumbent_before_new_valid_slot": int(before.long().argmax()),
        "chosen_after_new_valid_slot_within_dwell": int(after.long().argmax()),
        "initial_attacker_slot_choices_seeds_0_to_4": initial_choices,
        "sensitivity_resolved_settings": sensitivity,
    }


def corrected_summary(data):
    lines = [
        "# Corrected extension results for rev16",
        "",
        "This report supersedes the interpretation in final_package/EXTENSION_RESULTS_SUMMARY.md. Original archives remain unchanged.",
        "",
        "## Longer fixed-team training",
        "",
        "Five training seeds per condition; selected policies from fresh 5,000,000-transition runs, evaluated on the previously accessed 100-scenario common manifest (6200--6299). Not a new sealed test and not uniform endpoint evaluation.",
        "",
        "| Budget | Selected interception mean (sample SD) | Perfect defense | Endpoint validation mean | Reached 0.95 | Mean first crossing (M) |",
        "|---|---|---|---|---|---|",
    ]
    for cond, values in data["long"].items():
        stats = values["summary"]["mean_interception_rate"]
        threshold = values["thresholds"]["0.95"]
        lines.append(
            f"| {cond} | {stats['mean']:.4f} ({stats['sample_sd']:.4f}) | {values['summary']['perfect_defense_rate']['mean']:.3f} | {values['final_validation_mean']:.4f} | {threshold['reaching']}/5 | {threshold['mean_steps_among_reaching'] / 1e6:.4f} |"
        )
    contrast = data["long_k2_minus_k1"]
    lines.extend(
        [
            "",
            f"k2 minus k1: {contrast['difference']:.6f}; descriptive independent-seed 95% bootstrap interval {contrast['descriptive_independent_seed_bootstrap_95_percent']}. No equivalence conclusion. k1 reaches high validation interception earlier; dense runs are less consistent under this schedule, but successful dense seeds rule out interpreting weak means as a demonstrated capacity limit.",
            "",
            "Threshold times are means among reaching seeds at the first logged crossing, not medians or sustained convergence. Fixed-team schedules restart and decay over their respective horizon. The k2 extension also retrains its bridge parent, so the two horizons are not a paired duration-only intervention.",
            "",
            "## Native trained-scale validation",
            "",
            "All 25 policies use validation seeds 6100--6149 again. These results are selected-policy validation, not independent test generalization.",
            "",
            "| Budget | Validation interception mean (sample SD) | Perfect defense |",
            "|---|---|---|",
        ]
    )
    for cond, values in data["scale_validation"].items():
        stats = values["summary"]["mean_interception_rate"]
        lines.append(
            f"| {cond} | {stats['mean']:.4f} ({stats['sample_sd']:.4f}) | {values['summary']['perfect_defense_rate']['mean']:.3f} |"
        )
    audit = data["control_audit"]
    lines.extend(
        [
            "",
            "## Corrected boundaries",
            "",
            "- Bridge evaluations concern selected checkpoints, not uniformly 200,000-transition endpoints; k2 is absent. See verified_metrics.json for selected steps and immediate transfer.",
            "- Scripted controllers use scenario seeds 42--141 (primary) and 42--91 (scale), different from learned-policy evaluations. Their archived nearest label actually minimizes an urgency-adjusted cost, and guidance can use unseen target state during assignment dwell. No matched learned-versus-scripted superiority or necessity claim is supported.",
            f"- Step-random interception is {audit['step_random_interception_mean']:.4f} ({audit['step_random_interception_sample_sd']:.4f}), not 0.35. Archived sticky-random is {audit['sticky_interception_mean']:.4f} ({audit['sticky_interception_sample_sd']:.4f}) at the 500,000-transition horizon. Its synthetic within-dwell test changes slot {audit['incumbent_before_new_valid_slot']} to {audit['chosen_after_new_valid_slot_within_dwell']} when a new candidate becomes valid, although the incumbent is still valid. Initial attacker choices for seeds 0--4 are {audit['initial_attacker_slot_choices_seeds_0_to_4']}. Exclude this artifact as a persistence-isolating control.",
            "- PPO diagnostics are associations. The actor uses masked means, not learned attention weights; normalized advantage SD cannot establish raw variance changes; negative differential entropy alone does not prove collapse.",
            "- Hyperparameter-labeled runs retain the default actual learning rates and entropy coefficient; no varied-setting robustness conclusion is available.",
            "- Canonical/strict-local comparison is rebuilt at 500,000 fixed-team transitions for both conditions: 0.9762 versus 0.9680. Do not mix the new 5M canonical result with the historical strict-local result.",
            "- Checkpoint inventory hashes are retrospective. Legacy evaluation JSON/CSV files lack a contemporaneous checkpoint hash binding; definitive endpoint and provenance tests require rerunning evaluation with captured checkpoint identity.",
            "",
            "The manuscript revision fixes reporting and claim boundaries. It does not repair training implementations or generate new experimental evidence. Corrected persistence and scripted-control code, matched evaluations, genuine sensitivity settings, and independent scale testing remain follow-up work.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/extension_review/rev16")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "paper/figs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    data = {"long": {}, "scale_validation": {}, "bridge": {}, "diagnostics": {}}
    inventory, long_rows, scale_rows, histories, diag_rows = [], [], [], {}, []
    test_seeds = json.loads((ROOT / "configs/evaluation/stage3_sealed_test_seeds.json").read_text())
    val_seeds = json.loads((ROOT / "configs/evaluation/stage3_validation_seeds.json").read_text())
    for cond in CONDITIONS:
        seed_rows, final_values, threshold_steps, cond_histories = [], [], {}, []
        for seed in range(5):
            run = ROOT / f"runs/ext_long_{cond}_5m_seed{seed}"
            ev = evaluation(
                ROOT / f"results/extension_review/long_eval/{cond}_seed{seed}", test_seeds
            )
            history = read_csv(run / "evaluation_metrics.csv")
            steps = np.array([int(row["global_step"]) for row in history])
            rates = np.array([float(row["mean_interception_rate"]) for row in history])
            if steps[-1] != 5_000_000 or np.any(np.diff(steps) <= 0):
                raise ValueError(f"Incomplete or unsorted training history: {run}")
            cond_histories.append((steps, rates))
            final_values.append(float(rates[-1]))
            for threshold in (0.8, 0.9, 0.95):
                indices = np.flatnonzero(rates >= threshold)
                threshold_steps.setdefault(str(threshold), []).append(
                    int(steps[indices[0]]) if indices.size else None
                )
            info = checkpoint_info(run / "checkpoints/best_mission.pt")
            manifest = json.loads((run / "manifest.json").read_text())
            info["declared_parent"] = manifest.get("transfer")
            info["condition"], info["seed"] = cond, seed
            inventory.append(info)
            ev.update(condition=cond, seed=seed, selected_step=info["selected_step"])
            seed_rows.append(ev)
            long_rows.append(ev)
            late = [
                row
                for row in read_csv(run / "training_diagnostics.csv")
                if 4_500_000 <= int(row["transition"]) <= 5_000_000
            ]
            if not late:
                raise ValueError(f"Missing late diagnostics: {run}")
            diag_rows.append(
                {
                    "condition": cond,
                    "seed": seed,
                    "updates": len(late),
                    **{
                        key: float(np.mean([float(row[key]) for row in late]))
                        for key in DIAGNOSTICS
                    },
                }
            )
        histories[cond] = cond_histories
        data["long"][cond] = {
            "seed_rows": seed_rows,
            "summary": summarize(seed_rows),
            "final_validation_mean": float(np.mean(final_values)),
            "final_validation_sample_sd": float(np.std(final_values, ddof=1)),
            "thresholds": {
                key: {
                    "reaching": sum(value is not None for value in values),
                    "first_crossing_steps": values,
                    "mean_steps_among_reaching": float(
                        np.mean([value for value in values if value is not None])
                    ),
                }
                for key, values in threshold_steps.items()
            },
        }
        selected_diag = [row for row in diag_rows if row["condition"] == cond]
        data["diagnostics"][cond] = {
            key: float(np.mean([row[key] for row in selected_diag])) for key in DIAGNOSTICS
        }
    for cond in ("k1", "k2", "k4", "k8", "all"):
        rows = []
        for seed in range(5):
            ev = evaluation(
                ROOT / f"results/extension_review/scale_eval/{cond}_seed{seed}_on_scale", val_seeds
            )
            ev.update(condition=cond, seed=seed, partition="reused_validation")
            rows.append(ev)
            scale_rows.append(ev)
        data["scale_validation"][cond] = {"seed_rows": rows, "summary": summarize(rows)}
    bridge_inventory = []
    for cond, label in (("k1", "k1"), ("k4", "k4"), ("all_valid", "all")):
        paired = {}
        for env_name in ("bridge_env", "final_env_t0"):
            rows = [
                evaluation(
                    ROOT / f"results/extension_review/bridge_audit/{env_name}/{cond}_seed{seed}",
                    val_seeds,
                )
                for seed in range(5)
            ]
            paired[env_name] = {"seed_rows": rows, "summary": summarize(rows)}
        for seed in range(5):
            info = checkpoint_info(
                ROOT / f"runs/kbs_topk_{cond}_bridge_seed{seed}/checkpoints/best_mission.pt"
            )
            info.update(condition=label, seed=seed)
            bridge_inventory.append(info)
        paired["selected_steps"] = [
            row["selected_step"] for row in bridge_inventory if row["condition"] == label
        ]
        data["bridge"][label] = paired
    heuristics = []
    for policy in ("nearest_pursuit", "hungarian_pursuit", "hungarian_lead"):
        for setting in ("common_test", "scale8d40a"):
            path = ROOT / f"results/extension_review/heuristic_baselines/{policy}_{setting}"
            rows = read_csv(path / "episode_metrics.csv")
            agg = json.loads((path / "aggregate_metrics.json").read_text())
            seeds = [int(row["episode_seed"]) for row in rows]
            heuristics.append(
                {
                    "policy": policy,
                    "setting": setting,
                    "episodes": len(rows),
                    "episode_seed_min": min(seeds),
                    "episode_seed_max": max(seeds),
                    "mean_interception_rate": agg.get(
                        "mean_interception_rate", agg.get("interception_rate_mean")
                    ),
                    "perfect_defense_rate": agg.get(
                        "perfect_defense_rate", agg.get("perfect_defense_mean")
                    ),
                    "mean_penetrations_per_episode": agg.get(
                        "mean_penetrations", agg.get("penetrations_mean")
                    ),
                    "status": "unmatched_scenarios_and_information_boundary",
                }
            )
    data["provisional_heuristics"] = heuristics
    strict = []
    for label, pattern in (
        (
            "canonical_500k",
            "outputs/kbs_final_strengthening/topk_common/k1_seed*/aggregate_metrics.json",
        ),
        (
            "strict_local_500k",
            "outputs/kbs_final_two_issues/strict_local/common/*/aggregate_metrics.json",
        ),
    ):
        paths = sorted(ROOT.glob(pattern))
        if len(paths) != 5:
            raise ValueError(f"Expected five matched archived policies: {pattern}")
        rows = [json.loads(path.read_text()) for path in paths]
        strict.append(
            {
                "condition": label,
                "final_training_budget": 500_000,
                **{key: float(np.mean([row[key] for row in rows])) for key in METRICS},
                "interception_sample_sd": float(
                    np.std([row["mean_interception_rate"] for row in rows], ddof=1)
                ),
            }
        )
    data["matched_strict_local"] = strict
    a = np.array([row["mean_interception_rate"] for row in data["long"]["k1"]["seed_rows"]])
    b = np.array([row["mean_interception_rate"] for row in data["long"]["k2"]["seed_rows"]])
    rng = np.random.default_rng(462)
    differences = rng.choice(b, (10_000, 5), replace=True).mean(1) - rng.choice(
        a, (10_000, 5), replace=True
    ).mean(1)
    data["long_k2_minus_k1"] = {
        "difference": float(b.mean() - a.mean()),
        "descriptive_independent_seed_bootstrap_95_percent": np.quantile(
            differences, [0.025, 0.975]
        ).tolist(),
        "resamples": 10_000,
        "rng_seed": 462,
    }
    data["control_audit"] = control_audit()
    # Assert agreement with the numeric package, not its hard-coded conclusions.
    for row in read_csv(
        ROOT / "reports/extension_review/final_package/long_convergence_summary.csv"
    ):
        condition = row["condition"]
        if not np.isclose(
            float(row["sealed_test_interception_mean"]),
            data["long"][condition]["summary"]["mean_interception_rate"]["mean"],
            atol=1e-12,
        ):
            raise ValueError(f"Final-package long summary disagreement: {condition}")
    (args.output / "EXTENSION_RESULTS_SUMMARY_CORRECTED.md").write_text(
        corrected_summary(data), encoding="utf-8"
    )
    write_csv(args.output / "long_selected_per_seed.csv", long_rows)
    write_csv(args.output / "scale_validation_per_seed.csv", scale_rows)
    write_csv(args.output / "late_diagnostics_per_seed.csv", diag_rows)
    write_csv(args.output / "provisional_heuristics.csv", heuristics)
    write_csv(args.output / "strict_local_matched_500k.csv", strict)
    (args.output / "verified_metrics.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    (args.output / "checkpoint_inventory.json").write_text(
        json.dumps(
            {
                "association_limit": "Retrospective hashes do not bind legacy evaluation outputs to checkpoints.",
                "long_selected_candidates": inventory,
                "bridge_selected_candidates": bridge_inventory,
            },
            indent=2,
        )
        + "\n"
    )
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.7), gridspec_kw={"width_ratios": [1.65, 1]})
    colors = ("#1769aa", "#238b45", "#e67e22", "#c0392b")
    labels = ("$k=1$", "$k=2$", "$k=4$", "All-valid")
    plot_rows = []
    for index, (cond, color, label) in enumerate(zip(CONDITIONS, colors, labels, strict=True)):
        # Plot only exactly common logged transitions, without interpolation.
        common_steps = sorted(
            set.intersection(*[set(steps.tolist()) for steps, _ in histories[cond]])
        )
        values = np.array(
            [
                [rates[np.flatnonzero(steps == step)[0]] for step in common_steps]
                for steps, rates in histories[cond]
            ]
        )
        mean, sd = values.mean(0), values.std(0, ddof=1)
        grid = np.array(common_steps) / 1e6
        axes[0].plot(grid, mean, color=color, label=label, linewidth=1.7)
        axes[0].fill_between(
            grid, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=color, alpha=0.13
        )
        for step, avg, spread in zip(common_steps, mean, sd, strict=True):
            plot_rows.append(
                {
                    "condition": cond,
                    "global_step": step,
                    "validation_mean": avg,
                    "sample_sd": spread,
                }
            )
        rates = np.array([row["mean_interception_rate"] for row in data["long"][cond]["seed_rows"]])
        axes[1].scatter(index + np.linspace(-0.12, 0.12, 5), rates, color=color, s=24)
        axes[1].scatter(
            index, rates.mean(), marker="D", s=42, facecolors="white", edgecolors=color, zorder=3
        )
    axes[0].set(
        xlabel="Fixed-team transitions (millions)",
        ylabel="Validation interception",
        title="(a) Five-seed validation histories",
        xlim=(0, 5),
        ylim=(0, 1.04),
    )
    axes[0].legend(ncol=4, loc="lower right", fontsize=9)
    axes[1].set(
        xlabel="Relation budget",
        ylabel="Common-test interception",
        title="(b) Selected-policy seed outcomes",
        ylim=(0, 1.04),
        xticks=range(4),
        xticklabels=labels,
    )
    for ax in axes:
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(args.figure_dir / f"kbs_rev16_long_budget.{suffix}", dpi=240)
    plt.close(fig)
    write_csv(args.output / "long_curve_source.csv", plot_rows)
    source_files = list((ROOT / "reports/extension_review/final_package").glob("*"))
    (args.output / "final_package_inventory.json").write_text(
        json.dumps(
            {
                str(path.relative_to(ROOT)): digest(path)
                for path in sorted(source_files)
                if path.is_file()
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"Verified 20 long runs, 25 scale-validation policies, and 15 paired bridge policies. Outputs: {args.output}"
    )
    print(json.dumps(data["long_k2_minus_k1"], indent=2))


if __name__ == "__main__":
    main()
