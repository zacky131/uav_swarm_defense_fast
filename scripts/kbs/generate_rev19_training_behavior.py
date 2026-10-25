"""Generate rev19 validation-learning curves (Fig. 3 and its per-seed supplement figure).

Same frozen fixed-team training logs and plotting as the rev5 script; only the legend labels
(DRG-MARL budget naming) and output file names differ, so the rev18 figures stay unchanged.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.artist import Artist

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports/kbs_rev19_training_behavior"
FIGURE_DIR = ROOT / "paper/figs"
AGGREGATED_CSV = REPORT_DIR / "training_behavior_aggregated.csv"
PROVENANCE_REPORT = REPORT_DIR / "training_behavior_provenance.md"
MAIN_PDF = FIGURE_DIR / "kbs_rev19_training_behavior.pdf"
MAIN_PNG = FIGURE_DIR / "kbs_rev19_training_behavior.png"
SUPPLEMENT_PDF = FIGURE_DIR / "supp_rev19_training_behavior_individual_seeds.pdf"
SUPPLEMENT_PNG = FIGURE_DIR / "supp_rev19_training_behavior_individual_seeds.png"

STEP_FIELD = "global_step"
METRIC_FIELD = "mean_interception_rate"
EXPECTED_SEEDS = tuple(range(5))
EXPECTED_VALIDATION_MANIFEST = "configs/evaluation/stage3_validation_seeds.json"


@dataclass(frozen=True)
class MethodSpec:
    """A frozen method and its final-phase run naming convention."""

    method: str
    run_prefix: str
    panels: tuple[str, ...]
    color: str
    linestyle: str = "-"


@dataclass(frozen=True)
class History:
    """One seed's immutable validation history and transfer provenance."""

    spec: MethodSpec
    seed: int
    path: Path
    manifest_path: Path
    steps: tuple[int, ...]
    values: tuple[float, ...]
    episodes: tuple[int, ...]
    source_sha256: str
    parent_checkpoint: str
    parent_global_step: int
    validation_manifest: str
    git_commit: str


METHODS = (
    MethodSpec("Flat+M2 matched", "kbs_flat_m2_final", ("a",), "#6B7280"),
    MethodSpec("DeepSets", "stage3_deepsets_final", ("a",), "#4C78A8"),
    MethodSpec("DRG-MARL ($k=2$)", "stage3_relation_distance_final", ("a", "b"), "#F58518"),
    MethodSpec("DRG-MARL ($k=1$)", "kbs_topk_k1_final", ("b",), "#2CA02C"),
    MethodSpec("DRG-MARL ($k=4$)", "kbs_topk_k4_final", ("b",), "#9467BD"),
    MethodSpec(
        "DRG-MARL (all-valid)",
        "kbs_topk_all_valid_final",
        ("b",),
        "#D62728",
        "--",
    ),
)


def sha256(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed_from_run_name(prefix: str, run_name: str) -> int:
    match = re.fullmatch(rf"{re.escape(prefix)}_seed([0-4])", run_name)
    if match is None:
        raise ValueError(f"unexpected run name for {prefix}: {run_name}")
    return int(match.group(1))


def _read_history(root: Path, spec: MethodSpec, path: Path) -> History:
    seed = _seed_from_run_name(spec.run_prefix, path.parent.name)
    manifest_path = path.parent / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing training manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(manifest["seed"]) != seed:
        raise ValueError(f"seed mismatch between path and manifest: {path}")
    if manifest.get("validation_seed_file") != EXPECTED_VALIDATION_MANIFEST:
        raise ValueError(f"noncanonical validation manifest in {manifest_path}")
    transfer = manifest.get("transfer") or {}
    required_transfer = {
        "mode": "actor_and_critic",
        "optimizer_states_reset": True,
        "ppo_update_counter_reset": True,
        "schedule_thresholds_reset": True,
        "learning_rate_schedule_restarted": True,
    }
    for key, expected in required_transfer.items():
        if transfer.get(key) != expected:
            raise ValueError(f"unexpected transfer metadata {key!r} in {manifest_path}")
    parent_checkpoint = str(transfer.get("parent_checkpoint", ""))
    if not parent_checkpoint or "runs/" not in parent_checkpoint:
        raise ValueError(f"missing bridge-parent checkpoint in {manifest_path}")

    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required_fields = {STEP_FIELD, METRIC_FIELD, "episodes"}
    if not rows or not required_fields.issubset(rows[0]):
        raise ValueError(f"missing validation fields in {path}")
    steps = tuple(int(row[STEP_FIELD]) for row in rows)
    values = tuple(float(row[METRIC_FIELD]) for row in rows)
    episodes = tuple(int(float(row["episodes"])) for row in rows)
    if tuple(sorted(set(steps))) != steps:
        raise ValueError(f"validation steps are not strictly increasing and unique: {path}")
    if steps[-1] != 500_000 or any(step <= 0 or step > 500_000 for step in steps):
        raise ValueError(f"history is not the standalone 500k fixed-team phase: {path}")
    if any(value < 0.0 or value > 1.0 for value in values):
        raise ValueError(f"invalid interception rate in {path}")
    if set(episodes) != {50}:
        raise ValueError(f"validation history does not use 50 scenarios: {path}")

    return History(
        spec=spec,
        seed=seed,
        path=path.relative_to(root),
        manifest_path=manifest_path.relative_to(root),
        steps=steps,
        values=values,
        episodes=episodes,
        source_sha256=sha256(path),
        parent_checkpoint=parent_checkpoint,
        parent_global_step=int(transfer["parent_global_step"]),
        validation_manifest=str(manifest["validation_seed_file"]),
        git_commit=str(manifest.get("git_commit", "not recorded")),
    )


def discover_histories(root: Path = ROOT) -> dict[str, dict[int, History]]:
    """Discover and validate the exact fixed-team validation histories used in Rev5."""
    discovered: dict[str, dict[int, History]] = {}
    for spec in METHODS:
        candidates = sorted((root / "runs").glob(f"{spec.run_prefix}_seed*/evaluation_metrics.csv"))
        histories = {
            _seed_from_run_name(spec.run_prefix, path.parent.name): _read_history(root, spec, path)
            for path in candidates
        }
        if set(histories) != set(EXPECTED_SEEDS):
            raise FileNotFoundError(
                f"{spec.method} requires seeds {EXPECTED_SEEDS}; found {tuple(sorted(histories))}"
            )
        discovered[spec.method] = histories
    return discovered


def aggregate_histories(
    histories: dict[str, dict[int, History]],
) -> list[dict[str, str | int | float]]:
    """Aggregate only genuinely shared validation steps, without interpolation or smoothing."""
    rows: list[dict[str, str | int | float]] = []
    for spec in METHODS:
        by_seed = histories[spec.method]
        common_steps = sorted(set.intersection(*(set(item.steps) for item in by_seed.values())))
        if not common_steps:
            raise ValueError(f"no common logged validation steps for {spec.method}")
        value_maps = {
            seed: dict(zip(history.steps, history.values, strict=True))
            for seed, history in by_seed.items()
        }
        for panel in spec.panels:
            for step in common_steps:
                values = np.asarray([value_maps[seed][step] for seed in EXPECTED_SEEDS])
                row: dict[str, str | int | float] = {
                    "panel": panel,
                    "method": spec.method,
                    "training_step": step,
                    "n_seeds": len(values),
                    "mean_interception": float(np.mean(values)),
                    "sample_sd": float(np.std(values, ddof=1)),
                }
                row.update({f"seed{seed}": float(values[seed]) for seed in EXPECTED_SEEDS})
                rows.append(row)
    return rows


def write_aggregated_csv(rows: list[dict[str, str | int | float]]) -> None:
    """Write the machine-readable data underlying the main figure."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "panel",
        "method",
        "training_step",
        "n_seeds",
        "mean_interception",
        "sample_sd",
        *[f"seed{seed}" for seed in EXPECTED_SEEDS],
    ]
    with AGGREGATED_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_panel(
    axis: plt.Axes,
    panel: str,
    rows: list[dict[str, str | int | float]],
    *,
    individual: bool,
) -> None:
    for spec in (item for item in METHODS if panel in item.panels):
        selected = [row for row in rows if row["panel"] == panel and row["method"] == spec.method]
        steps = np.asarray([int(row["training_step"]) for row in selected])
        means = np.asarray([float(row["mean_interception"]) for row in selected])
        deviations = np.asarray([float(row["sample_sd"]) for row in selected])
        if individual:
            for seed in EXPECTED_SEEDS:
                values = np.asarray([float(row[f"seed{seed}"]) for row in selected])
                axis.plot(steps, values, color=spec.color, alpha=0.23, linewidth=0.85)
        else:
            axis.fill_between(
                steps,
                np.clip(means - deviations, 0.0, 1.0),
                np.clip(means + deviations, 0.0, 1.0),
                color=spec.color,
                alpha=0.16,
                linewidth=0,
            )
        axis.plot(
            steps,
            means,
            color=spec.color,
            linestyle=spec.linestyle,
            marker="o",
            markersize=3.0,
            linewidth=1.8,
            label=spec.method,
        )
    axis.set_xlim(0, 500_000)
    axis.set_ylim(0, 1.02)
    axis.set_xticks(np.arange(0, 500_001, 100_000))
    axis.set_xticklabels(["0", "100k", "200k", "300k", "400k", "500k"])
    axis.set_yticks(np.linspace(0.0, 1.0, 6))
    axis.grid(alpha=0.22, linewidth=0.6)
    axis.set_xlabel("Fixed-team environment transitions")


def _figure_legend(figure: plt.Figure, axes: np.ndarray) -> None:
    """Place one non-overlapping legend below the complete figure."""
    unique: dict[str, Artist] = {}
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        for handle, label in zip(handles, labels, strict=True):
            unique.setdefault(label, handle)
    figure.legend(
        unique.values(),
        unique.keys(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=False,
        fontsize=8,
    )


def plot_figures(rows: list[dict[str, str | int | float]]) -> None:
    """Export the main mean/SD figure and supplementary individual-seed figure."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(7.25, 3.05), sharey=True)
    _plot_panel(axes[0], "a", rows, individual=False)
    _plot_panel(axes[1], "b", rows, individual=False)
    axes[0].set_title("(a) Actor representation")
    axes[1].set_title("(b) Relation budget")
    axes[0].set_ylabel("Validation interception rate")
    _figure_legend(figure, axes)
    figure.tight_layout(rect=(0, 0.17, 1, 1), w_pad=1.4)
    figure.savefig(MAIN_PDF, bbox_inches="tight")
    figure.savefig(MAIN_PNG, dpi=350, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(2, 1, figsize=(7.25, 6.0), sharex=True, sharey=True)
    _plot_panel(axes[0], "a", rows, individual=True)
    _plot_panel(axes[1], "b", rows, individual=True)
    axes[0].set_title("(a) Actor representation: individual seeds and mean")
    axes[1].set_title("(b) Relation budget: individual seeds and mean")
    axes[0].set_ylabel("Validation interception rate")
    axes[1].set_ylabel("Validation interception rate")
    _figure_legend(figure, axes)
    figure.tight_layout(rect=(0, 0.10, 1, 1), h_pad=1.1)
    figure.savefig(SUPPLEMENT_PDF, bbox_inches="tight")
    figure.savefig(SUPPLEMENT_PNG, dpi=350, bbox_inches="tight")
    plt.close(figure)


def write_provenance(histories: dict[str, dict[int, History]]) -> None:
    """Write exact per-curve provenance and phase-semantics checks."""
    lines = [
        "# Rev5 training-behavior provenance",
        "",
        "Only `evaluation_metrics.csv` files written during the standalone fixed-team training phase are used. The plotted step field is `global_step`, which resets to zero when the final-phase `Trainer` is constructed and therefore counts fixed-team environment transitions only. The first scheduled 50k validation is logged at 51,200 because complete PPO rollouts are collected; the final point is exactly 500,000.",
        "",
        "Every source manifest identifies `configs/evaluation/stage3_validation_seeds.json`; each row is a deterministic validation over 50 scenarios. Test, 400-bank, OOD, qualitative, and prospective-holdout artifacts are excluded. Transfer manifests confirm actor-and-critic initialization from the corresponding bridge-phase checkpoint, optimizer/PPO/schedule reset, and learning-rate restart. No smoothing or interpolation is applied; aggregation uses the ten steps shared by all five seeds.",
        "",
        "| Panel | Method | Seed | Validation log | SHA-256 | Step field | Metric field | Bridge selected step | Validation manifest | Run commit |",
        "|---|---|---:|---|---|---|---|---:|---|---|",
    ]
    for spec in METHODS:
        panels = ",".join(spec.panels)
        for seed in EXPECTED_SEEDS:
            history = histories[spec.method][seed]
            lines.append(
                f"| {panels} | {spec.method} | {seed} | `{history.path}` | "
                f"`{history.source_sha256}` | `{STEP_FIELD}` | `{METRIC_FIELD}` | "
                f"{history.parent_global_step} | `{history.validation_manifest}` | "
                f"`{history.git_commit}` |"
            )
    lines.extend(
        [
            "",
            "## Aggregation",
            "",
            "For each method and shared logged step, the solid curve is the arithmetic mean of training seeds 0--4 and the band is plus/minus one sample standard deviation (`ddof=1`). The machine-readable values are in `reports/kbs_rev5_restructure/training_behavior_aggregated.csv`. The main figure uses no test-derived data and no smoothed or fabricated intermediate points.",
        ]
    )
    PROVENANCE_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate(
    root: Path = ROOT,
) -> tuple[dict[str, dict[int, History]], list[dict[str, str | int | float]]]:
    """Run the complete validated aggregation and export pipeline."""
    histories = discover_histories(root)
    rows = aggregate_histories(histories)
    write_aggregated_csv(rows)
    plot_figures(rows)
    write_provenance(histories)
    return histories, rows


def main() -> int:
    histories, rows = generate()
    shared_steps = sorted({int(row["training_step"]) for row in rows})
    print(
        json.dumps(
            {
                "status": "complete",
                "methods": len(histories),
                "seeds_per_method": len(EXPECTED_SEEDS),
                "shared_steps": shared_steps,
                "aggregated_rows": len(rows),
                "main_figure": str(MAIN_PDF.relative_to(ROOT)),
                "supplementary_figure": str(SUPPLEMENT_PDF.relative_to(ROOT)),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
