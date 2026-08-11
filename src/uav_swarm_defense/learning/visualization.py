"""Static training dashboards generated from auditable CSV run logs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_metrics(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _series(rows: list[dict[str, str]], name: str) -> np.ndarray:
    return np.asarray([float(row[name]) for row in rows], dtype=np.float64)


def _smooth(values: np.ndarray, window: int = 10) -> np.ndarray:
    if len(values) < 2:
        return values
    size = min(window, len(values))
    kernel = np.ones(size, dtype=np.float64) / size
    prefix = np.full(size - 1, np.nan)
    return np.concatenate((prefix, np.convolve(values, kernel, mode="valid")))


def _plot_if_present(
    axis: Any,
    steps: np.ndarray,
    rows: list[dict[str, str]],
    name: str,
    *,
    label: str,
    smooth: bool = False,
) -> None:
    if not rows or name not in rows[0]:
        return
    values = _series(rows, name)
    axis.plot(steps, _smooth(values) if smooth else values, label=label)


def plot_run_training(
    run_directory: str | Path,
    output_stem: str | Path | None = None,
) -> tuple[Path, Path]:
    """Render one six-panel PNG/PDF dashboard from a completed or active run."""
    run = Path(run_directory)
    training = _read_metrics(run / "training_metrics.csv")
    evaluation = (
        _read_metrics(run / "evaluation_metrics.csv")
        if (run / "evaluation_metrics.csv").is_file()
        else []
    )
    if not training:
        raise ValueError(f"training metrics are empty: {run}")

    destination = (
        Path(output_stem) if output_stem is not None else run / "reports" / "training_dashboard"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    train_steps = _series(training, "global_step")
    evaluation_steps = _series(evaluation, "global_step") if evaluation else np.asarray([])

    figure, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    axis = axes[0, 0]
    _plot_if_present(
        axis,
        train_steps,
        training,
        "interception_rate",
        label="training (10-update mean)",
        smooth=True,
    )
    _plot_if_present(
        axis,
        evaluation_steps,
        evaluation,
        "mean_interception_rate",
        label="validation",
    )
    axis.set_title("Interception")
    axis.set_ylim(bottom=0)

    axis = axes[0, 1]
    _plot_if_present(
        axis,
        train_steps,
        training,
        "rollout_return",
        label="rollout return (10-update mean)",
        smooth=True,
    )
    _plot_if_present(
        axis,
        evaluation_steps,
        evaluation,
        "mean_deterministic_policy_return",
        label="validation return",
    )
    axis.set_title("Policy return")

    axis = axes[0, 2]
    _plot_if_present(axis, train_steps, training, "policy_loss", label="policy loss")
    value_axis = axis.twinx()
    _plot_if_present(value_axis, train_steps, training, "value_loss", label="value loss")
    axis.set_ylabel("Policy loss")
    value_axis.set_ylabel("Value loss")
    lines = [*axis.lines, *value_axis.lines]
    if lines:
        axis.legend(lines, [line.get_label() for line in lines], fontsize=8)
    axis.set_title("PPO losses")

    axis = axes[1, 0]
    _plot_if_present(axis, train_steps, training, "entropy", label="entropy")
    _plot_if_present(axis, train_steps, training, "clip_fraction", label="clip fraction")
    axis.set_title("Exploration and clipping")

    axis = axes[1, 1]
    _plot_if_present(
        axis,
        train_steps,
        training,
        "actor_gradient_norm",
        label="actor gradient",
    )
    _plot_if_present(
        axis,
        train_steps,
        training,
        "critic_gradient_norm",
        label="critic gradient",
    )
    axis.set_title("Gradient norms")

    axis = axes[1, 2]
    _plot_if_present(
        axis,
        evaluation_steps,
        evaluation,
        "mission_score",
        label="validation mission score",
    )
    _plot_if_present(
        axis,
        evaluation_steps,
        evaluation,
        "mean_collision_contact_fraction",
        label="collision contact fraction",
    )
    _plot_if_present(
        axis,
        evaluation_steps,
        evaluation,
        "mean_boundary_contact_fraction",
        label="boundary contact fraction",
    )
    axis.set_title("Validation and safety")

    for axis in axes.flat:
        axis.set_xlabel("Environment steps")
        axis.grid(alpha=0.25)
        if axis.lines and axis is not axes[0, 2]:
            axis.legend(fontsize=8)
    figure.suptitle(run.name)

    png = destination.with_suffix(".png")
    pdf = destination.with_suffix(".pdf")
    figure.savefig(png, dpi=180)
    figure.savefig(pdf)
    plt.close(figure)
    return png, pdf
