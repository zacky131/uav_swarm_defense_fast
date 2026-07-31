"""Live-training CLI and static dashboard regression tests."""

from __future__ import annotations

import csv
from pathlib import Path

from uav_swarm_defense.cli.train import build_parser
from uav_swarm_defense.learning.visualization import plot_run_training


def _write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_training_cli_accepts_monitoring_overrides() -> None:
    args = build_parser().parse_args(
        [
            "--learning-config",
            "learning.yaml",
            "--env-config",
            "environment.yaml",
            "--run-name",
            "visible",
            "--tensorboard",
            "--progress",
            "--plot-training",
        ]
    )
    assert args.tensorboard is True
    assert args.progress is True
    assert args.plot_training is True


def test_plot_run_training_writes_png_and_pdf(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _write_csv(
        run / "training_metrics.csv",
        [
            {
                "global_step": step,
                "interception_rate": interception,
                "rollout_return": -2.0 + interception,
                "policy_loss": 0.2 - interception / 10,
                "value_loss": 1.0 - interception / 2,
                "entropy": 1.2 - interception / 10,
                "clip_fraction": 0.1,
                "actor_gradient_norm": 0.4,
                "critic_gradient_norm": 0.8,
            }
            for step, interception in ((10, 0.2), (20, 0.4), (30, 0.6))
        ],
    )
    _write_csv(
        run / "evaluation_metrics.csv",
        [
            {
                "global_step": 20,
                "mean_interception_rate": 0.5,
                "mean_deterministic_policy_return": -0.5,
                "mission_score": 0.3,
                "mean_collision_contact_fraction": 0.01,
                "mean_boundary_contact_fraction": 0.02,
            }
        ],
    )

    png, pdf = plot_run_training(run)

    assert png.is_file() and png.stat().st_size > 0
    assert pdf.is_file() and pdf.stat().st_size > 0
