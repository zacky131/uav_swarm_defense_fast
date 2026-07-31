"""Guarded Stage 3 matrix resume behavior."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_stage3_matrix.py"
SPEC = importlib.util.spec_from_file_location("run_stage3_matrix", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MATRIX = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MATRIX
SPEC.loader.exec_module(MATRIX)
Job = MATRIX.Job
_pending = MATRIX._pending


def _partial_run(root: Path, name: str, step: int) -> None:
    run = root / "runs" / name
    (run / "checkpoints").mkdir(parents=True)
    for relative in (
        "manifest.json",
        "resolved_learning_config.yaml",
        "resolved_environment_config.yaml",
        "observation_layout.json",
        "checkpoints/latest.pt",
    ):
        (run / relative).write_text("placeholder\n", encoding="utf-8")
    (run / "training_metrics.csv").write_text(
        f"global_step,loss\n{step},0.5\n",
        encoding="utf-8",
    )


def test_incomplete_matrix_run_requires_explicit_resume(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    job = Job("learning.yaml", "environment.yaml", "partial", 0, 200_000)
    _partial_run(tmp_path, job.run_name, 43_008)

    with pytest.raises(RuntimeError, match="refusing to reuse incomplete"):
        _pending([job])


def test_resume_incomplete_uses_latest_without_transfer(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    job = Job(
        "learning.yaml",
        "environment.yaml",
        "partial",
        0,
        200_000,
        parent="runs/parent/checkpoints/best_mission.pt",
    )
    _partial_run(tmp_path, job.run_name, 43_008)

    resumed = _pending([job], resume_incomplete=True)
    command = resumed[0].command(monitor=True)

    assert resumed[0].resume == "runs/partial/checkpoints/latest.pt"
    assert "--resume" in command
    assert "--initialize-from" not in command
    assert command[-2:] == ["--tensorboard", "--plot-training"]


def test_resume_rejects_missing_latest_checkpoint(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    job = Job("learning.yaml", "environment.yaml", "partial", 0, 200_000)
    _partial_run(tmp_path, job.run_name, 43_008)
    (tmp_path / "runs/partial/checkpoints/latest.pt").unlink()

    with pytest.raises(RuntimeError, match="required artifacts are missing"):
        _pending([job], resume_incomplete=True)
