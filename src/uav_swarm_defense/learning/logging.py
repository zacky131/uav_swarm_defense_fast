"""CSV, JSON, Markdown, and TensorBoard run logging."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


class RunLogger:
    """Write stable per-run metrics and optional TensorBoard scalars."""

    def __init__(
        self, run_directory: str | Path, tensorboard: bool = True, resume: bool = False
    ) -> None:
        self.run_directory = Path(run_directory)
        self.run_directory.mkdir(parents=True, exist_ok=True)
        (self.run_directory / "checkpoints").mkdir(exist_ok=True)
        (self.run_directory / "reports").mkdir(exist_ok=True)
        self.training_path = self.run_directory / "training_metrics.csv"
        self.evaluation_path = self.run_directory / "evaluation_metrics.csv"
        self.diagnostics_path = self.run_directory / "training_diagnostics.csv"
        self._training_fields: list[str] | None = None
        self._evaluation_fields: list[str] | None = None
        self._diagnostics_fields: list[str] | None = None
        if resume:
            self._training_fields = self._read_header(self.training_path)
            self._evaluation_fields = self._read_header(self.evaluation_path)
            self._diagnostics_fields = self._read_header(self.diagnostics_path)
        self.writer: Any = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as error:
                raise RuntimeError(
                    "TensorBoard logging requested but tensorboard is not installed"
                ) from error
            self.writer = SummaryWriter(
                self.run_directory / "tensorboard",
                flush_secs=10,
            )

    @staticmethod
    def _read_header(path: Path) -> list[str] | None:
        """Read an existing CSV schema before appending a resumed run."""
        if not path.exists() or path.stat().st_size == 0:
            return None
        with path.open(newline="", encoding="utf-8") as stream:
            return next(csv.reader(stream), None)

    def save_manifest(self, manifest: dict[str, Any]) -> None:
        """Write the run manifest as finite formatted JSON."""
        (self.run_directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
        )

    def _append(self, path: Path, row: dict[str, Any], kind: str) -> None:
        if kind == "training":
            fields = self._training_fields
        elif kind == "evaluation":
            fields = self._evaluation_fields
        else:
            fields = self._diagnostics_fields
        if fields is None:
            fields = list(row)
            if kind == "training":
                self._training_fields = fields
            else:
                if kind == "evaluation":
                    self._evaluation_fields = fields
                else:
                    self._diagnostics_fields = fields
        elif set(fields) != set(row):
            raise ValueError(f"metric schema changed while appending {path}")
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow({key: row.get(key, "") for key in fields})

    def log_training(self, global_step: int, metrics: dict[str, Any]) -> None:
        """Append training metrics and TensorBoard scalars."""
        row = {"global_step": global_step, **metrics}
        self._append(self.training_path, row, "training")
        if self.writer is not None:
            for key, value in metrics.items():
                if isinstance(value, int | float):
                    self.writer.add_scalar(f"training/{key}", value, global_step)

    def log_evaluation(self, global_step: int, metrics: dict[str, Any]) -> None:
        """Append deterministic evaluation metrics."""
        row = {"global_step": global_step, **metrics}
        self._append(self.evaluation_path, row, "evaluation")
        if self.writer is not None:
            for key, value in metrics.items():
                if isinstance(value, int | float):
                    self.writer.add_scalar(f"evaluation/{key}", value, global_step)

    def log_diagnostics(self, global_step: int, metrics: dict[str, Any]) -> None:
        """Append the stable extended PPO diagnostic schema."""
        self._append(
            self.diagnostics_path,
            {"transition": global_step, **metrics},
            "diagnostics",
        )

    def close(self) -> None:
        """Flush and close logging resources."""
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
