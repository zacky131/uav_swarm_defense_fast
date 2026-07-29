#!/usr/bin/env python
"""Aggregate and plot the frozen-weight Stage 3 sparsity intervention."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

ROOT = Path("outputs/stage3/sparsity")
LABELS = ("k1", "k2", "k4", "k8", "full")


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    """Write a machine-readable summary and the four required plots."""
    rows = []
    for label in LABELS:
        root = ROOT / label
        evaluation = _read(root / "evaluation/aggregate_metrics.json")
        graph = _read(root / "graph_diagnostics.json")
        inference = _read(root / "inference.json")
        rows.append(
            {
                "label": label,
                "retained_edges_per_actor_sample": (
                    float(graph["retained_edges"]) / max(float(graph["samples"]), 1.0)
                ),
                "interception_rate": float(evaluation["mean_interception_rate"]),
                "collision_contact_fraction": float(evaluation["mean_collision_contact_fraction"]),
                "cuda_batch1_actor_p50_seconds": float(
                    inference["devices"]["cuda"]["actor"]["1"]["p50_total_batch_latency_seconds"]
                ),
                "cuda_peak_allocated_bytes": int(
                    inference["devices"]["cuda"]["memory"]["cuda_peak_allocated_bytes"]
                ),
            }
        )
    destination = ROOT / "sparsity_summary.json"
    destination.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    edges = [row["retained_edges_per_actor_sample"] for row in rows]
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    panels = (
        ("interception_rate", "Interception rate"),
        ("collision_contact_fraction", "Collision contact fraction"),
        ("cuda_batch1_actor_p50_seconds", "CUDA batch-1 actor p50 (s)"),
        ("cuda_peak_allocated_bytes", "CUDA peak allocated bytes"),
    )
    for axis, (metric, title) in zip(axes.flat, panels, strict=True):
        axis.plot(edges, [row[metric] for row in rows], marker="o")
        for edge, row in zip(edges, rows, strict=True):
            axis.annotate(str(row["label"]), (edge, row[metric]))
        axis.set_xlabel("Retained edges per actor sample")
        axis.set_ylabel(title)
        axis.grid(alpha=0.25)
    plot = Path("reports/stage3_sparsity_study.png")
    figure.savefig(plot, dpi=180)
    plt.close(figure)
    print(destination)
    print(plot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
