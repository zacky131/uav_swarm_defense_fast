"""Benchmark pair scoring, Sinkhorn, and Hungarian projection."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from uav_swarm_defense.allocation.pairwise_score import PairwiseScoreNetwork
from uav_swarm_defense.allocation.projection import allocation_mask, hard_project
from uav_swarm_defense.allocation.schema import (
    ObservableAllocationState,
    ObservableDefenderSet,
    ObservableThreatSet,
)
from uav_swarm_defense.allocation.sinkhorn import masked_sinkhorn


def _state(defenders: int, threats: int, device: torch.device) -> ObservableAllocationState:
    return ObservableAllocationState(
        ObservableDefenderSet(
            torch.randn(defenders, 20, device=device),
            torch.ones(defenders, dtype=torch.bool, device=device),
            torch.ones(defenders, dtype=torch.bool, device=device),
        ),
        ObservableThreatSet(
            torch.randn(threats, 8, device=device),
            torch.ones(threats, dtype=torch.bool, device=device),
            torch.ones(threats, defenders, dtype=torch.bool, device=device),
            torch.ones(threats, device=device),
            torch.zeros(threats, device=device),
        ),
        torch.full((defenders,), -1, dtype=torch.long, device=device),
        torch.zeros(defenders, device=device),
    )


def _percentiles(values: list[float]) -> dict[str, float]:
    return {
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repetitions", type=int, default=20)
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite benchmark: {destination}")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    schema = payload["model_schema"]
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    rows = []
    for device in devices:
        model = PairwiseScoreNetwork(
            int(schema["defender_dim"]),
            int(schema["threat_dim"]),
            int(schema["hidden_size"]),
        ).to(device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        for defenders, threats in ((4, 12), (6, 24), (8, 40)):
            state = _state(defenders, threats, device)
            mask = allocation_mask(state)
            for batch_size in (1, 4, 8, 32):
                score_times, sinkhorn_times, projection_times, total_times = [], [], [], []
                for _ in range(args.repetitions):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    scores_batch = [model(state) for _ in range(batch_size)]
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    scored = time.perf_counter()
                    soft_batch = [
                        masked_sinkhorn(
                            scores,
                            mask,
                            threats,
                            temperature=0.4,
                            iterations=40,
                        )
                        for scores in scores_batch
                    ]
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    normalized = time.perf_counter()
                    for scores, soft in zip(scores_batch, soft_batch, strict=True):
                        hard_project(scores, mask, threats, soft_assignment=soft)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    projected = time.perf_counter()
                    score_times.append(1000.0 * (scored - start))
                    sinkhorn_times.append(1000.0 * (normalized - scored))
                    projection_times.append(1000.0 * (projected - normalized))
                    total_times.append(1000.0 * (projected - start))
                rows.append(
                    {
                        "device": device.type,
                        "defenders": defenders,
                        "attackers": threats,
                        "batch_size": batch_size,
                        "pairwise_score": _percentiles(score_times),
                        "sinkhorn": _percentiles(sinkhorn_times),
                        "hungarian_projection": _percentiles(projection_times),
                        "total": _percentiles(total_times),
                    }
                )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(rows, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
