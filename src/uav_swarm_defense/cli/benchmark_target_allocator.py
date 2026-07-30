"""Benchmark deterministic Stage 4B target-pointer inference."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from uav_swarm_defense.hierarchy.behavior_cloning import restore_behavior_clone
from uav_swarm_defense.learning.device import select_device


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite benchmark: {output}")
    device = select_device(args.device)
    actor, _ = restore_behavior_clone(args.checkpoint, device)
    defenders = actor.max_defenders
    attackers = actor.max_attackers
    width = 14 + defenders * 12 + defenders + attackers * 14 + attackers + 6
    observations = torch.zeros(args.batch_size, width, device=device)
    attacker_mask_start = 14 + defenders * 12 + defenders + attackers * 14
    observations[
        :,
        attacker_mask_start : attacker_mask_start + attackers,
    ] = 1.0
    masks = torch.ones(
        args.batch_size,
        attackers + 1,
        dtype=torch.bool,
        device=device,
    )
    previous = torch.full(
        (args.batch_size,),
        attackers,
        dtype=torch.long,
        device=device,
    )
    ages = torch.zeros(args.batch_size, device=device)
    for _ in range(args.warmup):
        actor(observations, masks, previous, ages)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(args.trials):
        actor(observations, masks, previous, ages)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = (time.perf_counter() - start) / args.trials
    checkpoint = Path(args.checkpoint)
    result = {
        "device": str(device),
        "batch_size": args.batch_size,
        "trials": args.trials,
        "mean_batch_latency_ms": 1000.0 * seconds,
        "mean_per_defender_latency_us": 1e6 * seconds / args.batch_size,
        "parameter_count": sum(parameter.numel() for parameter in actor.parameters()),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "target_capacity": attackers,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
