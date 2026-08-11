"""Benchmark KBS actor baselines, reusing complete frozen benchmark files."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from scripts.kbs.common import ROOT

CHECKPOINTS = {
    "deepsets": Path("runs/stage3_deepsets_final_seed0/checkpoints/best_mission.pt"),
    "distance": Path("runs/stage3_relation_distance_final_seed0/checkpoints/best_mission.pt"),
    "magat": Path("runs/stage3_magat_inspired_final_seed0/checkpoints/best_mission.pt"),
    "casec": Path("runs/stage3_casec_inspired_final_seed0/checkpoints/best_mission.pt"),
}
REUSED = {
    "deepsets": Path("outputs/stage3/performance/s1_deepsets.json"),
    "distance": Path("outputs/stage3/performance/g2_relation_distance.json"),
}


def _valid(path: Path) -> bool:
    if not path.is_file() or not path.stat().st_size:
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    return "cpu" in payload.get("devices", {}) and "actor" in payload["devices"]["cpu"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    output = ROOT / "outputs/kbs/performance"
    output.mkdir(parents=True, exist_ok=True)
    for method, checkpoint_relative in CHECKPOINTS.items():
        destination = output / f"{method}.json"
        reused = ROOT / REUSED[method] if method in REUSED else None
        if _valid(destination):
            print(f"SKIP complete: {destination}")
            continue
        if reused is not None and _valid(reused):
            destination.write_text(reused.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"REUSE: {reused}")
            continue
        checkpoint = ROOT / checkpoint_relative
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "uav_swarm_defense.cli.benchmark_policy_inference",
                str(checkpoint),
                "--iterations",
                str(args.iterations),
                "--output",
                str(destination),
            ],
            cwd=ROOT,
            check=True,
        )
        print(f"BENCHMARK complete: {method}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
