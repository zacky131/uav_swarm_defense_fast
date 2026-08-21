"""Record or verify immutable historical KBS artifacts during final completion."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from scripts.kbs.final_strengthening_common import ROOT, sha256

BASELINE = ROOT / "reports/kbs_final_completion/historical_artifact_baseline.json"
CHECKPOINT_PATTERNS = (
    "runs/kbs_topk_k1_final_seed{seed}/checkpoints/best_mission.pt",
    "runs/stage3_relation_distance_final_seed{seed}/checkpoints/best_mission.pt",
    "runs/kbs_random_k1_final_seed{seed}/checkpoints/best_mission.pt",
    "runs/kbs_untyped_k1_final_seed{seed}/checkpoints/best_mission.pt",
)
HISTORICAL_RESULTS = (
    "outputs/kbs_final_strengthening/topk_common/paired_episode_metrics.csv",
    "outputs/kbs_final_strengthening/topk_confirmatory/paired_episode_metrics.csv",
    "outputs/kbs_final_mechanism_ablations/common/random_k1_combined/paired_episode_metrics.csv",
    "outputs/kbs_final_mechanism_ablations/common/untyped_k1_combined/paired_episode_metrics.csv",
    "outputs/kbs_final_mechanism_ablations/bank/random_k1_combined/paired_episode_metrics.csv",
    "outputs/kbs_final_mechanism_ablations/bank/untyped_k1_combined/paired_episode_metrics.csv",
    "reports/kbs_k1_ood_results.csv",
    "reports/kbs_strict_local_safety.csv",
)


def artifact_paths() -> list[Path]:
    """Return the bounded historical artifact set."""
    paths = [
        Path(pattern.format(seed=seed)) for pattern in CHECKPOINT_PATTERNS for seed in range(5)
    ]
    paths.extend(Path(path) for path in HISTORICAL_RESULTS)
    return paths


def snapshot() -> dict[str, Any]:
    """Hash every historical artifact without changing it."""
    records = []
    for relative in artifact_paths():
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append(
            {"path": relative.as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}
        )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    return {"baseline_commit": commit, "artifacts": records}


def write_baseline() -> dict[str, Any]:
    """Write the baseline once, refusing silent replacement."""
    if BASELINE.exists():
        raise RuntimeError(f"historical baseline already exists: {BASELINE}")
    payload = snapshot()
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def verify() -> dict[str, Any]:
    """Verify every size and digest against the pre-training baseline."""
    if not BASELINE.is_file():
        raise FileNotFoundError(BASELINE)
    expected = json.loads(BASELINE.read_text(encoding="utf-8"))
    actual = {row["path"]: row for row in snapshot()["artifacts"]}
    changed = [
        row["path"]
        for row in expected["artifacts"]
        if actual.get(row["path"]) != {key: row[key] for key in ("path", "bytes", "sha256")}
    ]
    if changed:
        raise RuntimeError(f"historical artifacts changed: {changed}")
    return {
        "status": "PASS",
        "artifacts_verified": len(actual),
        "baseline_commit": expected["baseline_commit"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("baseline", "verify"))
    args = parser.parse_args()
    payload = write_baseline() if args.action == "baseline" else verify()
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
