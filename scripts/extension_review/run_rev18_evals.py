"""Frozen-policy GPU evaluations of the rev18 models (no training, no weight updates).

Each unit evaluates the validation-selected checkpoint (best_mission.pt) of one run in its own
saved environment. Checkpoint, manifest, and environment hashes are written to provenance files.
Completed units are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.learning.checkpointing import load_checkpoint
from uav_swarm_defense.learning.device import select_device

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/extension_review/rev18/eval"
SETS = {
    "common": ROOT / "configs/evaluation/stage3_sealed_test_seeds.json",
    "bank": ROOT / "configs/evaluation/kbs_confirmatory_test_seeds.json",
    "sealed": ROOT / "paper/reproducibility/sealed_eval_manifest/scenarios.json",
}
S0, S20 = range(5), range(20)


def groups():
    """Yield (run prefix, seeds, evaluation sets)."""
    for b, old in (("k1", "kbs_topk_k1_final"), ("k4", "kbs_topk_k4_final"), ("all", "kbs_topk_all_valid_final")):
        yield old, S0, ("sealed",)  # existing 500k seeds 0-4
        yield f"rev18_mean_{b}_500k", range(5, 20), ("sealed",)
        yield f"rev18_mean_{b}_5m", range(5, 20), ("sealed",)
    for b in ("k4", "all"):
        yield f"rev18_agg_max_{b}_final", range(5, 20), ("sealed",)
    for prior in ("urgency", "intercept", "doctrine"):
        for k in (1, 2):
            yield f"rev18_prior_{prior}_k{k}_final", S0, ("common", "bank", "sealed")
    for b in ("k2", "k4", "all"):
        yield f"rev18_agg_att_{b}_final", S0, ("common", "bank", "sealed")
    yield "rev18_strict_k2_final", S0, ("common", "bank", "sealed")
    yield "kbs_strict_local_k1_final", S0, ("sealed",)
    for b in ("k1", "k2", "k4", "all"):
        yield f"rev18_nobridge_{b}_700k", S0, ("common", "sealed")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def units():
    for prefix, seeds, sets in groups():
        for s in seeds:
            for label in sets:
                yield f"{label}/{prefix}_seed{s}", ROOT / f"runs/{prefix}_seed{s}/checkpoints/best_mission.pt", SETS[label]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--extra", nargs="*", default=[], help="extra 'set:runprefix:seeds' units, e.g. sealed:rev18_hp_magat_lr1e4_ent003_500k:0,1,2")
    args = parser.parse_args()
    device = select_device(args.device)
    shard, shards = (int(x) for x in args.shard.split("/"))
    work = list(units())
    for spec in args.extra:
        label, prefix, seeds = spec.split(":")
        for s in seeds.split(","):
            work.append((f"{label}/{prefix}_seed{s}", ROOT / f"runs/{prefix}_seed{s}/checkpoints/best_mission.pt", SETS[label]))
    log = OUT / f"provenance_{shard}of{shards}.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    for index, (name, ck, seed_file) in enumerate(work):
        if index % shards != shard or (OUT / name / "aggregate_metrics.json").is_file():
            continue
        payload = load_checkpoint(ck)
        env = EnvironmentConfig.model_validate(payload["environment_config"])
        seeds = [int(x) for x in json.loads(seed_file.read_text())]
        before, start = sha256(ck), time.time()
        _, summary = evaluate_checkpoint(ck, env, seeds, OUT / name, device)
        if sha256(ck) != before:
            raise RuntimeError(f"checkpoint changed during evaluation: {ck}")
        record = {"unit": name, "utc": datetime.now(UTC).isoformat(), "checkpoint": str(ck.relative_to(ROOT)),
                  "checkpoint_sha256": before, "global_step": int(payload.get("global_step", -1)),
                  "seed_file": str(seed_file.relative_to(ROOT)), "seed_file_sha256": sha256(seed_file),
                  "environment_sha256": hashlib.sha256(json.dumps(env.model_dump(mode="json"), sort_keys=True).encode()).hexdigest(),
                  "episodes": len(seeds), "seconds": round(time.time() - start, 1),
                  "mean_interception_rate": summary["mean_interception_rate"]}
        with log.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(f"DONE {name} {summary['mean_interception_rate']:.4f}", flush=True)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
