"""Frozen-policy evaluations for the rev17 manuscript (no training, no weight updates).

Batches
-------
endpoint   : actual 5M endpoints (step_5000000.pt) of the long runs on the common test (100).
sealed5m   : 5M selected policies (best_mission.pt) on the existing 1,000-scenario sealed manifest.
ood5m      : 5M selected policies on the eight Stage 3 stress-test configurations (100 each).
scale      : native 8D/40A selected policies on the common test seeds (disjoint from their
             6100--6149 selection scenarios), in their own checkpoint environment.
bridge_k2  : selected k=2 bridge parents of the long runs, in the bridge and final environments.

Every unit records checkpoint SHA-256 before and after evaluation, the seed-manifest SHA-256,
the resolved environment SHA-256, and the evaluator command in ``provenance.jsonl``.
Completed units (aggregate_metrics.json present) are skipped, never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.learning.checkpointing import load_checkpoint
from uav_swarm_defense.learning.device import select_device

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/extension_review/rev17"
COMMON = ROOT / "configs/evaluation/stage3_sealed_test_seeds.json"
OOD_SEEDS = ROOT / "configs/evaluation/stage3_ood_test_seeds.json"
VALIDATION = ROOT / "configs/evaluation/stage3_validation_seeds.json"
SEALED = ROOT / "paper/reproducibility/sealed_eval_manifest/scenarios.json"
BANK = ROOT / "configs/evaluation/kbs_confirmatory_test_seeds.json"
BRIDGE_ENV = ROOT / "configs/stage2/fixed_layout_mixed_curriculum.yaml"
FINAL_ENV = ROOT / "configs/stage2/fixed_team_multi_wave.yaml"
OOD_CONFIGS = (
    "ood_population_3d8a",
    "ood_population_5d16a",
    "ood_population_6d24a",
    "ood_population_8d40a",
    "ood_dynamics",
    "ood_attacker_strategies",
    "ood_sector_concentration",
    "ood_staggered_decoys_robustness",
)
LONG = ("k1", "k2", "k4", "all")
SCALE = ("k1", "k2", "k4", "k8", "all")
SEEDS = range(5)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def env_sha(config: EnvironmentConfig) -> str:
    text = json.dumps(config.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def checkpoint_env(path: Path) -> EnvironmentConfig:
    return EnvironmentConfig.model_validate(load_checkpoint(path)["environment_config"])


def units(batch: str):
    """Yield (name, checkpoint, environment-loader, environment label, seed file)."""
    if batch == "endpoint":
        for c in LONG:
            for s in SEEDS:
                ck = ROOT / f"runs/ext_long_{c}_5m_seed{s}/checkpoints/step_5000000.pt"
                yield f"endpoint/{c}_seed{s}", ck, lambda ck=ck: checkpoint_env(ck), "checkpoint", COMMON
    elif batch == "sealed5m":
        for c in LONG:
            for s in SEEDS:
                ck = ROOT / f"runs/ext_long_{c}_5m_seed{s}/checkpoints/best_mission.pt"
                yield f"sealed5m/{c}_seed{s}", ck, lambda ck=ck: checkpoint_env(ck), "checkpoint", SEALED
    elif batch == "ood5m":
        for cfg in OOD_CONFIGS:
            for c in LONG:
                for s in SEEDS:
                    ck = ROOT / f"runs/ext_long_{c}_5m_seed{s}/checkpoints/best_mission.pt"
                    path = ROOT / f"configs/stage3/{cfg}.yaml"
                    yield (f"ood5m/{cfg}/{c}_seed{s}", ck, lambda p=path: load_config(p),
                           str(path.relative_to(ROOT)), OOD_SEEDS)
    elif batch == "scale":
        for c in SCALE:
            for s in SEEDS:
                ck = ROOT / f"runs/ext_scale8x40_{c}_seed{s}/checkpoints/best_mission.pt"
                yield f"scale_heldout/{c}_seed{s}", ck, lambda ck=ck: checkpoint_env(ck), "checkpoint", COMMON
    elif batch == "bridge_k2":
        for s in SEEDS:
            ck = ROOT / f"runs/ext_bridge_k2_seed{s}/checkpoints/best_mission.pt"
            yield (f"bridge_k2/bridge_env/k2_seed{s}", ck, lambda: load_config(BRIDGE_ENV),
                   str(BRIDGE_ENV.relative_to(ROOT)), VALIDATION)
            yield (f"bridge_k2/final_env_t0/k2_seed{s}", ck, lambda: load_config(FINAL_ENV),
                   str(FINAL_ENV.relative_to(ROOT)), VALIDATION)
    elif batch == "trained":
        # rev17 training: tuned dense budgets, aggregator sweep, persistence control.
        sets = {"common": COMMON, "bank": BANK, "sealed": SEALED}
        groups = [f"rev17_hp_{b}_lr1e4_ent003_500k" for b in ("k4", "all")]
        groups += [f"rev17_agg_{a}_{b}_final" for a in ("sum", "max") for b in ("k2", "k4", "all")]
        groups += ["rev17_persist_k1_final"]
        for group in groups:
            for s in SEEDS:
                ck = ROOT / f"runs/{group}_seed{s}/checkpoints/best_mission.pt"
                for label, seeds in sets.items():
                    yield (f"trained/{label}/{group}_seed{s}", ck, lambda ck=ck: checkpoint_env(ck),
                           "checkpoint", seeds)
    elif batch == "trained5m":
        for b in ("k4", "all"):
            for s in SEEDS:
                ck = ROOT / f"runs/rev17_hp_{b}_lr1e4_ent003_5m_seed{s}/checkpoints/best_mission.pt"
                for label, seeds in {"common": COMMON, "sealed": SEALED}.items():
                    yield (f"trained5m/{label}/hp_{b}_seed{s}", ck, lambda ck=ck: checkpoint_env(ck),
                           "checkpoint", seeds)
    elif batch == "scale10m":
        for c in ("k1", "k2", "k4", "all"):
            for s in SEEDS:
                ck = ROOT / f"runs/rev17_scale_{c}_cont5m_seed{s}/checkpoints/best_mission.pt"
                yield f"scale10m_heldout/{c}_seed{s}", ck, lambda ck=ck: checkpoint_env(ck), "checkpoint", COMMON
    elif batch == "base5m":
        for name in ("flat_m2", "deepsets", "magat", "casec"):
            for s in SEEDS:
                ck = ROOT / f"runs/rev17_base_{name}_5m_seed{s}/checkpoints/best_mission.pt"
                for label, seeds in {"common": COMMON, "bank": BANK, "sealed": SEALED}.items():
                    yield (f"base5m/{label}/{name}_seed{s}", ck, lambda ck=ck: checkpoint_env(ck),
                           "checkpoint", seeds)
    else:
        raise ValueError(batch)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", nargs="+",
                        choices=["endpoint", "sealed5m", "ood5m", "scale", "bridge_k2",
                                 "trained", "trained5m", "scale10m", "base5m"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="stop after N new units (timing)")
    parser.add_argument("--shard", default="0/1", help="i/n: evaluate every n-th unit from i")
    parser.add_argument("--only", default="", help="evaluate only units whose name contains this text")
    args = parser.parse_args()
    device = select_device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    shard, shards = (int(x) for x in args.shard.split("/"))
    log = OUT / f"provenance_{'-'.join(args.batches)}_{shard}of{shards}.jsonl"
    done = 0
    for batch in args.batches:
        for index, (name, ck, env_loader, env_label, seed_file) in enumerate(units(batch)):
            if index % shards != shard or (args.only and args.only not in name):
                continue
            target = OUT / name
            if (target / "aggregate_metrics.json").is_file():
                print(f"SKIP {name}", flush=True)
                continue
            if not ck.is_file():
                raise FileNotFoundError(ck)
            seeds = [int(x) for x in json.loads(seed_file.read_text())]
            env = env_loader()
            before = sha256(ck)
            start = time.time()
            _, summary = evaluate_checkpoint(ck, env, seeds, target, device)
            after = sha256(ck)
            if before != after:
                raise RuntimeError(f"checkpoint changed during evaluation: {ck}")
            record = {
                "unit": name,
                "utc": datetime.now(UTC).isoformat(),
                "checkpoint": str(ck.relative_to(ROOT)),
                "checkpoint_sha256": before,
                "checkpoint_global_step": int(load_checkpoint(ck).get("global_step", -1)),
                "environment": env_label,
                "environment_sha256": env_sha(env),
                "seed_file": str(seed_file.relative_to(ROOT)),
                "seed_file_sha256": sha256(seed_file),
                "episodes": len(seeds),
                "seconds": round(time.time() - start, 1),
                "mean_interception_rate": summary["mean_interception_rate"],
                "argv": sys.argv,
            }
            with log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(f"DONE {name} {summary['mean_interception_rate']:.4f} {record['seconds']}s", flush=True)
            done += 1
            if args.limit and done >= args.limit:
                return 0
    print("ALL BATCHES COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
