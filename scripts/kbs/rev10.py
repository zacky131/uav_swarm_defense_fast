"""Sequential, guarded Rev10 training, sealing, evaluation, and summaries.

Run from the repository root with the zacks environment. Never detaches a process.
Existing partial outputs are refused; use the documented checkpoint resume command
after inspecting the failure. Tests/smoke seeds never enter five-seed summaries.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scripts.kbs.common import BRIDGE_ENV, FINAL_ENV, ROOT, complete_evaluation, complete_run
from scripts.kbs.final_strengthening_common import sha256

REPRO = ROOT / "paper/reproducibility"
OUT = ROOT / "outputs/kbs_rev10"
NEW = ("filtered_mlp_k1", "reachability_matched_k1")
PATTERNS = {
    "nearest_k1": "kbs_topk_k1_final_seed{seed}",
    "original_k2": "stage3_relation_distance_final_seed{seed}",
    "random_k1": "kbs_random_k1_final_seed{seed}",
    "shared_k1": "kbs_untyped_k1_final_seed{seed}",
    **{m: f"rev10_{m}_final_seed{{seed}}" for m in NEW},
}
MANIFESTS = {
    "common": ROOT / "configs/evaluation/stage3_sealed_test_seeds.json",
    "bank": ROOT / "configs/evaluation/kbs_confirmatory_test_seeds.json",
    "additional500": ROOT / "configs/kbs/final_untouched_bank_500.json",
    "sealed": REPRO / "sealed_eval_manifest/scenarios.json",
}


def write_new(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def source_records() -> dict[str, str]:
    paths = list((ROOT / "src").rglob("*.py")) + list((ROOT / "configs").rglob("*.yaml"))
    paths += [Path(__file__).resolve()]
    paths += [MANIFESTS[p] for p in ("common", "bank", "additional500")]
    paths += [ROOT / "configs/evaluation/stage3_validation_seeds.json"]
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(paths)}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def checkpoint(method: str, seed: int) -> Path:
    return ROOT / "runs" / PATTERNS[method].format(seed=seed) / "checkpoints/best_mission.pt"


def freeze() -> None:
    if any((ROOT / "runs").glob("rev10_*")) or OUT.exists():
        raise RuntimeError("protocol freeze must precede Rev10 training/evaluation")
    write_new(
        REPRO / "configs/rev10_protocol.json",
        {
            "created_utc": now(),
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "source_sha256": source_records(),
            "training_seeds": list(range(5)),
            "bridge_transitions": 200000,
            "final_transitions": 500000,
            "simple_actor": "64 selected-record inputs -> MLP 128,128,40 -> canonical 128-unit action head",
            "matched_prior": "nearest DD=1; historical observed analytical AD score top-1; canonical generic edge features and architecture",
            "inference": "training seed; sample SD; pointwise percentile bootstrap; independent seed resampling for contrasts; no equivalence claim",
        },
    )
    env = REPRO / "environment"
    env.mkdir(parents=True, exist_ok=True)
    (env / "python_version.txt").write_text(sys.version + "\n" + platform.platform() + "\n")
    (env / "package_versions.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    )
    (env / "hardware.md").write_text(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
            text=True,
        )
    )
    (REPRO / "configs/source_changes.patch").write_text(
        subprocess.check_output(["git", "diff", "--", "src"], cwd=ROOT, text=True)
    )
    # Preserve new files as well as modifications; commit alone omits this working tree.
    for rel in source_records():
        if rel.startswith("src/") or "rev10" in rel:
            target = REPRO / "source_snapshot" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / rel).read_bytes())
    print("Protocol and source hashes frozen before training.", flush=True)


def require_protocol() -> None:
    protocol = json.loads((REPRO / "configs/rev10_protocol.json").read_text())
    if protocol["source_sha256"] != source_records():
        raise RuntimeError(
            "source/config/manifest changed after protocol freeze; inspect before continuing"
        )


def train_command(method: str, seed: int, phase: str) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.train",
        "--learning-config",
        f"configs/kbs/rev10_{method}.yaml",
        "--env-config",
        str(BRIDGE_ENV if phase == "bridge" else FINAL_ENV),
        "--run-name",
        f"rev10_{method}_{phase}_seed{seed}",
        "--seed",
        str(seed),
        "--total-steps",
        str(200000 if phase == "bridge" else 500000),
        "--device",
        "cuda",
        "--tensorboard",
    ]
    if phase == "final":
        command += [
            "--initialize-from",
            f"runs/rev10_{method}_bridge_seed{seed}/checkpoints/best_mission.pt",
            "--transfer-mode",
            "actor_and_critic",
        ]
    return command


def train(method: str, seed: int, phase: str, print_only: bool) -> None:
    phases = ("bridge", "final") if phase == "both" else (phase,)
    for selected in phases:
        command = train_command(method, seed, selected)
        print(shlex.join(command), flush=True)
        if print_only:
            continue
        require_protocol()
        name = f"rev10_{method}_{selected}_seed{seed}"
        expected = 200000 if selected == "bridge" else 500000
        if not complete_run(name, expected):
            subprocess.run(command, cwd=ROOT, check=True)
        assert complete_run(name, expected)
        parent = ROOT / "runs" / name / "checkpoints/best_mission.pt"
        print(
            json.dumps(
                {
                    "verified_complete": name,
                    "transitions": expected,
                    "selected_checkpoint_sha256": sha256(parent),
                }
            ),
            flush=True,
        )


def smoke(method: str) -> None:
    import torch

    from uav_swarm_defense.config.loader import load_config
    from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
    from uav_swarm_defense.learning.config import load_training_config
    from uav_swarm_defense.learning.trainer import Trainer

    require_protocol()
    config = load_training_config(ROOT / f"configs/kbs/rev10_{method}.yaml")
    config.seed = 9910
    config.num_envs = 2
    config.rollout_steps = 8
    config.num_minibatches = 1
    config.update_epochs = 1
    config.total_environment_steps = 16
    config.evaluation_interval = 16
    config.evaluation_episodes = 2
    config.checkpoint_interval = 16
    config.device = "cuda"
    config.tensorboard = False
    parent = None
    for phase, envpath in (("bridge", BRIDGE_ENV), ("final", FINAL_ENV)):
        name = f"smoke_rev10_{method}_{phase}_seed9910"
        environment = load_config(ROOT / envpath)
        trainer = Trainer(
            config,
            environment,
            name,
            initialize_from=parent,
            transfer_mode="none" if parent is None else "actor_and_critic",
        )
        result = trainer.train()
        parent = ROOT / "runs" / name / "checkpoints/best_mission.pt"
        restored, payload = restore_algorithm(parent, torch.device("cpu"), environment)
        assert payload["global_step"] == 16
        assert all(torch.isfinite(t).all() for t in restored.actor.state_dict().values())
        print(
            json.dumps({"smoke_only": name, "sha256": sha256(parent), "result": result}), flush=True
        )


def freeze_checkpoints() -> None:
    require_protocol()
    records = []
    for method in PATTERNS:
        for seed in range(5):
            if method in NEW:
                for phase, steps in (("bridge", 200000), ("final", 500000)):
                    if not complete_run(f"rev10_{method}_{phase}_seed{seed}", steps):
                        raise RuntimeError(f"incomplete training: {method} {seed} {phase}")
            path = checkpoint(method, seed)
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    "path": str(path.relative_to(ROOT)),
                    "sha256": sha256(path),
                }
            )
    write_new(
        REPRO / "checkpoint_hashes/rev10_selected.json",
        {"created_utc": now(), "checkpoints": records},
    )


def require_checkpoints() -> dict:
    require_protocol()
    payload = json.loads((REPRO / "checkpoint_hashes/rev10_selected.json").read_text())
    if len(payload["checkpoints"]) != 30:
        raise RuntimeError("all six methods and five seeds must be frozen")
    for record in payload["checkpoints"]:
        if sha256(ROOT / record["path"]) != record["sha256"]:
            raise RuntimeError(f"checkpoint changed: {record['path']}")
    return payload


def seal(n: int, generation_seed: int) -> None:
    require_checkpoints()
    if OUT.exists():
        raise RuntimeError("seal the fresh set before any Rev10 policy evaluation")
    seen = set()
    for path in (ROOT / "configs").rglob("*.json"):
        data = json.loads(path.read_text())
        if isinstance(data, list) and all(type(x) is int for x in data):
            seen.update(data)
    rng = np.random.default_rng(generation_seed)
    seeds = []
    while len(seeds) < n:
        candidate = int(rng.integers(1_000_000_000, 2_000_000_000))
        if candidate not in seen:
            seeds.append(candidate)
            seen.add(candidate)
    write_new(MANIFESTS["sealed"], seeds)
    write_new(
        REPRO / "sealed_eval_manifest/freeze.json",
        {
            "created_utc": now(),
            "generation_seed": generation_seed,
            "N": n,
            "manifest_sha256": sha256(MANIFESTS["sealed"]),
            "generator": "scripts/kbs/rev10.py seal",
            "generator_sha256": sha256(Path(__file__)),
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "checkpoint_record_sha256": sha256(REPRO / "checkpoint_hashes/rev10_selected.json"),
            "environment_sha256": sha256(ROOT / FINAL_ENV),
            "prior_integer_seed_manifest_overlap": 0,
            "scope": "fresh sealed frozen-policy evaluation; not preregistered; same simulator distribution",
        },
    )
    print("Fresh manifest created and hashed before evaluation.", flush=True)


def evaluate(method: str, partition: str, seed: int, device: str) -> None:
    import torch

    from uav_swarm_defense.config.loader import load_config
    from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint

    require_checkpoints()
    if partition == "sealed":
        freeze = json.loads((REPRO / "sealed_eval_manifest/freeze.json").read_text())
        assert freeze["manifest_sha256"] == sha256(MANIFESTS[partition])
        assert freeze["checkpoint_record_sha256"] == sha256(
            REPRO / "checkpoint_hashes/rev10_selected.json"
        )
        assert freeze["environment_sha256"] == sha256(ROOT / FINAL_ENV)
    scenarios = json.loads(MANIFESTS[partition].read_text())
    destination = OUT / partition / f"{method}_seed{seed}"
    binding = {
        "manifest_sha256": sha256(MANIFESTS[partition]),
        "checkpoint_sha256": sha256(checkpoint(method, seed)),
        "method": method,
        "training_seed": seed,
        "partition": partition,
    }
    if destination.exists():
        if (
            not (destination / "rev10_binding.json").is_file()
            or json.loads((destination / "rev10_binding.json").read_text()) != binding
            or complete_evaluation(destination, scenarios) is None
        ):
            raise RuntimeError(f"partial or mismatched evaluation: {destination}")
        print(f"Verified existing evaluation: {destination}")
        return
    # The binding is written first so interrupted evaluations remain identifiable.
    write_new(destination / "rev10_binding.json", binding)
    rows, summary = evaluate_checkpoint(
        checkpoint(method, seed),
        load_config(ROOT / FINAL_ENV),
        scenarios,
        destination,
        torch.device(device),
    )
    assert complete_evaluation(destination, scenarios) is not None
    print(
        json.dumps({"output": str(destination), "episodes": len(rows), "summary": summary}),
        flush=True,
    )


def summarize(partition: str) -> None:
    require_checkpoints()
    scenarios = json.loads(MANIFESTS[partition].read_text())
    records, methods = [], {}
    metrics = (
        "interception_rate",
        "perfect_defense",
        "collision_contact_time_seconds",
        "collision_contact_fraction",
        "boundary_contact_fraction",
        "total_energy_consumed",
    )
    for method in PATTERNS:
        per_seed = []
        for seed in range(5):
            directory = OUT / partition / f"{method}_seed{seed}"
            binding = json.loads((directory / "rev10_binding.json").read_text())
            assert binding == {
                "manifest_sha256": sha256(MANIFESTS[partition]),
                "checkpoint_sha256": sha256(checkpoint(method, seed)),
                "method": method,
                "training_seed": seed,
                "partition": partition,
            }
            rows = complete_evaluation(directory, scenarios)
            if rows is None:
                raise RuntimeError(
                    f"incomplete partition: {method} seed {seed}; no partial summary"
                )
            record = {"method": method, "training_seed": seed}
            for metric in metrics:
                if metric in rows[0]:
                    values = [
                        float(r[metric])
                        if r[metric] not in ("True", "False")
                        else float(r[metric] == "True")
                        for r in rows
                    ]
                    record[metric] = float(np.mean(values))
            per_seed.append(record)
            records.append(record)
        result = {}
        for metric in metrics:
            if metric not in per_seed[0]:
                result[metric] = {"status": "not logged under this name"}
                continue
            values = np.array([r[metric] for r in per_seed])
            rng = np.random.default_rng(21000 + metrics.index(metric))
            boot = rng.choice(values, (10000, 5), replace=True).mean(axis=1)
            result[metric] = {
                "seed_means": values.tolist(),
                "mean": float(values.mean()),
                "sample_sd": float(values.std(ddof=1)),
                "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            }
        methods[method] = result
    contrasts = {}
    for method in PATTERNS:
        if method == "nearest_k1":
            continue
        x = np.array(methods["nearest_k1"]["interception_rate"]["seed_means"])
        y = np.array(methods[method]["interception_rate"]["seed_means"])
        rng = np.random.default_rng(21050)
        boot = rng.choice(x, (10000, 5)).mean(1) - rng.choice(y, (10000, 5)).mean(1)
        contrasts[method] = {
            "nearest_minus_comparator": float(x.mean() - y.mean()),
            "independent_seed_bootstrap_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    write_new(
        OUT / partition / "summary.json",
        {
            "manifest_sha256": sha256(MANIFESTS[partition]),
            "methods": methods,
            "contrasts": contrasts,
        },
    )
    with (OUT / partition / "seed_metrics.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("freeze", "smoke", "train", "checkpoints", "seal", "evaluate", "summarize"),
    )
    parser.add_argument("--method", choices=tuple(PATTERNS))
    parser.add_argument("--seed", type=int, choices=range(5), default=0)
    parser.add_argument("--phase", choices=("bridge", "final", "both"), default="both")
    parser.add_argument("--partition", choices=tuple(MANIFESTS), default="common")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n", type=int, choices=(500, 1000), default=1000)
    parser.add_argument("--generation-seed", type=int, default=20260921)
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    if args.action in ("smoke", "train") and args.method not in NEW:
        parser.error("training/smoke requires one of the two new controls")
    if args.action == "evaluate" and args.method is None:
        parser.error("evaluation requires --method")
    if args.action == "freeze":
        freeze()
    elif args.action == "smoke":
        smoke(args.method)
    elif args.action == "train":
        train(args.method, args.seed, args.phase, args.print_only)
    elif args.action == "checkpoints":
        freeze_checkpoints()
    elif args.action == "seal":
        seal(args.n, args.generation_seed)
    elif args.action == "evaluate":
        evaluate(args.method, args.partition, args.seed, args.device)
    elif args.action == "summarize":
        summarize(args.partition)


if __name__ == "__main__":
    main()
