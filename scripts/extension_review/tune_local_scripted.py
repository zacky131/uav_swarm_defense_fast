"""Tune collision-avoidance parameters of the local scripted controllers on validation seeds.

Selection mirrors the learned-policy rule: among settings whose collision-contact fraction
is at most 0.02 and boundary-contact fraction at most 0.05, maximize validation interception.
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.policies.extension_heuristics import LocalObservationLeadPolicy

ROOT = Path(__file__).resolve().parents[2]


def evaluate(policy, config, seeds):
    rows = []
    for seed in seeds:
        env = UAVSwarmDefenseParallelEnv(config)
        observations, _ = env.reset(seed=int(seed))
        rng = np.random.default_rng(int(seed))
        while env.agents:
            observations, *_ = env.step(policy.act(env, observations, rng))
        rows.append(env.get_metrics())
        env.close()
    keys = ("interception_rate", "collision_contact_fraction", "boundary_contact_fraction")
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def main() -> int:
    rule = sys.argv[1]
    config = load_config(ROOT / "configs/stage2/fixed_team_multi_wave.yaml")
    seeds = json.loads((ROOT / "configs/evaluation/stage3_validation_seeds.json").read_text())
    results = []
    for factor, gain in itertools.product((4.0, 6.0, 8.0, 12.0), (1.5, 3.0, 6.0)):
        m = evaluate(LocalObservationLeadPolicy(rule, avoid_factor=factor, avoid_gain=gain), config, seeds)
        feasible = m["collision_contact_fraction"] <= 0.02 and m["boundary_contact_fraction"] <= 0.05
        results.append({"avoid_factor": factor, "avoid_gain": gain, "feasible": feasible, **m})
        print(json.dumps(results[-1]), flush=True)
    feasible = [r for r in results if r["feasible"]] or results
    best = max(feasible, key=lambda r: r["interception_rate"])
    out = ROOT / f"reports/extension_review/rev18/local_scripted_tuning_{rule}.json"
    out.write_text(json.dumps({"rule": rule, "selected": best, "grid": results}, indent=1))
    print("SELECTED", json.dumps(best))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
