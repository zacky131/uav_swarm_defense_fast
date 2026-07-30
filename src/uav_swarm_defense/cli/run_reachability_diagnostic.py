"""Audit Stage 4 observed/oracle reachability inputs without selecting a method."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph.reachability import reachability_margin
from uav_swarm_defense.graph_learning.local_entities import (
    structured_actor_batch_from_flat,
)
from uav_swarm_defense.graph_learning.reachability_diagnostic import (
    ObservedReachabilityAblation,
    ReachabilityVariant,
    diagnostic_manifest,
    manifest_dict,
)
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.seeds import load_seed_file


def main() -> int:
    """Export paired feature statistics with the oracle boundary made explicit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/experiments/stage42_reachability_diagnostic.yaml",
    )
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    environment = load_config(config["environment"])
    seeds = load_seed_file(config["seed_file"])[: int(config["episodes"])]
    variants: list[ReachabilityVariant] = list(config["variants"])
    manifests = [
        diagnostic_manifest(variant, deployment_mode=bool(config["deployment_mode"]))
        for variant in variants
    ]
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    spec = GraphFeatureSpec.from_environment(environment)
    observed = {
        variant: ObservedReachabilityAblation(spec, variant)
        for variant in variants
        if variant != "oracle"
    }
    feature_norms: dict[str, list[float]] = {variant: [] for variant in variants}
    oracle_margins: list[float] = []
    for seed in seeds:
        observations, _ = env.reset(seed=seed)
        batch = None
        # Spawn points may begin outside sensor range. Advance with a bounded,
        # observation-independent command until at least one local track exists.
        while env.agents:
            flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
            candidate = structured_actor_batch_from_flat(
                flat,
                environment.defenders.max_count,
                environment.attackers.max_count,
            )
            if bool(candidate.attacker_mask.any()):
                batch = candidate
                break
            observations, _, _, _, _ = env.step(
                {agent: np.zeros(2, dtype=np.float32) for agent in env.possible_agents}
            )
        if batch is None:
            raise RuntimeError(f"no observed attacker track for development seed {seed}")
        for variant, module in observed.items():
            values = module(batch)
            feature_norms[variant].append(float(torch.linalg.vector_norm(values).item()))
        state = env._state
        _penetration, _intercept, rho = reachability_margin(
            state.defenders.positions,
            state.defenders.headings,
            state.defenders.active_mask,
            state.defenders.energy,
            state.attackers.positions,
            state.attackers.velocities,
            environment.arena.defense_line_x,
            environment.defenders.max_speed,
            environment.defenders.capture_radius,
            environment.defenders.max_turn_rate,
            environment.graph.turn_delay_weight,
            environment.graph.max_time,
        )
        active = state.defenders.active_mask[:, None] & state.attackers.active_mask[None, :]
        oracle_margins.extend(rho[active].astype(float).tolist())
        feature_norms["oracle"].append(
            float(np.linalg.norm(rho[active])) if np.any(active) else 0.0
        )
    env.close()
    result = {
        "status": "feature-path verification; no policy-performance claim",
        "partition": "stage4_development_seeds",
        "manifests": [manifest_dict(item) for item in manifests],
        "feature_norm_mean": {key: float(np.mean(values)) for key, values in feature_norms.items()},
        "oracle_margin_mean": float(np.mean(oracle_margins)) if oracle_margins else 0.0,
        "oracle_margin_count": len(oracle_margins),
        "note": (
            "Oracle values are read from simulator truth only in this diagnostic CLI and "
            "cannot enter deployment mode."
        ),
    }
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "diagnostic_manifest.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
