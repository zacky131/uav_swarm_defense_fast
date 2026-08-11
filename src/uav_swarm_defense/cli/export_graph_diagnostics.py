"""Export local actor graph edge, degree, turnover, and attention diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.graph_learning.diagnostics import GraphDiagnostics
from uav_swarm_defense.graph_learning.local_edges import build_local_actor_graph
from uav_swarm_defense.graph_learning.local_entities import (
    structured_actor_batch_from_flat,
)
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.seeds import load_seed_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--actor-top-k",
        type=int,
        help="relation-actor edge override; use 0 for full",
    )
    args = parser.parse_args()
    environment = load_config(args.env_config)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    algorithm, checkpoint = restore_algorithm(
        args.checkpoint,
        device,
        environment,
        actor_only=True,
    )
    learning = checkpoint["learning_config"]
    actor_encoder = str(learning["actor_encoder"])
    if actor_encoder == "flat":
        raise ValueError("graph diagnostics require a structured or graph actor")
    top_k = (
        int(learning["graph_top_k"])
        if actor_encoder in {"relation_distance", "relation_reachability_topk"}
        else None
    )
    if args.actor_top_k is not None:
        encoder = getattr(algorithm.actor, "encoder", None)
        if encoder is None or not hasattr(encoder, "top_k"):
            raise ValueError("actor top-k override requires a relation actor")
        top_k = args.actor_top_k if args.actor_top_k > 0 else None
        encoder.top_k = top_k
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    diagnostics = GraphDiagnostics()
    previous_masks: torch.Tensor | None = None
    for seed in load_seed_file(args.seed_file):
        observations, _ = env.reset(seed=seed)
        previous_masks = None
        while env.agents:
            flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents)).to(
                device
            )
            structured = structured_actor_batch_from_flat(
                flat,
                environment.defenders.max_count,
                environment.attackers.max_count,
            )
            graph = build_local_actor_graph(
                structured,
                GraphFeatureSpec.from_environment(environment),
                actor_encoder,
                top_k,
            )
            candidate = structured.defender_mask.sum(-1) + structured.attacker_mask.sum(-1)
            retained = graph.dd_edge_mask.sum(-1) + graph.da_edge_mask.sum(-1)
            diagnostics.samples += int(flat.shape[0])
            diagnostics.candidate_edges += int(candidate.sum())
            diagnostics.retained_edges += int(retained.sum())
            diagnostics.maximum_degree = max(diagnostics.maximum_degree, int(retained.max()))
            diagnostics.empty_neighborhoods += int((retained == 0).sum())
            current_mask = graph.da_edge_mask.detach().cpu()
            if previous_masks is not None:
                diagnostics.edge_turnover += int((previous_masks != current_mask).sum())
            previous_masks = current_mask
            if "reachability" in actor_encoder:
                diagnostics.reachability_edges += int(graph.da_edge_mask.sum())
                diagnostics.feasible_reachability_edges += int(
                    ((graph.da_edge_features[..., 9] >= 0) & graph.da_edge_mask).sum()
                )
            actions = algorithm.actor.deterministic(flat).detach().cpu().numpy()
            encoder = getattr(algorithm.actor, "encoder", None)
            if encoder is not None and hasattr(encoder, "last_attention_entropy"):
                diagnostics.attention_entropy_sum += (
                    float(encoder.last_attention_entropy) * flat.shape[0]
                )
            actions[~env.active_defender_mask()] = 0
            observations, _, _, _, _ = env.step(
                {
                    agent: actions[index].astype(np.float32)
                    for index, agent in enumerate(env.possible_agents)
                }
            )
    env.close()
    result = diagnostics.to_dict()
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
