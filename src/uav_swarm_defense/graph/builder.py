"""Reachability-aware heterogeneous graph construction."""

from __future__ import annotations

import numpy as np

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.core.geometry import pairwise_distances
from uav_swarm_defense.envs.state import EpisodeState
from uav_swarm_defense.graph.data import HeterogeneousGraphData
from uav_swarm_defense.graph.pruning import prune_per_source
from uav_swarm_defense.graph.reachability import reachability_margin

DEFENDER_NODE_DIM = 10
ATTACKER_NODE_DIM = 10
ASSET_NODE_DIM = 4
DD_EDGE_DIM = 10
DA_EDGE_DIM = 13
ATTACKER_ASSET_EDGE_DIM = 5


def build_graph(
    state: EpisodeState,
    config: EnvironmentConfig,
    confidence: np.ndarray | None = None,
    communication: np.ndarray | None = None,
) -> HeterogeneousGraphData:
    """Build a deterministic framework-independent graph from current world state."""
    d, a = state.defenders, state.attackers
    d_count, a_count = config.defenders.max_count, config.attackers.max_count
    x_span = config.arena.x_max - config.arena.x_min
    y_span = config.arena.y_max - config.arena.y_min
    diag = np.hypot(x_span, y_span)
    d_nodes = np.zeros((d_count, DEFENDER_NODE_DIM), np.float32)
    d_nodes[:, 0] = (d.positions[:, 0] - config.arena.x_min) / x_span
    d_nodes[:, 1] = (d.positions[:, 1] - config.arena.y_min) / y_span
    d_nodes[:, 2:4] = d.velocities / config.defenders.max_speed
    d_nodes[:, 4:6] = np.column_stack((np.sin(d.headings), np.cos(d.headings)))
    d_nodes[:, 6] = d.speeds / config.defenders.max_speed
    d_nodes[:, 7] = d.energy / config.defenders.initial_energy
    d_nodes[:, 8] = d.active_mask
    d_nodes[:, 9] = np.abs(d.positions[:, 0] - config.arena.defense_line_x) / x_span
    penetration, intercept, rho = reachability_margin(
        d.positions,
        d.headings,
        d.active_mask,
        d.energy,
        a.positions,
        a.velocities,
        config.arena.defense_line_x,
        config.defenders.max_speed,
        config.defenders.capture_radius,
        config.defenders.max_turn_rate,
        config.graph.turn_delay_weight,
        config.graph.max_time,
    )
    a_nodes = np.zeros((a_count, ATTACKER_NODE_DIM), np.float32)
    a_nodes[:, 0] = (a.positions[:, 0] - config.arena.x_min) / x_span
    a_nodes[:, 1] = (a.positions[:, 1] - config.arena.y_min) / y_span
    a_nodes[:, 2:4] = a.velocities / config.attackers.max_speed
    a_nodes[:, 4:6] = np.column_stack((np.sin(a.headings), np.cos(a.headings)))
    a_nodes[:, 6] = penetration / config.graph.max_time
    a_nodes[:, 7] = 1 - a_nodes[:, 6]
    a_nodes[:, 8] = a.group_id / 10.0
    a_nodes[:, 9] = a.active_mask
    asset = np.asarray(
        [
            config.arena.defense_line_x / x_span,
            np.count_nonzero(a.active_mask) / a_count,
            state.total_penetrations / config.attackers.episode_total,
            state.current_step / config.simulation.max_steps,
        ],
        np.float32,
    )[None, :]
    dd_sources, dd_targets = np.nonzero(
        d.active_mask[:, None] & d.active_mask[None, :] & ~np.eye(d_count, dtype=bool)
    )
    dd_distance = pairwise_distances(d.positions, d.positions)
    dd_features = np.zeros((dd_sources.size, DD_EDGE_DIM), np.float32)
    if dd_sources.size:
        rel = d.positions[dd_targets] - d.positions[dd_sources]
        rel_vel = d.velocities[dd_targets] - d.velocities[dd_sources]
        comm = (
            communication[dd_sources, dd_targets]
            if communication is not None
            else np.zeros(dd_sources.size)
        )
        dd_features[:, :2] = rel / (x_span, y_span)
        dd_features[:, 2:4] = rel_vel / config.defenders.max_speed
        dd_features[:, 4] = dd_distance[dd_sources, dd_targets] / diag
        dd_features[:, 5] = comm
        dd_features[:, 6] = d.assigned_target[dd_sources] == d.assigned_target[dd_targets]
        dd_features[:, 7] = np.maximum(
            0, 1 - dd_distance[dd_sources, dd_targets] / (4 * config.defenders.collision_radius)
        )
        dd_features[:, 8] = 1.0
        dd_features[:, 9] = 1 - dd_features[:, 4]
    da_sources, da_targets = np.nonzero(d.active_mask[:, None] & a.active_mask[None, :])
    candidate_count = da_sources.size
    da_distance = pairwise_distances(d.positions, a.positions)
    if candidate_count:
        mode = config.graph.pruning
        if mode == "range":
            keep = da_distance[da_sources, da_targets] <= config.graph.range
        elif mode == "top_k_distance":
            keep = prune_per_source(
                da_sources,
                da_targets,
                da_distance[da_sources, da_targets],
                config.graph.top_k,
                False,
            )
        elif mode in {"top_k_reachability", "top_k_relevance"}:
            score = (
                -np.abs(rho[da_sources, da_targets])
                if mode == "top_k_reachability"
                else (1 - penetration[da_targets] / config.graph.max_time)
                + np.clip(rho[da_sources, da_targets] / config.graph.max_time, -1, 1)
            )
            keep = prune_per_source(da_sources, da_targets, score, config.graph.top_k, True)
        else:
            keep = np.ones(candidate_count, bool)
        da_sources, da_targets = da_sources[keep], da_targets[keep]
    da_features = np.zeros((da_sources.size, DA_EDGE_DIM), np.float32)
    if da_sources.size:
        relative = a.positions[da_targets] - d.positions[da_sources]
        relative_velocity = a.velocities[da_targets] - d.velocities[da_sources]
        bearing = np.arctan2(relative[:, 1], relative[:, 0]) - d.headings[da_sources]
        observed_confidence = (
            confidence[da_sources, da_targets]
            if confidence is not None
            else np.ones(da_sources.size)
        )
        da_features[:, :2] = relative / (x_span, y_span)
        da_features[:, 2:4] = relative_velocity / config.attackers.max_speed
        da_features[:, 4] = da_distance[da_sources, da_targets] / diag
        da_features[:, 5:7] = np.column_stack((np.sin(bearing), np.cos(bearing)))
        da_features[:, 7] = intercept[da_sources, da_targets] / config.graph.max_time
        da_features[:, 8] = penetration[da_targets] / config.graph.max_time
        da_features[:, 9] = rho[da_sources, da_targets] / config.graph.max_time
        da_features[:, 10] = rho[da_sources, da_targets] > 0
        da_features[:, 11] = observed_confidence
        da_features[:, 12] = d.assigned_target[da_sources] == da_targets
    aa_targets = np.flatnonzero(a.active_mask)
    aa_index = np.vstack((aa_targets, np.zeros(aa_targets.size, np.int64)))
    aa_features = np.zeros((aa_targets.size, ATTACKER_ASSET_EDGE_DIM), np.float32)
    if aa_targets.size:
        aa_features[:, 0] = (
            np.abs(a.positions[aa_targets, 0] - config.arena.defense_line_x) / x_span
        )
        aa_features[:, 1] = penetration[aa_targets] / config.graph.max_time
        aa_features[:, 2] = a.positions[aa_targets, 1] / max(
            abs(config.arena.y_min), config.arena.y_max
        )
        aa_features[:, 3] = 1 - aa_features[:, 1]
        aa_features[:, 4] = a.group_id[aa_targets] / 10.0
    density = da_sources.size / max(candidate_count, 1)
    return HeterogeneousGraphData(
        d_nodes,
        a_nodes,
        asset,
        d.active_mask.copy(),
        a.active_mask.copy(),
        np.vstack((dd_sources, dd_targets)).astype(np.int64),
        dd_features,
        np.vstack((da_sources, da_targets)).astype(np.int64),
        da_features,
        aa_index.astype(np.int64),
        aa_features,
        {
            "candidate_edges": candidate_count,
            "retained_edges": int(da_sources.size),
            "edge_density": float(density),
            "per_defender_degree": np.bincount(da_sources, minlength=d_count).tolist(),
        },
    )
