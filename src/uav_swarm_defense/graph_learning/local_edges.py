"""Actor-safe relation features computed only from observed local tracks."""

from __future__ import annotations

import torch
from torch import Tensor

from uav_swarm_defense.graph_learning.pruning import deterministic_topk_mask
from uav_swarm_defense.graph_learning.schema import (
    GraphFeatureSpec,
    LocalActorGraphBatch,
    StructuredActorBatch,
)

_HASH_MODULUS = 2_147_483_647


def deterministic_uniform_valid_mask(
    valid_mask: Tensor,
    candidate_features: Tensor,
    context_features: Tensor,
    selection_seed: int,
    relation_stream: int,
) -> Tensor:
    """Choose one valid slot with a replayable pseudo-random uniform rank.

    The rank is a deterministic hash of the frozen policy seed, semantic
    relation stream, quantized ego/candidate observations, and stable slot.
    For a fixed observation and seed this is replayable on CPU or CUDA and it
    does not consume global Torch RNG state. Varying the seed supplies the
    uniform pseudo-random realizations used by the random-k1 control.
    """
    if valid_mask.ndim != 2 or candidate_features.ndim != 3:
        raise ValueError("random relation selection expects [batch, slots] tensors")
    if candidate_features.shape[:2] != valid_mask.shape:
        raise ValueError("candidate features and validity mask have incompatible shapes")
    if context_features.ndim != 2 or context_features.shape[0] != valid_mask.shape[0]:
        raise ValueError("context features must have shape [batch, features]")
    batch, slots = valid_mask.shape
    device = valid_mask.device
    row_hash = torch.full(
        (batch,),
        int(selection_seed + 104_729 * (relation_stream + 1)) % _HASH_MODULUS,
        dtype=torch.int64,
        device=device,
    )
    context = torch.round(context_features.detach() * 1_000_003).to(torch.int64)
    for index in range(context.shape[-1]):
        value = torch.remainder(context[:, index], _HASH_MODULUS)
        row_hash = torch.remainder(row_hash * 1_103_515_245 + value + 12_345, _HASH_MODULUS)
        row_hash = torch.bitwise_xor(row_hash, torch.bitwise_right_shift(row_hash, 16))
    slot = torch.arange(slots, dtype=torch.int64, device=device).unsqueeze(0) + 1
    candidate_hash = torch.remainder(
        row_hash.unsqueeze(1) * (slot * 2 + 1) + slot * 1_664_525 + 1_013_904_223,
        _HASH_MODULUS,
    )
    quantized = torch.round(candidate_features.detach() * 1_000_003).to(torch.int64)
    for index in range(quantized.shape[-1]):
        value = torch.remainder(quantized[..., index], _HASH_MODULUS)
        candidate_hash = torch.remainder(
            candidate_hash * 1_103_515_245 + value + (index + 1) * 12_345,
            _HASH_MODULUS,
        )
        candidate_hash = torch.bitwise_xor(
            candidate_hash,
            torch.bitwise_right_shift(candidate_hash, 16),
        )
    scores = candidate_hash.to(torch.float64).masked_fill(~valid_mask.bool(), -1.0)
    chosen = scores.argmax(dim=-1)
    result = torch.zeros_like(valid_mask, dtype=torch.bool)
    has_valid = valid_mask.bool().any(dim=-1)
    result.scatter_(1, chosen.unsqueeze(-1), has_valid.unsqueeze(-1))
    return result


def deterministic_sticky_uniform_valid_mask(
    valid_mask: Tensor,
    progress_remaining: Tensor,
    selection_seed: int,
    relation_stream: int,
    episode_steps: int,
    dwell_steps: int,
    *,
    episode_fixed: bool = False,
) -> Tensor:
    """Select a replayable random slot that persists for a time bucket.

    The selector is intentionally a pure function of the observation. PPO can
    therefore reconstruct the same relation mask after shuffled minibatching.
    Stable entity slots provide identity; a newly invalid slot immediately
    falls through to the next ranked valid slot within the same bucket.
    """
    if valid_mask.ndim != 2:
        raise ValueError("sticky random selection expects [batch, slots] validity")
    if progress_remaining.shape != (valid_mask.shape[0],):
        raise ValueError("progress_remaining must contain one value per batch row")
    if episode_steps <= 0 or dwell_steps <= 0:
        raise ValueError("episode_steps and dwell_steps must be positive")
    step = torch.round(
        (1.0 - progress_remaining.detach().clamp(0.0, 1.0)) * episode_steps
    ).to(torch.int64)
    bucket = torch.zeros_like(step) if episode_fixed else torch.div(
        step, dwell_steps, rounding_mode="floor"
    )
    slots = valid_mask.shape[1]
    slot = torch.arange(slots, dtype=torch.int64, device=valid_mask.device).unsqueeze(0) + 1
    base = (
        bucket.unsqueeze(1) * 1_103_515_245
        + slot * 1_664_525
        + int(selection_seed) * 104_729
        + (relation_stream + 1) * 1_013_904_223
    )
    hashed = torch.remainder(base, _HASH_MODULUS)
    hashed = torch.bitwise_xor(hashed, torch.bitwise_right_shift(hashed, 16))
    scores = hashed.to(torch.float64).masked_fill(~valid_mask.bool(), -1.0)
    chosen = scores.argmax(dim=-1)
    result = torch.zeros_like(valid_mask, dtype=torch.bool)
    has_valid = valid_mask.bool().any(dim=-1)
    result.scatter_(1, chosen.unsqueeze(-1), has_valid.unsqueeze(-1))
    return result


def masked_mean(values: Tensor, mask: Tensor, dimension: int = -2) -> Tensor:
    """Return a finite masked mean, including for an empty neighborhood."""
    weights = mask.to(values.dtype).unsqueeze(-1)
    return (values * weights).sum(dim=dimension) / weights.sum(dim=dimension).clamp_min(1.0)


def observed_reachability_edge_features(
    batch: StructuredActorBatch,
    spec: GraphFeatureSpec,
) -> Tensor:
    """Compute finite normalized reachability using observed relative tracks only."""
    attackers = batch.attacker_features
    relative_x = attackers[..., 0] * spec.x_span
    relative_y = attackers[..., 1] * spec.y_span
    relative_vx = attackers[..., 2] * spec.attacker_max_speed
    relative_vy = attackers[..., 3] * spec.attacker_max_speed
    ego_x = (batch.ego_features[:, 0:1] + 1.0) * 0.5 * spec.x_span + spec.arena_x_min
    ego_vx = batch.ego_features[:, 2:3] * spec.defender_max_speed
    observed_x = ego_x + relative_x
    observed_vx = ego_vx + relative_vx
    toward_line_speed = (-observed_vx).clamp_min(1e-6)
    time_to_penetration = torch.where(
        observed_vx < -1e-6,
        (observed_x - spec.defense_line_x).clamp_min(0.0) / toward_line_speed,
        torch.full_like(observed_x, spec.max_time),
    ).clamp(0.0, spec.max_time)
    distance = torch.sqrt(relative_x.square() + relative_y.square() + 1e-8)
    relative_speed = torch.sqrt(relative_vx.square() + relative_vy.square() + 1e-8)
    closing_capacity = (spec.defender_max_speed + relative_speed).clamp_min(1e-6)
    time_to_intercept = ((distance - spec.capture_radius).clamp_min(0.0) / closing_capacity).clamp(
        0.0, spec.max_time
    )
    margin = time_to_penetration - time_to_intercept
    return torch.stack(
        (
            attackers[..., 0],
            attackers[..., 1],
            attackers[..., 2],
            attackers[..., 3],
            attackers[..., 4],
            attackers[..., 5],
            attackers[..., 6],
            time_to_penetration / spec.max_time,
            time_to_intercept / spec.max_time,
            margin / spec.max_time,
            attackers[..., 10],
            attackers[..., 11],
        ),
        dim=-1,
    ).clamp(-1.0, 1.0)


def build_local_actor_graph(
    batch: StructuredActorBatch,
    spec: GraphFeatureSpec,
    relation: str,
    top_k: int | None = None,
    selection_seed: int = 0,
    sticky_episode_steps: int | None = None,
    sticky_dwell_steps: int = 13,
    sticky_episode_fixed: bool = False,
) -> LocalActorGraphBatch:
    """Build local relation tensors while respecting every observation mask."""
    dd_edges = batch.defender_features[..., (0, 1, 2, 3, 4, 5, 6, 9)]
    generic_da = batch.attacker_features[..., (0, 1, 2, 3, 4, 5, 6, 10)]
    reachability_da = observed_reachability_edge_features(batch, spec)
    da_edges = reachability_da if "reachability" in relation else generic_da
    dd_mask = batch.defender_mask.bool()
    da_mask = batch.attacker_mask.bool()
    distance_relations = {
        "relation_distance",
        "relation_distance_random",
        "relation_distance_sticky_random",
        "relation_distance_shared",
        "relation_prior_matched",
        "relation_prior_urgency",
        "relation_prior_intercept",
        "relation_prior_doctrine",
    }
    if top_k is not None and relation == "relation_distance_sticky_random":
        if sticky_episode_steps is None:
            raise ValueError("sticky random selection requires the episode step capacity")
        dd_mask = deterministic_sticky_uniform_valid_mask(
            dd_mask,
            batch.ego_features[:, 10],
            selection_seed,
            relation_stream=0,
            episode_steps=sticky_episode_steps,
            dwell_steps=sticky_dwell_steps,
            episode_fixed=sticky_episode_fixed,
        )
    elif top_k is not None and relation == "relation_distance_random":
        dd_mask = deterministic_uniform_valid_mask(
            dd_mask,
            dd_edges,
            batch.ego_features,
            selection_seed,
            relation_stream=0,
        )
    elif top_k is not None and relation in distance_relations:
        dd_mask = deterministic_topk_mask(-batch.defender_features[..., 4], dd_mask, top_k)
    if top_k is not None:
        if relation == "relation_distance_sticky_random":
            if sticky_episode_steps is None:
                raise ValueError("sticky random selection requires the episode step capacity")
            da_mask = deterministic_sticky_uniform_valid_mask(
                da_mask,
                batch.ego_features[:, 10],
                selection_seed,
                relation_stream=1,
                episode_steps=sticky_episode_steps,
                dwell_steps=sticky_dwell_steps,
                episode_fixed=sticky_episode_fixed,
            )
        elif relation == "relation_distance_random":
            da_mask = deterministic_uniform_valid_mask(
                da_mask,
                da_edges,
                batch.ego_features,
                selection_seed,
                relation_stream=1,
            )
        elif relation == "relation_distance_reachability":
            score = -batch.attacker_features[..., 4]
        elif relation == "relation_prior_urgency":
            # Threat evaluation: the attacker that reaches the protected boundary first.
            score = batch.attacker_features[..., 8]
        elif relation == "relation_prior_intercept":
            # Soonest feasible intercept (t_int / t_max = t_pen / t_max - margin), which
            # accounts for heading, turn-rate limit, and capture radius.
            score = batch.attacker_features[..., 9] - batch.attacker_features[..., 7]
        elif relation == "relation_prior_doctrine":
            # Rule base: IF engageable (margin >= 0) THEN most urgent, ELSE nearest.
            engageable = batch.attacker_features[..., 9] >= 0
            score = torch.where(
                engageable,
                1.0 + batch.attacker_features[..., 8],
                -batch.attacker_features[..., 4],
            )
        elif "reachability" in relation or relation == "relation_prior_matched":
            score = (
                reachability_da[..., 9]
                + batch.attacker_features[..., 8]
                - batch.attacker_features[..., 4]
            )
        else:
            score = -batch.attacker_features[..., 4]
        if relation not in {"relation_distance_random", "relation_distance_sticky_random"}:
            da_mask = deterministic_topk_mask(score, da_mask, top_k)
    return LocalActorGraphBatch(
        batch.ego_features,
        batch.defender_features,
        batch.defender_mask,
        batch.attacker_features,
        batch.attacker_mask,
        batch.asset_features,
        torch.where(dd_mask.unsqueeze(-1), dd_edges, torch.zeros_like(dd_edges)),
        dd_mask,
        torch.where(da_mask.unsqueeze(-1), da_edges, torch.zeros_like(da_edges)),
        da_mask,
    )
