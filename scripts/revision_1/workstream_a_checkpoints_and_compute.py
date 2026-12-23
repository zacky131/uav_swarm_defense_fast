"""Workstream A (Part 2): Frozen-Checkpoint Mechanistic Diagnostics,
Attention Analysis, Ranking-Noise Perturbation Sweep, and Compute Benchmarks.

Parallelized over CPU workers for fast env rollouts + RTX 5090 CUDA for GPU benchmarks.
Caches every section to disk immediately on completion.

Covers:
  - R5-6: Learned attention weight entropy, top-1 weight, and uniform-baseline comparison
          across all 15 rev18_agg_att_{k2,k4,all} seeds (working vs collapsed, early vs final)
  - R2-1 & R3-1: Forward-pass AD message top-1 dominance (cos(m_agg, m_top1), norm ratio)
                 and initialization Jacobian sensitivity across mean, max, and attention
  - R2-3: Controlled ranking-score perturbation sweep (sigma_rank in {0..0.50}) on frozen
          working policies (5M k=1, k=2, k=4, all-valid mean + 500k all-valid max)
  - R3-4 & R5-8: Matched CPU & RTX 5090 CUDA inference latency, peak VRAM, param counts,
                 and analytical MACs/FLOPs (dense padded vs compact top-k sparse gather)
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.graph_learning.local_edges import build_local_actor_graph
from uav_swarm_defense.graph_learning.local_entities import structured_actor_batch_from_flat
from uav_swarm_defense.graph_learning.pruning import deterministic_topk_mask
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.networks.graph_blocks import RelationUpdateBlock

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/revision_1/workstream_a"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_WORKERS = min(12, max(2, (os.cpu_count() or 4) // 2))


def load_seeds(path: Path, limit: int | None = None) -> list[int]:
    data = json.loads(path.read_text())
    seeds = data["seeds"] if isinstance(data, dict) and "seeds" in data else list(data)
    seeds = [int(s) for s in seeds]
    return seeds[:limit] if limit is not None else seeds


# ==============================================================================
# Worker functions (top-level for ProcessPoolExecutor, CPU single-threaded torch)
# ==============================================================================
def _worker_attention_seed(args: tuple[str, int, list[int]]) -> dict:
    b, s, eval_seeds = args
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    sealed_root = ROOT / "results/extension_review/rev18/eval/sealed"
    run_name = f"rev18_agg_att_{b}_final_seed{s}"
    ckpt_final = ROOT / "runs" / run_name / "checkpoints" / "best_constrained.pt"
    ckpt_early = ROOT / "runs" / run_name / "checkpoints" / "step_100352.pt"
    sealed_m = json.loads((sealed_root / run_name / "aggregate_metrics.json").read_text())
    sealed_inter = float(sealed_m["mean_interception_rate"])
    sealed_dist = float(sealed_m["mean_total_distance_traveled"])
    status = "working" if sealed_inter >= 0.90 else ("stationary" if (sealed_inter < 0.30 and sealed_dist < 800) else "active_incomplete")

    seed_entry = {
        "budget": b, "seed": s, "run": run_name, "sealed_interception": sealed_inter,
        "sealed_distance": sealed_dist, "status": status, "checkpoints": {}
    }
    with torch.no_grad():
        for tag, ckpt in [("final", ckpt_final), ("early_100k", ckpt_early)]:
            if not ckpt.exists():
                continue
            algo, ckpt_data = restore_algorithm(ckpt, dev, actor_only=True)
            env_cfg = EnvironmentConfig.model_validate(ckpt_data["environment_config"])
            env = UAVSwarmDefenseParallelEnv(env_cfg)
            adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
            enc = algo.actor.encoder

            layer_stats = {0: {"alpha_nearest": [], "uniform": [], "norm_ent": [], "max_w": [], "n_admitted": []},
                           1: {"alpha_nearest": [], "uniform": [], "norm_ent": [], "max_w": [], "n_admitted": []}}

            for ep_seed in eval_seeds:
                obs, _ = env.reset(seed=ep_seed)
                while env.agents:
                    flat = adapter.flatten_agents(obs, env.possible_agents)
                    obs_t = torch.from_numpy(flat)
                    active = env.active_defender_mask()

                    graph = enc._build_graph(obs_t)
                    ego = enc.ego_encoder(graph.ego_features)
                    defenders = enc.defender_encoder(graph.defender_features, graph.defender_mask)
                    attackers = enc.attacker_encoder(graph.attacker_features, graph.attacker_mask)
                    asset = enc.asset_encoder(graph.asset_features)
                    da_dists = graph.da_edge_features[..., 4]

                    for li, mod in enumerate(enc.layers):
                        layer: RelationUpdateBlock = mod
                        da_edge_emb = layer.relation_edge_encoder("da")(graph.da_edge_features)
                        ego_da = ego.unsqueeze(1).expand(-1, attackers.shape[1], -1)
                        da_msg = layer.relation_message("da")(torch.cat([attackers, ego_da, da_edge_emb], dim=-1))
                        da_msg = da_msg * graph.da_edge_mask.to(da_msg.dtype).unsqueeze(-1)

                        query = layer.attention_query["da"](ego).unsqueeze(-2)
                        keys = layer.attention_key["da"](da_msg)
                        scores = (query * keys).sum(-1) / (keys.shape[-1] ** 0.5)
                        valid = graph.da_edge_mask.bool()
                        scores = scores.masked_fill(~valid, float("-inf"))
                        weights = torch.softmax(scores, dim=-1)
                        weights = torch.where(valid, weights, torch.zeros_like(weights))

                        counts = valid.sum(dim=-1)
                        for di in range(weights.shape[0]):
                            if not active[di]:
                                continue
                            cnt = int(counts[di].item())
                            if cnt >= 2:
                                v_idx = valid[di]
                                w_v = weights[di, v_idx].numpy()
                                d_v = da_dists[di, v_idx].numpy()
                                nearest_i = int(np.argmin(d_v))
                                ent = float(-np.sum(w_v * np.log(np.clip(w_v, 1e-12, 1.0))))
                                layer_stats[li]["alpha_nearest"].append(float(w_v[nearest_i]))
                                layer_stats[li]["uniform"].append(1.0 / cnt)
                                layer_stats[li]["norm_ent"].append(ent / math.log(cnt))
                                layer_stats[li]["max_w"].append(float(np.max(w_v)))
                                layer_stats[li]["n_admitted"].append(cnt)

                        ego, _, _ = layer.forward_with_messages(
                            ego, defenders, graph.dd_edge_mask, attackers, graph.da_edge_mask,
                            asset, graph.dd_edge_features, graph.da_edge_features,
                        )

                    actions = algo.actor.deterministic(obs_t).numpy()
                    actions[~active] = 0.0
                    obs, _, _, _, _ = env.step({ag: actions[i].astype(np.float32) for i, ag in enumerate(env.possible_agents)})
            env.close()

            seed_entry["checkpoints"][tag] = {
                f"layer_{li}": {
                    "n_samples": len(st["alpha_nearest"]),
                    "mean_admitted": float(np.mean(st["n_admitted"])) if st["n_admitted"] else 0.0,
                    "mean_uniform_baseline": float(np.mean(st["uniform"])) if st["uniform"] else 0.0,
                    "mean_alpha_nearest": float(np.mean(st["alpha_nearest"])) if st["alpha_nearest"] else 0.0,
                    "ratio_nearest_to_uniform": float(np.mean(st["alpha_nearest"]) / np.mean(st["uniform"])) if st["uniform"] else 0.0,
                    "mean_norm_entropy": float(np.mean(st["norm_ent"])) if st["norm_ent"] else 0.0,
                    "mean_max_weight": float(np.mean(st["max_w"])) if st["max_w"] else 0.0,
                }
                for li, st in layer_stats.items()
            }
    return seed_entry


def _worker_ranking_noise(args: tuple[str, int, str, float, list[int]]) -> tuple[str, float, int, dict]:
    gname, seed_id, ckpt_str, sigma_rank, eval_seeds = args
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    with torch.no_grad():
        algo, ckpt_data = restore_algorithm(Path(ckpt_str), dev, actor_only=True)
        env_cfg = EnvironmentConfig.model_validate(ckpt_data["environment_config"])
        env = UAVSwarmDefenseParallelEnv(env_cfg)
        adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
        enc = algo.actor.encoder

        orig_build = enc._build_graph
        rng = torch.Generator(device=dev)
        rng.manual_seed(10000 + seed_id * 97 + int(sigma_rank * 1000))
        inversions = 0
        total_checks = 0

        def noisy_build_graph(observations: torch.Tensor, top_k_override: int | None = None):
            nonlocal inversions, total_checks
            graph = orig_build(observations, top_k_override)
            eff_k = enc.top_k if top_k_override is None else top_k_override
            if sigma_rank <= 0.0 or eff_k is None or enc.relation == "relation_full":
                return graph
            structured = structured_actor_batch_from_flat(observations, enc.max_defenders, enc.max_attackers)
            valid = structured.attacker_mask.bool()
            clean_score = -structured.attacker_features[..., 4]
            noise = torch.randn(clean_score.shape, generator=rng, dtype=clean_score.dtype) * sigma_rank
            noisy_score = clean_score + noise
            noisy_da_mask = deterministic_topk_mask(noisy_score, valid, eff_k)

            has2 = valid.sum(dim=-1) >= 2
            if has2.any():
                c_top1 = clean_score.masked_fill(~valid, -1e9).argmax(dim=-1)
                n_top1 = noisy_score.masked_fill(~valid, -1e9).argmax(dim=-1)
                inversions += int((c_top1[has2] != n_top1[has2]).sum().item())
                total_checks += int(has2.sum().item())

            full_graph = build_local_actor_graph(structured, enc.feature_spec, "relation_full", None)
            return replace(
                graph,
                da_edge_features=torch.where(noisy_da_mask.unsqueeze(-1), full_graph.da_edge_features, torch.zeros_like(full_graph.da_edge_features)),
                da_edge_mask=noisy_da_mask,
            )

        enc._build_graph = noisy_build_graph  # type: ignore[method-assign]

        rates, perfect = [], []
        for ep_seed in eval_seeds:
            obs, _ = env.reset(seed=ep_seed)
            while env.agents:
                flat = adapter.flatten_agents(obs, env.possible_agents)
                actions = algo.actor.deterministic(torch.from_numpy(flat)).numpy()
                actions[~env.active_defender_mask()] = 0.0
                obs, _, _, _, _ = env.step({ag: actions[i].astype(np.float32) for i, ag in enumerate(env.possible_agents)})
            m = env.get_metrics()
            rates.append(float(m["interception_rate"]))
            perfect.append(float(m["perfect_defense"]))
        env.close()

    return (gname, sigma_rank, seed_id, {
        "mean_interception": float(np.mean(rates)),
        "perfect_defense": float(np.mean(perfect)),
        "top1_inversion_rate": (inversions / total_checks) if total_checks > 0 else 0.0,
    })


# ==============================================================================
# 1. R5-6: Parallel Learned-Attention Diagnostics
# ==============================================================================
def run_r5_6(eval_seeds: list[int]) -> dict:
    cache = OUT / "cache_r5_6_attention.json"
    if cache.exists():
        return json.loads(cache.read_text())

    tasks = [(b, s, eval_seeds) for b in ("k2", "k4", "all") for s in range(5)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        rows = list(ex.map(_worker_attention_seed, tasks))

    conditions: dict[str, list[dict]] = {"k2": [], "k4": [], "all": []}
    for r in rows:
        conditions[r["budget"]].append(r)
    for b in conditions:
        conditions[b].sort(key=lambda x: x["seed"])

    by_status: dict[str, list[dict]] = {"working": [], "active_incomplete": [], "stationary": []}
    by_status_early: dict[str, list[dict]] = {"working": [], "active_incomplete": [], "stationary": []}
    for b, rlist in conditions.items():
        for r in rlist:
            by_status[r["status"]].append({"budget": b, **r["checkpoints"]["final"]["layer_1"]})
            if "early_100k" in r["checkpoints"]:
                by_status_early[r["status"]].append({"budget": b, **r["checkpoints"]["early_100k"]["layer_1"]})

    def summarize(bucket):
        return {
            st: {
                "n_seeds": len(items),
                "mean_alpha_nearest": float(np.mean([x["mean_alpha_nearest"] for x in items])) if items else None,
                "mean_uniform": float(np.mean([x["mean_uniform_baseline"] for x in items])) if items else None,
                "mean_ratio_to_uniform": float(np.mean([x["ratio_nearest_to_uniform"] for x in items])) if items else None,
                "mean_norm_entropy": float(np.mean([x["mean_norm_entropy"] for x in items])) if items else None,
                "mean_max_weight": float(np.mean([x["mean_max_weight"] for x in items])) if items else None,
            }
            for st, items in bucket.items()
        }

    res = {
        "seeds_used": len(eval_seeds),
        "conditions": conditions,
        "summary_by_status_layer2_final": summarize(by_status),
        "summary_by_status_layer2_early_100k": summarize(by_status_early),
    }
    cache.write_text(json.dumps(res, indent=2))
    return res


# ==============================================================================
# 2. R2-1 & R3-1: Forward-Pass Message Dilution & Step-0 Jacobian Share
# ==============================================================================
def run_r2_1(eval_seeds: list[int]) -> dict:
    cache = OUT / "cache_r2_1_dilution.json"
    if cache.exists():
        return json.loads(cache.read_text())

    ref_ckpt = ROOT / "runs/ext_long_k1_5m_seed0/checkpoints/best_constrained.pt"
    ref_algo, ref_data = restore_algorithm(ref_ckpt, DEVICE, actor_only=True)
    env_cfg = EnvironmentConfig.model_validate(ref_data["environment_config"])
    env = UAVSwarmDefenseParallelEnv(env_cfg)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))

    obs_pool = []
    with torch.no_grad():
        for ep_seed in eval_seeds[:20]:
            obs, _ = env.reset(seed=ep_seed)
            step = 0
            while env.agents:
                flat = adapter.flatten_agents(obs, env.possible_agents)
                active = env.active_defender_mask()
                if step % 3 == 0:
                    for di in range(flat.shape[0]):
                        if active[di]:
                            obs_pool.append(flat[di])
                actions = ref_algo.actor.deterministic(torch.from_numpy(flat).to(DEVICE)).cpu().numpy()
                actions[~active] = 0.0
                obs, _, _, _, _ = env.step({ag: actions[i].astype(np.float32) for i, ag in enumerate(env.possible_agents)})
                step += 1
    env.close()
    obs_tensor = torch.from_numpy(np.stack(obs_pool[:4000], axis=0)).to(DEVICE)

    specs = [
        ("5M_mean_k1", "ext_long_k1_5m_seed0"),
        ("5M_mean_k2", "ext_long_k2_5m_seed0"),
        ("5M_mean_k4", "ext_long_k4_5m_seed0"),
        ("5M_mean_all", "ext_long_all_5m_seed0"),
        ("500k_max_k4", "rev17_agg_max_k4_final_seed0"),
        ("500k_max_all", "rev17_agg_max_all_final_seed0"),
        ("500k_att_all", "rev18_agg_att_all_final_seed0"),
    ]

    trained_stats = {}
    with torch.no_grad():
        for label, run_name in specs:
            ckpt = ROOT / "runs" / run_name / "checkpoints" / "best_constrained.pt"
            algo, _ = restore_algorithm(ckpt, DEVICE, actor_only=True)
            enc = algo.actor.encoder
            graph = enc._build_graph(obs_tensor)
            ego = enc.ego_encoder(graph.ego_features)
            defenders = enc.defender_encoder(graph.defender_features, graph.defender_mask)
            attackers = enc.attacker_encoder(graph.attacker_features, graph.attacker_mask)
            asset = enc.asset_encoder(graph.asset_features)

            ego, _, _ = enc.layers[0].forward_with_messages(
                ego, defenders, graph.dd_edge_mask, attackers, graph.da_edge_mask,
                asset, graph.dd_edge_features, graph.da_edge_features,
            )
            layer1: RelationUpdateBlock = enc.layers[1]
            da_edge_emb = layer1.relation_edge_encoder("da")(graph.da_edge_features)
            ego_da = ego.unsqueeze(1).expand(-1, attackers.shape[1], -1)
            da_msgs = layer1.relation_message("da")(torch.cat([attackers, ego_da, da_edge_emb], dim=-1))
            da_msgs = da_msgs * graph.da_edge_mask.to(da_msgs.dtype).unsqueeze(-1)
            da_agg = layer1._aggregate("da", ego, da_msgs, graph.da_edge_mask)

            raw_counts = graph.attacker_mask.bool().sum(dim=-1)
            adm_counts = graph.da_edge_mask.bool().sum(dim=-1)
            keep = (raw_counts >= 2) & (adm_counts >= 1)

            da_dists = graph.da_edge_features[..., 4].masked_fill(~graph.da_edge_mask.bool(), 1e9)
            nearest_idx = da_dists.argmin(dim=-1)
            m_top1 = da_msgs[torch.arange(obs_tensor.shape[0], device=DEVICE), nearest_idx]

            cos = torch.nn.functional.cosine_similarity(da_agg[keep], m_top1[keep], dim=-1)
            norm_ratio = da_agg[keep].norm(dim=-1) / m_top1[keep].norm(dim=-1).clamp_min(1e-8)
            agg_var = float(da_agg[keep].var(dim=0).mean().item())
            top1_var = float(m_top1[keep].var(dim=0).mean().item())

            trained_stats[label] = {
                "aggregation": enc.aggregation,
                "top_k": enc.top_k,
                "n_states": int(keep.sum().item()),
                "mean_admitted_attackers": float(adm_counts[keep].float().mean().item()),
                "cos_agg_vs_top1_mean": float(cos.mean().item()),
                "cos_agg_vs_top1_sd": float(cos.std().item()),
                "norm_ratio_agg_over_top1": float(norm_ratio.mean().item()),
                "agg_message_variance": agg_var,
                "top1_message_variance": top1_var,
            }

    # Exact step-0 initialization gradient share using TRUE edge dimensions from feature_spec!
    init_grad_share = {}
    sub_obs = obs_tensor[:512]
    for agg_mode in ("masked_mean", "masked_max", "masked_attention"):
        for k_val in (1, 2, 4, None):
            if agg_mode != "masked_mean" and k_val == 1:
                continue
            ckpt = ROOT / "runs/ext_long_k1_5m_seed0/checkpoints/best_constrained.pt"
            algo, _ = restore_algorithm(ckpt, DEVICE, actor_only=True)
            enc = algo.actor.encoder
            enc.top_k = k_val
            enc.relation = "relation_full" if k_val is None else "relation_distance"
            torch.manual_seed(42)
            block = RelationUpdateBlock(
                enc.output_dim,
                enc.feature_spec.dd_edge_dim,
                enc.feature_spec.generic_da_edge_dim,
                32,
                "tanh",
                True,
                False,
                aggregation=agg_mode,
            ).to(DEVICE)
            with torch.no_grad():
                graph = enc._build_graph(sub_obs)
                ego = enc.ego_encoder(graph.ego_features)
                attackers = enc.attacker_encoder(graph.attacker_features, graph.attacker_mask)
                da_edge_emb = block.relation_edge_encoder("da")(graph.da_edge_features)
                ego_da = ego.unsqueeze(1).expand(-1, attackers.shape[1], -1)
                da_msgs_raw = block.relation_message("da")(torch.cat([attackers, ego_da, da_edge_emb], dim=-1))

            da_msgs = da_msgs_raw.detach().clone().requires_grad_(True)
            da_agg = block._aggregate("da", ego.detach(), da_msgs, graph.da_edge_mask)
            torch.manual_seed(99)
            g_out = torch.randn_like(da_agg)
            (da_agg * g_out).sum().backward()
            grad = da_msgs.grad

            keep = graph.attacker_mask.bool().sum(dim=-1) >= 2
            da_dists = graph.da_edge_features[..., 4].masked_fill(~graph.da_edge_mask.bool(), 1e9)
            nearest_idx = da_dists.argmin(dim=-1)
            g_norms = grad.norm(dim=-1)
            g_top1 = g_norms[torch.arange(sub_obs.shape[0], device=DEVICE), nearest_idx]
            g_total = g_norms.sum(dim=-1).clamp_min(1e-12)
            share_top1 = (g_top1[keep] / g_total[keep]).mean().item()
            abs_top1_norm = g_top1[keep].mean().item()
            key = f"{agg_mode}_k{'all' if k_val is None else k_val}"
            init_grad_share[key] = {
                "mean_admitted": float(graph.da_edge_mask.bool().sum(dim=-1)[keep].float().mean().item()),
                "top1_gradient_share": float(share_top1),
                "top1_abs_gradient_norm": float(abs_top1_norm),
            }

    res = {"trained_layer2_dilution": trained_stats, "init_step0_gradient_share": init_grad_share}
    cache.write_text(json.dumps(res, indent=2))
    return res


# ==============================================================================
# 3. R2-3: Parallel Controlled Ranking-Noise Perturbation Sweep
# ==============================================================================
def run_r2_3(eval_seeds: list[int]) -> dict:
    cache = OUT / "cache_r2_3_ranking_noise.json"
    if cache.exists():
        return json.loads(cache.read_text())

    def pick_working_5m(b: str, n: int = 5) -> list[tuple[int, str]]:
        e17 = ROOT / "results/extension_review/rev17/sealed5m"
        e18 = ROOT / "results/extension_review/rev18/eval/sealed"
        chosen = []
        for s in range(20):
            if s < 5:
                rname = f"ext_long_{b}_5m_seed{s}"
                p = e17 / f"{b}_seed{s}" / "aggregate_metrics.json"
            else:
                rname = f"rev18_mean_{b}_5m_seed{s}"
                p = e18 / rname / "aggregate_metrics.json"
            if p.exists() and json.loads(p.read_text())["mean_interception_rate"] >= 0.90:
                chosen.append((s, str(ROOT / "runs" / rname / "checkpoints" / "best_constrained.pt")))
            if len(chosen) >= n:
                break
        return chosen

    groups = {
        "k1_5M_mean": pick_working_5m("k1", 5),
        "k2_5M_mean": pick_working_5m("k2", 5),
        "k4_5M_mean": pick_working_5m("k4", 5),
        "all_5M_mean": pick_working_5m("all", 5),
    }
    max_all = []
    for s in range(20):
        rname = f"rev17_agg_max_all_final_seed{s}" if s < 5 else f"rev18_agg_max_all_final_seed{s}"
        p = (ROOT / "results/extension_review/rev17/trained/sealed" / rname if s < 5 else ROOT / "results/extension_review/rev18/eval/sealed" / rname) / "aggregate_metrics.json"
        if p.exists() and json.loads(p.read_text())["mean_interception_rate"] >= 0.90:
            max_all.append((s, str(ROOT / "runs" / rname / "checkpoints" / "best_constrained.pt")))
        if len(max_all) >= 5:
            break
    groups["all_500k_max"] = max_all

    sigmas = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]
    tasks = []
    for gname, ckpts in groups.items():
        run_sigs = [0.0] if "all_" in gname else sigmas
        for sig in run_sigs:
            for sid, ckpt_str in ckpts:
                tasks.append((gname, sid, ckpt_str, sig, eval_seeds))

    print(f"  Dispatching {len(tasks)} ranking-noise rollout jobs across {MAX_WORKERS} CPU workers...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        job_results = list(ex.map(_worker_ranking_noise, tasks))

    grouped: dict[tuple[str, float], list[dict]] = {}
    for gname, sig, sid, res in job_results:
        grouped.setdefault((gname, sig), []).append({"seed": sid, **res})

    out: dict[str, Any] = {"sigmas": sigmas, "n_scenarios": len(eval_seeds), "conditions": {}}
    for gname, ckpts in groups.items():
        out["conditions"][gname] = {"seeds": [s for s, _ in ckpts], "results": {}}
        for sig in sigmas:
            key_sig = 0.0 if "all_" in gname else sig
            items = sorted(grouped[(gname, key_sig)], key=lambda x: x["seed"])
            vals = [x["mean_interception"] for x in items]
            invs = [x["top1_inversion_rate"] for x in items]
            out["conditions"][gname]["results"][str(sig)] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "top1_inversion_rate": float(np.mean(invs)),
                "per_seed": vals,
            }

    # Plot 350-dpi trade-off figure
    fig, ax = plt.subplots(figsize=(6.9, 4.2), dpi=350)
    plot_cfg = [
        ("k1_5M_mean", "DRG-MARL k = 1 (5M, mean)", "#0284C7", "-o"),
        ("k2_5M_mean", "DRG-MARL k = 2 (5M, mean)", "#059669", "-s"),
        ("k4_5M_mean", "DRG-MARL k = 4 (5M, mean, working)", "#D97706", "--^"),
        ("all_5M_mean", "All-valid (5M, mean, working)", "#DC2626", ":d"),
        ("all_500k_max", "All-valid (500k, max, working)", "#7C3AED", "-.v"),
    ]
    inv_rates = [out["conditions"]["k1_5M_mean"]["results"][str(s)]["top1_inversion_rate"] * 100 for s in sigmas]
    for gname, lbl, col, fmt in plot_cfg:
        ys = [out["conditions"][gname]["results"][str(s)]["mean"] for s in sigmas]
        sds = [out["conditions"][gname]["results"][str(s)]["sd"] for s in sigmas]
        ax.errorbar(sigmas, ys, yerr=sds, fmt=fmt, color=col, linewidth=1.8, markersize=5.5, capsize=3, label=lbl)

    ax.set_xlabel(r"Attacker ranking-score perturbation $\sigma_{\mathrm{rank}}$ (normalized distance units)", fontsize=9.5)
    ax.set_ylabel("Common-test interception rate (5 working seeds)", fontsize=9.5)
    ax.set_ylim(0.55, 1.02)
    ax.set_xlim(-0.02, 0.52)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    ax_top.set_xticks(sigmas)
    ax_top.set_xticklabels([f"{v:.0f}%" for v in inv_rates], fontsize=8.5, color="#475569")
    ax_top.set_xlabel("Top-1 attacker rank-inversion rate (% of multi-threat steps)", fontsize=8.8, color="#475569")

    plt.tight_layout()
    fig_path = OUT / "fig_r1_ranking_noise_tradeoff.png"
    fig.savefig(fig_path, dpi=350, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    out["figure"] = str(fig_path.relative_to(ROOT))
    cache.write_text(json.dumps(out, indent=2))
    return out


# ==============================================================================
# 4. R3-4 & R5-8: Matched CPU & RTX 5090 Compute Benchmarks
# ==============================================================================
@torch.no_grad()
def run_r3_4() -> dict:
    models = [
        ("DRG-MARL k=1 (mean)", "runs/ext_long_k1_5m_seed0/checkpoints/best_constrained.pt"),
        ("DRG-MARL k=2 (mean)", "runs/ext_long_k2_5m_seed0/checkpoints/best_constrained.pt"),
        ("DRG-MARL k=4 (mean)", "runs/ext_long_k4_5m_seed0/checkpoints/best_constrained.pt"),
        ("DRG-MARL all-valid (mean)", "runs/ext_long_all_5m_seed0/checkpoints/best_constrained.pt"),
        ("DRG-MARL all-valid (max)", "runs/rev17_agg_max_all_final_seed0/checkpoints/best_constrained.pt"),
        ("DRG-MARL all-valid (attention)", "runs/rev18_agg_att_all_final_seed0/checkpoints/best_constrained.pt"),
        ("Filtered MLP k=1", "runs/rev10_filtered_mlp_k1_final_seed0/checkpoints/best_constrained.pt"),
        ("DeepSets", "runs/rev17_base_deepsets_5m_seed0/checkpoints/best_constrained.pt"),
        ("MAGAT-inspired PPO", "runs/rev17_base_magat_5m_seed0/checkpoints/best_constrained.pt"),
        ("CASEC-inspired sparse PPO", "runs/rev17_base_casec_5m_seed0/checkpoints/best_constrained.pt"),
        ("Flat+M2 matched", "runs/rev17_base_flat_m2_5m_seed0/checkpoints/best_constrained.pt"),
    ]

    ref_algo, ref_data = restore_algorithm(ROOT / models[0][1], torch.device("cpu"), actor_only=True)
    env_cfg = EnvironmentConfig.model_validate(ref_data["environment_config"])
    env = UAVSwarmDefenseParallelEnv(env_cfg)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    obs, _ = env.reset(seed=100)
    flat_b4 = adapter.flatten_agents(obs, env.possible_agents)
    flat_b1 = flat_b4[:1]
    env.close()

    rows = []
    for name, rel_ckpt in models:
        ckpt_path = ROOT / rel_ckpt
        if not ckpt_path.exists():
            continue
        algo_cpu, _ = restore_algorithm(ckpt_path, torch.device("cpu"), actor_only=False)
        actor_params = sum(p.numel() for p in algo_cpu.actor.parameters())
        critic_params = sum(p.numel() for p in algo_cpu.critic.parameters())

        x1_cpu = torch.from_numpy(flat_b1)
        x4_cpu = torch.from_numpy(flat_b4)
        for _ in range(100):
            algo_cpu.actor.deterministic(x4_cpu)
        t0 = time.perf_counter()
        for _ in range(500):
            algo_cpu.actor.deterministic(x1_cpu)
        cpu_b1_us = (time.perf_counter() - t0) / 500 * 1e6

        t0 = time.perf_counter()
        for _ in range(500):
            algo_cpu.actor.deterministic(x4_cpu)
        cpu_b4_us = (time.perf_counter() - t0) / 500 * 1e6

        cuda_b1_us = cuda_b4_us = cuda_peak_mb = None
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(DEVICE)
            algo_gpu, _ = restore_algorithm(ckpt_path, DEVICE, actor_only=True)
            x1_gpu = x1_cpu.to(DEVICE)
            x4_gpu = x4_cpu.to(DEVICE)
            for _ in range(200):
                algo_gpu.actor.deterministic(x4_gpu)
            torch.cuda.synchronize(DEVICE)
            t0 = time.perf_counter()
            for _ in range(1000):
                algo_gpu.actor.deterministic(x1_gpu)
            torch.cuda.synchronize(DEVICE)
            cuda_b1_us = (time.perf_counter() - t0) / 1000 * 1e6

            t0 = time.perf_counter()
            for _ in range(1000):
                algo_gpu.actor.deterministic(x4_gpu)
            torch.cuda.synchronize(DEVICE)
            cuda_b4_us = (time.perf_counter() - t0) / 1000 * 1e6
            cuda_peak_mb = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
            del algo_gpu

        rows.append({
            "method": name,
            "actor_params": actor_params,
            "critic_params": critic_params,
            "cpu_b1_us": round(cpu_b1_us, 1),
            "cpu_b4_us": round(cpu_b4_us, 1),
            "cuda_b1_us": round(cuda_b1_us, 1) if cuda_b1_us is not None else None,
            "cuda_b4_us": round(cuda_b4_us, 1) if cuda_b4_us is not None else None,
            "cuda_peak_mb": round(cuda_peak_mb, 2) if cuda_peak_mb is not None else None,
        })

    # Exact edge-encoder + message-MLP MACs per relation slot (dd_edge_dim=6, da_edge_dim=8, emb=40, edge_emb=32, 2 layers)
    dd_macs = 2 * (6 * 32 + 32 * 32 + (40 * 2 + 32) * 40 + 40 * 40)
    da_macs = 2 * (8 * 32 + 32 * 32 + (40 * 2 + 32) * 40 + 40 * 40)
    analytical = {
        "dd_macs_per_slot_2layers": dd_macs,
        "da_macs_per_slot_2layers": da_macs,
        "dense_padded_edge_macs_4d12a": 4 * dd_macs + 20 * da_macs,
        "compact_sparse_k1_edge_macs": 1 * dd_macs + 1 * da_macs,
        "edge_mac_reduction_4d12a_k1": round((4 * dd_macs + 20 * da_macs) / (dd_macs + da_macs), 2),
        "dense_padded_edge_macs_8d40a": 8 * dd_macs + 40 * da_macs,
        "edge_mac_reduction_8d40a_k1": round((8 * dd_macs + 40 * da_macs) / (dd_macs + da_macs), 2),
    }
    return {
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
        "benchmarks": rows,
        "analytical_complexity": analytical,
    }


def main() -> int:
    t_start = time.perf_counter()
    common_50 = load_seeds(ROOT / "configs/evaluation/fixed_team_test_seeds.json", limit=50)
    sealed_20 = load_seeds(ROOT / "paper/reproducibility/sealed_eval_manifest/scenarios.json", limit=20)

    print(f"1/4 Running R5-6 learned-attention diagnostics ({MAX_WORKERS} CPU workers)...", flush=True)
    r5_6 = run_r5_6(sealed_20)
    print("  Final (Layer 2):", flush=True)
    for st, v in r5_6["summary_by_status_layer2_final"].items():
        if v["n_seeds"] > 0:
            print(f"    {st:18s} (n={v['n_seeds']}): alpha_nearest={v['mean_alpha_nearest']:.3f} vs unif={v['mean_uniform']:.3f} "
                  f"({v['mean_ratio_to_uniform']:.2f}x), norm_ent={v['mean_norm_entropy']:.3f}, max_w={v['mean_max_weight']:.3f}", flush=True)
    print("  Early 100k (Layer 2):", flush=True)
    for st, v in r5_6["summary_by_status_layer2_early_100k"].items():
        if v["n_seeds"] > 0:
            print(f"    {st:18s} (n={v['n_seeds']}): alpha_nearest={v['mean_alpha_nearest']:.3f} vs unif={v['mean_uniform']:.3f} "
                  f"({v['mean_ratio_to_uniform']:.2f}x), norm_ent={v['mean_norm_entropy']:.3f}, max_w={v['mean_max_weight']:.3f}", flush=True)

    print("\n2/4 Running R2-1 / R3-1 message dilution & step-0 Jacobian share...", flush=True)
    r2_1 = run_r2_1(sealed_20)
    for k, v in r2_1["trained_layer2_dilution"].items():
        print(f"    {k:16s}: adm={v['mean_admitted_attackers']:.2f}, cos(agg,top1)={v['cos_agg_vs_top1_mean']:.3f}, "
              f"||agg||/||top1||={v['norm_ratio_agg_over_top1']:.3f}, var={v['agg_message_variance']:.4f}", flush=True)
    print("  Step-0 init top-1 gradient share:", flush=True)
    for k, v in r2_1["init_step0_gradient_share"].items():
        print(f"    {k:26s}: adm={v['mean_admitted']:.2f}, top1_grad_share={v['top1_gradient_share']:.3f}, top1_norm={v['top1_abs_gradient_norm']:.3f}", flush=True)

    print("\n3/4 Running R2-3 controlled ranking-noise perturbation sweep...", flush=True)
    r2_3 = run_r2_3(common_50)
    for gname, gdata in r2_3["conditions"].items():
        line = "  " + f"{gname:14s}: " + "  ".join(f"s={s}:{gdata['results'][str(s)]['mean']:.3f}" for s in r2_3["sigmas"])
        print(line, flush=True)
    invs = [r2_3["conditions"]["k1_5M_mean"]["results"][str(s)]["top1_inversion_rate"] * 100 for s in r2_3["sigmas"]]
    print("  Top-1 inversion %:", [round(x, 1) for x in invs], flush=True)

    print("\n4/4 Running R3-4 / R5-8 matched CPU & RTX 5090 compute benchmarks...", flush=True)
    r3_4 = run_r3_4()
    for r in r3_4["benchmarks"]:
        print(f"  {r['method']:30s}: actor={r['actor_params']:6d}, CPU(b1/b4)={r['cpu_b1_us']:6.1f}/{r['cpu_b4_us']:6.1f}us, "
              f"GPU(b1/b4)={r['cuda_b1_us']}/{r['cuda_b4_us']}us, VRAM={r['cuda_peak_mb']}MB", flush=True)
    print("  Analytical compact-sparse edge MAC reduction:", r3_4["analytical_complexity"], flush=True)

    out_path = OUT / "checkpoints_and_compute_summary.json"
    out_path.write_text(json.dumps({
        "R5_6_attention_diagnostics": r5_6,
        "R2_1_R3_1_message_dilution": r2_1,
        "R2_3_ranking_noise_sweep": r2_3,
        "R3_4_R5_8_compute_benchmarks": r3_4,
    }, indent=2))
    print(f"\nCompleted in {time.perf_counter() - t_start:.1f}s. Saved to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
