"""Workstream B4 (Professor Review 2 / F1 / R1-5): Converged Public MPE2 Benchmark.

Evaluates the fixed-architecture DRG-MARL typed ego-graph PPO/CTDE actor on the
unmodified official MPE2 1.2.0 Cooperative Navigation benchmark (`simple_spread`,
Lowe et al., NeurIPS 2017; `mpe2.simple_spread.simple_spread.parallel_env`) with
N=6 agents and 6 landmarks (5 teammate DD and 6 landmark AD candidates),
continuous actions, local_ratio=0.5, and official max_cycles=25.

All entity features are parsed directly from MPE2's standard observation vector
`obs[agent]` (zero privileged world access, zero simulator/reward modifications).
Also computes exact reference baselines (No-op, Random, Scripted Hungarian) on
the identical 200 disjoint held-out episodes (`seeds 20000..20199`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from mpe2.simple_spread import simple_spread
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu


def parse_mpe_obs_batch(obs_list: list[dict], agents: list[str], N: int):
    """Parse E official MPE2 observation dicts into batched typed ego-graph arrays."""
    E = len(obs_list)
    ego = np.empty((E, N, 4), dtype=np.float32)
    ad_feat = np.empty((E, N, N, 3), dtype=np.float32)
    ad_dist = np.empty((E, N, N), dtype=np.float32)
    dd_feat = np.empty((E, N, N - 1, 3), dtype=np.float32)
    dd_dist = np.empty((E, N, N - 1), dtype=np.float32)
    gstate = np.empty((E, 6 * N), dtype=np.float32)

    lm_end = 4 + 2 * N
    ag_end = lm_end + 2 * (N - 1)
    for e, obs_dict in enumerate(obs_list):
        for i, a in enumerate(agents):
            o = obs_dict[a]
            ego[e, i] = o[0:4]
            lm_rel = o[4:lm_end].reshape(N, 2)
            lm_d = np.linalg.norm(lm_rel, axis=-1)
            ad_feat[e, i, :, 0:2] = lm_rel
            ad_feat[e, i, :, 2] = lm_d
            ad_dist[e, i] = lm_d

            ag_rel = o[lm_end:ag_end].reshape(N - 1, 2)
            ag_d = np.linalg.norm(ag_rel, axis=-1)
            dd_feat[e, i, :, 0:2] = ag_rel
            dd_feat[e, i, :, 2] = ag_d
            dd_dist[e, i] = ag_d

        lm_abs = ego[e, 0, 2:4][None, :] + ad_feat[e, 0, :, 0:2]
        gstate[e, : 4 * N] = ego[e].reshape(-1)
        gstate[e, 4 * N :] = lm_abs.reshape(-1)

    return ego, dd_feat, dd_dist, ad_feat, ad_dist, gstate


def force2d_batch_to_mpe_actions(u2d: np.ndarray, agents: list[str]) -> list[dict]:
    """Lossless map from 2D force u=(ux,uy) in [-1,1]^2 to MPE2 5D Box([0,1]^5)."""
    E, N, _ = u2d.shape
    out = []
    for e in range(E):
        d = {}
        for i, a in enumerate(agents):
            ux, uy = float(u2d[e, i, 0]), float(u2d[e, i, 1])
            d[a] = np.array(
                [0.0, max(0.0, -ux), max(0.0, ux), max(0.0, -uy), max(0.0, uy)],
                dtype=np.float32,
            )
        out.append(d)
    return out


class RunningMeanStd:
    def __init__(self, eps: float = 1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        batch_mean = float(np.mean(x))
        batch_var = float(np.var(x))
        batch_count = x.size
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta * delta * self.count * batch_count / tot
        self.mean = new_mean
        self.var = m2 / tot
        self.count = tot

    @property
    def std(self) -> float:
        return float(np.sqrt(self.var) + 1e-8)


class DRGMpeActor(nn.Module):
    """Fixed-architecture typed ego-graph actor matching DRG-MARL structure."""

    def __init__(self, hidden: int = 64, top_k: int | None = 1, agg: str = "mean", selector: str = "distance"):
        super().__init__()
        self.top_k = top_k
        self.agg = agg
        self.selector = selector

        self.ego_enc = nn.Sequential(nn.Linear(4, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.dd_enc = nn.Sequential(nn.Linear(3, hidden), nn.Tanh())
        self.ad_enc = nn.Sequential(nn.Linear(3, hidden), nn.Tanh())

        self.dd_msg1 = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Tanh())
        self.ad_msg1 = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Tanh())
        self.upd1 = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.Tanh())
        self.ln1 = nn.LayerNorm(hidden)

        self.dd_msg2 = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Tanh())
        self.ad_msg2 = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Tanh())
        self.upd2 = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.Tanh())
        self.ln2 = nn.LayerNorm(hidden)

        self.mean_head = nn.Linear(hidden, 2)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.zeros_(self.mean_head.bias)
        self.log_std = nn.Parameter(torch.full((2,), -0.4))

    def _select_mask(self, dist: torch.Tensor) -> torch.Tensor:
        B, K = dist.shape
        if self.top_k is None or self.top_k >= K:
            return torch.ones((B, K), device=dist.device, dtype=dist.dtype)
        if self.selector == "distance":
            tie = torch.arange(K, device=dist.device, dtype=dist.dtype) * 1e-6
            scores = -dist - tie.unsqueeze(0)
        elif self.selector == "random":
            scores = torch.rand_like(dist)
        else:
            raise ValueError(self.selector)
        _, idx = torch.topk(scores, k=self.top_k, dim=-1)
        sel = torch.zeros((B, K), device=dist.device, dtype=dist.dtype)
        sel.scatter_(1, idx, 1.0)
        return sel

    def _aggregate(self, msg: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1)
        if self.agg == "mean":
            return (msg * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        elif self.agg == "max":
            masked = torch.where(m > 0.5, msg, torch.full_like(msg, -1e9))
            return masked.max(dim=1).values
        else:
            raise ValueError(self.agg)

    def forward(self, ego, dd_feat, dd_dist, ad_feat, ad_dist):
        h = self.ego_enc(ego)
        h_dd = self.dd_enc(dd_feat)
        h_ad = self.ad_enc(ad_feat)
        dd_m = self._select_mask(dd_dist)
        ad_m = self._select_mask(ad_dist)

        m_dd1 = self.dd_msg1(torch.cat([h_dd, h.unsqueeze(1).expand_as(h_dd)], dim=-1))
        m_ad1 = self.ad_msg1(torch.cat([h_ad, h.unsqueeze(1).expand_as(h_ad)], dim=-1))
        h = self.ln1(h + self.upd1(torch.cat([h, self._aggregate(m_dd1, dd_m), self._aggregate(m_ad1, ad_m)], dim=-1)))

        m_dd2 = self.dd_msg2(torch.cat([h_dd, h.unsqueeze(1).expand_as(h_dd)], dim=-1))
        m_ad2 = self.ad_msg2(torch.cat([h_ad, h.unsqueeze(1).expand_as(h_ad)], dim=-1))
        h = self.ln2(h + self.upd2(torch.cat([h, self._aggregate(m_dd2, dd_m), self._aggregate(m_ad2, ad_m)], dim=-1)))

        mean = self.mean_head(h)
        std = self.log_std.clamp(-2.5, 0.2).exp().expand_as(mean)
        return mean, std


class CentralizedCritic(nn.Module):
    def __init__(self, in_dim: int, n_agents: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Tanh(),
            nn.Linear(hidden, n_agents),
        )

    def forward(self, gs: torch.Tensor) -> torch.Tensor:
        return self.net(gs)


def evaluate_reference_baselines(N: int, max_cycles: int, eval_seeds: list[int]) -> dict:
    """Run exact No-op, Random, and Scripted Hungarian references on MPE2 1.2.0."""
    out = {}
    for mode in ["noop", "random", "hungarian"]:
        env = simple_spread.parallel_env(N=N, local_ratio=0.5, max_cycles=max_cycles, continuous_actions=True)
        rng = np.random.default_rng(462)
        rets, mdists, covs, cols = [], [], [], []
        for s in eval_seeds:
            obs, _ = env.reset(seed=s)
            agents = list(env.agents)
            rsum = 0.0
            col = 0
            for _ in range(max_cycles):
                w = env.unwrapped.world
                acts = {}
                if mode == "noop":
                    for a in agents:
                        acts[a] = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                elif mode == "random":
                    for a in agents:
                        acts[a] = rng.uniform(0.0, 1.0, size=5).astype(np.float32)
                elif mode == "hungarian":
                    a_pos = np.array([ag.state.p_pos for ag in w.agents])
                    a_vel = np.array([ag.state.p_vel for ag in w.agents])
                    l_pos = np.array([lm.state.p_pos for lm in w.landmarks])
                    cost = np.linalg.norm(a_pos[:, None, :] - l_pos[None, :, :], axis=-1)
                    _, col_ind = linear_sum_assignment(cost)
                    for i, a in enumerate(agents):
                        u = np.clip(5.0 * (l_pos[col_ind[i]] - a_pos[i]) - 1.5 * a_vel[i], -1.0, 1.0)
                        acts[a] = np.array([0.0, max(0.0, -u[0]), max(0.0, u[0]), max(0.0, -u[1]), max(0.0, u[1])], dtype=np.float32)
                obs, rews, _, _, _ = env.step(acts)
                rsum += float(np.mean(list(rews.values())))
                for i in range(N):
                    for j in range(i + 1, N):
                        if np.linalg.norm(w.agents[i].state.p_pos - w.agents[j].state.p_pos) < (w.agents[i].size + w.agents[j].size):
                            col += 1
            w = env.unwrapped.world
            a_pos = np.array([ag.state.p_pos for ag in w.agents])
            l_pos = np.array([lm.state.p_pos for lm in w.landmarks])
            min_d = np.linalg.norm(l_pos[:, None, :] - a_pos[None, :, :], axis=-1).min(axis=1)
            rets.append(rsum); mdists.append(float(min_d.mean())); covs.append(float((min_d <= 0.20).mean())); cols.append(float(col))
        env.close()
        out[mode] = {
            "mean_return": float(np.mean(rets)),
            "final_min_dist": float(np.mean(mdists)),
            "covered_020": float(np.mean(covs)),
            "collisions": float(np.mean(cols)),
        }
    return out


@torch.no_grad()
def evaluate_mpe(actor: DRGMpeActor, N: int, max_cycles: int, eval_seeds: list[int], device: torch.device) -> dict:
    env = simple_spread.parallel_env(N=N, local_ratio=0.5, max_cycles=max_cycles, continuous_actions=True)
    ep_returns, final_min_dists, covered_fracs, ep_collisions = [], [], [], []
    for es in eval_seeds:
        obs, _ = env.reset(seed=es)
        agents = list(env.agents)
        ret_sum = 0.0
        col_count = 0
        for _ in range(max_cycles):
            ego, ddf, ddd, adf, add, _ = parse_mpe_obs_batch([obs], agents, N)
            mean, _ = actor(
                torch.from_numpy(ego[0]).to(device),
                torch.from_numpy(ddf[0]).to(device),
                torch.from_numpy(ddd[0]).to(device),
                torch.from_numpy(adf[0]).to(device),
                torch.from_numpy(add[0]).to(device),
            )
            u2d = torch.tanh(mean).cpu().numpy()
            acts = force2d_batch_to_mpe_actions(u2d[None, :, :], agents)[0]
            obs, rews, _, _, _ = env.step(acts)
            ret_sum += float(np.mean(list(rews.values())))
            w = env.unwrapped.world
            for i in range(N):
                for j in range(i + 1, N):
                    if np.linalg.norm(w.agents[i].state.p_pos - w.agents[j].state.p_pos) < (w.agents[i].size + w.agents[j].size):
                        col_count += 1
        w = env.unwrapped.world
        a_pos = np.array([a.state.p_pos for a in w.agents])
        l_pos = np.array([l.state.p_pos for l in w.landmarks])
        min_d = np.linalg.norm(l_pos[:, None, :] - a_pos[None, :, :], axis=-1).min(axis=1)
        ep_returns.append(ret_sum)
        final_min_dists.append(float(min_d.mean()))
        covered_fracs.append(float((min_d <= 0.20).mean()))
        ep_collisions.append(float(col_count))
    env.close()
    return {
        "mean_return": float(np.mean(ep_returns)),
        "final_min_dist": float(np.mean(final_min_dists)),
        "covered_020": float(np.mean(covered_fracs)),
        "collisions": float(np.mean(ep_collisions)),
    }


def train_worker(task: tuple) -> dict:
    cond_name, top_k, agg, selector, seed, total_steps, N, max_cycles, use_cuda = task
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")

    # Batched pool of E=32 official MPE2 environments -> 32 * 25 = 800 env steps per rollout update
    E = 32
    envs = [simple_spread.parallel_env(N=N, local_ratio=0.5, max_cycles=max_cycles, continuous_actions=True) for _ in range(E)]
    steps_per_update = E * max_cycles  # 800 env steps/update (2,000,000 steps = 2,500 updates)
    total_updates = total_steps // steps_per_update

    actor = DRGMpeActor(hidden=64, top_k=top_k, agg=agg, selector=selector).to(device)
    critic = CentralizedCritic(in_dim=6 * N, n_agents=N, hidden=128).to(device)

    # Separate optimizers and separate grad clipping (matches main DRG-MARL codebase!)
    opt_a = torch.optim.Adam(actor.parameters(), lr=5e-4, eps=1e-5)
    opt_c = torch.optim.Adam(critic.parameters(), lr=1e-3, eps=1e-5)
    ret_rms = RunningMeanStd()

    val_seeds = list(range(10000, 10050))
    test_seeds = list(range(20000, 20200))
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    ent_coef = 0.005
    ppo_epochs = 4
    mb_size = 200  # 4 minibatches per epoch -> 16 optimizer steps per update

    val_every = max(1, total_updates // 12)
    best_val_ret = -1e9
    best_state = None
    curve = []
    ep_rng = np.random.default_rng(seed * 10007 + 13)
    t0 = time.perf_counter()

    for upd in range(1, total_updates + 1):
        # Linear LR decay matching DRG-MARL
        frac = 1.0 - (upd - 1) / max(1, total_updates)
        lr_a = 5e-5 + (5e-4 - 5e-5) * frac
        lr_c = 1e-4 + (1e-3 - 1e-4) * frac
        for pg in opt_a.param_groups:
            pg["lr"] = lr_a
        for pg in opt_c.param_groups:
            pg["lr"] = lr_c

        # Reset all E envs for one synchronized 25-step rollout
        obs_list = []
        for e in range(E):
            o, _ = envs[e].reset(seed=int(ep_rng.integers(0, 10_000_000)))
            obs_list.append(o)
        agents = list(envs[0].agents)

        b_ego = np.empty((max_cycles, E, N, 4), dtype=np.float32)
        b_ddf = np.empty((max_cycles, E, N, N - 1, 3), dtype=np.float32)
        b_ddd = np.empty((max_cycles, E, N, N - 1), dtype=np.float32)
        b_adf = np.empty((max_cycles, E, N, N, 3), dtype=np.float32)
        b_add = np.empty((max_cycles, E, N, N), dtype=np.float32)
        b_gs = np.empty((max_cycles, E, 6 * N), dtype=np.float32)
        b_u = np.empty((max_cycles, E, N, 2), dtype=np.float32)
        b_lp = np.empty((max_cycles, E, N), dtype=np.float32)
        b_val = np.empty((max_cycles, E, N), dtype=np.float32)
        b_rew = np.empty((max_cycles, E, N), dtype=np.float32)

        with torch.no_grad():
            for t in range(max_cycles):
                ego, ddf, ddd, adf, add, gs = parse_mpe_obs_batch(obs_list, agents, N)
                mean, std = actor(
                    torch.from_numpy(ego.reshape(E * N, 4)).to(device),
                    torch.from_numpy(ddf.reshape(E * N, N - 1, 3)).to(device),
                    torch.from_numpy(ddd.reshape(E * N, N - 1)).to(device),
                    torch.from_numpy(adf.reshape(E * N, N, 3)).to(device),
                    torch.from_numpy(add.reshape(E * N, N)).to(device),
                )
                dist = torch.distributions.Normal(mean, std)
                u = dist.sample()
                act_t = torch.tanh(u)
                lp = (dist.log_prob(u) - torch.log(1.0 - act_t.pow(2) + 1e-6)).sum(dim=-1)
                val_norm = critic(torch.from_numpy(gs).to(device))
                # Unnormalize critic predictions for exact GAE
                val_raw = val_norm.cpu().numpy() * ret_rms.std + ret_rms.mean

                u2d = act_t.cpu().numpy().reshape(E, N, 2)
                acts_list = force2d_batch_to_mpe_actions(u2d, agents)
                next_obs = []
                for e in range(E):
                    o_next, rews, _, _, _ = envs[e].step(acts_list[e])
                    next_obs.append(o_next)
                    b_rew[t, e] = [rews[a] for a in agents]
                obs_list = next_obs

                b_ego[t] = ego
                b_ddf[t] = ddf
                b_ddd[t] = ddd
                b_adf[t] = adf
                b_add[t] = add
                b_gs[t] = gs
                b_u[t] = u.cpu().numpy().reshape(E, N, 2)
                b_lp[t] = lp.cpu().numpy().reshape(E, N)
                b_val[t] = val_raw

        # GAE on raw rewards/values, then normalize value targets via ret_rms
        b_adv = np.empty((max_cycles, E, N), dtype=np.float32)
        gae = np.zeros((E, N), dtype=np.float32)
        for t in reversed(range(max_cycles)):
            nv = b_val[t + 1] if t < max_cycles - 1 else 0.0
            delta = b_rew[t] + gamma * nv - b_val[t]
            gae = delta + gamma * gae_lambda * gae
            b_adv[t] = gae
        b_ret = b_adv + b_val
        ret_rms.update(b_ret)
        b_ret_norm = (b_ret - ret_rms.mean) / ret_rms.std
        adv_norm = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        # Flatten [max_cycles * E, ...] -> move once to device
        S = steps_per_update
        t_ego = torch.from_numpy(b_ego.reshape(S, N, 4)).to(device)
        t_ddf = torch.from_numpy(b_ddf.reshape(S, N, N - 1, 3)).to(device)
        t_ddd = torch.from_numpy(b_ddd.reshape(S, N, N - 1)).to(device)
        t_adf = torch.from_numpy(b_adf.reshape(S, N, N, 3)).to(device)
        t_add = torch.from_numpy(b_add.reshape(S, N, N)).to(device)
        t_gs = torch.from_numpy(b_gs.reshape(S, 6 * N)).to(device)
        t_u = torch.from_numpy(b_u.reshape(S, N, 2)).to(device)
        t_lp = torch.from_numpy(b_lp.reshape(S, N)).to(device)
        t_adv = torch.from_numpy(adv_norm.reshape(S, N)).to(device)
        t_ret_n = torch.from_numpy(b_ret_norm.reshape(S, N)).to(device)

        for _ in range(ppo_epochs):
            perm = torch.randperm(S, device=device)
            for st in range(0, S, mb_size):
                idx = perm[st : st + mb_size]
                mb = len(idx)
                mean, std = actor(
                    t_ego[idx].reshape(mb * N, 4),
                    t_ddf[idx].reshape(mb * N, N - 1, 3),
                    t_ddd[idx].reshape(mb * N, N - 1),
                    t_adf[idx].reshape(mb * N, N, 3),
                    t_add[idx].reshape(mb * N, N),
                )
                dist = torch.distributions.Normal(mean, std)
                u_mb = t_u[idx].reshape(mb * N, 2)
                act_mb = torch.tanh(u_mb)
                nlp = (dist.log_prob(u_mb) - torch.log(1.0 - act_mb.pow(2) + 1e-6)).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1).mean()
                ratio = (nlp - t_lp[idx].reshape(mb * N)).exp()
                aa = t_adv[idx].reshape(mb * N)
                loss_a = -torch.min(ratio * aa, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * aa).mean() - ent_coef * ent

                opt_a.zero_grad(set_to_none=True)
                loss_a.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                opt_a.step()

                vp = critic(t_gs[idx])
                loss_c = 0.5 * ((vp - t_ret_n[idx]) ** 2).mean()
                opt_c.zero_grad(set_to_none=True)
                loss_c.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                opt_c.step()

        if upd % val_every == 0 or upd == total_updates:
            val_m = evaluate_mpe(actor, N, max_cycles, val_seeds, device)
            curve.append({"step": upd * steps_per_update, **val_m})
            if val_m["mean_return"] >= best_val_ret:
                best_val_ret = val_m["mean_return"]
                best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}

    for e in envs:
        e.close()
    actor.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_m = evaluate_mpe(actor, N, max_cycles, test_seeds, device)
    dt = time.perf_counter() - t0
    return {
        "condition": cond_name,
        "seed": seed,
        "actor_params": sum(p.numel() for p in actor.parameters()),
        "seconds": round(dt, 1),
        "best_val_return": best_val_ret,
        "test": test_m,
        "curve": curve,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--cuda", action="store_true")
    args = ap.parse_args()

    N = 6
    max_cycles = 25
    test_seeds = list(range(20000, 20200))
    refs = evaluate_reference_baselines(N, max_cycles, test_seeds)
    print("=== MPE2 1.2.0 Reference Baselines (200 held-out eps) ===", flush=True)
    for k, v in refs.items():
        print(f"  {k:10s}: ret={v['mean_return']:6.2f}, min_dist={v['final_min_dist']:.3f}, cov<=0.2={v['covered_020']:.3f}, coll={v['collisions']:.2f}", flush=True)

    conds = [
        ("mean_k1",   1,    "mean", "distance"),
        ("mean_k2",   2,    "mean", "distance"),
        ("mean_all",  None, "mean", "distance"),
        ("max_all",   None, "max",  "distance"),
        ("random_k1", 1,    "mean", "random"),
    ]
    n_seeds = 1 if args.pilot else args.seeds
    tasks = [
        (cname, k, agg, sel, 200 + s, args.steps, N, max_cycles, args.cuda)
        for cname, k, agg, sel in conds
        for s in range(n_seeds)
    ]
    print(f"\nRunning {len(tasks)} MPE2 simple_spread (N={N}, {args.steps:,} steps each, cuda={args.cuda}) across {min(args.workers, len(tasks))} workers...", flush=True)
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
        futs = [ex.submit(train_worker, tk) for tk in tasks]
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            print(
                f"  [{done_i:2d}/{len(tasks)}] {r['condition']:9s} s{r['seed']} ({r['seconds']:5.1f}s) | "
                f"ret={r['test']['mean_return']:6.2f} min_d={r['test']['final_min_dist']:.3f} cov={r['test']['covered_020']:.3f}",
                flush=True,
            )
    total_dt = time.perf_counter() - t0

    out_dir = Path(__file__).resolve().parents[2] / "results/revision_1/workstream_b/mpe2_simple_spread"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "benchmark": "MPE2 1.2.0 simple_spread (Lowe et al., NeurIPS 2017)",
        "config": {
            "env": "mpe2.simple_spread.simple_spread.parallel_env",
            "mpe2_version": "1.2.0",
            "N": N,
            "local_ratio": 0.5,
            "max_cycles": max_cycles,
            "continuous_actions": True,
            "total_env_steps": args.steps,
            "n_seeds": n_seeds,
            "n_val_episodes": 50,
            "n_test_episodes": 200,
            "actor_params": results[0]["actor_params"],
        },
        "reference_baselines": refs,
        "wall_clock_sec": round(total_dt, 1),
        "by_condition": {},
        "runs": results,
    }

    print(f"\n=== MPE2 simple_spread (N={N}, {args.steps:,} steps, n={n_seeds} seeds) — total {total_dt:.1f}s ===", flush=True)
    for cname, _, _, _ in conds:
        cr = sorted([r for r in results if r["condition"] == cname], key=lambda x: x["seed"])
        rets = [r["test"]["mean_return"] for r in cr]
        dists = [r["test"]["final_min_dist"] for r in cr]
        covs = [r["test"]["covered_020"] for r in cr]
        cols = [r["test"]["collisions"] for r in cr]
        steps = [pt["step"] for pt in cr[0]["curve"]]
        rmat = np.array([[pt["mean_return"] for pt in r["curve"]] for r in cr])
        cmat = np.array([[pt["covered_020"] for pt in r["curve"]] for r in cr])
        summary["by_condition"][cname] = {
            "n": len(cr),
            "return_mean": float(np.mean(rets)),
            "return_sd": float(np.std(rets, ddof=1)) if len(cr) > 1 else 0.0,
            "final_min_dist_mean": float(np.mean(dists)),
            "final_min_dist_sd": float(np.std(dists, ddof=1)) if len(cr) > 1 else 0.0,
            "covered_020_mean": float(np.mean(covs)),
            "covered_020_sd": float(np.std(covs, ddof=1)) if len(cr) > 1 else 0.0,
            "collisions_mean": float(np.mean(cols)),
            "collisions_sd": float(np.std(cols, ddof=1)) if len(cr) > 1 else 0.0,
            "per_seed_return": [round(x, 3) for x in rets],
            "per_seed_min_dist": [round(x, 4) for x in dists],
            "per_seed_covered_020": [round(x, 4) for x in covs],
            "curve_steps": steps,
            "curve_return_mean": [float(x) for x in rmat.mean(axis=0)],
            "curve_return_sd": [float(x) for x in rmat.std(axis=0, ddof=1)] if len(cr) > 1 else [0.0] * len(steps),
            "curve_cov_mean": [float(x) for x in cmat.mean(axis=0)],
            "curve_cov_sd": [float(x) for x in cmat.std(axis=0, ddof=1)] if len(cr) > 1 else [0.0] * len(steps),
        }
        print(
            f"  {cname:10s} | ret={np.mean(rets):7.2f} ({np.std(rets, ddof=1) if len(cr)>1 else 0:5.2f}) "
            f"| min_dist={np.mean(dists):.3f} | cov<=0.2={np.mean(covs):.3f} | coll={np.mean(cols):4.2f} "
            f"| curve: {rmat[:,0].mean():.1f} -> {rmat[:,len(steps)//2].mean():.1f} -> {rmat[:,-1].mean():.1f}",
            flush=True,
        )

    if not args.pilot:
        summary["mannwhitney_vs_mean_k1"] = {}
        k1_r = summary["by_condition"]["mean_k1"]["per_seed_return"]
        for cname, _, _, _ in conds:
            if cname == "mean_k1":
                continue
            cr_r = summary["by_condition"][cname]["per_seed_return"]
            stat, p2 = mannwhitneyu(k1_r, cr_r, alternative="two-sided")
            summary["mannwhitney_vs_mean_k1"][cname] = {"U": float(stat), "p_two_sided": float(p2)}

        out_json = out_dir / "mpe2_simple_spread_summary.json"
        out_json.write_text(json.dumps(summary, indent=2))
        print(f"\nSaved converged summary to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
