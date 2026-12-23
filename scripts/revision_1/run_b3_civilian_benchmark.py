"""Workstream B3 (R1-5, R2-2, R5-9): Independent Civilian Multi-Agent Coordination Benchmark.

Civilian Cooperative Sensor-Task Servicing (MPE-style Continuous Holonomic Navigation):
  - Completely independent of the UAV swarm defense simulator:
      * Civilian task: N=6 mobile robots cooperatively visit & service M=18 scattered
        monitoring waypoints in a bounded [-1, 1]^2 workspace (no attackers, no boundary defense).
      * Different kinematics: Holonomic damped double-integrator continuous acceleration control
        (vs. nonholonomic Dubins turning kinematics in UAV defense).
      * Different reward: +1.0 per serviced task, -0.05 inter-robot proximity penalty (<0.12),
        -0.002 step penalty (zero distance-based shaping!).
      * No curriculum / no bridge phase: trained directly from random initialization.
  - Controlled relation-budget experiment (exact same fixed-architecture typed ego-graph PPO/CTDE actor):
      * 10 independent seeds per condition (6 conditions = 60 runs):
        1. k=1 (nearest teammate + nearest task, mean aggregation)
        2. k=2 (mean aggregation)
        3. k=4 (mean aggregation)
        4. all-valid (mean aggregation)
        5. all-valid (max aggregation)
        6. random k=1 (mean aggregation; knowledge-relevance control)
      * Evaluated deterministically on 200 disjoint held-out civilian scenarios.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/revision_1/workstream_b/civilian_benchmark"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 1. Vectorized Civilian Multi-Robot Cooperative Sensor Servicing Environment
# ==============================================================================
class CivilianCoverageVecEnv:
    """Vectorized PyTorch MPE-style continuous civilian task-servicing environment."""

    def __init__(
        self,
        num_envs: int,
        n_agents: int = 6,
        n_tasks: int = 18,
        max_steps: int = 120,
        dt: float = 0.1,
        damping: float = 0.80,
        max_accel: float = 1.6,
        max_speed: float = 0.65,
        service_radius: float = 0.10,
        safety_radius: float = 0.12,
        sensing_range: float = 1.35,
        device: torch.device = DEVICE,
    ) -> None:
        self.num_envs = num_envs
        self.n_agents = n_agents
        self.n_tasks = n_tasks
        self.max_steps = max_steps
        self.dt = dt
        self.damping = damping
        self.max_accel = max_accel
        self.max_speed = max_speed
        self.service_radius = service_radius
        self.safety_radius = safety_radius
        self.sensing_range = sensing_range
        self.device = device

        self.agent_pos = torch.zeros(num_envs, n_agents, 2, device=device)
        self.agent_vel = torch.zeros(num_envs, n_agents, 2, device=device)
        self.task_pos = torch.zeros(num_envs, n_tasks, 2, device=device)
        self.task_active = torch.ones(num_envs, n_tasks, dtype=torch.bool, device=device)
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.ep_collisions = torch.zeros(num_envs, device=device)
        self.ep_distance = torch.zeros(num_envs, device=device)

    def reset(self, env_mask: Tensor | None = None, generator: torch.Generator | None = None):
        if env_mask is None:
            idx = torch.arange(self.num_envs, device=self.device)
        else:
            idx = torch.nonzero(env_mask, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                return self.get_obs()
        m = idx.numel()
        # Spawn robots near center [-0.6, 0.6]^2, civilian tasks across [-0.95, 0.95]^2
        self.agent_pos[idx] = (torch.rand(m, self.n_agents, 2, device=self.device, generator=generator) * 2.0 - 1.0) * 0.6
        self.agent_vel[idx] = 0.0
        self.task_pos[idx] = (torch.rand(m, self.n_tasks, 2, device=self.device, generator=generator) * 2.0 - 1.0) * 0.95
        self.task_active[idx] = True
        self.step_count[idx] = 0
        self.ep_collisions[idx] = 0.0
        self.ep_distance[idx] = 0.0
        return self.get_obs()

    def get_obs(self) -> dict[str, Tensor]:
        E, N, M = self.num_envs, self.n_agents, self.n_tasks
        # Ego features [E, N, 6]: pos(2), vel(2), frac_remaining_tasks(1), frac_remaining_time(1)
        frac_tasks = self.task_active.float().mean(dim=-1, keepdim=True).unsqueeze(1).expand(E, N, 1)
        frac_time = (1.0 - self.step_count.float() / self.max_steps).view(E, 1, 1).expand(E, N, 1)
        ego = torch.cat([self.agent_pos, self.agent_vel / self.max_speed, frac_tasks, frac_time], dim=-1)

        # Teammate relative features [E, N, N, 6]: rel_pos(2), rel_vel(2), dist(1), bearing(1)
        rel_aa = self.agent_pos.unsqueeze(2) - self.agent_pos.unsqueeze(1)  # [E, N, N, 2] (j - i)
        rel_va = (self.agent_vel.unsqueeze(2) - self.agent_vel.unsqueeze(1)) / self.max_speed
        dist_aa = rel_aa.norm(dim=-1, keepdim=True)
        eye = torch.eye(N, dtype=torch.bool, device=self.device).unsqueeze(0)
        aa_mask = (dist_aa.squeeze(-1) <= self.sensing_range) & (~eye)
        aa_feat = torch.cat([rel_aa, rel_va, dist_aa / 2.83, torch.atan2(rel_aa[..., 1:2], rel_aa[..., 0:1]) / math.pi], dim=-1)

        # Task relative features [E, N, M, 5]: rel_pos(2), dist(1), sin/cos bearing(2)
        rel_at = self.task_pos.unsqueeze(1) - self.agent_pos.unsqueeze(2)  # [E, N, M, 2]
        dist_at = rel_at.norm(dim=-1, keepdim=True)
        at_mask = (dist_at.squeeze(-1) <= self.sensing_range) & self.task_active.unsqueeze(1)
        ang_at = torch.atan2(rel_at[..., 1:2], rel_at[..., 0:1])
        at_feat = torch.cat([rel_at, dist_at / 2.83, torch.cos(ang_at), torch.sin(ang_at)], dim=-1)

        # Global state for centralized critic [E, N*4 + M*3 + 2]
        t_state = torch.cat([self.task_pos, self.task_active.float().unsqueeze(-1)], dim=-1).reshape(E, M * 3)
        a_state = torch.cat([self.agent_pos, self.agent_vel / self.max_speed], dim=-1).reshape(E, N * 4)
        g_state = torch.cat([a_state, t_state, frac_tasks[:, 0, :], frac_time[:, 0, :]], dim=-1)

        return {
            "ego": ego,
            "aa_feat": aa_feat,
            "aa_mask": aa_mask,
            "aa_dist": dist_aa.squeeze(-1),
            "at_feat": at_feat,
            "at_mask": at_mask,
            "at_dist": dist_at.squeeze(-1),
            "state": g_state,
        }

    def step(self, actions: Tensor, generator: torch.Generator | None = None):
        # actions: [E, N, 2] in [-1, 1]
        accel = actions.clamp(-1.0, 1.0) * self.max_accel
        new_vel = self.damping * self.agent_vel + accel * self.dt
        speed = new_vel.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        new_vel = torch.where(speed > self.max_speed, new_vel * (self.max_speed / speed), new_vel)
        prev_pos = self.agent_pos
        new_pos = (self.agent_pos + new_vel * self.dt).clamp(-1.0, 1.0)
        self.ep_distance += (new_pos - prev_pos).norm(dim=-1).sum(dim=-1)
        self.agent_pos = new_pos
        self.agent_vel = new_vel
        self.step_count += 1

        # Task servicing: any active task within service_radius of any robot is completed
        dist_at = (self.task_pos.unsqueeze(1) - self.agent_pos.unsqueeze(2)).norm(dim=-1)  # [E, N, M]
        serviced_now = self.task_active & (dist_at.min(dim=1).values <= self.service_radius)
        n_serviced = serviced_now.float().sum(dim=-1)
        self.task_active = self.task_active & (~serviced_now)

        # Inter-robot safety contacts
        dist_aa = (self.agent_pos.unsqueeze(2) - self.agent_pos.unsqueeze(1)).norm(dim=-1)
        upper = torch.triu(torch.ones(self.n_agents, self.n_agents, dtype=torch.bool, device=self.device), diagonal=1).unsqueeze(0)
        contacts = ((dist_aa < self.safety_radius) & upper).float().sum(dim=(1, 2))
        self.ep_collisions += contacts

        # Pure sparse team reward (NO distance shaping!)
        reward = n_serviced - 0.05 * contacts - 0.002
        all_done = (~self.task_active).all(dim=-1)
        timeout = self.step_count >= self.max_steps
        done = all_done | timeout

        info = None
        if done.any():
            d_idx = torch.nonzero(done, as_tuple=False).squeeze(-1)
            comp_rate = (~self.task_active[d_idx]).float().mean(dim=-1)
            info = {
                "completion_rate": comp_rate.cpu().numpy().tolist(),
                "collisions": self.ep_collisions[d_idx].cpu().numpy().tolist(),
                "distance": self.ep_distance[d_idx].cpu().numpy().tolist(),
            }
            self.reset(done, generator=generator)

        return self.get_obs(), reward, done.float(), info


# ==============================================================================
# 2. Fixed-Architecture Typed Ego-Graph Actor & Centralized Critic
# ==============================================================================
def select_topk_mask(dist: Tensor, valid: Tensor, top_k: int | None, random_select: bool, rng: torch.Generator | None) -> Tensor:
    if top_k is None:
        return valid
    if random_select:
        scores = torch.rand(dist.shape, device=dist.device, generator=rng)
    else:
        scores = -dist
    scores = scores.masked_fill(~valid, -1e9)
    k = min(top_k, dist.shape[-1])
    _, idx = torch.topk(scores, k=k, dim=-1)
    out = torch.zeros_like(valid)
    out.scatter_(-1, idx, True)
    return out & valid


class TypedGraphActor(nn.Module):
    def __init__(self, top_k: int | None, aggregation: str = "mean", random_select: bool = False, emb: int = 40):
        super().__init__()
        self.top_k = top_k
        self.aggregation = aggregation
        self.random_select = random_select
        self.ego_enc = nn.Sequential(nn.Linear(6, emb), nn.Tanh(), nn.Linear(emb, emb), nn.Tanh())
        self.aa_msg1 = nn.Sequential(nn.Linear(emb + 6, emb), nn.Tanh(), nn.Linear(emb, emb), nn.Tanh())
        self.at_msg1 = nn.Sequential(nn.Linear(emb + 5, emb), nn.Tanh(), nn.Linear(emb, emb), nn.Tanh())
        self.upd1 = nn.Sequential(nn.Linear(emb * 3, emb), nn.Tanh())
        self.ln1 = nn.LayerNorm(emb)
        self.aa_msg2 = nn.Sequential(nn.Linear(emb + 6, emb), nn.Tanh(), nn.Linear(emb, emb), nn.Tanh())
        self.at_msg2 = nn.Sequential(nn.Linear(emb + 5, emb), nn.Tanh(), nn.Linear(emb, emb), nn.Tanh())
        self.upd2 = nn.Sequential(nn.Linear(emb * 3, emb), nn.Tanh())
        self.ln2 = nn.LayerNorm(emb)
        self.head = nn.Sequential(nn.Linear(emb, 64), nn.Tanh(), nn.Linear(64, 2))
        self.log_std = nn.Parameter(torch.zeros(2))
        # Orthogonal init (standard PPO)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.head[-1].weight, gain=0.01)

    def _agg(self, msgs: Tensor, mask: Tensor) -> Tensor:
        m_f = mask.float().unsqueeze(-1)
        if self.aggregation == "mean":
            return (msgs * m_f).sum(dim=-2) / m_f.sum(dim=-2).clamp_min(1.0)
        elif self.aggregation == "max":
            has_any = mask.any(dim=-1, keepdim=True)
            masked = msgs.masked_fill(~mask.unsqueeze(-1), -1e9)
            mx = masked.max(dim=-2).values
            return torch.where(has_any, mx, torch.zeros_like(mx))
        raise ValueError(self.aggregation)

    def forward(self, ego: Tensor, aa_feat: Tensor, aa_mask: Tensor, aa_dist: Tensor,
                at_feat: Tensor, at_mask: Tensor, at_dist: Tensor, rng: torch.Generator | None = None):
        m_aa = select_topk_mask(aa_dist, aa_mask, self.top_k, self.random_select, rng)
        m_at = select_topk_mask(at_dist, at_mask, self.top_k, self.random_select, rng)

        h = self.ego_enc(ego)
        for aa_mlp, at_mlp, upd, ln in [(self.aa_msg1, self.at_msg1, self.upd1, self.ln1),
                                        (self.aa_msg2, self.at_msg2, self.upd2, self.ln2)]:
            h_aa = h.unsqueeze(-2).expand(*aa_feat.shape[:-1], h.shape[-1])
            h_at = h.unsqueeze(-2).expand(*at_feat.shape[:-1], h.shape[-1])
            agg_aa = self._agg(aa_mlp(torch.cat([h_aa, aa_feat], dim=-1)), m_aa)
            agg_at = self._agg(at_mlp(torch.cat([h_at, at_feat], dim=-1)), m_at)
            h = ln(h + upd(torch.cat([h, agg_aa, agg_at], dim=-1)))

        mean = torch.tanh(self.head(h))
        std = torch.exp(self.log_std.clamp(-3.0, 0.5)).expand_as(mean)
        return mean, std


class CentralizedCritic(nn.Module):
    def __init__(self, state_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)

    def forward(self, state: Tensor) -> Tensor:
        return self.net(state).squeeze(-1)


@torch.no_grad()
def evaluate_civilian(actor: TypedGraphActor, n_episodes: int = 200, seed_offset: int = 90000) -> dict[str, float]:
    actor.eval()
    env = CivilianCoverageVecEnv(num_envs=n_episodes, device=DEVICE)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed_offset)
    obs = env.reset(generator=gen)
    rng_sel = torch.Generator(device=DEVICE)
    rng_sel.manual_seed(seed_offset + 7)
    finished = torch.zeros(n_episodes, dtype=torch.bool, device=DEVICE)
    final_comp = torch.zeros(n_episodes, device=DEVICE)
    final_coll = torch.zeros(n_episodes, device=DEVICE)
    final_dist = torch.zeros(n_episodes, device=DEVICE)

    for _ in range(env.max_steps):
        mean, _ = actor(obs["ego"], obs["aa_feat"], obs["aa_mask"], obs["aa_dist"],
                        obs["at_feat"], obs["at_mask"], obs["at_dist"], rng=rng_sel)
        obs, _, done, _ = env.step(mean, generator=gen)
        newly = done.bool() & (~finished)
        # Note: env.step resets done envs; grab stats right before via separate tracking?
        # Instead run without auto-reset by checking step_count!
        break

    # Clean non-auto-reset rollout for exact 200-episode evaluation
    gen.manual_seed(seed_offset)
    obs = env.reset(generator=gen)
    active_env = torch.ones(n_episodes, dtype=torch.bool, device=DEVICE)
    for _ in range(env.max_steps):
        mean, _ = actor(obs["ego"], obs["aa_feat"], obs["aa_mask"], obs["aa_dist"],
                        obs["at_feat"], obs["at_mask"], obs["at_dist"], rng=rng_sel)
        accel = mean.clamp(-1.0, 1.0) * env.max_accel
        new_vel = env.damping * env.agent_vel + accel * env.dt
        speed = new_vel.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        new_vel = torch.where(speed > env.max_speed, new_vel * (env.max_speed / speed), new_vel)
        prev_pos = env.agent_pos
        new_pos = (env.agent_pos + new_vel * env.dt).clamp(-1.0, 1.0)
        step_dist = (new_pos - prev_pos).norm(dim=-1).sum(dim=-1)
        env.ep_distance += torch.where(active_env, step_dist, torch.zeros_like(step_dist))
        env.agent_pos = torch.where(active_env.view(-1, 1, 1), new_pos, env.agent_pos)
        env.agent_vel = torch.where(active_env.view(-1, 1, 1), new_vel, env.agent_vel)
        env.step_count += active_env.long()

        dist_at = (env.task_pos.unsqueeze(1) - env.agent_pos.unsqueeze(2)).norm(dim=-1)
        serviced_now = env.task_active & (dist_at.min(dim=1).values <= env.service_radius) & active_env.unsqueeze(-1)
        env.task_active = env.task_active & (~serviced_now)

        dist_aa = (env.agent_pos.unsqueeze(2) - env.agent_pos.unsqueeze(1)).norm(dim=-1)
        upper = torch.triu(torch.ones(env.n_agents, env.n_agents, dtype=torch.bool, device=DEVICE), diagonal=1).unsqueeze(0)
        contacts = ((dist_aa < env.safety_radius) & upper).float().sum(dim=(1, 2))
        env.ep_collisions += torch.where(active_env, contacts, torch.zeros_like(contacts))
        active_env = active_env & env.task_active.any(dim=-1)
        obs = env.get_obs()

    comp = (~env.task_active).float().mean(dim=-1)
    actor.train()
    return {
        "mean_completion": float(comp.mean().item()),
        "perfect_coverage": float((comp >= 0.999).float().mean().item()),
        "mean_collisions": float(env.ep_collisions.mean().item()),
        "mean_distance": float(env.ep_distance.mean().item()),
    }


def train_one_seed(top_k: int | None, aggregation: str, random_select: bool, seed: int, total_steps: int = 320_000) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_envs = 32
    rollout_len = 128
    steps_per_iter = num_envs * rollout_len  # 4,096
    n_iters = total_steps // steps_per_iter  # 78

    env = CivilianCoverageVecEnv(num_envs=num_envs, device=DEVICE)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed * 1009 + 17)
    obs = env.reset(generator=gen)
    state_dim = obs["state"].shape[-1]

    actor = TypedGraphActor(top_k=top_k, aggregation=aggregation, random_select=random_select).to(DEVICE)
    critic = CentralizedCritic(state_dim).to(DEVICE)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=5e-4, eps=1e-5)

    best_val = -1.0
    best_state = None
    first_cross_085 = None
    curve = []
    rng_sel = torch.Generator(device=DEVICE)
    rng_sel.manual_seed(seed * 313 + 5)

    for it in range(1, n_iters + 1):
        # Storage
        b_ego, b_aaf, b_aam, b_aad = [], [], [], []
        b_atf, b_atm, b_atd, b_st = [], [], [], []
        b_act, b_logp, b_rew, b_done, b_val = [], [], [], [], []

        with torch.no_grad():
            for _ in range(rollout_len):
                mean, std = actor(obs["ego"], obs["aa_feat"], obs["aa_mask"], obs["aa_dist"],
                                  obs["at_feat"], obs["at_mask"], obs["at_dist"], rng=rng_sel)
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)  # [E, N]
                val = critic(obs["state"])  # [E]

                b_ego.append(obs["ego"]); b_aaf.append(obs["aa_feat"]); b_aam.append(obs["aa_mask"]); b_aad.append(obs["aa_dist"])
                b_atf.append(obs["at_feat"]); b_atm.append(obs["at_mask"]); b_atd.append(obs["at_dist"]); b_st.append(obs["state"])
                b_act.append(act); b_logp.append(logp); b_val.append(val)

                obs, rew, done, _ = env.step(act, generator=gen)
                b_rew.append(rew); b_done.append(done)

            next_val = critic(obs["state"])
            rews = torch.stack(b_rew)    # [T, E]
            dones = torch.stack(b_done)  # [T, E]
            vals = torch.stack(b_val)    # [T, E]
            adv = torch.zeros_like(rews)
            last_gae = torch.zeros(num_envs, device=DEVICE)
            for t in reversed(range(rollout_len)):
                nv = next_val if t == rollout_len - 1 else vals[t + 1]
                nt = 1.0 - dones[t]
                delta = rews[t] + 0.99 * nv * nt - vals[t]
                last_gae = delta + 0.99 * 0.95 * nt * last_gae
                adv[t] = last_gae
            rets = adv + vals

        # Flatten [T*E, ...]
        B = rollout_len * num_envs
        f_ego = torch.stack(b_ego).reshape(B, env.n_agents, -1)
        f_aaf = torch.stack(b_aaf).reshape(B, env.n_agents, env.n_agents, -1)
        f_aam = torch.stack(b_aam).reshape(B, env.n_agents, env.n_agents)
        f_aad = torch.stack(b_aad).reshape(B, env.n_agents, env.n_agents)
        f_atf = torch.stack(b_atf).reshape(B, env.n_agents, env.n_tasks, -1)
        f_atm = torch.stack(b_atm).reshape(B, env.n_agents, env.n_tasks)
        f_atd = torch.stack(b_atd).reshape(B, env.n_agents, env.n_tasks)
        f_st = torch.stack(b_st).reshape(B, -1)
        f_act = torch.stack(b_act).reshape(B, env.n_agents, 2)
        f_logp = torch.stack(b_logp).reshape(B, env.n_agents)
        f_adv = adv.reshape(B)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        f_ret = rets.reshape(B)

        mb = B // 4
        for _ in range(4):
            perm = torch.randperm(B, device=DEVICE)
            for start in range(0, B, mb):
                idx = perm[start:start + mb]
                mean, std = actor(f_ego[idx], f_aaf[idx], f_aam[idx], f_aad[idx],
                                  f_atf[idx], f_atm[idx], f_atd[idx], rng=rng_sel)
                dist = torch.distributions.Normal(mean, std)
                new_logp = dist.log_prob(f_act[idx]).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1).mean()
                ratio = (new_logp - f_logp[idx]).exp()
                adv_b = f_adv[idx].unsqueeze(-1)
                pg1 = -adv_b * ratio
                pg2 = -adv_b * ratio.clamp(0.8, 1.2)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * (critic(f_st[idx]) - f_ret[idx]).pow(2).mean()
                loss = pg_loss + 0.5 * v_loss - 0.01 * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
                opt.step()

        if it % 13 == 0 or it == n_iters:
            val_res = evaluate_civilian(actor, n_episodes=64, seed_offset=50000)
            step_now = it * steps_per_iter
            curve.append((step_now, val_res["mean_completion"]))
            if first_cross_085 is None and val_res["mean_completion"] >= 0.85:
                first_cross_085 = step_now
            if val_res["mean_completion"] >= best_val:
                best_val = val_res["mean_completion"]
                best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}

    if best_state is not None:
        actor.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    held_out = evaluate_civilian(actor, n_episodes=200, seed_offset=90000)
    return {
        "seed": seed,
        "held_out": held_out,
        "first_cross_085": first_cross_085,
        "curve": curve,
    }


def main() -> int:
    t0 = time.perf_counter()
    conditions = [
        ("mean_k1", 1, "mean", False),
        ("mean_k2", 2, "mean", False),
        ("mean_k4", 4, "mean", False),
        ("mean_all", None, "mean", False),
        ("max_all", None, "max", False),
        ("random_k1", 1, "mean", True),
    ]
    n_seeds = 10
    results = {}
    for name, tk, agg_mode, rand_sel in conditions:
        t_c = time.perf_counter()
        seed_rows = [train_one_seed(tk, agg_mode, rand_sel, s) for s in range(n_seeds)]
        comps = [r["held_out"]["mean_completion"] for r in seed_rows]
        colls = [r["held_out"]["mean_collisions"] for r in seed_rows]
        dists = [r["held_out"]["mean_distance"] for r in seed_rows]
        n_work = sum(c >= 0.85 for c in comps)
        lo = float(stats.beta.ppf(0.025, n_work, n_seeds - n_work + 1)) if n_work > 0 else 0.0
        hi = float(stats.beta.ppf(0.975, n_work + 1, n_seeds - n_work)) if n_work < n_seeds else 1.0
        results[name] = {
            "top_k": tk,
            "aggregation": agg_mode,
            "random_select": rand_sel,
            "n_seeds": n_seeds,
            "mean_completion": float(np.mean(comps)),
            "sd_completion": float(np.std(comps, ddof=1)),
            "working_ge_085": n_work,
            "cp95": [lo, hi],
            "mean_collisions": float(np.mean(colls)),
            "mean_distance": float(np.mean(dists)),
            "per_seed": seed_rows,
        }
        print(
            f"[B3 Civilian] {name:10s}: completion={np.mean(comps):.3f} ({np.std(comps, ddof=1):.3f}), "
            f"working>=0.85: {n_work}/{n_seeds} [{lo:.2f}, {hi:.2f}], coll={np.mean(colls):.2f}, "
            f"time={time.perf_counter() - t_c:.1f}s",
            flush=True,
        )

    # Fisher exact tests vs mean_k1
    k1_w = results["mean_k1"]["working_ge_085"]
    fisher = {}
    for name in ("mean_k2", "mean_k4", "mean_all", "max_all", "random_k1"):
        ow = results[name]["working_ge_085"]
        fisher[f"mean_k1_vs_{name}"] = float(stats.fisher_exact([[k1_w, n_seeds - k1_w], [ow, n_seeds - ow]], alternative="greater")[1])
    results["fisher_one_sided_vs_mean_k1"] = fisher

    # Plot 350-dpi summary figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9), dpi=350)
    styles = [
        ("mean_k1", "k = 1 (mean)", "#0284C7", "-"),
        ("mean_k2", "k = 2 (mean)", "#059669", "-"),
        ("mean_k4", "k = 4 (mean)", "#D97706", "--"),
        ("mean_all", "All-valid (mean)", "#DC2626", "--"),
        ("max_all", "All-valid (max)", "#7C3AED", "-."),
        ("random_k1", "Random k = 1 (mean)", "#64748B", ":"),
    ]
    for name, lbl, col, ls in styles:
        curves = [r["curve"] for r in results[name]["per_seed"]]
        steps = np.array([pt[0] / 1e3 for pt in curves[0]])
        vals = np.array([[pt[1] for pt in c] for c in curves])
        m, sd = vals.mean(axis=0), vals.std(axis=0, ddof=1)
        ax1.plot(steps, m, color=col, linestyle=ls, linewidth=1.8, label=lbl)
        ax1.fill_between(steps, m - sd, m + sd, color=col, alpha=0.12)
    ax1.axhline(0.85, color="#334155", linestyle=":", linewidth=1.0)
    ax1.set_xlabel("Environment transitions (thousands)", fontsize=9.5)
    ax1.set_ylabel("Validation task-servicing rate", fontsize=9.5)
    ax1.set_title("(a) Learning curves (10 seeds)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0.0, 1.03)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

    names_ord = [s[0] for s in styles]
    xlabels = ["k=1\nmean", "k=2\nmean", "k=4\nmean", "All\nmean", "All\nmax", "Rand\nk=1"]
    cols_ord = [s[2] for s in styles]
    for i, (name, col) in enumerate(zip(names_ord, cols_ord)):
        pts = [r["held_out"]["mean_completion"] for r in results[name]["per_seed"]]
        jitter = np.linspace(-0.16, 0.16, len(pts))
        ax2.scatter(np.full(len(pts), i) + jitter, pts, color=col, s=26, alpha=0.85, edgecolors="white", linewidth=0.4, zorder=3)
        ax2.plot([i - 0.25, i + 0.25], [np.mean(pts), np.mean(pts)], color="#0F172A", linewidth=2.0, zorder=4)
        w = results[name]["working_ge_085"]
        ax2.text(i, 1.015, f"{w}/10", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax2.axhline(0.85, color="#334155", linestyle=":", linewidth=1.0)
    ax2.set_xticks(range(len(xlabels)))
    ax2.set_xticklabels(xlabels, fontsize=8.5)
    ax2.set_ylabel("Held-out task-servicing rate (200 scenarios)", fontsize=9.5)
    ax2.set_title("(b) Held-out performance per seed", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0.0, 1.08)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    fig_path = OUT / "fig_r1_civilian_benchmark.png"
    fig.savefig(fig_path, dpi=350, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    out_json = OUT / "civilian_benchmark_summary.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\n[B3 Civilian] Completed in {time.perf_counter() - t0:.1f}s. Saved to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
