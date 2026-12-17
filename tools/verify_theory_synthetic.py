"""Controlled synthetic verification of Theorems 1 & 2 (Experiment E1).

Verifies the paper's two core theoretical mechanisms in isolation on fast,
deterministic CPU benchmarks (zero external plotting dependencies):

* **E1a (Theorem 1 — Inert Sub-Action Pollution in Factorized PPO):**
  Sweeps the inert sub-action rate ``1 - p_active`` in a ``MultiDiscrete([M, S])``
  contextual bandit / MDP, comparing:
    1. ``naive_multidiscrete`` (standard factorized PPO: ``lp0 + lp1``, ``H0 + H1``)
    2. ``flattened_quotient`` (exact quotient entropy without stop-gradient:
       induces ``+alpha * H(pi_1)`` combinatorial multiplicity bias)
    3. ``inert_masked`` (sampled inert masking: ``lp0 + I*lp1``, ``H0 + sg(I)*H1``)

  Logs exact Theorem 1.1 covariance trace identity error, empirical gradient
  variance ratio, spurious PPO clip rate on inert steps, active-vs-inert
  multiplicity bias on reward-tied states, and final policy regret.

* **E1b (Theorem 2 — Afterstate Sufficiency vs. Heavy-Tailed Action Starvation):**
  Sweeps the Zipf action-legality skew ``gamma`` in a combinatorial residual-hand
  task whose true value combines a shared post-play afterstate component and a
  full-rank action-specific residual, comparing:
    1. ``flat`` (standard ``Linear(hidden, M)``)
    2. ``lowrank_afterstate`` (shared FiLM afterstate scorer without ``direct_head``)
    3. ``hybrid_actcond`` (shared FiLM afterstate scorer + small-init full-rank
       ``direct_head``, matching ``ActionConditionedHead`` in ``networks.py``)

  Logs overall MSE, bottom-quartile rare-action MSE, top-quartile common-action
  MSE, and greedy decision regret.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from seven523.networks import layer_init


# ---------------------------------------------------------------------------
# Exact numerical identity check for Theorem 1.1 (float64 population check)
# ---------------------------------------------------------------------------


def verify_theorem1_exact_identity(
    *,
    n_states: int = 5,
    n_primary: int = 8,
    n_secondary: int = 4,
    hidden_dim: int = 6,
    p_active: float = 0.2,
    seed: int = 0,
) -> dict[str, float]:
    """Compute exact population Cov(g_naive) - Cov(g_mask) vs. E[(1-I) A^2 F_1].

    Enumerates every ``(o, a0, a1)`` triple in float64 to confirm Theorem 1.1
    holds to machine precision.
    """
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n_states, hidden_dim, generator=gen, dtype=torch.float64)
    w_trunk = (
        torch.randn(hidden_dim, hidden_dim, generator=gen, dtype=torch.float64)
        .detach()
        .requires_grad_(True)
    )
    w0 = (
        torch.randn(hidden_dim, n_primary, generator=gen, dtype=torch.float64)
        .detach()
        .requires_grad_(True)
    )
    w1 = (
        torch.randn(hidden_dim, n_secondary, generator=gen, dtype=torch.float64)
        .detach()
        .requires_grad_(True)
    )
    params = [w_trunk, w0, w1]

    i_mat = (torch.rand(n_states, n_primary, generator=gen) < p_active).double()
    # Ensure at least one inert and one active entry for a non-trivial check.
    i_mat[0, 0] = 0.0
    i_mat[0, 1] = 1.0
    a_base = torch.randn(n_states, n_primary, generator=gen, dtype=torch.float64)
    a_extra = torch.randn(
        n_states, n_primary, n_secondary, generator=gen, dtype=torch.float64
    )
    a_full = a_base.unsqueeze(-1).expand(n_states, n_primary, n_secondary) + (
        i_mat.unsqueeze(-1) * a_extra
    )

    def flat_grad(scalar: torch.Tensor) -> torch.Tensor:
        grads = torch.autograd.grad(
            scalar, params, retain_graph=True, allow_unused=True
        )
        return torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).reshape(-1)
                for p, g in zip(params, grads)
            ]
        )

    h = torch.tanh(x @ w_trunk)
    p0 = torch.softmax(h @ w0, dim=-1).detach()
    p1 = torch.softmax(h @ w1, dim=-1).detach()

    g_naive_rows: list[torch.Tensor] = []
    g_mask_rows: list[torch.Tensor] = []
    weights: list[float] = []
    rhs_trace = 0.0

    for s_i in range(n_states):
        hs = torch.tanh(x[s_i] @ w_trunk)
        lp1_all = torch.log_softmax(hs @ w1, dim=-1)
        f1_trace = 0.0
        for a1 in range(n_secondary):
            gv = flat_grad(lp1_all[a1])
            f1_trace += float(p1[s_i, a1].item()) * float((gv * gv).sum().item())

        lp0_all = torch.log_softmax(hs @ w0, dim=-1)
        for a0 in range(n_primary):
            ind = float(i_mat[s_i, a0].item())
            if ind == 0.0:
                rhs_trace += (
                    (1.0 / n_states)
                    * float(p0[s_i, a0].item())
                    * float(a_base[s_i, a0].item() ** 2)
                    * f1_trace
                )
            for a1 in range(n_secondary):
                w = (
                    (1.0 / n_states)
                    * float(p0[s_i, a0].item())
                    * float(p1[s_i, a1].item())
                )
                weights.append(w)
                adv = a_full[s_i, a0, a1]
                g_naive_rows.append(
                    flat_grad(adv * (lp0_all[a0] + lp1_all[a1])).detach()
                )
                g_mask_rows.append(
                    flat_grad(adv * (lp0_all[a0] + ind * lp1_all[a1])).detach()
                )

    w_t = torch.tensor(weights, dtype=torch.float64).unsqueeze(-1)
    gn = torch.stack(g_naive_rows)
    gm = torch.stack(g_mask_rows)
    mean_n = (w_t * gn).sum(dim=0)
    mean_m = (w_t * gm).sum(dim=0)
    cov_n = ((gn - mean_n).T * w_t.T) @ (gn - mean_n)
    cov_m = ((gm - mean_m).T * w_t.T) @ (gm - mean_m)
    diff = cov_n - cov_m
    tr_n = float(torch.trace(cov_n).item())
    tr_m = float(torch.trace(cov_m).item())
    tr_diff = float(torch.trace(diff).item())
    min_eig = float(torch.linalg.eigvalsh(0.5 * (diff + diff.T)).min().item())

    return {
        "max_mean_diff": float((mean_n - mean_m).abs().max().item()),
        "trace_cov_naive": tr_n,
        "trace_cov_mask": tr_m,
        "trace_diff": tr_diff,
        "rhs_fisher_trace": rhs_trace,
        "trace_identity_abs_err": abs(tr_diff - rhs_trace),
        "min_eig_cov_diff": min_eig,
        "variance_ratio": tr_n / max(tr_m, 1e-15),
    }


# ---------------------------------------------------------------------------
# E1a: Controlled MultiDiscrete([M, S]) Inert Sub-Action PPO Sweep
# ---------------------------------------------------------------------------


class _FactorizedPolicy(nn.Module):
    """Shared-trunk MultiDiscrete([M, S]) actor + critic for E1a."""

    def __init__(
        self, obs_dim: int, n_primary: int, n_secondary: int, hidden: int = 64
    ) -> None:
        super().__init__()
        self.n_primary = n_primary
        self.n_secondary = n_secondary
        self.trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
        )
        self.head0 = layer_init(nn.Linear(hidden, n_primary), std=0.01)
        self.head1 = layer_init(nn.Linear(hidden, n_secondary), std=0.01)
        self.critic = layer_init(nn.Linear(hidden, 1), std=1.0)

    def forward(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        return self.head0(h), self.head1(h), self.critic(h).squeeze(-1)


@dataclass(frozen=True)
class E1aResult:
    method: str
    p_inert: float
    seed: int
    final_regret: float
    active_logit_bias: float
    spurious_inert_clip_frac: float
    total_clip_frac: float
    grad_var_trace_ratio_init: float
    mean_ent0: float
    mean_ent1: float


def _run_e1a_trial(
    *,
    method: str,
    p_inert: float,
    seed: int,
    n_primary: int = 32,
    n_secondary: int = 4,
    obs_dim: int = 16,
    hidden: int = 64,
    n_updates: int = 80,
    batch_size: int = 512,
    minibatch_size: int = 256,
    update_epochs: int = 4,
    clip_coef: float = 0.1,
    ent_coef: float = 0.08,
    lr: float = 3e-3,
    reward_noise: float = 0.25,
) -> E1aResult:
    """Run one controlled PPO trial under method in {naive, flattened_quotient, inert_masked}."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Fixed ground-truth environment parameters (seeded by task seed=1000+seed
    # so all 3 methods face the exact same MDP at each (p_inert, seed)).
    env_gen = torch.Generator().manual_seed(10_000 + seed)
    # Partition primary actions into active vs inert deterministically per state
    # using a fixed indicator vector embedded directly in the observation.
    # For clean multiplicity-bias measurement, reserve indices 0 and 1 as a
    # reward-tied pair (action 0 always inert, action 1 always active) when
    # 0 < p_inert < 1, while the remaining actions match target p_inert.
    w_r0 = torch.randn(obs_dim, n_primary, generator=env_gen) / math.sqrt(obs_dim)
    w_r1 = torch.randn(obs_dim, n_secondary, generator=env_gen) / math.sqrt(obs_dim)
    # Tie actions 0 (inert) and 1 (active) to share identical primary reward
    # weight and slightly positive baseline so we can measure multiplicity bias
    # directly on states where both have equal true expected reward.
    w_r0[:, 1] = w_r0[:, 0]

    # Active mask pattern per primary action (observable via obs augmentation).
    n_active_rest = max(0, min(n_primary - 2, round((1.0 - p_inert) * (n_primary - 2))))
    base_active = torch.zeros(n_primary, dtype=torch.float32)
    base_active[0] = 0.0  # probe inert action
    base_active[1] = 1.0 if p_inert < 1.0 else 0.0  # probe active action
    if n_active_rest > 0:
        base_active[2 : 2 + n_active_rest] = 1.0

    # Zero-mean centered secondary reward so active actions do not get a free
    # mean-reward shift under uniform a1; optimal a1 still earns positive bonus
    # only if the policy learns head 1, except on probe pair (0, 1) where r1=0
    # so true optimal reward of action 0 and action 1 is IDENTICAL!
    policy = _FactorizedPolicy(obs_dim, n_primary, n_secondary, hidden=hidden)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    def sample_batch(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = torch.randn(n, obs_dim, generator=env_gen)
        r0 = obs @ w_r0  # (n, M)
        r1 = obs @ w_r1  # (n, S)
        # Shift r1 so max_{a1} r1(o, a1) == 0: every active action's optimal
        # reward equals r0(o, a0) (matching inert actions exactly), while
        # suboptimal secondary choices incur a negative penalty!
        r1 = r1 - r1.max(dim=-1, keepdim=True).values
        return obs, r0, r1

    # Measure empirical single-sample gradient variance ratio at init on a probe batch
    probe_obs, probe_r0, probe_r1 = sample_batch(64)
    with torch.no_grad():
        l0_p, l1_p, v_p = policy(probe_obs)
        p0_p = torch.softmax(l0_p, dim=-1)
        p1_p = torch.softmax(l1_p, dim=-1)
        a0_p = torch.multinomial(p0_p, 1).squeeze(1)
        a1_p = torch.multinomial(p1_p, 1).squeeze(1)
        act_p = base_active[a0_p]
        use_r1 = act_p * (a0_p != 1).float()
        rew_p = (
            probe_r0.gather(1, a0_p.unsqueeze(1)).squeeze(1)
            + use_r1 * probe_r1.gather(1, a1_p.unsqueeze(1)).squeeze(1)
        )
        adv_p = rew_p - v_p

    params_actor = (
        list(policy.trunk.parameters())
        + list(policy.head0.parameters())
        + list(policy.head1.parameters())
    )
    gn_sq, gm_sq = [], []
    gn_sum = torch.zeros(sum(p.numel() for p in params_actor))
    gm_sum = torch.zeros_like(gn_sum)
    n_var = 24
    for i in range(n_var):
        l0_i, l1_i, _ = policy(probe_obs[i : i + 1])
        lp0_i = F.log_softmax(l0_i, dim=-1)[0, a0_p[i]]
        lp1_i = F.log_softmax(l1_i, dim=-1)[0, a1_p[i]]
        g_n = torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).reshape(-1)
                for p, g in zip(
                    params_actor,
                    torch.autograd.grad(
                        adv_p[i] * (lp0_i + lp1_i),
                        params_actor,
                        retain_graph=True,
                        allow_unused=True,
                    ),
                )
            ]
        ).detach()
        g_m = torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).reshape(-1)
                for p, g in zip(
                    params_actor,
                    torch.autograd.grad(
                        adv_p[i] * (lp0_i + act_p[i] * lp1_i),
                        params_actor,
                        retain_graph=False,
                        allow_unused=True,
                    ),
                )
            ]
        ).detach()
        gn_sq.append(float((g_n * g_n).sum().item()))
        gm_sq.append(float((g_m * g_m).sum().item()))
        gn_sum += g_n
        gm_sum += g_m
    tr_var_n = float(np.mean(gn_sq)) - float(((gn_sum / n_var) ** 2).sum().item())
    tr_var_m = float(np.mean(gm_sq)) - float(((gm_sum / n_var) ** 2).sum().item())
    grad_var_ratio = tr_var_n / max(tr_var_m, 1e-12)

    spurious_clips: list[float] = []
    total_clips: list[float] = []
    ent0_hist: list[float] = []
    ent1_hist: list[float] = []

    for _upd in range(n_updates):
        obs, r0, r1 = sample_batch(batch_size)
        with torch.no_grad():
            l0_old, l1_old, v_old = policy(obs)
            logp0_all_old = F.log_softmax(l0_old, dim=-1)
            logp1_all_old = F.log_softmax(l1_old, dim=-1)
            a0 = torch.multinomial(logp0_all_old.exp(), 1).squeeze(1)
            a1 = torch.multinomial(logp1_all_old.exp(), 1).squeeze(1)
            active = base_active[a0]
            use_r1 = active * (a0 != 1).float()
            noise = torch.randn(batch_size, generator=env_gen) * reward_noise
            rewards = (
                r0.gather(1, a0.unsqueeze(1)).squeeze(1)
                + use_r1 * r1.gather(1, a1.unsqueeze(1)).squeeze(1)
                + noise
            )
            adv = rewards - v_old
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            lp0_old = logp0_all_old.gather(1, a0.unsqueeze(1)).squeeze(1)
            lp1_old = logp1_all_old.gather(1, a1.unsqueeze(1)).squeeze(1)
            if method == "naive_multidiscrete":
                lp_old = lp0_old + lp1_old
            else:
                lp_old = lp0_old + active * lp1_old

        inds = np.arange(batch_size)
        for _ep in range(update_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb = torch.as_tensor(inds[start : start + minibatch_size])
                l0, l1, v = policy(obs[mb])
                logp0_all = F.log_softmax(l0, dim=-1)
                logp1_all = F.log_softmax(l1, dim=-1)
                p0_mb = logp0_all.exp()
                p1_mb = logp1_all.exp()
                lp0 = logp0_all.gather(1, a0[mb].unsqueeze(1)).squeeze(1)
                lp1 = logp1_all.gather(1, a1[mb].unsqueeze(1)).squeeze(1)
                ent0 = -(p0_mb * logp0_all).sum(dim=-1)
                ent1 = -(p1_mb * logp1_all).sum(dim=-1)
                act_mb = active[mb]

                if method == "naive_multidiscrete":
                    lp_new = lp0 + lp1
                    ent = ent0 + ent1
                elif method == "flattened_quotient":
                    lp_new = lp0 + act_mb * lp1
                    p_act_state = (p0_mb * base_active.unsqueeze(0)).sum(dim=-1)
                    ent = ent0 + p_act_state * ent1
                elif method == "inert_masked":
                    lp_new = lp0 + act_mb * lp1
                    ent = ent0 + act_mb * ent1
                else:
                    raise ValueError(f"Unknown E1a method: {method}")

                ratio = (lp_new - lp_old[mb]).exp()
                ratio0 = (lp0 - lp0_old[mb]).exp()
                with torch.no_grad():
                    clipped = (ratio - 1.0).abs() > clip_coef
                    clipped0 = (ratio0 - 1.0).abs() > clip_coef
                    inert_mask = act_mb < 0.5
                    total_clips.append(float(clipped.float().mean().item()))
                    if bool(inert_mask.any()):
                        spur = clipped & (~clipped0) & inert_mask
                        spurious_clips.append(
                            float(spur.float().sum().item())
                            / float(inert_mask.float().sum().item())
                        )

                adv_mb = adv[mb]
                pg1 = -adv_mb * ratio
                pg2 = -adv_mb * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((v - rewards[mb]) ** 2).mean()
                loss = pg_loss - ent_coef * ent.mean() + 0.5 * v_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

                if _upd >= n_updates - 10:
                    ent0_hist.append(float(ent0.mean().item()))
                    ent1_hist.append(float(ent1.mean().item()))

    # Evaluate final regret and multiplicity logit bias on fresh held-out states
    eval_obs, eval_r0, eval_r1 = sample_batch(2048)
    with torch.no_grad():
        l0_e, l1_e, _ = policy(eval_obs)
        p0_e = torch.softmax(l0_e, dim=-1)
        p1_e = torch.softmax(l1_e, dim=-1)
        # Expected reward of every (a0, a1) under policy's head 1
        exp_r1 = (p1_e * eval_r1).sum(dim=-1, keepdim=True)  # (N, 1)
        use_r1_vec = base_active.clone()
        use_r1_vec[1] = 0.0  # probe pair (0, 1) has zero r1 so exact reward tie!
        exp_q_pi = eval_r0 + use_r1_vec.unsqueeze(0) * exp_r1
        # True optimal reward per state
        best_r1 = eval_r1.max(dim=-1, keepdim=True).values
        opt_q = eval_r0 + use_r1_vec.unsqueeze(0) * best_r1
        opt_val = opt_q.max(dim=-1).values
        pi_val = (p0_e * exp_q_pi).sum(dim=-1)
        final_regret = float((opt_val - pi_val).mean().item())
        # Multiplicity logit bias on the reward-tied probe pair (action 1 active vs action 0 inert):
        # Under flattened_quotient, theoretical bias is +H(pi_1) ≈ +log(4) ≈ +1.386!
        active_logit_bias = float((l0_e[:, 1] - l0_e[:, 0]).mean().item())

    return E1aResult(
        method=method,
        p_inert=p_inert,
        seed=seed,
        final_regret=final_regret,
        active_logit_bias=active_logit_bias,
        spurious_inert_clip_frac=float(np.mean(spurious_clips)) if spurious_clips else 0.0,
        total_clip_frac=float(np.mean(total_clips)) if total_clips else 0.0,
        grad_var_trace_ratio_init=grad_var_ratio,
        mean_ent0=float(np.mean(ent0_hist)),
        mean_ent1=float(np.mean(ent1_hist)),
    )


# ---------------------------------------------------------------------------
# E1b: Heavy-Tailed Combinatorial Afterstate Sweep (Theorem 2.1 & 2.2)
# ---------------------------------------------------------------------------


class _FlatActionQNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.SiLU(),
        )
        self.head = layer_init(nn.Linear(hidden, n_actions), std=0.01)

    def forward(
        self, obs: torch.Tensor, static_feat: torch.Tensor, dyn_feat: torch.Tensor
    ) -> torch.Tensor:
        del static_feat, dyn_feat
        return self.head(self.trunk(obs))


class _HybridAfterstateQNet(nn.Module):
    """Mirrors ActionConditionedHead (networks.py:624-727) with optional direct_head."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        static_dim: int,
        dyn_dim: int,
        hidden: int = 64,
        act_dim: int = 16,
        use_direct: bool = True,
    ) -> None:
        super().__init__()
        self.use_direct = use_direct
        self.trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.SiLU(),
        )
        self.static_proj = layer_init(nn.Linear(static_dim, act_dim))
        self.dyn_proj = layer_init(nn.Linear(dyn_dim, act_dim, bias=False))
        self.act_out = layer_init(nn.Linear(act_dim, act_dim))
        self.state_film = layer_init(nn.Linear(hidden, act_dim * 2), std=0.5)
        self.score_out = layer_init(nn.Linear(act_dim, 1), std=0.01)
        self.direct_head = (
            layer_init(nn.Linear(hidden, n_actions), std=0.01) if use_direct else None
        )

    def forward(
        self, obs: torch.Tensor, static_feat: torch.Tensor, dyn_feat: torch.Tensor
    ) -> torch.Tensor:
        h = self.trunk(obs)
        h_act = F.silu(
            self.static_proj(static_feat).unsqueeze(0) + self.dyn_proj(dyn_feat)
        )
        act_emb = self.act_out(h_act)
        gate, bias = self.state_film(h).chunk(2, dim=-1)
        fused = F.silu(act_emb * (1.0 + gate.unsqueeze(1)) + bias.unsqueeze(1))
        out = self.score_out(fused).squeeze(-1)
        if self.direct_head is not None:
            out = out + self.direct_head(h)
        return out


@dataclass(frozen=True)
class E1bResult:
    method: str
    zipf_gamma: float
    seed: int
    overall_mse: float
    rare_q_mse: float
    common_q_mse: float
    greedy_regret: float
    rare_visit_frac: float


def _run_e1b_trial(
    *,
    method: str,
    zipf_gamma: float,
    seed: int,
    n_ranks: int = 12,
    pub_dim: int = 8,
    n_actions: int = 64,
    n_train: int = 4096,
    n_eval: int = 1024,
    n_epochs: int = 25,
    batch_size: int = 256,
    hidden: int = 64,
    act_dim: int = 16,
    residual_scale: float = 0.25,
    obs_noise: float = 0.15,
    lr: float = 3e-3,
) -> E1bResult:
    """Run one controlled heavy-tailed afterstate Q-regression trial."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    env_gen = torch.Generator().manual_seed(20_000 + seed)
    # Build combinatorial catalog: each action consumes 1-3 cards from n_ranks
    act_need = torch.zeros(n_actions, n_ranks)
    for a in range(n_actions):
        r0 = a % n_ranks
        kind = a // n_ranks
        if kind == 0:
            act_need[a, r0] = 1.0
        elif kind == 1:
            act_need[a, r0] = 2.0
        elif kind == 2:
            act_need[a, r0] = 1.0
            act_need[a, (r0 + 1) % n_ranks] = 1.0
            act_need[a, (r0 + 2) % n_ranks] = 1.0
        elif kind == 3:
            act_need[a, r0] = 3.0
        else:
            act_need[a, r0] = 1.0
            act_need[a, (r0 + 2) % n_ranks] = 1.0

    # Static combo descriptor xi(a): need + size + combo strength proxy
    act_size = act_need.sum(dim=-1, keepdim=True)
    act_strength = (
        (act_need * torch.linspace(0.1, 1.0, n_ranks).unsqueeze(0)).sum(
            dim=-1, keepdim=True
        )
        / act_size.clamp(min=1.0)
    )
    static_feat = torch.cat([act_need * 0.25, act_size / 3.0, act_strength], dim=-1)
    static_dim = static_feat.shape[-1]

    # True nonlinear afterstate Q-value + full-rank action-specific residual
    w_res_val = torch.randn(n_ranks, generator=env_gen) / math.sqrt(n_ranks)
    w_res_quad = torch.randn(n_ranks, generator=env_gen) / math.sqrt(n_ranks)
    w_pub_int = torch.randn(pub_dim, n_ranks, generator=env_gen) / math.sqrt(
        pub_dim * n_ranks
    )
    w_xi = torch.randn(static_dim, generator=env_gen) / math.sqrt(static_dim)
    # Full-rank action-specific residual (cannot be captured by low-rank afterstate alone)
    obs_dim = n_ranks + pub_dim
    w_direct_true = torch.randn(obs_dim, n_actions, generator=env_gen) / math.sqrt(
        obs_dim
    )

    # Zipf action-sampling probabilities controlling heavy-tailed rarity
    ranks_idx = torch.arange(1, n_actions + 1, dtype=torch.float32)
    zipf_probs = ranks_idx.pow(-zipf_gamma)
    zipf_probs = zipf_probs / zipf_probs.sum()

    def build_dataset(
        n: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Hand rank counts in {0..4}, public context ~ N(0, 1)
        hand = torch.randint(0, 4, (n, n_ranks), generator=env_gen).float()
        pub = torch.randn(n, pub_dim, generator=env_gen)
        obs = torch.cat([hand * 0.25, pub], dim=-1)

        # Deterministic post-play residual hand across all M actions simultaneously
        res_counts = (hand.unsqueeze(1) - act_need.unsqueeze(0)).clamp(min=0.0)
        cards_left = res_counts.sum(dim=-1, keepdim=True) / 12.0
        empties = (res_counts.sum(dim=-1, keepdim=True) <= 0.5).float()
        pairs_after = (res_counts >= 1.5).float().sum(dim=-1, keepdim=True) / 4.0
        dyn_feat = torch.cat(
            [res_counts * 0.25, cards_left, empties, pairs_after], dim=-1
        )  # (n, M, n_ranks + 3)

        # Ground-truth Q*(o, a)
        pub_mod = pub @ w_pub_int  # (n, n_ranks)
        after_q = (
            (res_counts * 0.25) @ w_res_val
            + 0.4 * ((res_counts >= 1.5).float() @ w_res_quad)
            + 0.5 * ((res_counts * 0.25) * pub_mod.unsqueeze(1)).sum(dim=-1)
            + 0.8 * empties.squeeze(-1)
            + 0.5 * (static_feat @ w_xi).unsqueeze(0)
        )
        direct_q = obs @ w_direct_true
        true_q = after_q + residual_scale * direct_q
        return obs, dyn_feat, true_q

    train_obs, train_dyn, train_q = build_dataset(n_train)
    eval_obs, eval_dyn, eval_q = build_dataset(n_eval)

    # Sample one taken action per training transition from Zipf(gamma)
    train_actions = torch.multinomial(
        zipf_probs, num_samples=n_train, replacement=True, generator=env_gen
    )
    train_targets = (
        train_q.gather(1, train_actions.unsqueeze(1)).squeeze(1)
        + torch.randn(n_train, generator=env_gen) * obs_noise
    )

    q_cut = n_actions // 4
    common_slice = slice(0, q_cut)  # top quartile most frequent
    rare_slice = slice(n_actions - q_cut, n_actions)  # bottom quartile rarest
    rare_visit_frac = float(
        (train_actions >= (n_actions - q_cut)).float().mean().item()
    )

    dyn_dim = train_dyn.shape[-1]
    if method == "flat":
        model: nn.Module = _FlatActionQNet(obs_dim, n_actions, hidden=hidden)
    elif method == "lowrank_afterstate":
        model = _HybridAfterstateQNet(
            obs_dim,
            n_actions,
            static_dim,
            dyn_dim,
            hidden=hidden,
            act_dim=act_dim,
            use_direct=False,
        )
    elif method == "hybrid_actcond":
        model = _HybridAfterstateQNet(
            obs_dim,
            n_actions,
            static_dim,
            dyn_dim,
            hidden=hidden,
            act_dim=act_dim,
            use_direct=True,
        )
    else:
        raise ValueError(f"Unknown E1b method: {method}")

    # Weight decay lightly regularizes direct_head toward 0 on unseen rare actions
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    inds = np.arange(n_train)
    for _ep in range(n_epochs):
        np.random.shuffle(inds)
        for start in range(0, n_train, batch_size):
            mb = torch.as_tensor(inds[start : start + batch_size])
            preds = model(train_obs[mb], static_feat, train_dyn[mb])
            pred_a = preds.gather(1, train_actions[mb].unsqueeze(1)).squeeze(1)
            loss = F.mse_loss(pred_a, train_targets[mb])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        eval_pred = model(eval_obs, static_feat, eval_dyn)
        sq_err = (eval_pred - eval_q) ** 2
        overall_mse = float(sq_err.mean().item())
        rare_q_mse = float(sq_err[:, rare_slice].mean().item())
        common_q_mse = float(sq_err[:, common_slice].mean().item())
        chosen = eval_pred.argmax(dim=-1)
        best_q = eval_q.max(dim=-1).values
        chosen_q = eval_q.gather(1, chosen.unsqueeze(1)).squeeze(1)
        greedy_regret = float((best_q - chosen_q).mean().item())

    return E1bResult(
        method=method,
        zipf_gamma=zipf_gamma,
        seed=seed,
        overall_mse=overall_mse,
        rare_q_mse=rare_q_mse,
        common_q_mse=common_q_mse,
        greedy_regret=greedy_regret,
        rare_visit_frac=rare_visit_frac,
    )


# ---------------------------------------------------------------------------
# Aggregation & CLI
# ---------------------------------------------------------------------------


def _agg_stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    se = sd / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return {"mean": mean, "sd": sd, "se": se, "ci95_half": 1.96 * se}


def _e1a_worker(kwargs: dict[str, Any]) -> E1aResult:
    torch.set_num_threads(1)
    return _run_e1a_trial(**kwargs)


def _e1b_worker(kwargs: dict[str, Any]) -> E1bResult:
    torch.set_num_threads(1)
    return _run_e1b_trial(**kwargs)


def run_suite(
    *,
    seeds: list[int],
    p_inerts: list[float],
    gammas: list[float],
    e1a_updates: int = 120,
    e1b_epochs: int = 35,
    workers: int = 1,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Exact Theorem 1.1 population identity verification
    exact_identity = verify_theorem1_exact_identity(seed=0)

    # 2. E1a sweep
    e1a_methods = ("naive_multidiscrete", "flattened_quotient", "inert_masked")
    e1a_jobs = [
        {
            "method": method,
            "p_inert": p_inert,
            "seed": s,
            "n_updates": e1a_updates,
        }
        for p_inert in p_inerts
        for method in e1a_methods
        for s in seeds
    ]
    e1b_methods = ("flat", "lowrank_afterstate", "hybrid_actcond")
    e1b_jobs = [
        {
            "method": method,
            "zipf_gamma": gamma,
            "seed": s,
            "n_epochs": e1b_epochs,
        }
        for gamma in gammas
        for method in e1b_methods
        for s in seeds
    ]

    if workers > 1:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            e1a_rows = list(ex.map(_e1a_worker, e1a_jobs))
            e1b_rows = list(ex.map(_e1b_worker, e1b_jobs))
    else:
        e1a_rows = [_run_e1a_trial(**job) for job in e1a_jobs]
        e1b_rows = [_run_e1b_trial(**job) for job in e1b_jobs]

    e1a_summary: dict[str, Any] = {}
    for p_inert in p_inerts:
        key = f"{p_inert:.2f}"
        e1a_summary[key] = {}
        for method in e1a_methods:
            sub = [
                r
                for r in e1a_rows
                if r.method == method and abs(r.p_inert - p_inert) < 1e-9
            ]
            e1a_summary[key][method] = {
                "final_regret": _agg_stats([r.final_regret for r in sub]),
                "active_logit_bias": _agg_stats([r.active_logit_bias for r in sub]),
                "spurious_inert_clip_frac": _agg_stats(
                    [r.spurious_inert_clip_frac for r in sub]
                ),
                "total_clip_frac": _agg_stats([r.total_clip_frac for r in sub]),
                "grad_var_trace_ratio_init": _agg_stats(
                    [r.grad_var_trace_ratio_init for r in sub]
                ),
            }

    # 3. E1b sweep summary
    e1b_summary: dict[str, Any] = {}
    for gamma in gammas:
        key = f"{gamma:.2f}"
        e1b_summary[key] = {}
        for method in e1b_methods:
            sub = [
                r
                for r in e1b_rows
                if r.method == method and abs(r.zipf_gamma - gamma) < 1e-9
            ]
            e1b_summary[key][method] = {
                "overall_mse": _agg_stats([r.overall_mse for r in sub]),
                "rare_q_mse": _agg_stats([r.rare_q_mse for r in sub]),
                "common_q_mse": _agg_stats([r.common_q_mse for r in sub]),
                "greedy_regret": _agg_stats([r.greedy_regret for r in sub]),
                "rare_visit_frac": _agg_stats([r.rare_visit_frac for r in sub]),
            }

    elapsed = time.perf_counter() - t0
    doc: dict[str, Any] = {
        "meta": {
            "seeds": seeds,
            "p_inerts": p_inerts,
            "gammas": gammas,
            "e1a_updates": e1a_updates,
            "e1b_epochs": e1b_epochs,
            "elapsed_seconds": elapsed,
        },
        "theorem1_exact_identity": exact_identity,
        "e1a_summary": e1a_summary,
        "e1b_summary": e1b_summary,
        "e1a_rows": [asdict(r) for r in e1a_rows],
        "e1b_rows": [asdict(r) for r in e1b_rows],
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(
            json.dumps(doc, indent=2) + "\n", encoding="utf-8"
        )
        _write_csv(out_dir / "e1a_trials.csv", [asdict(r) for r in e1a_rows])
        _write_csv(out_dir / "e1b_trials.csv", [asdict(r) for r in e1b_rows])
        (out_dir / "REPORT.md").write_text(format_markdown_report(doc), encoding="utf-8")

    return doc


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def format_markdown_report(doc: dict[str, Any]) -> str:
    ex = doc["theorem1_exact_identity"]
    lines = [
        "# Experiment E1: Controlled Synthetic Verification of Theorems 1 & 2",
        "",
        f"- Seeds: `{doc['meta']['seeds']}` | Wall time: `{doc['meta']['elapsed_seconds']:.1f}s`",
        "",
        "## 1. Theorem 1.1 Exact Population Covariance Identity (float64)",
        "",
        f"- `max |E[g_naive] - E[g_mask]|` = `{ex['max_mean_diff']:.3e}`",
        f"- `min eig(Cov_naive - Cov_mask)` = `{ex['min_eig_cov_diff']:.3e}` (PSD)",
        f"- `Tr(Cov_naive - Cov_mask)` = `{ex['trace_cov_naive'] - ex['trace_cov_mask']:.10f}` vs. `E[(1-I) A^2 Tr(F_1)]` = `{ex['rhs_fisher_trace']:.10f}` (abs err `{ex['trace_identity_abs_err']:.3e}`)",
        "",
        "## 2. E1a: Inert Sub-Action PPO Sweep (`MultiDiscrete([32, 4])`)",
        "",
        "| `1 - p_active` | Method | Final Regret (mean±SE) | Active Logit Bias | Spurious Inert Clip | Init Grad Var Ratio |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for p_key, methods in doc["e1a_summary"].items():
        for m, st in methods.items():
            lines.append(
                f"| {p_key} | `{m}` | "
                f"{st['final_regret']['mean']:.4f} ± {st['final_regret']['se']:.4f} | "
                f"{st['active_logit_bias']['mean']:+.3f} ± {st['active_logit_bias']['se']:.3f} | "
                f"{st['spurious_inert_clip_frac']['mean']:.4f} | "
                f"{st['grad_var_trace_ratio_init']['mean']:.2f}x |"
            )

    lines.extend(
        [
            "",
            "## 3. E1b: Heavy-Tailed Combinatorial Afterstate Sweep (`M = 64`)",
            "",
            "| Zipf `gamma` | Rare Visit % | Method | Overall MSE | Rare-Quartile MSE | Common-Quartile MSE | Greedy Regret |",
            "|---:|---:|---|---:|---:|---:|---:|",
        ]
    )
    for g_key, methods in doc["e1b_summary"].items():
        for m, st in methods.items():
            lines.append(
                f"| {g_key} | {100.0 * st['rare_visit_frac']['mean']:.2f}% | `{m}` | "
                f"{st['overall_mse']['mean']:.4f} ± {st['overall_mse']['se']:.4f} | "
                f"{st['rare_q_mse']['mean']:.4f} ± {st['rare_q_mse']['se']:.4f} | "
                f"{st['common_q_mse']['mean']:.4f} ± {st['common_q_mse']['se']:.4f} | "
                f"{st['greedy_regret']['mean']:.4f} ± {st['greedy_regret']['se']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/paper/e1_synthetic"),
        help="output directory for summary.json, CSVs, and REPORT.md",
    )
    p.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4,5,6,7,8,9",
        help="comma-separated RNG seeds (default 10 seeds: 0..9)",
    )
    p.add_argument(
        "--p-inerts",
        type=str,
        default="0.0,0.25,0.50,0.75,0.90,0.95",
        help="comma-separated inert fractions for E1a",
    )
    p.add_argument(
        "--gammas",
        type=str,
        default="0.0,0.8,1.4",
        help="comma-separated Zipf skew exponents for E1b",
    )
    p.add_argument("--e1a-updates", type=int, default=80)
    p.add_argument("--e1b-epochs", type=int, default=25)
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of parallel CPU worker processes (default 1; keep <=4 on 15GB RAM)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    torch.set_num_threads(1)
    args = parse_args(argv)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    p_inerts = [float(x) for x in args.p_inerts.split(",") if x.strip()]
    gammas = [float(x) for x in args.gammas.split(",") if x.strip()]
    doc = run_suite(
        seeds=seeds,
        p_inerts=p_inerts,
        gammas=gammas,
        e1a_updates=args.e1a_updates,
        e1b_epochs=args.e1b_epochs,
        workers=args.workers,
        out_dir=args.out,
    )
    print(format_markdown_report(doc))
    print(f"Saved artifacts to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
