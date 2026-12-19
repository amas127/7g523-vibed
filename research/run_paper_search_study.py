"""Experiment E3: Phase-Transition Search Scaling & Exact Endgame Audit (Theorem 3).

Evaluates the three empirical predictions of Theorem 3 on `revision 3`
(`rules_id = 2e36dbea44893696`) using the C99 bitboard search backend
(`_fastmcts.c` / `seven523.mcts`):

* **E3c (Theorem 3.1 — Exact Empty-Draw Minimax Audit):**
  Samples `N` i.i.d. non-forced `draw_count == 0` states (1 per game) and
  measures exact alpha-beta solve rate, latency, node counts, and exact
  score-point regret / outcome-flip rates for Raw Policy, Truncated Rollout
  (`endgame=0`), Full Rollout (`endgame=0`), and Exact Minimax (`endgame=1`).
* **E3_crn (Theorem 3.2 — Direct CRN Pairwise Variance Measurement):**
  Samples mid-game states (`draw_count > 0`) and compares pairwise candidate
  difference variance `Var(Q_hat(a) - Q_hat(a'))` under paired worlds (CRN)
  versus independent worlds against the theoretical `1 / (1 - rho)` ratio.
* **E3a (Theorem 3.3 — Diminishing Search Gain Curve):**
  Runs paired seat-swapped CRN duels (`Search` vs. `Raw`) across 5 base
  policy strengths spanning 180+ probit-mu (`lvl1`, `lvl3`, `lvl4`,
  `bres221_9M`, `F1_40m`).
* **E3b (Theorem 3.2 & 3.3 — Horizon, Strategy-Fusion, & Endgame Elo Ablations):**
  Sweeps truncation horizon `H in {1_imm, 1_turn, 3, 5, 7, full}`, compares
  per-world determinized MCTS vs. shared-root IS-MCTS vs. root-committed
  rollout, and measures direct `endgame=1` vs. `endgame=0` H2H Elo.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from seven523.actions import legal_ids
from seven523.duel import combine_duel_seeds, paired_duel_stats, plan_duel_schedule
from seven523.elo import PlayedGame
from seven523.game import Game, GameState
from seven523.ladder import Entrant
from seven523.match import Match
from seven523.mcts import (
    NUM_ACTIONS,
    OBS_DIM,
    ISMCTSConfig,
    ISMCTSPolicy,
    extract_public_root,
    load_mcts_lib,
)
from seven523.networks import NeuralPolicy, load_agent
from seven523.rules import DEFAULT_RULES, RULES_REVISION, rules_id


@dataclass(frozen=True)
class LadderModel:
    model_id: str
    ckpt_path: str
    published_mu: float
    terminal_mode: str  # "margin" for [-1,1] critics, "arcsin" for [-2,2] jump critics
    value_scale: float
    leaf_bias: float


LADDER_MODELS: tuple[LadderModel, ...] = (
    LadderModel(
        model_id="lvl1",
        ckpt_path="runs/t17early2k__1__1790439615/agent.pt",
        published_mu=81.64,
        terminal_mode="margin",
        value_scale=1.0,
        leaf_bias=0.0,
    ),
    LadderModel(
        model_id="lvl3",
        ckpt_path="runs/t17pool__1__1790439615/snapshots/checkpoint_step65536.pt",
        published_mu=121.96,
        terminal_mode="margin",
        value_scale=1.0,
        leaf_bias=0.0,
    ),
    LadderModel(
        model_id="lvl4",
        ckpt_path="runs/t17long__1__1790439615/snapshots/checkpoint_step1024000.pt",
        published_mu=169.13,
        terminal_mode="margin",
        value_scale=1.0,
        leaf_bias=0.0,
    ),
    LadderModel(
        model_id="bres221_9M",
        ckpt_path="runs/bres/cont/selected/bres221_cont10m_9M.pt",
        published_mu=197.93,
        terminal_mode="margin",
        value_scale=1.0,
        leaf_bias=0.0,
    ),
    LadderModel(
        model_id="F1_40m",
        ckpt_path="runs/innov_exp/F1_actcond_h512_40m__1__1797328958/agent.pt",
        published_mu=265.35,
        terminal_mode="arcsin",
        value_scale=2.0,
        leaf_bias=0.09,
    ),
)

MODEL_BY_ID: dict[str, LadderModel] = {m.model_id: m for m in LADDER_MODELS}


def _reseed_policy(policy: Any, seed: int) -> None:
    if hasattr(policy, "reseed"):
        policy.reseed(seed)
    elif hasattr(policy, "rng") and isinstance(policy.rng, random.Random):
        policy.rng.seed(seed)


def run_paired_duel_inprocess(
    left_id: str,
    left_policy: Any,
    right_id: str,
    right_policy: Any,
    *,
    deal_seeds: list[int],
    pairs: int,
    bootstrap: int = 4000,
) -> dict[str, Any]:
    """Run paired seat-swapped CRN duels directly in-process (optimal for GPU search)."""
    t0 = time.perf_counter()
    per_seed_stats: list[dict[str, Any]] = []
    left_ent = Entrant(left_id, "random")
    right_ent = Entrant(right_id, "random")
    for ds in deal_seeds:
        schedule = plan_duel_schedule(left_ent, right_ent, pairs=pairs, seed=ds)
        games: list[PlayedGame] = []
        for idx, sg in enumerate(schedule):
            seats = sg.seats
            p0 = left_policy if seats[0] == left_id else right_policy
            p1 = left_policy if seats[1] == left_id else right_policy
            # Deterministic per-game seed for stochastic world sampling
            _reseed_policy(p0, (sg.seed * 131 + idx * 7 + 1) & 0xFFFF_FFFF)
            _reseed_policy(p1, (sg.seed * 131 + idx * 7 + 2) & 0xFFFF_FFFF)
            final = Match(DEFAULT_RULES, [p0, p1], rng=random.Random(sg.seed)).run_to_end()
            games.append(PlayedGame(seed=sg.seed, seats=seats, scores=final.scores))
        stats = paired_duel_stats(
            games,
            left_id=left_id,
            right_id=right_id,
            bootstrap=bootstrap,
            rng=random.Random(ds),
        )
        per_seed_stats.append(stats)

    dt = time.perf_counter() - t0
    if len(per_seed_stats) >= 2:
        out = combine_duel_seeds(per_seed_stats, seeds=deal_seeds)
    else:
        out = per_seed_stats[0]
    out["wall_seconds"] = round(dt, 2)
    if hasattr(left_policy, "stats"):
        out["left_search_stats"] = dict(left_policy.stats)
    return out


# ---------------------------------------------------------------------------
# E3c: i.i.d. Empty-Draw (draw_count == 0) Exact Minimax Regret Audit
# ---------------------------------------------------------------------------


def _solve_exact_margin(
    lib: ctypes.CDLL,
    sess: int,
    game: Game,
    state: GameState,
    *,
    node_budget: int = 2_000_000,
    clear_tt: int = 1,
) -> tuple[bool, int, int, int, int]:
    """Solve `state` (with `draw_count == 0`) for exact point margin `own - opp`.

    Returns ``(solved, best_tpl, best_suit, best_val, nodes)``.
    """
    if state.done:
        s0, s1 = state.scores
        val = (s0 - s1) if state.current == 0 else (s1 - s0)
        return True, -1, -1, int(val), 0

    view = game.view(state, state.current)
    pr = extract_public_root(view, DEFAULT_RULES)
    best_tpl = ctypes.c_int32(-1)
    best_suit = ctypes.c_int32(-1)
    best_val = ctypes.c_int32(0)
    nodes = ctypes.c_uint64(0)
    rc = lib.mcts_solve_endgame(
        sess,
        pr["own_hand"], pr["played_bits"], pr["trick_bits"],
        pr["rev0"], pr["rev1"],
        pr["score0"], pr["score1"],
        pr["opp_count"], pr["trick_points"],
        pr["root_seat"], pr["last_player"],
        pr["inc_kind"], pr["inc_family"], pr["inc_tier"],
        pr["inc_size"], pr["inc_top_rank"], pr["inc_top_suit"],
        pr["empty_len"], pr["empty0"], pr["empty1"],
        0,  # margin mode: exact own - opp point differential in [-100, +100]
        int(node_budget),
        int(clear_tt),
        ctypes.byref(best_tpl),
        ctypes.byref(best_suit),
        ctypes.byref(best_val),
        ctypes.byref(nodes),
    )
    return (
        rc == 1 and best_tpl.value >= 0,
        int(best_tpl.value),
        int(best_suit.value),
        int(best_val.value),
        int(nodes.value),
    )


def _exact_action_value(
    lib: ctypes.CDLL,
    sess: int,
    game: Game,
    state: GameState,
    action: tuple[int, int | None],
    *,
    node_budget: int = 2_000_000,
) -> tuple[bool, int]:
    """Exact minimax value for `state.current` after playing `action`."""
    root_seat = state.current
    tpl, suit = action
    next_state, _ = game.step(state, tpl, suit)
    if next_state.done:
        s0, s1 = next_state.scores
        return True, int((s0 - s1) if root_seat == 0 else (s1 - s0))
    # Handle single-legal-move child explicitly since mcts_solve_endgame returns
    # best_val=0 on forced 1-move shortcuts; step forced moves cleanly.
    cur = next_state
    while not cur.done:
        v = game.view(cur, cur.current)
        lids = legal_ids(v.mask)
        if len(lids) != 1:
            break
        cur, _ = game.step(cur, lids[0], None)
    if cur.done:
        s0, s1 = cur.scores
        return True, int((s0 - s1) if root_seat == 0 else (s1 - s0))

    solved, _, _, val, _ = _solve_exact_margin(
        lib, sess, game, cur, node_budget=node_budget, clear_tt=0
    )
    if not solved:
        return False, 0
    signed = val if cur.current == root_seat else -val
    return True, int(signed)


def _outcome_sign(margin: int) -> int:
    return 1 if margin > 0 else (-1 if margin < 0 else 0)


def run_endgame_audit(
    model: LadderModel,
    *,
    n_states: int = 500,
    seed: int = 7000,
    device: str = "cuda",
    node_budget: int = 2_000_000,
) -> dict[str, Any]:
    """E3c: i.i.d. empty-draw exact minimax audit across `n_states` distinct games."""
    agent, _ = load_agent(model.ckpt_path, device=device)
    agent.eval()
    raw_pol = NeuralPolicy(agent, DEFAULT_RULES, device=device, sample=False)
    pol_t3 = ISMCTSPolicy(
        agent,
        config=ISMCTSConfig(
            search_mode="rollout",
            num_worlds=128,
            trunc_ply=3,
            max_candidates=6,
            opp_branch_mode=2,
            opp_branch_thresh=0.15,
            prior_weight=0.04,
            leaf_bias=model.leaf_bias,
            value_scale=model.value_scale,
            terminal_mode=model.terminal_mode,
            use_endgame=False,
        ),
        device=device,
        seed=seed,
    )
    pol_full = ISMCTSPolicy(
        agent,
        config=ISMCTSConfig(
            search_mode="rollout",
            num_worlds=32,
            trunc_ply=64,
            max_rollout_ply=64,
            max_candidates=6,
            opp_branch_mode=0,
            prior_weight=0.0,
            leaf_bias=model.leaf_bias,
            value_scale=model.value_scale,
            terminal_mode=model.terminal_mode,
            use_endgame=False,
        ),
        device=device,
        seed=seed + 1,
    )
    pol_eg = ISMCTSPolicy(
        agent,
        config=ISMCTSConfig(
            search_mode="rollout",
            num_worlds=1,
            use_endgame=True,
            endgame_mode="margin",
            endgame_node_budget=node_budget,
        ),
        device=device,
        seed=seed + 2,
    )

    lib = load_mcts_lib()
    assert lib is not None, "_fastmcts library failed to load"
    sess = lib.mcts_create(ctypes.c_uint64(1))
    game = Game(DEFAULT_RULES)
    rng = random.Random(seed)

    # 1. Sample n_states i.i.d. non-forced draw_count==0 states (at most 1 per game)
    sampled_states: list[GameState] = []
    game_idx = 0
    while len(sampled_states) < n_states:
        g_rng = random.Random(seed * 1000 + game_idx)
        game_idx += 1
        st = game.new(g_rng)
        cands: list[GameState] = []
        while not st.done:
            v = game.view(st, st.current)
            lids = legal_ids(v.mask)
            if len(st.draw_pile) == 0 and len(lids) >= 2:
                cands.append(st)
            a_tpl, a_suit = raw_pol.act(v)
            st, _ = game.step(st, a_tpl, a_suit)
        if cands:
            sampled_states.append(rng.choice(cands))

    # 2. Solve every state exactly and score all 4 policies
    arms = {
        "raw": raw_pol,
        "rollout_t3_no_eg": pol_t3,
        "rollout_full_no_eg": pol_full,
        "exact_minimax": pol_eg,
    }
    regrets: dict[str, list[int]] = {k: [] for k in arms}
    outcome_flips: dict[str, int] = {k: 0 for k in arms}
    win_to_nonwin: dict[str, int] = {k: 0 for k in arms}
    suboptimal_cnt: dict[str, int] = {k: 0 for k in arms}
    solve_times_ms: list[float] = []
    solve_nodes: list[int] = []
    n_solved = 0
    n_aborted = 0

    try:
        for idx, st in enumerate(sampled_states):
            t0 = time.perf_counter()
            solved, best_tpl, best_suit, v_star, nodes = _solve_exact_margin(
                lib, sess, game, st, node_budget=node_budget, clear_tt=1
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            solve_times_ms.append(dt_ms)
            solve_nodes.append(nodes)
            if not solved:
                n_aborted += 1
                continue
            # Double-check exact root value via child evaluation on best move
            ok_star, v_star_check = _exact_action_value(
                lib,
                sess,
                game,
                st,
                (best_tpl, None if best_suit < 0 else best_suit),
                node_budget=node_budget,
            )
            if not ok_star:
                n_aborted += 1
                continue
            v_opt = max(v_star, v_star_check)
            n_solved += 1
            view = game.view(st, st.current)
            opt_sign = _outcome_sign(v_opt)

            for name, pol in arms.items():
                _reseed_policy(pol, seed + idx * 17 + 3)
                act = pol.act(view)
                ok_a, q_a = _exact_action_value(
                    lib, sess, game, st, act, node_budget=node_budget
                )
                if not ok_a:
                    continue
                reg = max(0, v_opt - q_a)
                regrets[name].append(reg)
                if reg > 0:
                    suboptimal_cnt[name] += 1
                a_sign = _outcome_sign(q_a)
                if a_sign < opt_sign:
                    outcome_flips[name] += 1
                    if opt_sign == 1:
                        win_to_nonwin[name] += 1
    finally:
        lib.mcts_free(sess)
        pol_t3.close()
        pol_full.close()
        pol_eg.close()

    arm_summary: dict[str, Any] = {}
    for name in arms:
        arr = np.asarray(regrets[name], dtype=np.float64)
        n_eval = len(arr)
        arm_summary[name] = {
            "n_eval": n_eval,
            "suboptimal_count": suboptimal_cnt[name],
            "suboptimal_rate": suboptimal_cnt[name] / max(n_eval, 1),
            "mean_regret_pts": float(arr.mean()) if n_eval else 0.0,
            "se_regret_pts": float(arr.std(ddof=1) / math.sqrt(n_eval)) if n_eval > 1 else 0.0,
            "total_regret_pts": float(arr.sum()) if n_eval else 0.0,
            "max_regret_pts": float(arr.max()) if n_eval else 0.0,
            "outcome_flips": outcome_flips[name],
            "outcome_flip_rate": outcome_flips[name] / max(n_eval, 1),
            "win_to_nonwin": win_to_nonwin[name],
        }

    t_arr = np.asarray(solve_times_ms, dtype=np.float64)
    n_arr = np.asarray(solve_nodes, dtype=np.float64)
    return {
        "model_id": model.model_id,
        "n_requested": n_states,
        "n_solved": n_solved,
        "n_aborted": n_aborted,
        "solve_rate": n_solved / max(n_states, 1),
        "games_scanned": game_idx,
        "solve_ms_median": float(np.median(t_arr)) if len(t_arr) else 0.0,
        "solve_ms_p95": float(np.percentile(t_arr, 95)) if len(t_arr) else 0.0,
        "solve_ms_p99": float(np.percentile(t_arr, 99)) if len(t_arr) else 0.0,
        "solve_ms_max": float(np.max(t_arr)) if len(t_arr) else 0.0,
        "nodes_median": float(np.median(n_arr)) if len(n_arr) else 0.0,
        "nodes_p99": float(np.percentile(n_arr, 99)) if len(n_arr) else 0.0,
        "arms": arm_summary,
    }


# ---------------------------------------------------------------------------
# E3_crn: Direct Measurement of CRN Pairwise Variance Reduction (Theorem 3.2)
# ---------------------------------------------------------------------------


def run_crn_variance_study(
    model: LadderModel,
    *,
    n_states: int = 80,
    num_worlds: int = 64,
    n_reps: int = 20,
    trunc_ply: int = 3,
    seed: int = 8000,
    device: str = "cuda",
) -> dict[str, Any]:
    """Measure Var(Q_hat(a) - Q_hat(a')) under CRN vs. independent worlds (Theorem 3.2)."""
    agent, _ = load_agent(model.ckpt_path, device=device)
    agent.eval()
    raw_pol = NeuralPolicy(agent, DEFAULT_RULES, device=device, sample=False)
    cfg = ISMCTSConfig(
        search_mode="rollout",
        num_worlds=num_worlds,
        trunc_ply=trunc_ply,
        max_candidates=2,
        opp_branch_mode=0,
        prior_weight=0.0,
        leaf_bias=model.leaf_bias,
        value_scale=model.value_scale,
        terminal_mode=model.terminal_mode,
        use_endgame=False,
    )
    pol = ISMCTSPolicy(agent, config=cfg, device=device, seed=seed)
    game = Game(DEFAULT_RULES)
    rng = random.Random(seed)

    # Sample n_states i.i.d. mid-game non-forced states (draw_count >= 10)
    views = []
    game_idx = 0
    while len(views) < n_states:
        g_rng = random.Random(seed * 100 + game_idx)
        game_idx += 1
        st = game.new(g_rng)
        cands = []
        while not st.done:
            v = game.view(st, st.current)
            if v.draw_count >= 10 and len(legal_ids(v.mask)) >= 2:
                cands.append(v)
            a_tpl, a_suit = raw_pol.act(v)
            st, _ = game.step(st, a_tpl, a_suit)
        if cands:
            views.append(rng.choice(cands))

    var_crn_list: list[float] = []
    var_ind_list: list[float] = []
    rho_list: list[float] = []
    ratio_list: list[float] = []

    try:
        for s_idx, view in enumerate(views):
            pr = extract_public_root(view, DEFAULT_RULES)
            qa_reps = np.empty(n_reps, dtype=np.float64)
            qb_reps = np.empty(n_reps, dtype=np.float64)
            for r in range(n_reps):
                pol.reseed((seed * 1000 + s_idx * 97 + r * 13 + 1) & 0xFFFF_FFFF)
                pol._act_rollout(view, pr, time.perf_counter())
                qa_reps[r] = float(pol._roll_q[0])
                qb_reps[r] = float(pol._roll_q[1])
            va = float(np.var(qa_reps, ddof=1))
            vb = float(np.var(qb_reps, ddof=1))
            v_crn = float(np.var(qa_reps - qb_reps, ddof=1))
            v_ind = va + vb
            if v_crn > 1e-12 and va > 1e-12 and vb > 1e-12:
                cov_ab = float(np.cov(qa_reps, qb_reps, ddof=1)[0, 1])
                rho = max(-0.99, min(0.99, cov_ab / math.sqrt(va * vb)))
                var_crn_list.append(v_crn)
                var_ind_list.append(v_ind)
                rho_list.append(rho)
                ratio_list.append(v_ind / v_crn)
    finally:
        pol.close()

    arr_crn = np.asarray(var_crn_list, dtype=np.float64)
    arr_ind = np.asarray(var_ind_list, dtype=np.float64)
    arr_rho = np.asarray(rho_list, dtype=np.float64)
    arr_rat = np.asarray(ratio_list, dtype=np.float64)
    pooled_ratio = float(arr_ind.mean() / max(arr_crn.mean(), 1e-15))
    mean_rho = float(arr_rho.mean()) if len(arr_rho) else 0.0
    return {
        "model_id": model.model_id,
        "n_states_valid": len(arr_crn),
        "num_worlds": num_worlds,
        "n_reps": n_reps,
        "trunc_ply": trunc_ply,
        "mean_rho": mean_rho,
        "median_rho": float(np.median(arr_rho)) if len(arr_rho) else 0.0,
        "frac_positive_rho": float((arr_rho > 0).mean()) if len(arr_rho) else 0.0,
        "mean_var_crn": float(arr_crn.mean()) if len(arr_crn) else 0.0,
        "mean_var_indep": float(arr_ind.mean()) if len(arr_ind) else 0.0,
        "pooled_variance_reduction_ratio": pooled_ratio,
        "median_variance_reduction_ratio": float(np.median(arr_rat)) if len(arr_rat) else 1.0,
        "theory_ratio_at_mean_rho": 1.0 / max(1.0 - mean_rho, 1e-6),
    }


# ---------------------------------------------------------------------------
# E3a: Search Scaling Law across 5 Base Policy Strengths (Theorem 3.3)
# ---------------------------------------------------------------------------


def run_scaling_curve(
    models: list[LadderModel],
    *,
    deal_seeds: list[int],
    pairs: int,
    num_worlds: int = 128,
    trunc_ply: int = 3,
    device: str = "cuda",
    out_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for m in models:
        cache = (
            out_dir / f"e3a_scaling_{m.model_id}.json"
            if out_dir is not None
            else None
        )
        if cache is not None and cache.is_file() and not force:
            print(f"[skip] E3a {m.model_id} loaded from {cache}", flush=True)
            results[m.model_id] = json.loads(cache.read_text(encoding="utf-8"))
            continue
        print(
            f"[E3a] {m.model_id} (mu={m.published_mu:.1f}): search vs raw "
            f"({len(deal_seeds)}x{pairs} paired deals on {device})",
            flush=True,
        )
        agent, _ = load_agent(m.ckpt_path, device=device)
        agent.eval()
        cfg = ISMCTSConfig(
            search_mode="rollout",
            num_worlds=num_worlds,
            trunc_ply=trunc_ply,
            max_candidates=6,
            opp_branch_mode=2,
            opp_branch_thresh=0.15,
            prior_weight=0.04,
            leaf_bias=m.leaf_bias,
            value_scale=m.value_scale,
            terminal_mode=m.terminal_mode,
            use_endgame=True,
        )
        spol = ISMCTSPolicy(agent, config=cfg, device=device, seed=1)
        try:
            res = run_paired_duel_inprocess(
                f"search_{m.model_id}",
                spol,
                m.model_id,
                spol.base_policy,
                deal_seeds=deal_seeds,
                pairs=pairs,
            )
            res["published_mu"] = m.published_mu
            res["terminal_mode"] = m.terminal_mode
            res["value_scale"] = m.value_scale
        finally:
            spol.close()
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        results[m.model_id] = res
        ed = res["combined"]["elo_diff"] if "combined" in res else {
            "mean": res["elo_diff"], "ci": res["elo_diff_ci"]
        }
        print(
            f"  -> {m.model_id}: {ed['mean']:+.1f} [{ed['ci'][0]:+.1f}, {ed['ci'][1]:+.1f}] Elo "
            f"({res['wall_seconds']:.1f}s)",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# E3b: Horizon Sweep, Strategy Fusion (MCTS vs Rollout), & Endgame H2H
# ---------------------------------------------------------------------------


def run_mechanism_ablations(
    model: LadderModel,
    *,
    deal_seeds: list[int],
    pairs: int,
    device: str = "cuda",
    out_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run E3b horizon sweep, MCTS vs rollout, and endgame=1 vs 0 on `model`."""
    agent, _ = load_agent(model.ckpt_path, device=device)
    agent.eval()

    # 1. Horizon sweep (K=64, opp_branch_mode=0, use_endgame=False) vs Raw
    horizon_specs: list[tuple[str, ISMCTSConfig]] = [
        (
            "H1_imm",
            ISMCTSConfig(
                search_mode="rollout",
                num_worlds=64,
                trunc_ply=1,
                root_turn=False,
                max_candidates=6,
                opp_branch_mode=0,
                prior_weight=0.04,
                leaf_bias=model.leaf_bias,
                value_scale=model.value_scale,
                terminal_mode=model.terminal_mode,
                use_endgame=False,
            ),
        ),
        (
            "H1_turn",
            ISMCTSConfig(
                search_mode="rollout",
                num_worlds=64,
                trunc_ply=1,
                root_turn=True,
                max_candidates=6,
                opp_branch_mode=0,
                prior_weight=0.04,
                leaf_bias=model.leaf_bias,
                value_scale=model.value_scale,
                terminal_mode=model.terminal_mode,
                use_endgame=False,
            ),
        ),
        (
            "H3",
            ISMCTSConfig(
                search_mode="rollout",
                num_worlds=64,
                trunc_ply=3,
                root_turn=True,
                max_candidates=6,
                opp_branch_mode=0,
                prior_weight=0.04,
                leaf_bias=model.leaf_bias,
                value_scale=model.value_scale,
                terminal_mode=model.terminal_mode,
                use_endgame=False,
            ),
        ),
        (
            "H5",
            ISMCTSConfig(
                search_mode="rollout",
                num_worlds=64,
                trunc_ply=5,
                root_turn=True,
                max_candidates=6,
                opp_branch_mode=0,
                prior_weight=0.04,
                leaf_bias=model.leaf_bias,
                value_scale=model.value_scale,
                terminal_mode=model.terminal_mode,
                use_endgame=False,
            ),
        ),
        (
            "H7",
            ISMCTSConfig(
                search_mode="rollout",
                num_worlds=64,
                trunc_ply=7,
                root_turn=True,
                max_candidates=6,
                opp_branch_mode=0,
                prior_weight=0.04,
                leaf_bias=model.leaf_bias,
                value_scale=model.value_scale,
                terminal_mode=model.terminal_mode,
                use_endgame=False,
            ),
        ),
        (
            "H_full",
            ISMCTSConfig(
                search_mode="rollout",
                num_worlds=64,
                trunc_ply=64,
                max_rollout_ply=64,
                root_turn=True,
                max_candidates=6,
                opp_branch_mode=0,
                prior_weight=0.04,
                leaf_bias=model.leaf_bias,
                value_scale=model.value_scale,
                terminal_mode=model.terminal_mode,
                use_endgame=False,
            ),
        ),
    ]

    # 2. Strategy-fusion arms: per-world determinized MCTS vs shared-root IS-MCTS
    mode_specs: list[tuple[str, ISMCTSConfig]] = [
        (
            "mcts_per_world_sf",
            ISMCTSConfig(
                search_mode="mcts",
                num_worlds=32,
                sims_per_world=25,
                shared_root=False,
                selection="q_prior",
                prior_weight=0.04,
                leaf_bias=model.leaf_bias,
                value_scale=model.value_scale,
                terminal_mode=model.terminal_mode,
                use_endgame=False,
            ),
        ),
        (
            "mcts_shared_root",
            ISMCTSConfig(
                search_mode="mcts",
                num_worlds=32,
                sims_per_world=25,
                shared_root=True,
                selection="q_prior",
                prior_weight=0.04,
                leaf_bias=model.leaf_bias,
                value_scale=model.value_scale,
                terminal_mode=model.terminal_mode,
                use_endgame=False,
            ),
        ),
    ]

    out: dict[str, Any] = {"model_id": model.model_id, "vs_raw": {}, "direct": {}}
    for label, cfg in horizon_specs + mode_specs:
        cache = (
            out_dir / f"e3b_{model.model_id}_{label}.json"
            if out_dir is not None
            else None
        )
        if cache is not None and cache.is_file() and not force:
            print(f"[skip] E3b {model.model_id}/{label} loaded from {cache}", flush=True)
            out["vs_raw"][label] = json.loads(cache.read_text(encoding="utf-8"))
            continue
        print(
            f"[E3b] {model.model_id}/{label} vs raw ({len(deal_seeds)}x{pairs} pairs)",
            flush=True,
        )
        spol = ISMCTSPolicy(agent, config=cfg, device=device, seed=1)
        try:
            res = run_paired_duel_inprocess(
                f"{model.model_id}_{label}",
                spol,
                model.model_id,
                spol.base_policy,
                deal_seeds=deal_seeds,
                pairs=pairs,
            )
        finally:
            spol.close()
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        out["vs_raw"][label] = res
        ed = res["combined"]["elo_diff"] if "combined" in res else {
            "mean": res["elo_diff"], "ci": res["elo_diff_ci"]
        }
        print(
            f"  -> {label}: {ed['mean']:+.1f} [{ed['ci'][0]:+.1f}, {ed['ci'][1]:+.1f}] Elo ({res['wall_seconds']:.1f}s)",
            flush=True,
        )

    # 3. Direct H2H: endgame=1 vs endgame=0 on top of the exact same rollout search
    eg_cache = (
        out_dir / f"e3b_{model.model_id}_endgame_on_vs_off.json"
        if out_dir is not None
        else None
    )
    if eg_cache is not None and eg_cache.is_file() and not force:
        print(f"[skip] E3b {model.model_id}/endgame_on_vs_off loaded", flush=True)
        out["direct"]["endgame_on_vs_off"] = json.loads(
            eg_cache.read_text(encoding="utf-8")
        )
    else:
        print(
            f"[E3b] {model.model_id}: endgame=1 vs endgame=0 direct H2H "
            f"({len(deal_seeds)}x{pairs} pairs)",
            flush=True,
        )
        base_kw = dict(
            search_mode="rollout",
            num_worlds=64,
            trunc_ply=3,
            max_candidates=6,
            opp_branch_mode=2,
            opp_branch_thresh=0.15,
            prior_weight=0.04,
            leaf_bias=model.leaf_bias,
            value_scale=model.value_scale,
            terminal_mode=model.terminal_mode,
        )
        p_on = ISMCTSPolicy(
            agent, config=ISMCTSConfig(**base_kw, use_endgame=True), device=device, seed=1
        )
        p_off = ISMCTSPolicy(
            agent, config=ISMCTSConfig(**base_kw, use_endgame=False), device=device, seed=2
        )
        try:
            res_eg = run_paired_duel_inprocess(
                f"{model.model_id}_eg1",
                p_on,
                f"{model.model_id}_eg0",
                p_off,
                deal_seeds=deal_seeds,
                pairs=pairs,
            )
        finally:
            p_on.close()
            p_off.close()
        if eg_cache is not None:
            eg_cache.parent.mkdir(parents=True, exist_ok=True)
            eg_cache.write_text(json.dumps(res_eg, indent=2) + "\n", encoding="utf-8")
        out["direct"]["endgame_on_vs_off"] = res_eg
        ed = res_eg["combined"]["elo_diff"] if "combined" in res_eg else {
            "mean": res_eg["elo_diff"], "ci": res_eg["elo_diff_ci"]
        }
        print(
            f"  -> endgame_on_vs_off: {ed['mean']:+.1f} [{ed['ci'][0]:+.1f}, {ed['ci'][1]:+.1f}] Elo",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Markdown formatting & CLI
# ---------------------------------------------------------------------------


def _fmt_duel(res: dict[str, Any]) -> tuple[str, str, str, int]:
    if "combined" in res:
        c = res["combined"]
        ed = c["elo_diff"]
        wr = c["winrate"]["mean"]
        pv = c["deal_sign"]["p_value"]
        return (
            f"{ed['mean']:+.1f} [{ed['ci'][0]:+.1f}, {ed['ci'][1]:+.1f}]",
            f"{100.0 * wr:.1f}%",
            f"{pv:.3g}",
            int(res["deals"]),
        )
    lo, hi = res["elo_diff_ci"]
    return (
        f"{res['elo_diff']:+.1f} [{lo:+.1f}, {hi:+.1f}]",
        f"{100.0 * res['winrate']:.1f}%",
        f"{res['deal_sign']['p_value']:.3g}",
        int(res["deals"]),
    )


def format_report(doc: dict[str, Any]) -> str:
    lines = [
        "# Experiment E3: Phase-Transition Search Scaling & Exact Endgame Audit (Theorem 3)",
        "",
        f"- Contract: `rules_id={doc['meta']['rules_id']}` (rev {doc['meta']['rules_revision']}), device=`{doc['meta']['device']}`",
        "",
    ]

    if "e3a_scaling" in doc and doc["e3a_scaling"]:
        lines.extend(
            [
                "## 1. E3a: Diminishing Search Gain Across Base Policy Strength (Theorem 3.3)",
                "",
                "| Base Model | Published Probit $\\mu$ | Critic Mode | Deals | Search vs. Raw $\\Delta$ Elo (95% CI) | Win Rate | Sign $p$ | Flip Rate | ms/dec |",
                "|---|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for mid, res in doc["e3a_scaling"].items():
            elo_s, wr_s, p_s, deals = _fmt_duel(res)
            st = res.get("left_search_stats", {})
            searched = max(int(st.get("searched", 0)), 1)
            flip_r = 100.0 * int(st.get("changed_from_raw", 0)) / searched
            ms_dec = float(st.get("total_ms", 0.0)) / max(int(st.get("decisions", 1)), 1)
            lines.append(
                f"| `{mid}` | {res['published_mu']:.1f} | `{res['terminal_mode']}` (scale={res['value_scale']}) | "
                f"{deals} | {elo_s} | {wr_s} | {p_s} | {flip_r:.1f}% | {ms_dec:.1f} |"
            )
        lines.append("")

    if "e3b_ablations" in doc and doc["e3b_ablations"]:
        lines.append("## 2. E3b: Horizon Sweep, Strategy Fusion (MCTS vs. Rollout), & Endgame H2H")
        lines.append("")
        for mid, blk in doc["e3b_ablations"].items():
            lines.extend(
                [
                    f"### Base: `{mid}`",
                    "",
                    "| Search Variant | Deals | $\\Delta$ Elo vs. Raw (95% CI) | Win Rate | Sign $p$ |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for label, res in blk["vs_raw"].items():
                elo_s, wr_s, p_s, deals = _fmt_duel(res)
                lines.append(f"| `{label}` | {deals} | {elo_s} | {wr_s} | {p_s} |")
            if "endgame_on_vs_off" in blk.get("direct", {}):
                elo_s, wr_s, p_s, deals = _fmt_duel(blk["direct"]["endgame_on_vs_off"])
                lines.append(
                    f"| **`endgame=1` vs. `endgame=0` (direct)** | {deals} | **{elo_s}** | **{wr_s}** | {p_s} |"
                )
            lines.append("")

    if "e3_crn" in doc and doc["e3_crn"]:
        c = doc["e3_crn"]
        lines.extend(
            [
                "## 3. E3_crn: Direct CRN Pairwise Variance Reduction (Theorem 3.2)",
                "",
                f"- Base: `{c['model_id']}`, `{c['n_states_valid']}` i.i.d. mid-game states (`draw_count >= 10`), `K={c['num_worlds']}`, `reps={c['n_reps']}`, `t={c['trunc_ply']}`",
                f"- Mean cross-action correlation $\\bar{{\\rho}}_{{a,a'}}$ = **`{c['mean_rho']:+.3f}`** (median `{c['median_rho']:+.3f}`, positive on `{100.0 * c['frac_positive_rho']:.1f}%` of states)",
                f"- Mean pairwise variance: CRN = `{c['mean_var_crn']:.6f}` vs. Independent = `{c['mean_var_indep']:.6f}`",
                f"- **Observed pooled variance reduction:** **`{c['pooled_variance_reduction_ratio']:.2f}x`** (median `{c['median_variance_reduction_ratio']:.2f}x`; Theorem 3.2 $1/(1-\\bar{{\\rho}})$ prediction = **`{c['theory_ratio_at_mean_rho']:.2f}x`**)",
                "",
            ]
        )

    if "e3c_endgame" in doc and doc["e3c_endgame"]:
        eg = doc["e3c_endgame"]
        lines.extend(
            [
                "## 4. E3c: i.i.d. Empty-Draw (`draw_count == 0`) Exact Minimax Regret Audit (Theorem 3.1)",
                "",
                f"- Base: `{eg['model_id']}` | Sampled `{eg['n_requested']}` i.i.d. non-forced states across `{eg['games_scanned']}` games",
                f"- **Exact solve rate:** **`{eg['n_solved']}/{eg['n_requested']}` ({100.0 * eg['solve_rate']:.2f}%)** | Median latency `{eg['solve_ms_median']:.2f} ms` (p95 `{eg['solve_ms_p95']:.2f} ms`, p99 `{eg['solve_ms_p99']:.2f} ms`, max `{eg['solve_ms_max']:.2f} ms`) | Median nodes `{eg['nodes_median']:.0f}` (p99 `{eg['nodes_p99']:.0f}`)",
                "",
                "| Policy | States | Suboptimal Rate | Mean Exact Regret (pts ± SE) | Max Regret (pts) | Outcome Flips | Win → Non-Win |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, a in eg["arms"].items():
            lines.append(
                f"| `{name}` | {a['n_eval']} | {100.0 * a['suboptimal_rate']:.1f}% ({a['suboptimal_count']}) | "
                f"{a['mean_regret_pts']:.2f} ± {a['se_regret_pts']:.2f} | "
                f"{a['max_regret_pts']:.0f} | {100.0 * a['outcome_flip_rate']:.1f}% ({a['outcome_flips']}) | "
                f"{a['win_to_nonwin']} |"
            )
        lines.append("")

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--parts",
        type=str,
        default="e3c,e3_crn,e3a,e3b",
        help="comma-separated parts to run: e3c,e3_crn,e3a,e3b",
    )
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/paper/e3_search"))
    p.add_argument("--e3c-states", type=int, default=500)
    p.add_argument("--crn-states", type=int, default=80)
    p.add_argument("--e3a-deal-seeds", type=str, default="0,1,2,3")
    p.add_argument("--e3a-pairs", type=int, default=400)
    p.add_argument("--e3b-deal-seeds", type=str, default="0,1")
    p.add_argument("--e3b-pairs", type=int, default=400)
    p.add_argument(
        "--e3b-models",
        type=str,
        default="bres221_9M,F1_40m",
        help="models for E3b horizon/mode/endgame ablations",
    )
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    parts = {x.strip().lower() for x in args.parts.split(",") if x.strip()}
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    doc: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else {}
    )
    doc["meta"] = {
        "rules_revision": RULES_REVISION,
        "rules_id": rules_id(DEFAULT_RULES),
        "device": args.device,
    }

    if "e3c" in parts:
        print(f"=== Running E3c: {args.e3c_states}-state Exact Endgame Audit ===", flush=True)
        doc["e3c_endgame"] = run_endgame_audit(
            MODEL_BY_ID["F1_40m"],
            n_states=args.e3c_states,
            device=args.device,
        )
        summary_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    if "e3_crn" in parts:
        print(f"=== Running E3_crn: {args.crn_states}-state CRN Variance Check ===", flush=True)
        doc["e3_crn"] = run_crn_variance_study(
            MODEL_BY_ID["F1_40m"],
            n_states=args.crn_states,
            device=args.device,
        )
        summary_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    if "e3a" in parts:
        print("=== Running E3a: 5-Level Diminishing Search Gain Curve ===", flush=True)
        e3a_seeds = [int(x) for x in args.e3a_deal_seeds.split(",") if x.strip()]
        doc["e3a_scaling"] = run_scaling_curve(
            list(LADDER_MODELS),
            deal_seeds=e3a_seeds,
            pairs=args.e3a_pairs,
            device=args.device,
            out_dir=out_dir / "cache",
            force=args.force,
        )
        summary_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    if "e3b" in parts:
        print("=== Running E3b: Horizon, Strategy-Fusion, & Endgame Ablations ===", flush=True)
        e3b_seeds = [int(x) for x in args.e3b_deal_seeds.split(",") if x.strip()]
        e3b_mids = [x.strip() for x in args.e3b_models.split(",") if x.strip()]
        doc.setdefault("e3b_ablations", {})
        for mid in e3b_mids:
            doc["e3b_ablations"][mid] = run_mechanism_ablations(
                MODEL_BY_ID[mid],
                deal_seeds=e3b_seeds,
                pairs=args.e3b_pairs,
                device=args.device,
                out_dir=out_dir / "cache",
                force=args.force,
            )
            summary_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    report_md = format_report(doc)
    (out_dir / "REPORT.md").write_text(report_md, encoding="utf-8")
    print(report_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
