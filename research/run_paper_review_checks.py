"""Local reviewer-check diagnostics (no 20M training required).

Implements three fast CPU diagnostics requested in the ICML review:
  1. ``learning_curves``: 20-bin trajectories across all 8 E2 arms x 3 seeds
     from ``runs/paper_e2/*/metrics.csv`` (mean +- SD of entropy, clipfrac,
     spurious_inert_clipfrac, explained_variance, value_loss, belief_loss, sps).
  2. ``solver_parity``: Independent pure-Python alpha-beta minimax using only
     ``seven523.game.Game`` compared bit-for-bit against C ``mcts_solve_endgame``
     across empty-draw states, stratified by total cards and root branching.
  3. ``equal_compute_search``: Benchmarks per-move wall-clock latency of
     ``rollout`` vs ``mcts`` on ``F1`` and runs equal-ms paired H2H + CRN check.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from seven523.actions import (
    CATALOG,
    action_mask,
    beats,
    legal_ids,
    resolve_catalog_action,
)
from seven523.env import Seven523Env, encode_observation_into
from seven523.game import Game, GameState
from seven523.mcts import (
    NUM_ACTIONS,
    OBS_DIM,
    ISMCTSConfig,
    ISMCTSPolicy,
    extract_public_root,
    load_mcts_lib,
)
from seven523.networks import load_agent
from seven523.ppo import compute_gae
from seven523.rules import DEFAULT_RULES

from research.run_paper_ablations import (
    ALL_ARMS,
    E2_ARMS,
    find_run_checkpoint,
    flatten_h2h_for_train_seed_combine,
)
from research.run_paper_search_study import run_paired_duel_inprocess
from research.run_paper_tier2 import student_t_95_ci

CURVE_METRICS: tuple[str, ...] = (
    "entropy",
    "ent_tpl",
    "ent_suit",
    "suit_active_frac",
    "clipfrac",
    "spurious_inert_clipfrac",
    "explained_variance",
    "value_loss",
    "belief_loss",
    "sps",
)


def _mean_sd(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return (0.0, 0.0)
    if len(vals) == 1:
        return (vals[0], 0.0)
    return (statistics.mean(vals), statistics.stdev(vals))


def _find_run_dir(run_dir: Path, arm_id: str, steps: int, seed: int) -> Path | None:
    ckpt = find_run_checkpoint(run_dir, arm_id, steps, seed)
    if ckpt is not None:
        return ckpt.parent
    prefix = f"{arm_id}_{steps // 1_000_000}m__{seed}__"
    if not run_dir.is_dir():
        return None
    for p in sorted(run_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.is_dir() and p.name.startswith(prefix) and (p / "metrics.csv").is_file():
            return p
    return None


def run_learning_curves(
    *,
    run_dir: Path,
    out_dir: Path,
    steps: int = 20_000_000,
    seeds: list[int] | None = None,
    bins: int = 20,
) -> dict[str, Any]:
    seeds = seeds or [1, 2, 3]
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_edges = [int(i * steps / bins) for i in range(bins + 1)]
    arms_out: dict[str, Any] = {}

    for arm_id in ALL_ARMS:
        seed_binned: list[list[dict[str, float]]] = []
        for seed in seeds:
            rdir = _find_run_dir(run_dir, arm_id, steps, seed)
            if rdir is None or not (rdir / "metrics.csv").is_file():
                continue
            buckets: list[dict[str, list[float]]] = [
                {k: [] for k in CURVE_METRICS} for _ in range(bins)
            ]
            with (rdir / "metrics.csv").open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    try:
                        step = float(row.get("global_step", "0"))
                    except ValueError:
                        continue
                    idx = min(bins - 1, max(0, int(step * bins / steps)))
                    for k in CURVE_METRICS:
                        raw = row.get(k, "")
                        if raw == "":
                            continue
                        try:
                            val = float(raw)
                        except ValueError:
                            continue
                        if math.isfinite(val):
                            buckets[idx][k].append(val)
            binned_rows: list[dict[str, float]] = []
            for b in buckets:
                binned_rows.append(
                    {k: (statistics.mean(b[k]) if b[k] else float("nan")) for k in CURVE_METRICS}
                )
            seed_binned.append(binned_rows)
        if not seed_binned:
            continue

        arm_bins: list[dict[str, Any]] = []
        for b_idx in range(bins):
            entry: dict[str, Any] = {
                "bin": b_idx + 1,
                "step_start": bin_edges[b_idx],
                "step_end": bin_edges[b_idx + 1],
                "metrics": {},
            }
            for k in CURVE_METRICS:
                vals = [
                    sb[b_idx][k]
                    for sb in seed_binned
                    if b_idx < len(sb) and math.isfinite(sb[b_idx][k])
                ]
                m, sd = _mean_sd(vals)
                entry["metrics"][k] = {"mean": m, "sd": sd, "n": len(vals)}
            arm_bins.append(entry)
        arms_out[arm_id] = {
            "num_seeds_found": len(seed_binned),
            "bins": arm_bins,
        }

    e2_summary_path = Path("artifacts/paper/e2_ablations/summary.json")
    e2_student_t: dict[str, Any] = {}
    if e2_summary_path.is_file():
        e2_doc = json.loads(e2_summary_path.read_text(encoding="utf-8"))
        for key, comp in e2_doc.get("comparisons", {}).items():
            per_seed = comp.get("per_seed", [])
            elos = [
                float(flatten_h2h_for_train_seed_combine(entry)["elo_diff"])
                for entry in per_seed
            ]
            if elos:
                e2_student_t[key] = {
                    "per_seed_elo_diff": elos,
                    "student_t_95": student_t_95_ci(elos),
                }

    result = {
        "run_dir": str(run_dir),
        "total_timesteps": steps,
        "num_bins": bins,
        "arms": arms_out,
        "e2_student_t_95": e2_student_t,
    }
    (out_dir / "learning_curves.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "learning_curves.md").write_text(
        _format_learning_curves_md(result), encoding="utf-8"
    )
    return result


def _format_learning_curves_md(doc: dict[str, Any]) -> str:
    lines = [
        "# E2 20-Bin Learning Curves (20M steps, 3 seeds)",
        "",
        "## Final Bin (19M-20M) Summary (Mean +- SD)",
        "| Arm | Seeds | ent_tpl | ent_suit | clipfrac | spur_inert_clip | exp_var | belief_loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_id, data in doc["arms"].items():
        n_seeds = data["num_seeds_found"]
        last = data["bins"][-1]["metrics"] if data["bins"] else {}
        def fmt(k: str, prec: int = 4) -> str:
            m = last.get(k, {})
            return f"{m.get('mean', 0.0):.{prec}f}+-{m.get('sd', 0.0):.{prec}f}"
        lines.append(
            f"| `{arm_id}` | {n_seeds} | {fmt('ent_tpl', 3)} | {fmt('ent_suit', 3)} | "
            f"{fmt('clipfrac', 4)} | {fmt('spurious_inert_clipfrac', 4)} | "
            f"{fmt('explained_variance', 3)} | {fmt('belief_loss', 3)} |"
        )
    e2_st = doc.get("e2_student_t_95", {})
    if e2_st:
        lines.extend(
            [
                "",
                "## E2 Student-t (df=2, t_0.975=4.303) 95% CIs",
                "| Comparison | Seed Elos | Mean Elo | SD | 95% Student-t CI |",
                "| --- | --- | ---: | ---: | --- |",
            ]
        )
        for key, entry in e2_st.items():
            st = entry["student_t_95"]
            seeds_str = ", ".join(f"{x:+.1f}" for x in entry["per_seed_elo_diff"])
            lines.append(
                f"| `{key}` | {seeds_str} | {st['mean']:+.1f} | {st['sd']:.1f} | "
                f"[{st['ci_low']:+.1f}, {st['ci_high']:+.1f}] |"
            )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Independent Pure-Python Alpha-Beta Endgame Solver (uses ONLY seven523.game)
# ---------------------------------------------------------------------------


def _state_key(state: GameState) -> tuple[Any, ...]:
    inc = state.incumbent
    inc_key = (
        None
        if inc is None
        else (
            inc.kind,
            inc.family,
            inc.tier,
            inc.size,
            inc.top_rank,
            tuple(inc.cards),
        )
    )
    return (
        state.hands[0],
        state.hands[1],
        state.current,
        state.last_player,
        state.trick_points,
        tuple(state.scores),
        tuple(state.empty_order),
        inc_key,
    )


def _legal_action_pairs(game: Game, state: GameState) -> list[tuple[int, int | None, int]]:
    """Return list of (action_id, suit, num_cards) deduplicated by resolved cards."""
    hand = state.hands[state.current]
    mask = action_mask(hand, state.incumbent, game.rules)
    moves: list[tuple[int, int | None, int]] = []
    for aid in legal_ids(mask):
        act = game.catalog[aid]
        if act.is_pass:
            moves.append((aid, None, 0))
            continue
        seen_cards: set[frozenset[Any]] = set()
        for s in (0, 1, 2, 3):
            combo = resolve_catalog_action(act, hand, game.rules, suit=s)
            if combo is None:
                continue
            if state.incumbent is not None and not beats(
                combo, state.incumbent, game.rules
            ):
                continue
            ckey = frozenset(combo.cards)
            if ckey not in seen_cards:
                seen_cards.add(ckey)
                moves.append((aid, s, len(combo.cards)))
        if not seen_cards:
            moves.append((aid, None, act.size))
    return moves


def solve_endgame_pure_python(
    game: Game,
    state: GameState,
    *,
    root_seat: int,
    node_budget: int = 250_000,
) -> tuple[int, int]:
    """Independent alpha-beta minimax over ``seven523.game.Game`` returning (margin, nodes)."""
    nodes = 0
    memo: dict[tuple[Any, ...], tuple[int, int, int]] = {}
    INF = 10_000

    def alphabeta(s: GameState, alpha: int, beta: int) -> int:
        nonlocal nodes
        nodes += 1
        if nodes > node_budget:
            raise TimeoutError("node budget exceeded")
        if s.done:
            return int(s.scores[root_seat] - s.scores[1 - root_seat])

        key = _state_key(s)
        cached = memo.get(key)
        orig_alpha, orig_beta = alpha, beta
        if cached is not None:
            val, flag, _ = cached
            if flag == 0:
                return val
            if flag == 1:
                alpha = max(alpha, val)
            elif flag == 2:
                beta = min(beta, val)
            if alpha >= beta:
                return val

        legal = _legal_action_pairs(game, s)
        # Simple deterministic move ordering: non-PASS plays first, larger plays first.
        legal_sorted = sorted(
            legal,
            key=lambda m: (m[2] == 0, -m[2]),
        )
        maximizing = s.current == root_seat
        if maximizing:
            best = -INF
            for aid, suit, _ in legal_sorted:
                nxt, _ = game.step(s, aid, suit=suit)
                v = alphabeta(nxt, alpha, beta)
                if v > best:
                    best = v
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
        else:
            best = INF
            for aid, suit, _ in legal_sorted:
                nxt, _ = game.step(s, aid, suit=suit)
                v = alphabeta(nxt, alpha, beta)
                if v < best:
                    best = v
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break

        flag = 0
        if best <= orig_alpha:
            flag = 2  # upper bound
        elif best >= orig_beta:
            flag = 1  # lower bound
        memo[key] = (best, flag, 0)
        return best

    margin = alphabeta(state, -INF, INF)
    return margin, nodes


def run_solver_parity(
    *,
    out_dir: Path,
    num_states: int = 200,
    max_total_cards: int = 12,
    seed_start: int = 5000,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    lib = load_mcts_lib()
    if lib is None:
        raise RuntimeError("_fastmcts shared library could not be loaded")
    sess = lib.mcts_create(ctypes.c_uint64(7))
    game = Game(DEFAULT_RULES)

    matches = 0
    mismatches: list[dict[str, Any]] = []
    timeouts = 0
    strata: dict[str, dict[str, int]] = {}
    branch_strata: dict[str, dict[str, int]] = {}
    c_times_ms: list[float] = []
    py_times_ms: list[float] = []

    try:
        seed_idx = 0
        while (matches + len(mismatches)) < num_states and seed_idx < num_states * 25:
            rng = random.Random(seed_start + seed_idx)
            seed_idx += 1
            state = game.new(rng)
            while not state.done:
                total_cards = len(state.hands[0]) + len(state.hands[1])
                if len(state.draw_pile) == 0 and 2 <= total_cards <= max_total_cards:
                    legal_n = len(_legal_action_pairs(game, state))
                    if legal_n < 2:
                        lids = legal_ids(
                            action_mask(
                                state.hands[state.current], state.incumbent, game.rules
                            )
                        )
                        state, _ = game.step(state, rng.choice(lids))
                        continue
                    t0 = time.perf_counter()
                    try:
                        py_margin, py_nodes = solve_endgame_pure_python(
                            game, state, root_seat=state.current, node_budget=250_000
                        )
                    except TimeoutError:
                        timeouts += 1
                        break
                    py_ms = (time.perf_counter() - t0) * 1000.0

                    view = game.view(state, state.current)
                    pr = extract_public_root(view, DEFAULT_RULES)
                    best_tpl = ctypes.c_int32(-1)
                    best_suit = ctypes.c_int32(-1)
                    best_val = ctypes.c_int32(0)
                    c_nodes = ctypes.c_uint64(0)
                    t1 = time.perf_counter()
                    rc = lib.mcts_solve_endgame(
                        sess,
                        pr["own_hand"],
                        pr["played_bits"],
                        pr["trick_bits"],
                        pr["rev0"],
                        pr["rev1"],
                        pr["score0"],
                        pr["score1"],
                        pr["opp_count"],
                        pr["trick_points"],
                        pr["root_seat"],
                        pr["last_player"],
                        pr["inc_kind"],
                        pr["inc_family"],
                        pr["inc_tier"],
                        pr["inc_size"],
                        pr["inc_top_rank"],
                        pr["inc_top_suit"],
                        pr["empty_len"],
                        pr["empty0"],
                        pr["empty1"],
                        0,  # margin mode
                        2_000_000,
                        1,
                        ctypes.byref(best_tpl),
                        ctypes.byref(best_suit),
                        ctypes.byref(best_val),
                        ctypes.byref(c_nodes),
                    )
                    c_ms = (time.perf_counter() - t1) * 1000.0
                    if rc != 1:
                        timeouts += 1
                        break

                    c_times_ms.append(c_ms)
                    py_times_ms.append(py_ms)
                    card_bucket = (
                        "<=6"
                        if total_cards <= 6
                        else ("7-8" if total_cards <= 8 else ("9-10" if total_cards <= 10 else "11-12"))
                    )
                    br_bucket = (
                        "<=3" if legal_n <= 3 else ("4-7" if legal_n <= 7 else ">=8")
                    )
                    for bmap, bkey in ((strata, card_bucket), (branch_strata, br_bucket)):
                        bmap.setdefault(bkey, {"total": 0, "match": 0, "mismatch": 0})
                        bmap[bkey]["total"] += 1

                    if int(best_val.value) == int(py_margin):
                        matches += 1
                        strata[card_bucket]["match"] += 1
                        branch_strata[br_bucket]["match"] += 1
                    else:
                        strata[card_bucket]["mismatch"] += 1
                        branch_strata[br_bucket]["mismatch"] += 1
                        mismatches.append(
                            {
                                "seed": seed_start + seed_idx - 1,
                                "total_cards": total_cards,
                                "legal_moves": legal_n,
                                "py_margin": int(py_margin),
                                "c_margin": int(best_val.value),
                                "py_nodes": py_nodes,
                                "c_nodes": int(c_nodes.value),
                            }
                        )
                    break
                lids = legal_ids(
                    action_mask(
                        state.hands[state.current], state.incumbent, game.rules
                    )
                )
                state, _ = game.step(state, rng.choice(lids))
    finally:
        lib.mcts_free(sess)

    total = matches + len(mismatches)
    result = {
        "total_compared": total,
        "matches": matches,
        "mismatches": mismatches,
        "parity_rate": (matches / total) if total else 0.0,
        "py_timeouts": timeouts,
        "by_total_cards": strata,
        "by_root_branching": branch_strata,
        "c_solve_ms_mean": statistics.mean(c_times_ms) if c_times_ms else 0.0,
        "py_solve_ms_mean": statistics.mean(py_times_ms) if py_times_ms else 0.0,
    }
    (out_dir / "solver_parity.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "solver_parity.md").write_text(
        _format_solver_parity_md(result), encoding="utf-8"
    )
    return result


def _format_solver_parity_md(doc: dict[str, Any]) -> str:
    lines = [
        "# Independent Pure-Python vs C Endgame Solver Parity",
        "",
        f"- Total states compared: **{doc['total_compared']}**",
        f"- Exact margin matches: **{doc['matches']}** ({doc['parity_rate'] * 100:.2f}%)",
        f"- Mismatches: **{len(doc['mismatches'])}**",
        f"- Mean solve time: C = {doc['c_solve_ms_mean']:.3f} ms, Python = {doc['py_solve_ms_mean']:.3f} ms",
        "",
        "## Stratified by Total Cards",
        "| Bucket | Total | Matches | Mismatches |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k, v in sorted(doc["by_total_cards"].items()):
        lines.append(f"| {k} | {v['total']} | {v['match']} | {v['mismatch']} |")
    lines.extend(
        [
            "",
            "## Stratified by Root Branching Factor",
            "| Legal Moves | Total | Matches | Mismatches |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for k, v in sorted(doc["by_root_branching"].items()):
        lines.append(f"| {k} | {v['total']} | {v['match']} | {v['mismatch']} |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Equal-Compute Search Check (equal ms/move MCTS vs Rollout + CRN check)
# ---------------------------------------------------------------------------


def _sample_decision_views(num_views: int = 40, seed: int = 9100) -> list[tuple[Any, Any]]:
    game = Game(DEFAULT_RULES)
    rng = random.Random(seed)
    views: list[tuple[Any, Any]] = []
    while len(views) < num_views:
        state = game.new(rng)
        while not state.done and len(views) < num_views:
            lids = legal_ids(
                action_mask(state.hands[state.current], state.incumbent, game.rules)
            )
            if len(lids) >= 3 and len(state.draw_pile) > 0:
                view = game.view(state, state.current)
                views.append((view, extract_public_root(view, DEFAULT_RULES)))
            state, _ = game.step(state, rng.choice(lids))
    return views


def _benchmark_policy_ms(
    agent: Any,
    cfg: ISMCTSConfig,
    views: list[tuple[Any, Any]],
    device: torch.device,
) -> float:
    pol = ISMCTSPolicy(agent, config=cfg, device=device, seed=1)
    try:
        # Warm up 2 views
        for v, _ in views[:2]:
            pol.act(v)
        t0 = time.perf_counter()
        for v, _ in views:
            pol.act(v)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return elapsed_ms / max(1, len(views))
    finally:
        pol.close()


def run_crn_audit(
    *,
    ckpt_path: Path,
    out_dir: Path,
    num_states: int = 80,
    num_worlds_per_state: int = 64,
) -> dict[str, Any]:
    """Audit exact per-world CRN correlation rho_{a,a'} including negative-rho rate."""
    out_dir.mkdir(parents=True, exist_ok=True)
    agent, _ = load_agent(str(ckpt_path), device="cpu")
    agent.eval()

    views = _sample_decision_views(num_views=num_states, seed=9200)
    cfg = ISMCTSConfig(
        search_mode="rollout",
        num_worlds=1,
        max_candidates=2,
        trunc_ply=3,
        max_rollout_ply=24,
        shared_root=True,
        opp_branch_mode=0,
        use_endgame=False,
        terminal_mode="arcsin",
        value_scale=2.0,
        leaf_bias=0.09,
    )
    pol = ISMCTSPolicy(agent, config=cfg, device=torch.device("cpu"), seed=1)

    rho_list: list[float] = []
    var_crn_list: list[float] = []
    var_indep_list: list[float] = []
    ratio_list: list[float] = []
    try:
        for view, pr in views:
            ya = np.empty(num_worlds_per_state, dtype=np.float64)
            yb = np.empty(num_worlds_per_state, dtype=np.float64)
            for k in range(num_worlds_per_state):
                pol._act_rollout(view, pr, time.perf_counter())
                ya[k] = float(pol._roll_q[0])
                yb[k] = float(pol._roll_q[1])
            va = float(np.var(ya, ddof=1))
            vb = float(np.var(yb, ddof=1))
            if va <= 1e-12 or vb <= 1e-12:
                continue
            cov_ab = float(np.cov(ya, yb, ddof=1)[0, 1])
            rho = max(-0.99, min(0.99, cov_ab / math.sqrt(va * vb)))
            var_indep = va + vb
            var_crn = float(np.var(ya - yb, ddof=1))
            rho_list.append(rho)
            var_indep_list.append(var_indep)
            var_crn_list.append(var_crn)
            ratio_list.append(var_indep / max(var_crn, 1e-12))
    finally:
        pol.close()

    arr_rho = np.asarray(rho_list, dtype=np.float64)
    arr_ratio = np.asarray(ratio_list, dtype=np.float64)
    mean_rho = float(arr_rho.mean()) if len(arr_rho) else 0.0
    sum_indep = float(sum(var_indep_list))
    sum_crn = float(sum(var_crn_list))
    result = {
        "ckpt_path": str(ckpt_path),
        "n_states_valid": len(rho_list),
        "worlds_per_state": num_worlds_per_state,
        "mean_rho": mean_rho,
        "median_rho": float(np.median(arr_rho)) if len(arr_rho) else 0.0,
        "min_rho": float(np.min(arr_rho)) if len(arr_rho) else 0.0,
        "p10_rho": float(np.percentile(arr_rho, 10)) if len(arr_rho) else 0.0,
        "p90_rho": float(np.percentile(arr_rho, 90)) if len(arr_rho) else 0.0,
        "frac_positive_rho": float((arr_rho > 0.0).mean()) if len(arr_rho) else 0.0,
        "frac_negative_rho": float((arr_rho < 0.0).mean()) if len(arr_rho) else 0.0,
        "frac_var_inflated": float((np.asarray(var_crn_list) > np.asarray(var_indep_list)).mean()) if len(arr_rho) else 0.0,
        "pooled_exact_ratio": sum_indep / max(sum_crn, 1e-12),
        "median_ratio": float(np.median(arr_ratio)) if len(arr_ratio) else 1.0,
        "equal_var_approx_ratio": 1.0 / max(1.0 - mean_rho, 1e-6),
    }
    (out_dir / "crn_audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    md = "\n".join([
        "# CRN Single-World Correlation Audit",
        "",
        f"- Valid mid-game states: **{result['n_states_valid']}** ({num_worlds_per_state} worlds/state)",
        f"- Cross-action correlation $\\rho_{{a,a'}}$: mean **{result['mean_rho']:+.3f}**, median **{result['median_rho']:+.3f}**, p10 **{result['p10_rho']:+.3f}**, p90 **{result['p90_rho']:+.3f}**, min **{result['min_rho']:+.3f}**",
        f"- Positive $\\rho > 0$: **{100.0 * result['frac_positive_rho']:.1f}%** | Negative $\\rho < 0$: **{100.0 * result['frac_negative_rho']:.1f}%** | Variance-inflated: **{100.0 * result['frac_var_inflated']:.1f}%**",
        f"- Pooled exact variance ratio $\\sum(\\sigma_a^2+\\sigma_{{a'}}^2)/\\sum\\mathrm{{Var}}(Y_a-Y_{{a'}})$: **{result['pooled_exact_ratio']:.2f}x** (equal-variance $1/(1-\\bar\\rho)$ = {result['equal_var_approx_ratio']:.2f}x)",
        "",
    ])
    (out_dir / "crn_audit.md").write_text(md, encoding="utf-8")
    return result


def run_equal_compute_search(
    *,
    ckpt_path: Path,
    out_dir: Path,
    deal_seeds: list[int] | None = None,
    pairs: int = 80,
    rollout_worlds: int = 32,
    device_str: str = "cpu",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    deal_seeds = deal_seeds or [0, 1, 2]
    device = torch.device(device_str)
    agent, _ = load_agent(str(ckpt_path), device=device_str)
    agent.eval()

    views = _sample_decision_views(num_views=30)
    rollout_cfg = ISMCTSConfig(
        search_mode="rollout",
        num_worlds=rollout_worlds,
        max_candidates=6,
        trunc_ply=3,
        max_rollout_ply=24,
        shared_root=True,
        opp_branch_mode=0,
        prior_weight=0.03,
        terminal_mode="arcsin",
        value_scale=2.0,
        leaf_bias=0.09,
        use_endgame=False,
    )
    rollout_indep_cfg = ISMCTSConfig(
        search_mode="rollout",
        num_worlds=rollout_worlds,
        max_candidates=6,
        trunc_ply=3,
        max_rollout_ply=24,
        shared_root=False,
        opp_branch_mode=0,
        prior_weight=0.03,
        terminal_mode="arcsin",
        value_scale=2.0,
        leaf_bias=0.09,
        use_endgame=False,
    )
    rollout_ms = _benchmark_policy_ms(agent, rollout_cfg, views, device)
    rollout_indep_ms = _benchmark_policy_ms(agent, rollout_indep_cfg, views, device)

    mcts_sweep: list[dict[str, Any]] = []
    for sims in (1, 2, 3, 4, 6, 8, 12, 16, 20, 25):
        mcfg = ISMCTSConfig(
            search_mode="mcts",
            num_worlds=rollout_worlds,
            sims_per_world=sims,
            shared_root=True,
            selection="q_prior",
            prior_weight=0.04,
            terminal_mode="arcsin",
            value_scale=2.0,
            leaf_bias=0.09,
            use_endgame=False,
        )
        ms = _benchmark_policy_ms(agent, mcfg, views, device)
        mcts_sweep.append({"sims_per_world": sims, "ms_per_move": ms})

    best_entry = min(mcts_sweep, key=lambda x: abs(x["ms_per_move"] - rollout_ms))
    equal_mcts_cfg = ISMCTSConfig(
        search_mode="mcts",
        num_worlds=rollout_worlds,
        sims_per_world=int(best_entry["sims_per_world"]),
        shared_root=True,
        selection="q_prior",
        prior_weight=0.04,
        terminal_mode="arcsin",
        value_scale=2.0,
        leaf_bias=0.09,
        use_endgame=False,
    )

    pol_rollout = ISMCTSPolicy(agent, config=rollout_cfg, device=device, seed=1)
    pol_rollout_indep = ISMCTSPolicy(
        agent, config=rollout_indep_cfg, device=device, seed=1
    )
    pol_mcts = ISMCTSPolicy(agent, config=equal_mcts_cfg, device=device, seed=1)
    try:
        duel_rollout_vs_mcts = run_paired_duel_inprocess(
            "rollout_crn",
            pol_rollout,
            f"mcts_s{best_entry['sims_per_world']}",
            pol_mcts,
            deal_seeds=deal_seeds,
            pairs=pairs,
        )
        duel_crn_vs_indep = run_paired_duel_inprocess(
            "rollout_crn",
            pol_rollout,
            "rollout_indep",
            pol_rollout_indep,
            deal_seeds=deal_seeds,
            pairs=pairs,
        )
    finally:
        pol_rollout.close()
        pol_rollout_indep.close()
        pol_mcts.close()

    result = {
        "ckpt_path": str(ckpt_path),
        "rollout_worlds": rollout_worlds,
        "rollout_ms_per_move": rollout_ms,
        "rollout_indep_ms_per_move": rollout_indep_ms,
        "mcts_latency_sweep": mcts_sweep,
        "matched_mcts_sims_per_world": best_entry["sims_per_world"],
        "matched_mcts_ms_per_move": best_entry["ms_per_move"],
        "rollout_vs_equal_ms_mcts": duel_rollout_vs_mcts,
        "rollout_crn_vs_indep": duel_crn_vs_indep,
    }
    (out_dir / "equal_compute_search.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local ICML reviewer-check diagnostics.")
    p.add_argument(
        "--checks",
        default="learning_curves,solver_parity",
        help="Comma-separated checks from {learning_curves,solver_parity,crn_audit,equal_compute_search,all}",
    )
    p.add_argument("--run-dir", type=Path, default=Path("runs/paper_e2"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/paper/review_checks"))
    p.add_argument("--steps", type=int, default=20_000_000)
    p.add_argument("--bins", type=int, default=20)
    p.add_argument("--parity-states", type=int, default=200)
    p.add_argument("--parity-max-cards", type=int, default=12)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--deal-seeds", default="0,1,2")
    p.add_argument("--pairs", type=int, default=60)
    p.add_argument("--rollout-worlds", type=int, default=16)
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for equal_compute_search (default: cuda if available else cpu)",
    )
    return p.parse_args(argv)


def _resolve_search_ckpt(args: argparse.Namespace) -> Path:
    if args.ckpt is not None:
        return args.ckpt
    f1_40m = Path("runs/innov_exp/F1_actcond_h512_40m__1__1797328958/agent.pt")
    if f1_40m.is_file():
        return f1_40m
    ckpt = find_run_checkpoint(args.run_dir, "F1_full", args.steps, 1)
    if ckpt is None:
        raise SystemExit("No checkpoint found for search checks; pass --ckpt")
    return ckpt


def _sign_aligned_clip_audit(run_dir: Path, steps: int = 20_000_000) -> dict[str, Any]:
    """Measure two-sided vs advantage-sign-aligned spurious clipping & grad L2 diff."""
    per_seed: list[dict[str, float]] = []
    n_steps = 512
    clip_coef = 0.1
    for seed in (1, 2, 3):
        ckpt = find_run_checkpoint(run_dir, "A3_no_suitmask", steps, seed)
        if ckpt is None:
            continue
        agent, _ = load_agent(str(ckpt), device="cpu")
        agent.train()
        env = Seven523Env(rules=DEFAULT_RULES, seed=100 * seed)
        obs_np, _ = env.reset()
        obs_list, mask_list, act_list, lp_list, lp0_list, sa_list, val_list, rew_list, done_list = (
            [], [], [], [], [], [], [], [], []
        )
        for _ in range(n_steps):
            obs_t = torch.from_numpy(obs_np).unsqueeze(0)
            mask_t = torch.as_tensor(env.action_mask, dtype=torch.bool).unsqueeze(0)
            with torch.no_grad():
                act, lp, _, val = agent.get_action_and_value(
                    obs_t, mask_t, mask_inert_suit=False
                )
                lp0 = agent._last_diag["lp0"].squeeze(0)
                sa = agent._last_diag["suit_active"].squeeze(0)
            a_np = act.squeeze(0).numpy()
            obs_list.append(obs_t.squeeze(0))
            mask_list.append(mask_t.squeeze(0))
            act_list.append(act.squeeze(0))
            lp_list.append(lp.squeeze(0))
            lp0_list.append(lp0)
            sa_list.append(sa)
            val_list.append(val.squeeze())
            next_obs_np, rew, term, trunc, _ = env.step((int(a_np[0]), int(a_np[1])))
            done = bool(term or trunc)
            rew_list.append(float(rew))
            done_list.append(float(done))
            obs_np = env.reset()[0] if done else next_obs_np

        b_obs = torch.stack(obs_list)
        b_mask = torch.stack(mask_list)
        b_act = torch.stack(act_list)
        b_old_lp = torch.stack(lp_list)
        b_old_lp0 = torch.stack(lp0_list)
        b_sa = torch.stack(sa_list)
        b_vals = torch.stack(val_list).unsqueeze(1)
        b_rews = torch.tensor(rew_list, dtype=torch.float32).unsqueeze(1)
        b_dones = torch.tensor(done_list, dtype=torch.float32).unsqueeze(1)
        with torch.no_grad():
            next_v = agent.get_value(torch.from_numpy(obs_np).unsqueeze(0)).reshape(1, 1)
        adv, _ = compute_gae(
            b_rews, b_vals, b_dones, next_v, torch.zeros((1, 1)), gamma=0.995, gae_lambda=0.95
        )
        adv = adv.squeeze(1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        opt = torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5)
        inert_mask = b_sa < 0.5
        two_sided_rates: list[float] = []
        sign_aligned_rates: list[float] = []
        grad_rel_diffs: list[float] = []

        for epoch in range(4):
            perm = torch.randperm(n_steps)
            for start in range(0, n_steps, 128):
                mb = perm[start : start + 128]
                if epoch == 1 and start == 0:
                    # Measure exact clipped-surrogate gradient discrepancy from identical weights
                    def _pol_grad(mask_inert: bool) -> torch.Tensor:
                        opt.zero_grad()
                        _, nlp, _, _ = agent.get_action_and_value(
                            b_obs, b_mask, b_act.T, mask_inert_suit=mask_inert
                        )
                        old_ref = b_old_lp0 if mask_inert else b_old_lp
                        r = (nlp - old_ref).exp()
                        l1 = -adv * r
                        l2 = -adv * torch.clamp(r, 1.0 - clip_coef, 1.0 + clip_coef)
                        loss = torch.max(l1, l2).mean()
                        loss.backward()
                        vecs = [
                            p.grad.detach().reshape(-1)
                            for p in agent.parameters()
                            if p.grad is not None
                        ]
                        return torch.cat(vecs)

                    g_naive = _pol_grad(False)
                    g_mask = _pol_grad(True)
                    grad_rel_diffs.append(
                        float((g_naive - g_mask).norm() / max(float(g_mask.norm()), 1e-12))
                    )
                    opt.zero_grad()

                _, nlp, ent, val = agent.get_action_and_value(
                    b_obs[mb], b_mask[mb], b_act[mb].T, mask_inert_suit=False
                )
                ratio = (nlp - b_old_lp[mb]).exp()
                mb_adv = adv[mb]
                loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef),
                ).mean() - 0.01 * ent.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

                if epoch >= 1:
                    with torch.no_grad():
                        mb_inert = inert_mask[mb]
                        if bool(mb_inert.any()):
                            r0 = (agent._last_diag["lp0"] - b_old_lp0[mb]).exp()
                            exc_both = ((ratio - 1.0).abs() > clip_coef) & (
                                (r0 - 1.0).abs() <= clip_coef
                            )
                            act_r = ((ratio > 1.0 + clip_coef) & (mb_adv > 0)) | (
                                (ratio < 1.0 - clip_coef) & (mb_adv < 0)
                            )
                            act_r0 = ((r0 > 1.0 + clip_coef) & (mb_adv > 0)) | (
                                (r0 < 1.0 - clip_coef) & (mb_adv < 0)
                            )
                            spur_sign = act_r & (~act_r0)
                            denom = float(mb_inert.float().sum().item())
                            two_sided_rates.append(
                                float((exc_both & mb_inert).float().sum().item()) / denom
                            )
                            sign_aligned_rates.append(
                                float((spur_sign & mb_inert).float().sum().item()) / denom
                            )

        ts_mean = statistics.mean(two_sided_rates) if two_sided_rates else 0.0
        sa_mean = statistics.mean(sign_aligned_rates) if sign_aligned_rates else 0.0
        per_seed.append(
            {
                "seed": seed,
                "two_sided_spurious_excursion": ts_mean,
                "sign_aligned_spurious_clip": sa_mean,
                "active_clip_share_of_excursions": sa_mean / max(ts_mean, 1e-12),
                "rel_grad_l2_diff": statistics.mean(grad_rel_diffs) if grad_rel_diffs else 0.0,
            }
        )
    return {
        "per_seed": per_seed,
        "two_sided_mean": statistics.mean([x["two_sided_spurious_excursion"] for x in per_seed]),
        "sign_aligned_mean": statistics.mean([x["sign_aligned_spurious_clip"] for x in per_seed]),
        "active_share_mean": statistics.mean(
            [x["active_clip_share_of_excursions"] for x in per_seed]
        ),
        "rel_grad_l2_diff_mean": statistics.mean([x["rel_grad_l2_diff"] for x in per_seed]),
    }


def _analytical_dynamic_macs(agent: Any) -> dict[str, int]:
    """Exact single-decision forward-pass linear MACs (multiply-accumulates)."""
    trunk_macs = sum(
        int(m.in_features) * int(m.out_features)
        for m in agent.network.modules()
        if isinstance(m, torch.nn.Linear)
    )
    if agent.arch != "actcond":
        actor_macs = sum(
            int(m.in_features) * int(m.out_features)
            for m in agent.actor.modules()
            if isinstance(m, torch.nn.Linear)
        )
    else:
        n_tpl = int(agent.actor.n_tpl)
        actor_macs = 0
        if getattr(agent.actor, "dyn_proj", None) is not None:
            actor_macs += n_tpl * int(agent.actor.dyn_proj.in_features) * int(
                agent.actor.dyn_proj.out_features
            )
            actor_macs += n_tpl * int(agent.actor.act_out.in_features) * int(
                agent.actor.act_out.out_features
            )
        else:
            # static_proj + act_out on (1, 134, act_dim) is state-independent; count 134x fuse/score
            actor_macs += 0
        actor_macs += int(agent.actor.state_film.in_features) * int(
            agent.actor.state_film.out_features
        )
        actor_macs += n_tpl * int(agent.actor.score_out.in_features) * int(
            agent.actor.score_out.out_features
        )
        if getattr(agent.actor, "direct_head", None) is not None:
            actor_macs += int(agent.actor.direct_head.in_features) * int(
                agent.actor.direct_head.out_features
            )
        if getattr(agent.actor, "extra_head", None) is not None:
            actor_macs += int(agent.actor.extra_head.in_features) * int(
                agent.actor.extra_head.out_features
            )
    return {
        "trunk_macs": trunk_macs,
        "actor_macs": actor_macs,
        "total_policy_macs": trunk_macs + actor_macs,
    }


def _flops_and_rare_template_audit(run_dir: Path, steps: int = 20_000_000) -> dict[str, Any]:
    """Compare dynamic MACs, SPS, and exact minimax regret stratified by template type."""
    game = Game(DEFAULT_RULES)
    # 1. Sample 150 non-forced empty-draw states and compute exact Q*(s, a) for every legal move
    states_data: list[dict[str, Any]] = []
    seed_idx = 0
    while len(states_data) < 150 and seed_idx < 4000:
        rng = random.Random(7000 + seed_idx)
        seed_idx += 1
        state = game.new(rng)
        while not state.done:
            total_cards = len(state.hands[0]) + len(state.hands[1])
            if len(state.draw_pile) == 0 and 2 <= total_cards <= 10:
                moves = _legal_action_pairs(game, state)
                if len(moves) >= 2:
                    q_by_move: list[tuple[int, int | None, int, int]] = []
                    ok = True
                    root_seat = state.current
                    for aid, suit, n_cards in moves:
                        nxt, _ = game.step(state, aid, suit=suit)
                        if nxt.done:
                            val = int(nxt.scores[root_seat] - nxt.scores[1 - root_seat])
                        else:
                            try:
                                m_val, _ = solve_endgame_pure_python(
                                    game, nxt, root_seat=root_seat, node_budget=120_000
                                )
                                val = m_val if nxt.current == root_seat else -m_val
                            except TimeoutError:
                                ok = False
                                break
                        q_by_move.append((aid, suit, n_cards, val))
                    if ok:
                        best_q = max(v for _, _, _, v in q_by_move)
                        is_multi = all(
                            n_cards >= 2
                            for _, _, n_cards, v in q_by_move
                            if v == best_q
                        )
                        view = game.view(state, root_seat)
                        obs_arr = np.zeros(OBS_DIM, dtype=np.float32)
                        encode_observation_into(view, DEFAULT_RULES, obs_arr)
                        best_q_by_aid: dict[int, int] = {}
                        for aid, _, _, v in q_by_move:
                            if aid not in best_q_by_aid or v > best_q_by_aid[aid]:
                                best_q_by_aid[aid] = v
                        states_data.append(
                            {
                                "obs": obs_arr,
                                "mask": int(view.mask),
                                "best_q": best_q,
                                "best_q_by_aid": best_q_by_aid,
                                "is_multi_opt": is_multi,
                            }
                        )
                        break
            lids = legal_ids(
                action_mask(state.hands[state.current], state.incumbent, game.rules)
            )
            state, _ = game.step(state, rng.choice(lids))

    obs_batch = torch.from_numpy(np.stack([s["obs"] for s in states_data]))
    arms_out: dict[str, Any] = {}
    for arm_id in ("A1_no_actcond", "C3_combo_only_no_res", "A2_no_direct", "F1_full"):
        seed_regrets_all: list[float] = []
        seed_regrets_single: list[float] = []
        seed_regrets_multi: list[float] = []
        seed_sps: list[float] = []
        macs_info: dict[str, int] = {}
        for s in (1, 2, 3):
            ckpt = find_run_checkpoint(run_dir, arm_id, steps, s)
            if ckpt is None:
                continue
            agent, _ = load_agent(str(ckpt), device="cpu")
            agent.eval()
            if not macs_info:
                macs_info = _analytical_dynamic_macs(agent)
            tel = read_metrics_summary(ckpt.parent) if False else None
            # Read mean sps from metrics.csv
            with (ckpt.parent / "metrics.csv").open("r", encoding="utf-8") as fh:
                sps_vals = [float(r["sps"]) for r in csv.DictReader(fh) if r.get("sps")]
                if sps_vals:
                    seed_sps.append(statistics.mean(sps_vals))

            with torch.no_grad():
                logits = agent.policy_logits(obs_batch)[:, :NUM_ACTIONS].numpy()
            r_all, r_sin, r_mul = [], [], []
            for idx, st in enumerate(states_data):
                lids = legal_ids(st["mask"])
                chosen_aid = max(lids, key=lambda a: float(logits[idx, a]))
                reg = float(st["best_q"] - st["best_q_by_aid"][chosen_aid])
                r_all.append(reg)
                if st["is_multi_opt"]:
                    r_mul.append(reg)
                else:
                    r_sin.append(reg)
            seed_regrets_all.append(statistics.mean(r_all))
            if r_sin:
                seed_regrets_single.append(statistics.mean(r_sin))
            if r_mul:
                seed_regrets_multi.append(statistics.mean(r_mul))
        arms_out[arm_id] = {
            **macs_info,
            "mean_sps": statistics.mean(seed_sps) if seed_sps else 0.0,
            "regret_all_mean": statistics.mean(seed_regrets_all),
            "regret_all_sd": statistics.stdev(seed_regrets_all) if len(seed_regrets_all) > 1 else 0.0,
            "regret_single_pass_mean": statistics.mean(seed_regrets_single) if seed_regrets_single else 0.0,
            "regret_multi_card_mean": statistics.mean(seed_regrets_multi) if seed_regrets_multi else 0.0,
            "regret_multi_card_sd": statistics.stdev(seed_regrets_multi) if len(seed_regrets_multi) > 1 else 0.0,
        }
    return {
        "n_states": len(states_data),
        "n_single_pass_opt": sum(1 for s in states_data if not s["is_multi_opt"]),
        "n_multi_card_opt": sum(1 for s in states_data if s["is_multi_opt"]),
        "arms": arms_out,
    }


def _posterior_sampler_audit(ckpt_path: Path, device_str: str = "cpu") -> dict[str, Any]:
    """Compare uniform count/reveal sampler q_unif against 1-step policy-filtered P_filt."""
    device = torch.device(device_str)
    agent, _ = load_agent(str(ckpt_path), device=device_str)
    agent.eval()
    game = Game(DEFAULT_RULES)
    rng = random.Random(8100)

    collected: list[tuple[GameState, GameState, int]] = []
    from itertools import combinations

    games_played = 0
    while len(collected) < 100 and games_played < 500:
        state = game.new(rng)
        games_played += 1
        while not state.done and len(collected) < 100:
            cur = state.current
            view = game.view(state, cur)
            obs_arr = np.zeros(OBS_DIM, dtype=np.float32)
            encode_observation_into(view, DEFAULT_RULES, obs_arr)
            with torch.no_grad():
                logits = agent.policy_logits(
                    torch.from_numpy(obs_arr).unsqueeze(0).to(device)
                ).cpu().numpy()[0]
            lids = legal_ids(view.mask)
            aid = max(lids, key=lambda a: float(logits[a]))
            suit = int(np.argmax(logits[NUM_ACTIONS:]))
            nxt, _ = game.step(state, aid, suit=suit)
            if (
                not nxt.done
                and nxt.current == (1 - cur)
                and len(nxt.draw_pile) == len(state.draw_pile)
                and 1 <= len(nxt.draw_pile) <= 4
            ):
                seat = nxt.current
                opp = cur
                n_opp = len(nxt.hands[opp])
                n_unseen = n_opp + len(nxt.draw_pile)
                if 1 <= n_opp <= 7 and math.comb(n_unseen, n_opp) <= 330:
                    if len(legal_ids(action_mask(nxt.hands[seat], nxt.incumbent, game.rules))) >= 2:
                        collected.append((state, nxt, aid))
            state = nxt

    tv_list, ll_gain_list, implausible_list, top1_agree, reg_list = [], [], [], [], []
    obs_buf = np.zeros(OBS_DIM, dtype=np.float32)
    for prev_st, cur_st, opp_aid in collected:
        seat = cur_st.current
        opp = 1 - seat
        played_cards = prev_st.hands[opp] - cur_st.hands[opp]
        # Reconstruct unseen pool directly from cur_st
        full_deck = set(cur_st.hands[0]) | set(cur_st.hands[1]) | set(cur_st.draw_pile) | set(cur_st.played) | set(cur_st.trick_cards)
        unseen_cards = sorted(
            full_deck - set(cur_st.hands[seat]) - set(cur_st.played) - set(cur_st.trick_cards),
            key=lambda c: (int(c.rank), -1 if c.suit is None else int(c.suit)),
        )
        opp_rev = cur_st.revealed[opp]
        fixed = [opp_rev] if (opp_rev is not None and opp_rev in unseen_cards) else []
        pool = [c for c in unseen_cards if c not in fixed]
        need = len(cur_st.hands[opp]) - len(fixed)
        if need < 0 or need > len(pool):
            continue

        worlds_opp = [frozenset(fixed) | frozenset(comb) for comb in combinations(pool, need)]
        true_opp = frozenset(cur_st.hands[opp])
        if true_opp not in worlds_opp:
            continue
        true_idx = worlds_opp.index(true_opp)

        # Evaluate P(opp_aid | prev_st with world w)
        prev_obs = np.empty((len(worlds_opp), OBS_DIM), dtype=np.float32)
        prev_masks = np.zeros((len(worlds_opp), NUM_ACTIONS), dtype=np.bool_)
        for m_i, w_opp in enumerate(worlds_opp):
            h_prev = w_opp | played_cards
            m_int = action_mask(h_prev, prev_st.incumbent, game.rules)
            prev_st_m = GameState(
                hands=(h_prev, prev_st.hands[1]) if opp == 0 else (prev_st.hands[0], h_prev),
                draw_pile=prev_st.draw_pile,
                scores=prev_st.scores,
                trick_points=prev_st.trick_points,
                trick_cards=prev_st.trick_cards,
                revealed=prev_st.revealed,
                current=opp,
                incumbent=prev_st.incumbent,
                last_player=prev_st.last_player,
                collected=prev_st.collected,
                phase=prev_st.phase,
                played=prev_st.played,
                empty_order=prev_st.empty_order,
                plays=prev_st.plays,
            )
            encode_observation_into(game.view(prev_st_m, opp), game.rules, obs_buf)
            prev_obs[m_i] = obs_buf
            for aid_l in legal_ids(m_int):
                prev_masks[m_i, aid_l] = True

        with torch.no_grad():
            t_obs = torch.from_numpy(prev_obs).to(device)
            t_logits = agent.policy_logits(t_obs)[:, :NUM_ACTIONS]
            t_masks = torch.from_numpy(prev_masks).to(device)
            t_logits = t_logits.masked_fill(~t_masks, -1e9)
            probs = torch.softmax(t_logits, dim=-1)[:, opp_aid].cpu().numpy()

        p_sum = float(probs.sum())
        if p_sum <= 1e-12:
            continue
        q_unif = np.full(len(worlds_opp), 1.0 / len(worlds_opp), dtype=np.float64)
        p_filt = probs.astype(np.float64) / p_sum
        tv = 0.5 * float(np.abs(q_unif - p_filt).sum())
        tv_list.append(tv)
        ll_gain_list.append(float(math.log(max(p_filt[true_idx], 1e-12)) - math.log(q_unif[true_idx])))
        implausible_list.append(float((probs < 0.05).mean()))

        # Compare 1-step critic Q_unif vs Q_filt across legal root candidates
        root_lids = legal_ids(action_mask(cur_st.hands[seat], cur_st.incumbent, game.rules))
        cand_obs = np.empty((len(worlds_opp) * len(root_lids), OBS_DIM), dtype=np.float32)
        cand_signs = np.empty((len(worlds_opp) * len(root_lids),), dtype=np.float64)
        cand_done_vals = np.zeros((len(worlds_opp) * len(root_lids),), dtype=np.float64)
        cand_is_done = np.zeros((len(worlds_opp) * len(root_lids),), dtype=np.bool_)
        draw_set_base = full_deck - set(cur_st.hands[seat]) - set(cur_st.played) - set(cur_st.trick_cards)
        ptr = 0
        for m_i, w_opp in enumerate(worlds_opp):
            d_cards = tuple(draw_set_base - w_opp)
            st_m = GameState(
                hands=(cur_st.hands[0], w_opp) if seat == 0 else (w_opp, cur_st.hands[1]),
                draw_pile=d_cards,
                scores=cur_st.scores,
                trick_points=cur_st.trick_points,
                trick_cards=cur_st.trick_cards,
                revealed=cur_st.revealed,
                current=seat,
                incumbent=cur_st.incumbent,
                last_player=cur_st.last_player,
                collected=cur_st.collected,
                phase=cur_st.phase,
                played=cur_st.played,
                empty_order=cur_st.empty_order,
                plays=cur_st.plays,
            )
            for aid_r in root_lids:
                nxt_m, _ = game.step(st_m, aid_r)
                if nxt_m.done:
                    cand_is_done[ptr] = True
                    cand_done_vals[ptr] = 1.0 if nxt_m.scores[seat] > nxt_m.scores[opp] else (-1.0 if nxt_m.scores[seat] < nxt_m.scores[opp] else 0.0)
                    cand_obs[ptr] = 0.0
                    cand_signs[ptr] = 1.0
                else:
                    encode_observation_into(game.view(nxt_m, nxt_m.current), game.rules, obs_buf)
                    cand_obs[ptr] = obs_buf
                    cand_signs[ptr] = 1.0 if nxt_m.current == seat else -1.0
                ptr += 1

        with torch.no_grad():
            vals_raw = agent.get_value(torch.from_numpy(cand_obs).to(device)).squeeze(-1).cpu().numpy()
        vals = np.where(cand_is_done, cand_done_vals, (vals_raw - 0.09) / 2.0 * cand_signs)
        mat = vals.reshape(len(worlds_opp), len(root_lids))
        q_u = (q_unif[:, None] * mat).sum(axis=0)
        q_f = (p_filt[:, None] * mat).sum(axis=0)
        a_u = int(np.argmax(q_u))
        a_f = int(np.argmax(q_f))
        top1_agree.append(1.0 if a_u == a_f else 0.0)
        reg_list.append(float(q_f[a_f] - q_f[a_u]))

    return {
        "n_states": len(tv_list),
        "tv_distance_mean": statistics.mean(tv_list),
        "tv_distance_median": statistics.median(tv_list),
        "true_world_loglik_gain_mean": statistics.mean(ll_gain_list),
        "frac_implausible_lt_005_mean": statistics.mean(implausible_list),
        "top1_agreement_rate": statistics.mean(top1_agree),
        "mean_value_regret_under_filt": statistics.mean(reg_list),
    }


def _f1_search_decomposition(
    ckpt_path: Path,
    *,
    device_str: str = "cuda",
    deal_seeds: list[int] | None = None,
    pairs: int = 80,
) -> dict[str, Any]:
    """4-step common-deal search attribution on F1_40m + win_first vs margin parity."""
    deal_seeds = deal_seeds or [0, 1, 2]
    device = torch.device(device_str)
    agent, _ = load_agent(str(ckpt_path), device=device_str)
    agent.eval()

    arms = {}
    for label, ob_mode, use_eg in (
        ("branch0_no_eg", 0, False),
        ("branch2_no_eg", 2, False),
        ("branch2_winfirst_eg", 2, True),
    ):
        cfg = ISMCTSConfig(
            search_mode="rollout",
            num_worlds=64,
            max_candidates=6,
            trunc_ply=3,
            max_rollout_ply=24,
            shared_root=True,
            opp_branch_mode=ob_mode,
            opp_branch_thresh=0.15,
            prior_weight=0.03,
            terminal_mode="arcsin",
            value_scale=2.0,
            leaf_bias=0.09,
            use_endgame=use_eg,
            endgame_mode="win_first",
        )
        pol = ISMCTSPolicy(agent, config=cfg, device=device, seed=1)
        try:
            arms[label] = run_paired_duel_inprocess(
                f"F1_40m_{label}",
                pol,
                "F1_40m_raw",
                pol.base_policy,
                deal_seeds=deal_seeds,
                pairs=pairs,
            )
        finally:
            pol.close()

    # Compare win_first (mode=1) vs margin (mode=0) W/D/L parity on 100 empty-draw states
    lib = load_mcts_lib()
    sess = lib.mcts_create(ctypes.c_uint64(7))
    game = Game(DEFAULT_RULES)
    wdl_agree = 0
    margin_exact_agree = 0
    n_eg = 0
    try:
        s_idx = 0
        while n_eg < 100 and s_idx < 2500:
            rng = random.Random(6000 + s_idx)
            s_idx += 1
            st = game.new(rng)
            while not st.done:
                if len(st.draw_pile) == 0 and 2 <= (len(st.hands[0]) + len(st.hands[1])) <= 12:
                    if len(_legal_action_pairs(game, st)) >= 2:
                        pr = extract_public_root(game.view(st, st.current), DEFAULT_RULES)
                        t0, s0, v0, n0 = ctypes.c_int32(-1), ctypes.c_int32(-1), ctypes.c_int32(0), ctypes.c_uint64(0)
                        t1, s1, v1, n1 = ctypes.c_int32(-1), ctypes.c_int32(-1), ctypes.c_int32(0), ctypes.c_uint64(0)
                        rc0 = lib.mcts_solve_endgame(
                            sess, pr["own_hand"], pr["played_bits"], pr["trick_bits"],
                            pr["rev0"], pr["rev1"], pr["score0"], pr["score1"],
                            pr["opp_count"], pr["trick_points"], pr["root_seat"], pr["last_player"],
                            pr["inc_kind"], pr["inc_family"], pr["inc_tier"], pr["inc_size"],
                            pr["inc_top_rank"], pr["inc_top_suit"], pr["empty_len"], pr["empty0"], pr["empty1"],
                            0, 2_000_000, 1, ctypes.byref(t0), ctypes.byref(s0), ctypes.byref(v0), ctypes.byref(n0)
                        )
                        rc1 = lib.mcts_solve_endgame(
                            sess, pr["own_hand"], pr["played_bits"], pr["trick_bits"],
                            pr["rev0"], pr["rev1"], pr["score0"], pr["score1"],
                            pr["opp_count"], pr["trick_points"], pr["root_seat"], pr["last_player"],
                            pr["inc_kind"], pr["inc_family"], pr["inc_tier"], pr["inc_size"],
                            pr["inc_top_rank"], pr["inc_top_suit"], pr["empty_len"], pr["empty0"], pr["empty1"],
                            1, 2_000_000, 1, ctypes.byref(t1), ctypes.byref(s1), ctypes.byref(v1), ctypes.byref(n1)
                        )
                        if rc0 == 1 and rc1 == 1:
                            n_eg += 1
                            sgn0 = 1 if v0.value > 0 else (-1 if v0.value < 0 else 0)
                            sgn1 = 1 if v1.value > 0 else (-1 if v1.value < 0 else 0)
                            if sgn0 == sgn1:
                                wdl_agree += 1
                            if v0.value == v1.value:
                                margin_exact_agree += 1
                        break
                lids = legal_ids(action_mask(st.hands[st.current], st.incumbent, game.rules))
                st, _ = game.step(st, rng.choice(lids))
    finally:
        lib.mcts_free(sess)

    return {
        "deal_seeds": deal_seeds,
        "pairs_per_seed": pairs,
        "arms_vs_raw": arms,
        "winfirst_vs_margin_states": n_eg,
        "winfirst_vs_margin_wdl_agree_rate": wdl_agree / max(1, n_eg),
        "winfirst_vs_margin_exact_margin_rate": margin_exact_agree / max(1, n_eg),
    }


def run_v4_diagnostics(
    *,
    run_dir: Path,
    ckpt_path: Path,
    out_dir: Path,
    steps: int = 20_000_000,
    device_str: str = "cpu",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_audit = _sign_aligned_clip_audit(run_dir, steps=steps)
    flops_audit = _flops_and_rare_template_audit(run_dir, steps=steps)
    post_audit = _posterior_sampler_audit(ckpt_path, device_str=device_str)
    search_decomp = _f1_search_decomposition(ckpt_path, device_str=device_str)
    doc = {
        "sign_aligned_clip_audit": clip_audit,
        "flops_and_rare_template_audit": flops_audit,
        "posterior_sampler_audit": post_audit,
        "f1_search_decomposition": search_decomp,
    }
    (out_dir / "v4_diagnostics.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# v4 Reviewer Diagnostics",
        "",
        "## 1. Advantage-Sign-Aligned Spurious Clipping (A3_no_suitmask, 3 seeds)",
        f"- Two-sided spurious excursion: **{100.0 * clip_audit['two_sided_mean']:.2f}%**",
        f"- Sign-aligned active spurious clip: **{100.0 * clip_audit['sign_aligned_mean']:.2f}%** ({100.0 * clip_audit['active_share_mean']:.1f}% of excursions)",
        f"- Relative clipped-surrogate gradient L2 discrepancy: **{clip_audit['rel_grad_l2_diff_mean']:.3f}x**",
        "",
        "## 2. Dynamic Policy MACs, SPS & Stratified Endgame Regret (150 states)",
        "| Arm | Policy MACs | Mean SPS | Regret All | Single/Pass | Multi-Card |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for aid, d in flops_audit["arms"].items():
        lines.append(
            f"| `{aid}` | {d['total_policy_macs']:,} | {d['mean_sps']:,.0f} | "
            f"{d['regret_all_mean']:.2f} | {d['regret_single_pass_mean']:.2f} | {d['regret_multi_card_mean']:.2f} |"
        )
    lines.extend([
        "",
        "## 3. Small-State Posterior Mismatch Audit",
        f"- States: {post_audit['n_states']} | TV(q_unif, P_filt) = **{post_audit['tv_distance_mean']:.3f}** (median {post_audit['tv_distance_median']:.3f})",
        f"- True-world log-prob gain: **+{post_audit['true_world_loglik_gain_mean']:.3f} nats** | Implausible (<0.05) uniform worlds: **{100.0 * post_audit['frac_implausible_lt_005_mean']:.1f}%**",
        f"- Top-1 candidate agreement: **{100.0 * post_audit['top1_agreement_rate']:.1f}%** | Mean regret under P_filt: **{post_audit['mean_value_regret_under_filt']:.4f}**",
        "",
        "## 4. F1_40m 4-Step Search Decomposition (K=64, H=3, C=6, 240 deals)",
    ])
    for lbl, r in search_decomp["arms_vs_raw"].items():
        ed = r["combined"]["elo_diff"]
        lines.append(f"- `{lbl}` vs raw: **{ed['mean']:+.1f}** [{ed['ci'][0]:+.1f}, {ed['ci'][1]:+.1f}] Elo")
    lines.append(
        f"- `win_first` vs `margin` minimax ({search_decomp['winfirst_vs_margin_states']} states): "
        f"W/D/L agree = **{100.0 * search_decomp['winfirst_vs_margin_wdl_agree_rate']:.1f}%**, "
        f"exact margin agree = **{100.0 * search_decomp['winfirst_vs_margin_exact_margin_rate']:.1f}%**"
    )
    (out_dir / "v4_diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return doc


def _f1_multiseed_search_replication(
    run_dir: Path,
    *,
    steps: int = 20_000_000,
    device_str: str = "cuda",
    deal_seeds: list[int] | None = None,
    pairs: int = 80,
) -> dict[str, Any]:
    """Replicate rollout + win_first endgame search across the 3 independent F1_full 20M seeds."""
    from research.run_paper_search_study import run_paired_duel_inprocess
    from research.run_paper_tier2 import student_t_95_ci

    deal_seeds = deal_seeds or [0, 1, 2]
    device = torch.device(device_str)
    per_seed: list[dict[str, Any]] = []
    seed_elos: list[float] = []
    seed_wrs: list[float] = []

    for s in (1, 2, 3):
        ckpt = find_run_checkpoint(run_dir, "F1_full", steps, s)
        if ckpt is None:
            raise FileNotFoundError(f"Missing F1_full checkpoint for seed={s}, steps={steps}")
        agent, _ = load_agent(str(ckpt), device=device_str)
        agent.eval()
        cfg = ISMCTSConfig(
            search_mode="rollout",
            num_worlds=64,
            max_candidates=6,
            trunc_ply=3,
            max_rollout_ply=24,
            shared_root=True,
            opp_branch_mode=2,
            opp_branch_thresh=0.15,
            prior_weight=0.03,
            terminal_mode="arcsin",
            value_scale=2.0,
            leaf_bias=0.09,
            use_endgame=True,
            endgame_mode="win_first",
        )
        pol = ISMCTSPolicy(agent, config=cfg, device=device, seed=s)
        try:
            duel = run_paired_duel_inprocess(
                f"F1_20m_s{s}_search",
                pol,
                f"F1_20m_s{s}_raw",
                pol.base_policy,
                deal_seeds=deal_seeds,
                pairs=pairs,
            )
        finally:
            pol.close()
        elo = float(duel["combined"]["elo_diff"]["mean"])
        wr = float(duel["combined"]["winrate"]["mean"])
        seed_elos.append(elo)
        seed_wrs.append(wr)
        print(f"[v6] F1_full 20M seed={s} search vs raw: {elo:+.1f} Elo (WR={100*wr:.1f}%)", flush=True)
        per_seed.append(
            {
                "seed": s,
                "ckpt": str(ckpt),
                "elo_diff": elo,
                "elo_diff_ci": duel["combined"]["elo_diff"]["ci"],
                "winrate": wr,
                "mean_score_diff": float(duel["combined"]["mean_score_diff"]["mean"]),
            }
        )

    return {
        "steps": steps,
        "deal_seeds": deal_seeds,
        "pairs_per_deal_seed": pairs,
        "deals_per_training_seed": len(deal_seeds) * pairs,
        "per_seed": per_seed,
        "seed_elos": seed_elos,
        "seed_wrs": seed_wrs,
        "student_t_95": student_t_95_ci(seed_elos),
    }


class _KeyDoorParamEnv:
    """Vectorized 7x7 Key-Chest sequential MDP with conditionally inert action parameters.

    Action space: MultiDiscrete([6, 8])
      - a0 in {0:N, 1:S, 2:W, 3:E, 4:pickup_key, 5:unlock_adjacent_chest}
      - a1 in {0..7}: chest unlock code, active iff a0 == 5 (I(s, a0) = 1[a0 == 5]).
    """

    OBS_DIM = 32
    MAX_STEPS = 40

    def __init__(self, num_envs: int, seed: int = 0) -> None:
        self.num_envs = int(num_envs)
        self.rng = np.random.default_rng(seed)
        self.agent_xy = np.zeros((self.num_envs, 2), dtype=np.int64)
        self.has_key = np.zeros((self.num_envs,), dtype=np.bool_)
        self.key_xy = np.zeros((self.num_envs, 2), dtype=np.int64)
        self.chest_xy = np.zeros((self.num_envs, 3, 2), dtype=np.int64)
        self.chest_open = np.zeros((self.num_envs, 3), dtype=np.bool_)
        self.chest_code = np.zeros((self.num_envs, 3), dtype=np.int64)
        self.steps = np.zeros((self.num_envs,), dtype=np.int64)
        self.reset_all()

    def _reset_indices(self, idx: np.ndarray) -> None:
        for i in idx.tolist():
            coords = self.rng.choice(49, size=5, replace=False)
            pts = np.stack([coords // 7, coords % 7], axis=-1)
            self.agent_xy[i] = pts[0]
            self.key_xy[i] = pts[1]
            self.chest_xy[i] = pts[2:5]
            self.has_key[i] = False
            self.chest_open[i] = False
            self.chest_code[i] = self.rng.integers(0, 8, size=3)
            self.steps[i] = 0

    def reset_all(self) -> np.ndarray:
        self._reset_indices(np.arange(self.num_envs))
        return self._obs()

    def _obs(self) -> np.ndarray:
        obs = np.zeros((self.num_envs, self.OBS_DIM), dtype=np.float32)
        obs[:, 0:2] = self.agent_xy / 6.0
        obs[:, 2] = self.has_key.astype(np.float32)
        obs[:, 3:5] = self.key_xy / 6.0
        for j in range(3):
            base = 5 + 3 * j
            obs[:, base : base + 2] = self.chest_xy[:, j, :] / 6.0
            obs[:, base + 2] = self.chest_open[:, j].astype(np.float32)
            obs[:, 17 + j] = self.chest_code[:, j] / 7.0
        dist = np.abs(self.chest_xy - self.agent_xy[:, None, :]).sum(axis=-1)
        adj = (dist <= 1) & (~self.chest_open) & self.has_key[:, None]
        obs[:, 14:17] = adj.astype(np.float32)
        for j in range(3):
            m = adj[:, j]
            if np.any(m):
                obs[m, 20 + self.chest_code[m, j]] = 1.0
        obs[:, 28] = self.steps / float(self.MAX_STEPS)
        obs[:, 29] = self.chest_open.sum(axis=-1) / 3.0
        obs[:, 30] = np.abs(self.key_xy - self.agent_xy).sum(axis=-1) / 12.0
        closed_dist = np.where(~self.chest_open, dist, 12)
        obs[:, 31] = closed_dist.min(axis=-1) / 12.0
        return obs

    def step(self, a0: np.ndarray, a1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rew = np.full((self.num_envs,), -0.01, dtype=np.float32)
        self.steps += 1

        # Movement a0 in {0:N, 1:S, 2:W, 3:E}
        m0 = a0 == 0
        self.agent_xy[m0, 0] = np.maximum(0, self.agent_xy[m0, 0] - 1)
        m1 = a0 == 1
        self.agent_xy[m1, 0] = np.minimum(6, self.agent_xy[m1, 0] + 1)
        m2 = a0 == 2
        self.agent_xy[m2, 1] = np.maximum(0, self.agent_xy[m2, 1] - 1)
        m3 = a0 == 3
        self.agent_xy[m3, 1] = np.minimum(6, self.agent_xy[m3, 1] + 1)

        # Pickup key a0 == 4
        on_key = (a0 == 4) & (~self.has_key) & np.all(self.agent_xy == self.key_xy, axis=-1)
        self.has_key[on_key] = True
        rew[on_key] += 0.2

        # Unlock chest a0 == 5 with code a1
        unlock_try = (a0 == 5) & self.has_key
        if np.any(unlock_try):
            dist = np.abs(self.chest_xy - self.agent_xy[:, None, :]).sum(axis=-1)
            adj = (dist <= 1) & (~self.chest_open)
            for j in range(3):
                hit = unlock_try & adj[:, j] & (a1 == self.chest_code[:, j]) & (~self.chest_open[:, j])
                self.chest_open[hit, j] = True
                rew[hit] += 1.0
                miss = unlock_try & adj[:, j] & (a1 != self.chest_code[:, j]) & (~self.chest_open[:, j])
                rew[miss] -= 0.05

        solved = self.chest_open.all(axis=-1)
        rew[solved] += 0.5
        done = solved | (self.steps >= self.MAX_STEPS)
        if np.any(done):
            self._reset_indices(np.where(done)[0])
        return self._obs(), rew, done, solved


def _run_one_keydoor_seed(task: tuple[str, bool, bool, int]) -> tuple[str, dict[str, float]]:
    import torch.nn as nn
    from torch.distributions import Categorical

    torch.set_num_threads(1)
    arm_name, mask_ratio, mask_ent, seed = task

    class _PolicyNet(nn.Module):
        def __init__(self, obs_dim: int = 32, hidden: int = 64) -> None:
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
            )
            self.head0 = nn.Linear(hidden, 6)
            self.head1 = nn.Linear(hidden, 8)
            self.val = nn.Linear(hidden, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head0(h), self.head1(h), self.val(h).squeeze(-1)

    num_envs = 64
    num_steps = 32
    num_updates = 350  # 716,800 env steps per seed
    gamma = 0.99
    gae_lambda = 0.95
    clip_coef = 0.1
    ent_coef = 0.02
    vf_coef = 0.5

    torch.manual_seed(1000 + seed)
    np.random.seed(1000 + seed)
    env = _KeyDoorParamEnv(num_envs=num_envs, seed=1000 + seed)
    net = _PolicyNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)

    obs_np = env.reset_all()
    obs_buf = torch.zeros(num_steps, num_envs, env.OBS_DIM)
    a0_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    a1_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    lp0_buf = torch.zeros(num_steps, num_envs)
    lp1_buf = torch.zeros(num_steps, num_envs)
    rew_buf = torch.zeros(num_steps, num_envs)
    done_buf = torch.zeros(num_steps, num_envs)
    val_buf = torch.zeros(num_steps, num_envs)
    act_buf = torch.zeros(num_steps, num_envs)

    inert_fracs: list[float] = []
    clipfracs: list[float] = []
    spurious_clips: list[float] = []

    for _ in range(num_updates):
        with torch.no_grad():
            for t in range(num_steps):
                obs_t = torch.from_numpy(obs_np)
                obs_buf[t] = obs_t
                l0, l1, v = net(obs_t)
                d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                a0 = d0.sample()
                a1 = d1.sample()
                a0_buf[t] = a0
                a1_buf[t] = a1
                lp0_buf[t] = d0.log_prob(a0)
                lp1_buf[t] = d1.log_prob(a1)
                val_buf[t] = v
                act_buf[t] = (a0 == 5).float()
                obs_np, rew_np, done_np, _ = env.step(a0.numpy(), a1.numpy())
                rew_buf[t] = torch.from_numpy(rew_np)
                done_buf[t] = torch.from_numpy(done_np.astype(np.float32))

            _, _, next_v = net(torch.from_numpy(obs_np))
            adv = torch.zeros_like(rew_buf)
            lastgaelam = torch.zeros(num_envs)
            for t in reversed(range(num_steps)):
                nextnonterminal = 1.0 - done_buf[t]
                nextvalues = next_v if t == num_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * nextvalues * nextnonterminal - val_buf[t]
                lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
                adv[t] = lastgaelam
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, env.OBS_DIM)
        b_a0 = a0_buf.reshape(-1)
        b_a1 = a1_buf.reshape(-1)
        b_lp0 = lp0_buf.reshape(-1)
        b_lp1 = lp1_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_act = act_buf.reshape(-1)
        inert_fracs.append(float((1.0 - b_act).mean().item()))

        n_batch = b_obs.shape[0]
        mb_size = n_batch // 4
        for _epoch in range(4):
            perm = torch.randperm(n_batch)
            for start in range(0, n_batch, mb_size):
                idx = perm[start : start + mb_size]
                l0, l1, v = net(b_obs[idx])
                d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                new_lp0 = d0.log_prob(b_a0[idx])
                new_lp1 = d1.log_prob(b_a1[idx])
                act_m = b_act[idx]
                inert_m = 1.0 - act_m

                log_r0 = new_lp0 - b_lp0[idx]
                log_r1 = new_lp1 - b_lp1[idx]
                r0 = torch.exp(log_r0)
                if mask_ratio:
                    ratio = torch.exp(log_r0 + act_m * log_r1)
                else:
                    ratio = torch.exp(log_r0 + log_r1)

                mb_adv = b_adv[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                with torch.no_grad():
                    clip_tot = ((ratio - 1.0).abs() > clip_coef).float().mean().item()
                    clipfracs.append(clip_tot)
                    if not mask_ratio:
                        pos_sp = (mb_adv > 0) & (r0 <= 1.0 + clip_coef) & (ratio > 1.0 + clip_coef)
                        neg_sp = (mb_adv < 0) & (r0 >= 1.0 - clip_coef) & (ratio < 1.0 - clip_coef)
                        sp = (inert_m.bool() & (pos_sp | neg_sp)).float().mean().item()
                    else:
                        sp = 0.0
                    spurious_clips.append(sp)

                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                ent = d0.entropy() + (act_m * d1.entropy() if mask_ent else d1.entropy())
                loss = pg_loss - ent_coef * ent.mean() + vf_coef * v_loss

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

    eval_env = _KeyDoorParamEnv(num_envs=256, seed=5000 + seed)
    e_obs = eval_env.reset_all()
    ep_ret = np.zeros(256, dtype=np.float64)
    ep_done = np.zeros(256, dtype=np.bool_)
    ep_solved = np.zeros(256, dtype=np.bool_)
    with torch.no_grad():
        for _t in range(eval_env.MAX_STEPS):
            l0, l1, _ = net(torch.from_numpy(e_obs))
            a0 = l0.argmax(dim=-1).numpy()
            a1 = l1.argmax(dim=-1).numpy()
            e_obs, r, d, s = eval_env.step(a0, a1)
            ep_ret[~ep_done] += r[~ep_done]
            ep_solved[~ep_done] |= s[~ep_done]
            ep_done |= d
            if ep_done.all():
                break

    return arm_name, {
        "seed": float(seed),
        "mean_return": float(ep_ret.mean()),
        "solve_rate": float(ep_solved.mean()),
        "inert_frac": float(statistics.mean(inert_fracs)),
        "clipfrac": float(statistics.mean(clipfracs)),
        "spurious_inert_clipfrac": float(statistics.mean(spurious_clips)),
    }


def _second_env_inert_ratio_masking(*, num_seeds: int = 10) -> dict[str, Any]:
    """10-seed PPO validation on KeyDoorParamEnv isolating inert ratio masking."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from research.run_paper_tier2 import student_t_95_ci

    arms_cfg = (
        ("unmasked_ppo", False, False),
        ("ratio_mask_only", True, False),
        ("full_inert_mask", True, True),
    )
    tasks = [
        (arm_name, mask_ratio, mask_ent, seed)
        for arm_name, mask_ratio, mask_ent in arms_cfg
        for seed in range(num_seeds)
    ]
    per_arm_seeds: dict[str, list[dict[str, float]]] = {a[0]: [] for a in arms_cfg}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as ex:
        for arm_name, row in ex.map(_run_one_keydoor_seed, tasks):
            per_arm_seeds[arm_name].append(row)
    for rows in per_arm_seeds.values():
        rows.sort(key=lambda r: r["seed"])
    print("[v6] KeyDoorParamEnv 30 runs complete.", flush=True)
    num_envs, num_steps, num_updates = 64, 32, 350

    summary_arms: dict[str, Any] = {}
    for arm_name, rows in per_arm_seeds.items():
        rets = [r["mean_return"] for r in rows]
        sols = [r["solve_rate"] for r in rows]
        summary_arms[arm_name] = {
            "per_seed": rows,
            "return_t95": student_t_95_ci(rets),
            "solve_rate_t95": student_t_95_ci(sols),
            "inert_frac_mean": statistics.mean(r["inert_frac"] for r in rows),
            "clipfrac_mean": statistics.mean(r["clipfrac"] for r in rows),
            "spurious_inert_clipfrac_mean": statistics.mean(r["spurious_inert_clipfrac"] for r in rows),
        }

    u_ret = [r["mean_return"] for r in per_arm_seeds["unmasked_ppo"]]
    rm_ret = [r["mean_return"] for r in per_arm_seeds["ratio_mask_only"]]
    fm_ret = [r["mean_return"] for r in per_arm_seeds["full_inert_mask"]]
    u_sol = [r["solve_rate"] for r in per_arm_seeds["unmasked_ppo"]]
    rm_sol = [r["solve_rate"] for r in per_arm_seeds["ratio_mask_only"]]
    fm_sol = [r["solve_rate"] for r in per_arm_seeds["full_inert_mask"]]

    return {
        "env": "KeyDoorParamEnv",
        "num_seeds": num_seeds,
        "steps_per_seed": num_envs * num_steps * num_updates,
        "arms": summary_arms,
        "paired_contrasts": {
            "ratio_mask_vs_unmasked_return": student_t_95_ci([a - b for a, b in zip(rm_ret, u_ret)]),
            "full_mask_vs_unmasked_return": student_t_95_ci([a - b for a, b in zip(fm_ret, u_ret)]),
            "ratio_mask_vs_unmasked_solve": student_t_95_ci([a - b for a, b in zip(rm_sol, u_sol)]),
            "full_mask_vs_unmasked_solve": student_t_95_ci([a - b for a, b in zip(fm_sol, u_sol)]),
        },
    }


def _phase_stratified_history_proposal_audit(
    ckpt_path: Path, *, device_str: str = "cpu"
) -> dict[str, Any]:
    """Compare K=32 uniform vs. multi-step history-filtered world proposals by stock phase."""
    from itertools import combinations

    agent, _ = load_agent(str(ckpt_path), device=device_str)
    agent.eval()
    device = torch.device(device_str)
    game = Game(DEFAULT_RULES)
    rng = random.Random(202612)
    np_rng = np.random.default_rng(202612)

    phases = {
        "mid_stock_d3_4": [],
        "late_stock_d1_2": [],
    }
    games_played = 0
    while (len(phases["mid_stock_d3_4"]) < 50 or len(phases["late_stock_d1_2"]) < 50) and games_played < 900:
        state = game.new(rng)
        games_played += 1
        opp_hist: list[tuple[GameState, GameState, int]] = []
        while not state.done:
            cur = state.current
            view = game.view(state, cur)
            obs_arr = np.zeros(OBS_DIM, dtype=np.float32)
            encode_observation_into(view, DEFAULT_RULES, obs_arr)
            with torch.no_grad():
                logits = agent.policy_logits(
                    torch.from_numpy(obs_arr).unsqueeze(0).to(device)
                ).cpu().numpy()[0]
            lids = legal_ids(view.mask)
            aid = max(lids, key=lambda a: float(logits[a]))
            suit = int(np.argmax(logits[NUM_ACTIONS:]))
            nxt, _ = game.step(state, aid, suit=suit)

            if not nxt.done and len(nxt.draw_pile) == len(state.draw_pile):
                opp_hist.append((state, nxt, aid))
                if len(opp_hist) > 6:
                    opp_hist = opp_hist[-6:]
            elif len(nxt.draw_pile) != len(state.draw_pile):
                opp_hist = []

            if not nxt.done and nxt.current == (1 - cur) and len(opp_hist) >= 1:
                d_len = len(nxt.draw_pile)
                pkey = (
                    "mid_stock_d3_4"
                    if d_len in (3, 4)
                    else ("late_stock_d1_2" if d_len in (1, 2) else None)
                )
                if pkey is not None and len(phases[pkey]) < 50:
                    seat = nxt.current
                    opp = cur
                    n_opp = len(nxt.hands[opp])
                    n_unseen = n_opp + d_len
                    if 1 <= n_opp <= 7 and math.comb(n_unseen, n_opp) <= 330:
                        if len(legal_ids(action_mask(nxt.hands[seat], nxt.incumbent, game.rules))) >= 2:
                            # Take up to last 3 opponent transitions in opp_hist
                            opp_steps = [(p, c, a) for (p, c, a) in opp_hist if p.current == opp][-3:]
                            if opp_steps:
                                phases[pkey].append((nxt, opp_steps))
                                opp_hist = []
            state = nxt

    out_phases: dict[str, Any] = {}
    obs_buf = np.zeros(OBS_DIM, dtype=np.float32)
    for pkey, items in phases.items():
        tv_l, top1_exact_l, top1_u32_l, top1_h32_l, reg_u32_l, reg_h32_l = [], [], [], [], [], []
        for cur_st, opp_steps in items:
            seat = cur_st.current
            opp = 1 - seat
            full_deck = set(cur_st.hands[0]) | set(cur_st.hands[1]) | set(cur_st.draw_pile) | set(cur_st.played) | set(cur_st.trick_cards)
            unseen_cards = sorted(
                full_deck - set(cur_st.hands[seat]) - set(cur_st.played) - set(cur_st.trick_cards),
                key=lambda c: (int(c.rank), -1 if c.suit is None else int(c.suit)),
            )
            opp_rev = cur_st.revealed[opp]
            fixed = [opp_rev] if (opp_rev is not None and opp_rev in unseen_cards) else []
            pool = [c for c in unseen_cards if c not in fixed]
            need = len(cur_st.hands[opp]) - len(fixed)
            if need < 0 or need > len(pool):
                continue
            worlds_opp = [frozenset(fixed) | frozenset(comb) for comb in combinations(pool, need)]
            if not worlds_opp:
                continue

            log_w = np.zeros(len(worlds_opp), dtype=np.float64)
            valid_hist = True
            for prev_s, step_s, opp_aid in opp_steps:
                # Cards played by opp between step_s and cur_st
                played_since = set(prev_s.hands[opp]) - set(cur_st.hands[opp])
                prev_obs = np.empty((len(worlds_opp), OBS_DIM), dtype=np.float32)
                prev_masks = np.zeros((len(worlds_opp), NUM_ACTIONS), dtype=np.bool_)
                for m_i, w_opp in enumerate(worlds_opp):
                    h_prev = w_opp | played_since
                    m_int = action_mask(h_prev, prev_s.incumbent, game.rules)
                    if not ((m_int >> opp_aid) & 1):
                        prev_masks[m_i, :] = True
                        prev_obs[m_i] = 0.0
                    else:
                        prev_st_m = GameState(
                            hands=(h_prev, prev_s.hands[1]) if opp == 0 else (prev_s.hands[0], h_prev),
                            draw_pile=prev_s.draw_pile,
                            scores=prev_s.scores,
                            trick_points=prev_s.trick_points,
                            trick_cards=prev_s.trick_cards,
                            revealed=prev_s.revealed,
                            current=opp,
                            incumbent=prev_s.incumbent,
                            last_player=prev_s.last_player,
                            collected=prev_s.collected,
                            phase=prev_s.phase,
                            played=prev_s.played,
                            empty_order=prev_s.empty_order,
                            plays=prev_s.plays,
                        )
                        encode_observation_into(game.view(prev_st_m, opp), game.rules, obs_buf)
                        prev_obs[m_i] = obs_buf
                        for aid_l in legal_ids(m_int):
                            prev_masks[m_i, aid_l] = True
                with torch.no_grad():
                    t_obs = torch.from_numpy(prev_obs).to(device)
                    t_logits = agent.policy_logits(t_obs)[:, :NUM_ACTIONS]
                    t_masks = torch.from_numpy(prev_masks).to(device)
                    probs = torch.softmax(t_logits.masked_fill(~t_masks, -1e9), dim=-1)[:, opp_aid].cpu().numpy()
                for m_i, w_opp in enumerate(worlds_opp):
                    h_prev = w_opp | played_since
                    m_int = action_mask(h_prev, prev_s.incumbent, game.rules)
                    if not ((m_int >> opp_aid) & 1):
                        log_w[m_i] = -1e9
                    else:
                        log_w[m_i] += math.log(max(float(probs[m_i]), 1e-12))

            max_lw = float(log_w.max())
            if max_lw <= -1e8:
                continue
            w_prob = np.exp(log_w - max_lw)
            p_hist = w_prob / float(w_prob.sum())
            q_unif = np.full(len(worlds_opp), 1.0 / len(worlds_opp), dtype=np.float64)
            tv_l.append(0.5 * float(np.abs(q_unif - p_hist).sum()))

            root_lids = legal_ids(action_mask(cur_st.hands[seat], cur_st.incumbent, game.rules))
            cand_obs = np.empty((len(worlds_opp) * len(root_lids), OBS_DIM), dtype=np.float32)
            cand_signs = np.empty((len(worlds_opp) * len(root_lids),), dtype=np.float64)
            cand_done_vals = np.zeros((len(worlds_opp) * len(root_lids),), dtype=np.float64)
            cand_is_done = np.zeros((len(worlds_opp) * len(root_lids),), dtype=np.bool_)
            draw_set_base = full_deck - set(cur_st.hands[seat]) - set(cur_st.played) - set(cur_st.trick_cards)
            ptr = 0
            for w_opp in worlds_opp:
                d_cards = tuple(draw_set_base - w_opp)
                st_m = GameState(
                    hands=(cur_st.hands[0], w_opp) if seat == 0 else (w_opp, cur_st.hands[1]),
                    draw_pile=d_cards,
                    scores=cur_st.scores,
                    trick_points=cur_st.trick_points,
                    trick_cards=cur_st.trick_cards,
                    revealed=cur_st.revealed,
                    current=seat,
                    incumbent=cur_st.incumbent,
                    last_player=cur_st.last_player,
                    collected=cur_st.collected,
                    phase=cur_st.phase,
                    played=cur_st.played,
                    empty_order=cur_st.empty_order,
                    plays=cur_st.plays,
                )
                for aid_r in root_lids:
                    nxt_m, _ = game.step(st_m, aid_r)
                    if nxt_m.done:
                        cand_is_done[ptr] = True
                        cand_done_vals[ptr] = 1.0 if nxt_m.scores[seat] > nxt_m.scores[opp] else (-1.0 if nxt_m.scores[seat] < nxt_m.scores[opp] else 0.0)
                        cand_obs[ptr] = 0.0
                        cand_signs[ptr] = 1.0
                    else:
                        encode_observation_into(game.view(nxt_m, nxt_m.current), game.rules, obs_buf)
                        cand_obs[ptr] = obs_buf
                        cand_signs[ptr] = 1.0 if nxt_m.current == seat else -1.0
                    ptr += 1

            with torch.no_grad():
                vals_raw = agent.get_value(torch.from_numpy(cand_obs).to(device)).squeeze(-1).cpu().numpy()
            vals = np.where(cand_is_done, cand_done_vals, (vals_raw - 0.09) / 2.0 * cand_signs)
            mat = vals.reshape(len(worlds_opp), len(root_lids))

            q_exact_hist = (p_hist[:, None] * mat).sum(axis=0)
            q_exact_unif = (q_unif[:, None] * mat).sum(axis=0)
            a_star = int(np.argmax(q_exact_hist))
            top1_exact_l.append(1.0 if int(np.argmax(q_exact_unif)) == a_star else 0.0)

            idx_u32 = np_rng.integers(0, len(worlds_opp), size=32)
            idx_h32 = np_rng.choice(len(worlds_opp), size=32, replace=True, p=p_hist)
            a_u32 = int(np.argmax(mat[idx_u32].mean(axis=0)))
            a_h32 = int(np.argmax(mat[idx_h32].mean(axis=0)))
            top1_u32_l.append(1.0 if a_u32 == a_star else 0.0)
            top1_h32_l.append(1.0 if a_h32 == a_star else 0.0)
            reg_u32_l.append(float(q_exact_hist[a_star] - q_exact_hist[a_u32]))
            reg_h32_l.append(float(q_exact_hist[a_star] - q_exact_hist[a_h32]))

        out_phases[pkey] = {
            "n_states": len(tv_l),
            "tv_mean": statistics.mean(tv_l),
            "exact_unif_top1_agree": statistics.mean(top1_exact_l),
            "unif_k32_top1_agree": statistics.mean(top1_u32_l),
            "hist_k32_top1_agree": statistics.mean(top1_h32_l),
            "unif_k32_regret": statistics.mean(reg_u32_l),
            "hist_k32_regret": statistics.mean(reg_h32_l),
        }
    return out_phases


def run_v6_diagnostics(
    *,
    run_dir: Path,
    ckpt_path: Path,
    out_dir: Path,
    steps: int = 20_000_000,
    device_str: str = "cpu",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    f1_rep = _f1_multiseed_search_replication(run_dir, steps=steps, device_str=device_str)
    sec_env = _second_env_inert_ratio_masking(num_seeds=10)
    phase_prop = _phase_stratified_history_proposal_audit(ckpt_path, device_str=device_str)
    doc = {
        "f1_multiseed_search_replication": f1_rep,
        "second_env_inert_ratio_masking": sec_env,
        "phase_stratified_history_proposal_audit": phase_prop,
    }
    (out_dir / "v6_diagnostics.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf-8"
    )
    st = f1_rep["student_t_95"]
    rm_ret = sec_env["paired_contrasts"]["ratio_mask_vs_unmasked_return"]
    fm_ret = sec_env["paired_contrasts"]["full_mask_vs_unmasked_return"]
    rm_sol = sec_env["paired_contrasts"]["ratio_mask_vs_unmasked_solve"]
    lines = [
        "# v6 Reviewer Diagnostics",
        "",
        "## 1. Multi-Seed F1_full 20M Search Replication (3 seeds x 360 paired deals = 2,160 games)",
        f"- Per-seed Elos: {', '.join(f'{x:+.1f}' for x in f1_rep['seed_elos'])}",
        f"- Mean: **{st['mean']:+.1f}** (SD {st['sd']:.1f}), df=2 t-CI: **[{st['ci_low']:+.1f}, {st['ci_high']:+.1f}]**",
        "",
        "## 2. Second Environment: KeyDoorParamEnv (10 seeds, 716.8k steps/seed)",
        f"- `ratio_mask_only - unmasked_ppo` Return: **{rm_ret['mean']:+.3f}** [{rm_ret['ci_low']:+.3f}, {rm_ret['ci_high']:+.3f}] | Solve rate: **{100*rm_sol['mean']:+.1f}%** [{100*rm_sol['ci_low']:+.1f}%, {100*rm_sol['ci_high']:+.1f}%]",
        f"- `full_inert_mask - unmasked_ppo` Return: **{fm_ret['mean']:+.3f}** [{fm_ret['ci_low']:+.3f}, {fm_ret['ci_high']:+.3f}]",
        "",
        "## 3. Phase-Stratified Multi-Step History Proposal Audit (K=32)",
    ]
    for pkey, pd in phase_prop.items():
        lines.append(
            f"- `{pkey}` (n={pd['n_states']}): TV={pd['tv_mean']:.3f}, "
            f"unif_K32 top1={100*pd['unif_k32_top1_agree']:.1f}% (regret={pd['unif_k32_regret']:.4f}) vs "
            f"hist_K32 top1={100*pd['hist_k32_top1_agree']:.1f}% (regret={pd['hist_k32_regret']:.4f})"
        )
    (out_dir / "v6_diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return doc


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.checks.strip().lower() == "all":
        checks = ["learning_curves", "solver_parity", "crn_audit", "equal_compute_search", "v4_diagnostics", "v6_diagnostics"]
    else:
        checks = [x.strip() for x in args.checks.split(",") if x.strip()]

    if "learning_curves" in checks:
        lc = run_learning_curves(
            run_dir=args.run_dir, out_dir=args.out_dir, steps=args.steps, bins=args.bins
        )
        print(f"[learning_curves] wrote {args.out_dir / 'learning_curves.json'} ({len(lc['arms'])} arms)")

    if "solver_parity" in checks:
        sp = run_solver_parity(
            out_dir=args.out_dir,
            num_states=args.parity_states,
            max_total_cards=args.parity_max_cards,
        )
        print(
            f"[solver_parity] {sp['matches']}/{sp['total_compared']} matched "
            f"({sp['parity_rate'] * 100:.2f}%)"
        )

    if "crn_audit" in checks:
        ckpt = _resolve_search_ckpt(args)
        ca = run_crn_audit(ckpt_path=ckpt, out_dir=args.out_dir)
        print(
            f"[crn_audit] states={ca['n_states_valid']}, mean_rho={ca['mean_rho']:+.3f}, "
            f"neg_frac={100.0 * ca['frac_negative_rho']:.1f}%, pooled_ratio={ca['pooled_exact_ratio']:.2f}x"
        )

    if "equal_compute_search" in checks:
        ckpt = _resolve_search_ckpt(args)
        deal_seeds = [int(x) for x in args.deal_seeds.split(",") if x.strip()]
        ec = run_equal_compute_search(
            ckpt_path=ckpt,
            out_dir=args.out_dir,
            deal_seeds=deal_seeds,
            pairs=args.pairs,
            rollout_worlds=args.rollout_worlds,
            device_str=args.device,
        )
        print(
            f"[equal_compute_search] rollout={ec['rollout_ms_per_move']:.2f}ms vs "
            f"mcts(sims={ec['matched_mcts_sims_per_world']})={ec['matched_mcts_ms_per_move']:.2f}ms | "
            f"rollout_vs_mcts={ec['rollout_vs_equal_ms_mcts']['combined']['elo_diff']['mean']:+.1f} Elo | "
            f"crn_vs_indep={ec['rollout_crn_vs_indep']['combined']['elo_diff']['mean']:+.1f} Elo"
        )

    if "v4_diagnostics" in checks:
        ckpt = _resolve_search_ckpt(args)
        v4 = run_v4_diagnostics(
            run_dir=args.run_dir,
            ckpt_path=ckpt,
            out_dir=args.out_dir,
            steps=args.steps,
            device_str=args.device,
        )
        print(
            f"[v4_diagnostics] sign_clip={100.0 * v4['sign_aligned_clip_audit']['sign_aligned_mean']:.2f}% | "
            f"tv={v4['posterior_sampler_audit']['tv_distance_mean']:.3f} | "
            f"top1_agree={100.0 * v4['posterior_sampler_audit']['top1_agreement_rate']:.1f}%"
        )

    if "v6_diagnostics" in checks:
        ckpt = _resolve_search_ckpt(args)
        v6 = run_v6_diagnostics(
            run_dir=args.run_dir,
            ckpt_path=ckpt,
            out_dir=args.out_dir,
            steps=args.steps,
            device_str=args.device,
        )
        st = v6["f1_multiseed_search_replication"]["student_t_95"]
        rm = v6["second_env_inert_ratio_masking"]["paired_contrasts"]["ratio_mask_vs_unmasked_return"]
        print(
            f"[v6_diagnostics] f1_20m_search={st['mean']:+.1f} [{st['ci_low']:+.1f}, {st['ci_high']:+.1f}] | "
            f"keydoor_ratio_mask_ret={rm['mean']:+.3f} [{rm['ci_low']:+.3f}, {rm['ci_high']:+.3f}]"
        )

    if "path1_experiments" in checks:
        ckpt = _resolve_search_ckpt(args)
        p1 = run_path1_experiments(
            ckpt_path=ckpt,
            out_dir=args.out_dir,
            device_str=args.device,
        )
        inv = p1["inertness_invariance_audit"]
        print(
            f"[path1_experiments] invariance={inv['exact_matches']}/{inv['total_checked']} | "
            f"done -> {args.out_dir / 'path1_experiments.md'}"
        )

    if "path1_v2_controls" in checks:
        p1v2 = run_path1_v2_controls(
            run_dir=args.run_dir,
            out_dir=args.out_dir,
            steps=args.steps,
            device_str=args.device,
        )
        e2e = p1v2["end_to_end_pipeline_invariance_7g523"]
        print(
            f"[path1_v2_controls] e2e_inv={e2e['exact_episodes']}/{e2e['total_episodes']} | "
            f"done -> {args.out_dir / 'path1_v2_controls.md'}"
        )

    if "path1_v3_polish" in checks:
        p1v3 = run_path1_v3_polish(
            run_dir=args.run_dir,
            out_dir=args.out_dir,
            steps=args.steps,
        )
        print(f"[path1_v3_polish] done -> {args.out_dir / 'path1_v3_polish.md'}")

    if "path1_curves" in checks:
        run_path1_curves(out_dir=args.out_dir)
        print(f"[path1_curves] done -> {args.out_dir / 'path1_curves.json'}")

    if "universal_diagnostic" in checks:
        ud = run_universal_diagnostic(out_dir=args.out_dir)
        inv = ud["pipeline_invariance"]["pooled"]
        print(
            f"[universal_diagnostic] inv={inv['exact_episodes']}/{inv['total_episodes']} "
            f"| done -> {args.out_dir / 'universal_diagnostic.md'}"
        )
    return 0


def _run_one_kd_path1(
    task: tuple[str, str, float, int, int]
) -> tuple[str, str, dict[str, float]]:
    """Run one (regime, arm_name, clip_coef, update_epochs, seed) on KeyDoorParamEnv."""
    import torch.nn as nn
    from torch.distributions import Categorical

    torch.set_num_threads(1)
    regime, arm_name, clip_coef, update_epochs, seed = task
    is_quotient = arm_name.startswith("canonical_quotient")
    use_nomult = arm_name == "canonical_quotient_nomult"
    mask_ratio = arm_name in ("ratio_mask_only", "full_inert_mask")
    mask_ent = arm_name == "full_inert_mask"
    unclipped = regime == "unclipped_a2c"

    class _FactoredNet(nn.Module):
        def __init__(self, obs_dim: int = 32, hidden: int = 64) -> None:
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
            )
            self.head0 = nn.Linear(hidden, 6)
            self.head1 = nn.Linear(hidden, 8)
            self.val = nn.Linear(hidden, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head0(h), self.head1(h), self.val(h).squeeze(-1)

    class _QuotientNet(nn.Module):
        def __init__(self, obs_dim: int = 32, hidden: int = 64) -> None:
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
            )
            self.head_q = nn.Linear(hidden, 13)
            self.val = nn.Linear(hidden, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head_q(h), self.val(h).squeeze(-1)

    num_envs, num_steps, num_updates = 64, 32, 350
    gamma, gae_lambda, ent_coef, vf_coef = 0.99, 0.95, 0.02, 0.5

    torch.manual_seed(2000 + seed)
    np.random.seed(2000 + seed)
    env = _KeyDoorParamEnv(num_envs=num_envs, seed=2000 + seed)
    net = _QuotientNet() if is_quotient else _FactoredNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)

    obs_np = env.reset_all()
    obs_buf = torch.zeros(num_steps, num_envs, env.OBS_DIM)
    a0_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    a1_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    aq_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    lp0_buf = torch.zeros(num_steps, num_envs)
    lp1_buf = torch.zeros(num_steps, num_envs)
    lpq_buf = torch.zeros(num_steps, num_envs)
    rew_buf = torch.zeros(num_steps, num_envs)
    done_buf = torch.zeros(num_steps, num_envs)
    val_buf = torch.zeros(num_steps, num_envs)
    act_buf = torch.zeros(num_steps, num_envs)

    inert_fracs: list[float] = []
    clipfracs: list[float] = []
    spurious_clips: list[float] = []

    for _ in range(num_updates):
        with torch.no_grad():
            for t in range(num_steps):
                obs_t = torch.from_numpy(obs_np)
                obs_buf[t] = obs_t
                if is_quotient:
                    lq, v = net(obs_t)
                    dq = Categorical(logits=lq)
                    aq = dq.sample()
                    aq_buf[t] = aq
                    lpq_buf[t] = dq.log_prob(aq)
                    a0 = torch.clamp(aq, max=5)
                    a1 = torch.where(aq >= 5, aq - 5, torch.zeros_like(aq))
                else:
                    l0, l1, v = net(obs_t)
                    d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                    a0, a1 = d0.sample(), d1.sample()
                    lp0_buf[t] = d0.log_prob(a0)
                    lp1_buf[t] = d1.log_prob(a1)
                a0_buf[t] = a0
                a1_buf[t] = a1
                val_buf[t] = v
                act_buf[t] = (a0 == 5).float()
                obs_np, rew_np, done_np, _ = env.step(a0.numpy(), a1.numpy())
                rew_buf[t] = torch.from_numpy(rew_np)
                done_buf[t] = torch.from_numpy(done_np.astype(np.float32))

            next_v = net(torch.from_numpy(obs_np))[-1]
            adv = torch.zeros_like(rew_buf)
            lastgaelam = torch.zeros(num_envs)
            for t in reversed(range(num_steps)):
                nnt = 1.0 - done_buf[t]
                nv = next_v if t == num_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * nv * nnt - val_buf[t]
                lastgaelam = delta + gamma * gae_lambda * nnt * lastgaelam
                adv[t] = lastgaelam
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, env.OBS_DIM)
        b_a0 = a0_buf.reshape(-1)
        b_a1 = a1_buf.reshape(-1)
        b_aq = aq_buf.reshape(-1)
        b_lp0 = lp0_buf.reshape(-1)
        b_lp1 = lp1_buf.reshape(-1)
        b_lpq = lpq_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_act = act_buf.reshape(-1)
        inert_fracs.append(float((1.0 - b_act).mean().item()))

        n_batch = b_obs.shape[0]
        mb_size = n_batch // 4
        for _epoch in range(update_epochs):
            perm = torch.randperm(n_batch)
            for start in range(0, n_batch, mb_size):
                idx = perm[start : start + mb_size]
                mb_adv = b_adv[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                if is_quotient:
                    lq, v = net(b_obs[idx])
                    dq = Categorical(logits=lq)
                    new_lp = dq.log_prob(b_aq[idx])
                    log_r = new_lp - b_lpq[idx]
                    ratio = torch.exp(log_r)
                    with torch.no_grad():
                        clipfracs.append(((ratio - 1.0).abs() > clip_coef).float().mean().item())
                        spurious_clips.append(0.0)
                    if use_nomult:
                        probs = torch.softmax(lq, dim=-1)
                        p_non = probs[:, :5]
                        p_act = probs[:, 5:].sum(dim=-1, keepdim=True)
                        p0 = torch.cat([p_non, p_act], dim=-1).clamp(min=1e-8)
                        h0 = -(p0 * torch.log(p0)).sum(dim=-1)
                        p1 = (probs[:, 5:] / p_act.clamp(min=1e-8)).clamp(min=1e-8)
                        h1 = -(p1 * torch.log(p1)).sum(dim=-1)
                        ent = h0 + p_act.squeeze(-1).detach() * h1
                    else:
                        ent = dq.entropy()
                    if unclipped:
                        pg_loss = -(mb_adv * new_lp).mean()
                    else:
                        pg1 = -mb_adv * ratio
                        pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                        pg_loss = torch.max(pg1, pg2).mean()
                else:
                    l0, l1, v = net(b_obs[idx])
                    d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                    new_lp0 = d0.log_prob(b_a0[idx])
                    new_lp1 = d1.log_prob(b_a1[idx])
                    act_m = b_act[idx]
                    inert_m = 1.0 - act_m
                    log_r0 = new_lp0 - b_lp0[idx]
                    log_r1 = new_lp1 - b_lp1[idx]
                    r0 = torch.exp(log_r0)
                    log_r = log_r0 + (act_m * log_r1 if mask_ratio else log_r1)
                    ratio = torch.exp(log_r)
                    with torch.no_grad():
                        if unclipped:
                            clipfracs.append(0.0)
                            spurious_clips.append(0.0)
                        else:
                            clipfracs.append(((ratio - 1.0).abs() > clip_coef).float().mean().item())
                            if not mask_ratio:
                                pos_sp = (mb_adv > 0) & (r0 <= 1.0 + clip_coef) & (ratio > 1.0 + clip_coef)
                                neg_sp = (mb_adv < 0) & (r0 >= 1.0 - clip_coef) & (ratio < 1.0 - clip_coef)
                                n_in = float(inert_m.sum().item())
                                spurious_clips.append(
                                    float((inert_m.bool() & (pos_sp | neg_sp)).float().sum().item()) / n_in
                                    if n_in > 0
                                    else 0.0
                                )
                            else:
                                spurious_clips.append(0.0)
                    ent = d0.entropy() + (act_m * d1.entropy() if mask_ent else d1.entropy())
                    if unclipped:
                        nlp = new_lp0 + (act_m * new_lp1 if mask_ratio else new_lp1)
                        pg_loss = -(mb_adv * nlp).mean()
                    else:
                        pg1 = -mb_adv * ratio
                        pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                        pg_loss = torch.max(pg1, pg2).mean()

                v_loss = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                loss = pg_loss - ent_coef * ent.mean() + vf_coef * v_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

    eval_env = _KeyDoorParamEnv(num_envs=256, seed=7000 + seed)
    e_obs = eval_env.reset_all()
    ep_ret = np.zeros(256, dtype=np.float64)
    ep_done = np.zeros(256, dtype=np.bool_)
    ep_solved = np.zeros(256, dtype=np.bool_)
    with torch.no_grad():
        for _t in range(eval_env.MAX_STEPS):
            if is_quotient:
                lq, _ = net(torch.from_numpy(e_obs))
                aq = lq.argmax(dim=-1)
                a0 = torch.clamp(aq, max=5).numpy()
                a1 = torch.where(aq >= 5, aq - 5, torch.zeros_like(aq)).numpy()
            else:
                l0, l1, _ = net(torch.from_numpy(e_obs))
                a0 = l0.argmax(dim=-1).numpy()
                a1 = l1.argmax(dim=-1).numpy()
            e_obs, r, d, s = eval_env.step(a0, a1)
            ep_ret[~ep_done] += r[~ep_done]
            ep_solved[~ep_done] |= s[~ep_done]
            ep_done |= d
            if ep_done.all():
                break

    return regime, arm_name, {
        "seed": float(seed),
        "mean_return": float(ep_ret.mean()),
        "solve_rate": float(ep_solved.mean()),
        "inert_frac": float(statistics.mean(inert_fracs)),
        "clipfrac": float(statistics.mean(clipfracs)),
        "spurious_inert_clipfrac": float(statistics.mean(spurious_clips)),
    }


class _ResourceDispatchEnv:
    """Vectorized 4-server job-routing + conditional migration MDP.

    Action space: MultiDiscrete([6, 12])
      - a0 in {0..3}: route incoming job to server a0 (a1 inert)
      - a0 == 4: throttle/drop incoming job at small cost (a1 inert)
      - a0 == 5: migrate 2 queued jobs from src to dst indexed by a1 in {0..11}
        over ordered pairs (src, dst) with src != dst (I(s, a0) = 1[a0 == 5]).
    Quotient action space has |A_bar| = 5 + 12 = 17 executed actions.
    """

    OBS_DIM = 24
    MAX_STEPS = 50
    PAIRS = [(i, j) for i in range(4) for j in range(4) if i != j]

    def __init__(self, num_envs: int, seed: int = 0) -> None:
        self.num_envs = int(num_envs)
        self.rng = np.random.default_rng(seed)
        self.queues = np.zeros((self.num_envs, 4), dtype=np.float32)
        self.thermal = np.zeros((self.num_envs, 4), dtype=np.float32)
        self.job_size = np.zeros((self.num_envs,), dtype=np.float32)
        self.job_affinity = np.zeros((self.num_envs,), dtype=np.int64)
        self.steps = np.zeros((self.num_envs,), dtype=np.int64)
        self.pairs_src = np.array([p[0] for p in self.PAIRS], dtype=np.int64)
        self.pairs_dst = np.array([p[1] for p in self.PAIRS], dtype=np.int64)
        self.reset_all()

    def _sample_jobs(self, idx: np.ndarray) -> None:
        n = len(idx)
        self.job_size[idx] = self.rng.integers(1, 4, size=n).astype(np.float32)
        # Skewed arrival creates overload pressure on server 0/1 unless balanced/migrated
        self.job_affinity[idx] = self.rng.choice(4, size=n, p=[0.45, 0.30, 0.15, 0.10])

    def _reset_indices(self, idx: np.ndarray) -> None:
        self.queues[idx] = self.rng.uniform(0.0, 3.0, size=(len(idx), 4)).astype(np.float32)
        self.thermal[idx] = self.rng.uniform(0.0, 0.2, size=(len(idx), 4)).astype(np.float32)
        self.steps[idx] = 0
        self._sample_jobs(idx)

    def reset_all(self) -> np.ndarray:
        self._reset_indices(np.arange(self.num_envs))
        return self._obs()

    def _obs(self) -> np.ndarray:
        obs = np.zeros((self.num_envs, self.OBS_DIM), dtype=np.float32)
        obs[:, 0:4] = self.queues / 10.0
        obs[:, 4:8] = self.thermal
        obs[:, 8] = self.job_size / 3.0
        obs[np.arange(self.num_envs), 9 + self.job_affinity] = 1.0
        obs[:, 13:17] = (self.queues > 6.5).astype(np.float32)
        obs[:, 17] = self.steps / float(self.MAX_STEPS)
        obs[:, 18] = self.queues.max(axis=-1) / 10.0
        obs[:, 19] = self.queues.min(axis=-1) / 10.0
        obs[np.arange(self.num_envs), 20 + self.queues.argmax(axis=-1)] = 1.0
        return obs

    def step(self, a0: np.ndarray, a1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rew = np.zeros((self.num_envs,), dtype=np.float32)
        self.steps += 1
        env_idx = np.arange(self.num_envs)

        # Route job (a0 in 0..3)
        is_route = a0 < 4
        if np.any(is_route):
            ri = env_idx[is_route]
            srv = a0[is_route]
            self.queues[ri, srv] += self.job_size[is_route]
            match = (srv == self.job_affinity[is_route]).astype(np.float32)
            rew[ri] += 0.25 + 0.15 * match

        # Throttle/shed (a0 == 4)
        is_shed = a0 == 4
        rew[is_shed] -= 0.10

        # Migrate 2 jobs from src -> dst (a0 == 5)
        is_mig = a0 == 5
        if np.any(is_mig):
            mi = env_idx[is_mig]
            src = self.pairs_src[a1[is_mig]]
            dst = self.pairs_dst[a1[is_mig]]
            amt = np.minimum(2.0, self.queues[mi, src])
            self.queues[mi, src] -= amt
            self.queues[mi, dst] += amt
            # Incoming job dropped during migrate step unless small
            rew[mi] -= 0.02

        # Server processing and thermal dynamics
        proc = np.minimum(self.queues, np.where(self.thermal < 0.85, 1.35, 0.7))
        self.queues = np.maximum(0.0, self.queues - proc)
        self.thermal = np.clip(0.85 * self.thermal + 0.03 * self.queues, 0.0, 1.0)
        overload = (self.queues > 8.0).any(axis=-1)
        rew += 0.05 * proc.sum(axis=-1) - 0.04 * self.queues.sum(axis=-1)
        rew[overload] -= 0.8
        self.queues = np.minimum(self.queues, 10.0)

        self._sample_jobs(env_idx)
        done = self.steps >= self.MAX_STEPS
        if np.any(done):
            self._reset_indices(env_idx[done])
        return self._obs(), rew, done, overload.astype(np.float32)


def _run_one_rd_seed(task: tuple[str, int]) -> tuple[str, dict[str, float]]:
    import torch.nn as nn
    from torch.distributions import Categorical

    torch.set_num_threads(1)
    arm_name, seed = task
    is_quotient = arm_name == "canonical_quotient_ppo"
    mask_ratio = arm_name in ("ratio_mask_only", "full_inert_mask")
    mask_ent = arm_name == "full_inert_mask"

    class _FactoredNet(nn.Module):
        def __init__(self, obs_dim: int = 24, hidden: int = 64) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
            self.head0 = nn.Linear(hidden, 6)
            self.head1 = nn.Linear(hidden, 12)
            self.val = nn.Linear(hidden, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head0(h), self.head1(h), self.val(h).squeeze(-1)

    class _QuotientNet(nn.Module):
        def __init__(self, obs_dim: int = 24, hidden: int = 64) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
            self.head_q = nn.Linear(hidden, 17)
            self.val = nn.Linear(hidden, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head_q(h), self.val(h).squeeze(-1)

    num_envs, num_steps, num_updates = 64, 32, 300
    gamma, gae_lambda, clip_coef, ent_coef, vf_coef = 0.99, 0.95, 0.1, 0.02, 0.5

    torch.manual_seed(3000 + seed)
    np.random.seed(3000 + seed)
    env = _ResourceDispatchEnv(num_envs=num_envs, seed=3000 + seed)
    net = _QuotientNet() if is_quotient else _FactoredNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)

    obs_np = env.reset_all()
    obs_buf = torch.zeros(num_steps, num_envs, env.OBS_DIM)
    a0_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    a1_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    aq_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    lp0_buf = torch.zeros(num_steps, num_envs)
    lp1_buf = torch.zeros(num_steps, num_envs)
    lpq_buf = torch.zeros(num_steps, num_envs)
    rew_buf = torch.zeros(num_steps, num_envs)
    done_buf = torch.zeros(num_steps, num_envs)
    val_buf = torch.zeros(num_steps, num_envs)
    act_buf = torch.zeros(num_steps, num_envs)
    inert_fracs, clipfracs, spurious_clips = [], [], []

    for _ in range(num_updates):
        with torch.no_grad():
            for t in range(num_steps):
                obs_t = torch.from_numpy(obs_np)
                obs_buf[t] = obs_t
                if is_quotient:
                    lq, v = net(obs_t)
                    dq = Categorical(logits=lq)
                    aq = dq.sample()
                    aq_buf[t] = aq
                    lpq_buf[t] = dq.log_prob(aq)
                    a0 = torch.clamp(aq, max=5)
                    a1 = torch.where(aq >= 5, aq - 5, torch.zeros_like(aq))
                else:
                    l0, l1, v = net(obs_t)
                    d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                    a0, a1 = d0.sample(), d1.sample()
                    lp0_buf[t] = d0.log_prob(a0)
                    lp1_buf[t] = d1.log_prob(a1)
                a0_buf[t] = a0
                a1_buf[t] = a1
                val_buf[t] = v
                act_buf[t] = (a0 == 5).float()
                obs_np, rew_np, done_np, _ = env.step(a0.numpy(), a1.numpy())
                rew_buf[t] = torch.from_numpy(rew_np)
                done_buf[t] = torch.from_numpy(done_np.astype(np.float32))
            next_v = net(torch.from_numpy(obs_np))[-1]
            adv = torch.zeros_like(rew_buf)
            lg = torch.zeros(num_envs)
            for t in reversed(range(num_steps)):
                nnt = 1.0 - done_buf[t]
                nv = next_v if t == num_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * nv * nnt - val_buf[t]
                lg = delta + gamma * gae_lambda * nnt * lg
                adv[t] = lg
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, env.OBS_DIM)
        b_a0, b_a1, b_aq = a0_buf.reshape(-1), a1_buf.reshape(-1), aq_buf.reshape(-1)
        b_lp0, b_lp1, b_lpq = lp0_buf.reshape(-1), lp1_buf.reshape(-1), lpq_buf.reshape(-1)
        b_adv, b_ret, b_act = adv.reshape(-1), ret.reshape(-1), act_buf.reshape(-1)
        inert_fracs.append(float((1.0 - b_act).mean().item()))
        n_batch = b_obs.shape[0]
        mb_size = n_batch // 4
        for _ep in range(4):
            perm = torch.randperm(n_batch)
            for start in range(0, n_batch, mb_size):
                idx = perm[start : start + mb_size]
                mb_adv = b_adv[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                if is_quotient:
                    lq, v = net(b_obs[idx])
                    dq = Categorical(logits=lq)
                    ratio = torch.exp(dq.log_prob(b_aq[idx]) - b_lpq[idx])
                    with torch.no_grad():
                        clipfracs.append(((ratio - 1.0).abs() > clip_coef).float().mean().item())
                        spurious_clips.append(0.0)
                    ent = dq.entropy()
                else:
                    l0, l1, v = net(b_obs[idx])
                    d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                    act_m = b_act[idx]
                    inert_m = 1.0 - act_m
                    log_r0 = d0.log_prob(b_a0[idx]) - b_lp0[idx]
                    log_r1 = d1.log_prob(b_a1[idx]) - b_lp1[idx]
                    r0 = torch.exp(log_r0)
                    ratio = torch.exp(log_r0 + (act_m * log_r1 if mask_ratio else log_r1))
                    with torch.no_grad():
                        clipfracs.append(((ratio - 1.0).abs() > clip_coef).float().mean().item())
                        if not mask_ratio:
                            pos_sp = (mb_adv > 0) & (r0 <= 1.0 + clip_coef) & (ratio > 1.0 + clip_coef)
                            neg_sp = (mb_adv < 0) & (r0 >= 1.0 - clip_coef) & (ratio < 1.0 - clip_coef)
                            n_in = float(inert_m.sum().item())
                            spurious_clips.append(
                                float((inert_m.bool() & (pos_sp | neg_sp)).float().sum().item()) / n_in
                                if n_in > 0
                                else 0.0
                            )
                        else:
                            spurious_clips.append(0.0)
                    ent = d0.entropy() + (act_m * d1.entropy() if mask_ent else d1.entropy())
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                loss = pg_loss - ent_coef * ent.mean() + vf_coef * v_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

    eval_env = _ResourceDispatchEnv(num_envs=256, seed=8000 + seed)
    e_obs = eval_env.reset_all()
    ep_ret = np.zeros(256, dtype=np.float64)
    ep_ov = np.zeros(256, dtype=np.float64)
    with torch.no_grad():
        for _t in range(eval_env.MAX_STEPS):
            if is_quotient:
                lq, _ = net(torch.from_numpy(e_obs))
                aq = lq.argmax(dim=-1)
                a0 = torch.clamp(aq, max=5).numpy()
                a1 = torch.where(aq >= 5, aq - 5, torch.zeros_like(aq)).numpy()
            else:
                l0, l1, _ = net(torch.from_numpy(e_obs))
                a0 = l0.argmax(dim=-1).numpy()
                a1 = l1.argmax(dim=-1).numpy()
            e_obs, r, _, ov = eval_env.step(a0, a1)
            ep_ret += r
            ep_ov += ov
    return arm_name, {
        "seed": float(seed),
        "mean_return": float(ep_ret.mean()),
        "overload_rate": float((ep_ov / eval_env.MAX_STEPS).mean()),
        "inert_frac": float(statistics.mean(inert_fracs)),
        "clipfrac": float(statistics.mean(clipfracs)),
        "spurious_inert_clipfrac": float(statistics.mean(spurious_clips)),
    }


def _audit_7g523_inertness_invariance(num_checks: int = 10_000) -> dict[str, Any]:
    """Verify bit-exact transition/reward/obs/mask invariance across all 4 suits when inert."""
    from seven523.networks import _build_card_action_tables

    tables = _build_card_action_tables()
    act_tr = tables["act_top_rank"].numpy()
    act_elig = tables["act_suit_eligible"].numpy()
    game = Game(DEFAULT_RULES)
    rng = random.Random(20261219)
    checked = 0
    matches = 0
    obs_bufs = [np.zeros(OBS_DIM, dtype=np.float32) for _ in range(4)]

    while checked < num_checks:
        st = game.new(rng)
        while not st.done and checked < num_checks:
            seat = st.current
            mask = action_mask(st.hands[seat], st.incumbent, game.rules)
            lids = legal_ids(mask)
            rank_counts = [0] * 15
            for c in st.hands[seat]:
                rank_counts[int(c.rank)] += 1
            inert_lids = [
                a for a in lids if (not act_elig[a]) or rank_counts[int(act_tr[a])] < 2
            ]
            if inert_lids:
                a0 = rng.choice(inert_lids)
                results = []
                for s_idx in range(4):
                    nxt, rew = game.step(st, a0, suit=s_idx)
                    encode_observation_into(game.view(nxt, nxt.current), game.rules, obs_bufs[s_idx])
                    nmask = action_mask(nxt.hands[nxt.current], nxt.incumbent, game.rules)
                    results.append((nxt.hands, nxt.scores, nxt.trick_points, nxt.trick_cards, nxt.incumbent, nxt.current, nxt.done, (rew.trick_over, rew.winner, rew.points_taken, rew.refilled, rew.dug, rew.done), nmask, obs_bufs[s_idx].tobytes()))
                if all(r == results[0] for r in results[1:]):
                    matches += 1
                checked += 1
            st, _ = game.step(st, rng.choice(lids))
    return {"total_checked": checked, "exact_matches": matches, "parity_rate": matches / max(1, checked)}


def _direct_search_variant_duels(
    ckpt_path: Path, *, device_str: str = "cuda", deal_seeds: list[int] | None = None, pairs: int = 80
) -> dict[str, Any]:
    """Direct paired variant-vs-variant duels on F1_40m (240 common deals)."""
    from research.run_paper_search_study import run_paired_duel_inprocess

    deal_seeds = deal_seeds or [0, 1, 2]
    device = torch.device(device_str)
    agent, _ = load_agent(str(ckpt_path), device=device_str)
    agent.eval()

    def _cfg(ob_mode: int, use_eg: bool) -> ISMCTSConfig:
        return ISMCTSConfig(
            search_mode="rollout",
            num_worlds=64,
            max_candidates=6,
            trunc_ply=3,
            max_rollout_ply=24,
            shared_root=True,
            opp_branch_mode=ob_mode,
            opp_branch_thresh=0.15,
            prior_weight=0.03,
            terminal_mode="arcsin",
            value_scale=2.0,
            leaf_bias=0.09,
            use_endgame=use_eg,
            endgame_mode="win_first",
        )

    out = {}
    for name, lc, rc in (
        ("branch2_no_eg_vs_branch0_no_eg", _cfg(2, False), _cfg(0, False)),
        ("branch2_winfirst_eg_vs_branch2_no_eg", _cfg(2, True), _cfg(2, False)),
    ):
        pl = ISMCTSPolicy(agent, config=lc, device=device, seed=11)
        pr = ISMCTSPolicy(agent, config=rc, device=device, seed=11)
        try:
            duel = run_paired_duel_inprocess(name, pl, f"{name}_r", pr, deal_seeds=deal_seeds, pairs=pairs)
        finally:
            pl.close()
            pr.close()
        out[name] = duel["combined"]["elo_diff"]
        print(f"[path1] {name}: {out[name]['mean']:+.1f} [{out[name]['ci'][0]:+.1f}, {out[name]['ci'][1]:+.1f}] Elo", flush=True)
    return out


def run_path1_experiments(
    *, ckpt_path: Path, out_dir: Path, device_str: str = "cuda"
) -> dict[str, Any]:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from research.run_paper_tier2 import student_t_95_ci

    out_dir.mkdir(parents=True, exist_ok=True)
    num_seeds = 10
    ctx = mp.get_context("spawn")

    # P1a: KeyDoorParamEnv canonical quotient + epsilon sweep
    kd_cache = out_dir / "_cache_p1_kd.json"
    if kd_cache.is_file():
        kd_summary = json.loads(kd_cache.read_text(encoding="utf-8"))
        print("[path1] Loaded cached KeyDoorParamEnv summary.", flush=True)
    else:
        kd_tasks: list[tuple[str, str, float, int, int]] = []
        for arm in ("unmasked_ppo", "ratio_mask_only", "full_inert_mask", "canonical_quotient_ppo", "canonical_quotient_nomult"):
            for s in range(num_seeds):
                kd_tasks.append(("ppo_eps_0.1", arm, 0.1, 4, s))
        for reg, eps, ep in (("unclipped_a2c", 0.1, 1), ("ppo_eps_0.2", 0.2, 4), ("ppo_eps_0.05", 0.05, 4)):
            for arm in ("unmasked_ppo", "ratio_mask_only", "full_inert_mask"):
                for s in range(num_seeds):
                    kd_tasks.append((reg, arm, eps, ep, s))

        kd_raw: dict[str, dict[str, list[dict[str, float]]]] = {}
        with ProcessPoolExecutor(max_workers=16, mp_context=ctx) as ex:
            for reg, arm, row in ex.map(_run_one_kd_path1, kd_tasks):
                kd_raw.setdefault(reg, {}).setdefault(arm, []).append(row)
        for reg_d in kd_raw.values():
            for rows in reg_d.values():
                rows.sort(key=lambda r: r["seed"])
        print(f"[path1] KeyDoorParamEnv {len(kd_tasks)} runs complete.", flush=True)

        kd_summary = {}
        for reg, arms_d in kd_raw.items():
            s_arms: dict[str, Any] = {}
            for arm, rows in arms_d.items():
                s_arms[arm] = {
                    "return_t95": student_t_95_ci([r["mean_return"] for r in rows]),
                    "solve_t95": student_t_95_ci([r["solve_rate"] for r in rows]),
                    "inert_frac_mean": statistics.mean(r["inert_frac"] for r in rows),
                    "clipfrac_mean": statistics.mean(r["clipfrac"] for r in rows),
                    "spurious_inert_clipfrac_mean": statistics.mean(r["spurious_inert_clipfrac"] for r in rows),
                }
            u_ret = [r["mean_return"] for r in arms_d["unmasked_ppo"]]
            u_sol = [r["solve_rate"] for r in arms_d["unmasked_ppo"]]
            contrasts = {}
            for arm in arms_d:
                if arm == "unmasked_ppo":
                    continue
                contrasts[f"{arm}_minus_unmasked_return"] = student_t_95_ci(
                    [r["mean_return"] - u for r, u in zip(arms_d[arm], u_ret)]
                )
                contrasts[f"{arm}_minus_unmasked_solve"] = student_t_95_ci(
                    [r["solve_rate"] - u for r, u in zip(arms_d[arm], u_sol)]
                )
            kd_summary[reg] = {"arms": s_arms, "paired_contrasts": contrasts}
        kd_cache.write_text(json.dumps(kd_summary, indent=2) + "\n", encoding="utf-8")

    # P1b: ResourceDispatchEnv (4 arms x 10 seeds)
    rd_cache = out_dir / "_cache_p1_rd.json"
    if rd_cache.is_file():
        rd_doc = json.loads(rd_cache.read_text(encoding="utf-8"))
        rd_arms = rd_doc["arms"]
        rd_contrasts = rd_doc["paired_contrasts"]
        print("[path1] Loaded cached ResourceDispatchEnv summary.", flush=True)
    else:
        rd_tasks = [
            (arm, s)
            for arm in ("unmasked_ppo", "ratio_mask_only", "full_inert_mask", "canonical_quotient_ppo")
            for s in range(num_seeds)
        ]
        rd_raw: dict[str, list[dict[str, float]]] = {}
        with ProcessPoolExecutor(max_workers=16, mp_context=ctx) as ex:
            for arm, row in ex.map(_run_one_rd_seed, rd_tasks):
                rd_raw.setdefault(arm, []).append(row)
        for rows in rd_raw.values():
            rows.sort(key=lambda r: r["seed"])
        print(f"[path1] ResourceDispatchEnv {len(rd_tasks)} runs complete.", flush=True)

        rd_arms = {}
        for arm, rows in rd_raw.items():
            rd_arms[arm] = {
                "return_t95": student_t_95_ci([r["mean_return"] for r in rows]),
                "overload_t95": student_t_95_ci([r["overload_rate"] for r in rows]),
                "inert_frac_mean": statistics.mean(r["inert_frac"] for r in rows),
                "clipfrac_mean": statistics.mean(r["clipfrac"] for r in rows),
                "spurious_inert_clipfrac_mean": statistics.mean(r["spurious_inert_clipfrac"] for r in rows),
            }
        ru_ret = [r["mean_return"] for r in rd_raw["unmasked_ppo"]]
        rd_contrasts = {
            f"{arm}_minus_unmasked_return": student_t_95_ci(
                [r["mean_return"] - u for r, u in zip(rd_raw[arm], ru_ret)]
            )
            for arm in rd_raw
            if arm != "unmasked_ppo"
        }
        rd_cache.write_text(json.dumps({"arms": rd_arms, "paired_contrasts": rd_contrasts}, indent=2) + "\n", encoding="utf-8")

    # P1c: 7g523 no-downstream-leakage audit + direct search variant duels
    inv_audit = _audit_7g523_inertness_invariance(num_checks=10_000)
    print(f"[path1] 7g523 inertness invariance: {inv_audit['exact_matches']}/{inv_audit['total_checked']}", flush=True)
    search_duels = _direct_search_variant_duels(ckpt_path, device_str=device_str, pairs=80)

    doc = {
        "keydoor_path1": kd_summary,
        "resource_dispatch": {"arms": rd_arms, "paired_contrasts": rd_contrasts},
        "inertness_invariance_audit": inv_audit,
        "direct_search_variant_duels": search_duels,
    }
    (out_dir / "path1_experiments.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    lines = ["# Path 1 Experiments Summary", "", "## 1. KeyDoorParamEnv (10 seeds, df=9 t-CIs)"]
    for reg, rd in kd_summary.items():
        lines.append(f"### {reg}")
        for arm, ad in rd["arms"].items():
            lines.append(
                f"- `{arm}`: ret={ad['return_t95']['mean']:.3f}, solve={100*ad['solve_t95']['mean']:.1f}%, "
                f"clip={ad['clipfrac_mean']:.4f}, spur={ad['spurious_inert_clipfrac_mean']:.4f}"
            )
    lines.extend(["", "## 2. ResourceDispatchEnv (10 seeds, df=9 t-CIs)"])
    for arm, ad in rd_arms.items():
        lines.append(
            f"- `{arm}`: ret={ad['return_t95']['mean']:.3f}, overload={100*ad['overload_t95']['mean']:.1f}%, "
            f"clip={ad['clipfrac_mean']:.4f}, spur={ad['spurious_inert_clipfrac_mean']:.4f}"
        )
    lines.extend([
        "",
        f"## 3. 7g523 Inertness Invariance Audit: **{inv_audit['exact_matches']}/{inv_audit['total_checked']}** ({100*inv_audit['parity_rate']:.2f}%)",
        "",
        "## 4. Direct Paired Search Variant Duels (F1_40m, 240 common deals)",
    ])
    for name, ed in search_duels.items():
        lines.append(f"- `{name}`: **{ed['mean']:+.1f}** [{ed['ci'][0]:+.1f}, {ed['ci'][1]:+.1f}] Elo")
    (out_dir / "path1_experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return doc


# ==============================================================================
# Path 1 v2 Controls (Option 1 reviewer controls)
# ==============================================================================


def _flat_grad(params: list[torch.nn.Parameter], loss: torch.Tensor) -> torch.Tensor:
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    parts = []
    for p, g in zip(params, grads):
        parts.append(torch.zeros_like(p).reshape(-1) if g is None else g.detach().reshape(-1))
    return torch.cat(parts)


def _grad_metrics(g_ref: torch.Tensor, g_other: torch.Tensor) -> tuple[float, float]:
    n_ref = float(g_ref.norm().item())
    n_oth = float(g_other.norm().item())
    denom = max(n_ref * n_oth, 1e-12)
    cos = float(torch.dot(g_ref, g_other).item() / denom)
    rel_l2 = float((g_other - g_ref).norm().item() / max(n_ref, 1e-12))
    return cos, rel_l2


def _frozen_batch_exact_enumeration(
    run_dir: Path, *, steps: int = 20_000_000
) -> dict[str, Any]:
    """Exact inert-head enumeration separating Jensen clipping bias from sampling variance."""
    from torch.distributions import Categorical
    from seven523.networks import _build_card_action_tables

    # (a) 7g523: 3 trained A3_no_suitmask 20M seeds, 512-step rollout batch, 1 Adam step (lr=3e-4)
    tables = _build_card_action_tables()
    act_tr = tables["act_top_rank"].numpy()
    act_elig = tables["act_suit_eligible"].numpy()
    game = Game(DEFAULT_RULES)
    s7_rows: list[dict[str, float]] = []

    for seed in (1, 2, 3):
        ckpt = find_run_checkpoint(run_dir, "A3_no_suitmask", steps, seed)
        if ckpt is None:
            continue
        agent, _ = load_agent(str(ckpt), device="cpu")
        agent.train()
        rng = random.Random(31000 + seed)
        obs_list, mask_list, act_list, suit_list, lp0_list, lp1_list, adv_list, inert_list = (
            [], [], [], [], [], [], [], []
        )
        obs_buf = np.zeros(OBS_DIM, dtype=np.float32)
        st = game.new(rng)
        while len(obs_list) < 512:
            if st.done:
                st = game.new(rng)
            seat = st.current
            view = game.view(st, seat)
            encode_observation_into(view, DEFAULT_RULES, obs_buf)
            m_int = int(view.mask)
            lids = legal_ids(m_int)
            obs_t = torch.from_numpy(obs_buf).unsqueeze(0)
            with torch.no_grad():
                logits = agent.policy_logits(obs_t)[0]
                act_l = logits[:NUM_ACTIONS].clone()
                m_bool = torch.zeros(NUM_ACTIONS, dtype=torch.bool)
                for lid in lids:
                    m_bool[lid] = True
                act_l[~m_bool] = -1e9
                d0 = Categorical(logits=act_l)
                d1 = Categorical(logits=logits[NUM_ACTIONS:])
                a0 = int(d0.sample().item())
                a1 = int(d1.sample().item())
                lp0 = float(d0.log_prob(torch.tensor(a0)).item())
                lp1 = float(d1.log_prob(torch.tensor(a1)).item())
            rc = [0] * 15
            for c in st.hands[seat]:
                rc[int(c.rank)] += 1
            is_inert = float((not act_elig[a0]) or rc[int(act_tr[a0])] < 2)
            # Deterministic centered advantage proxy via policy-value delta
            nxt, rew = game.step(st, a0, suit=a1)
            with torch.no_grad():
                v_cur = float(agent.get_value(obs_t).squeeze(-1).item())
                if nxt.done:
                    v_nxt = 1.0 if nxt.scores[seat] > nxt.scores[1 - seat] else (-1.0 if nxt.scores[seat] < nxt.scores[1 - seat] else 0.0)
                else:
                    n_buf = np.zeros(OBS_DIM, dtype=np.float32)
                    encode_observation_into(game.view(nxt, nxt.current), DEFAULT_RULES, n_buf)
                    v_raw = float(agent.get_value(torch.from_numpy(n_buf).unsqueeze(0)).squeeze(-1).item())
                    v_nxt = v_raw if nxt.current == seat else -v_raw
            obs_list.append(obs_buf.copy())
            mask_list.append(m_bool)
            act_list.append(a0)
            suit_list.append(a1)
            lp0_list.append(lp0)
            lp1_list.append(lp1)
            adv_list.append(v_nxt - v_cur)
            inert_list.append(is_inert)
            st = nxt

        b_obs = torch.from_numpy(np.stack(obs_list))
        b_mask = torch.stack(mask_list)
        b_a0 = torch.tensor(act_list, dtype=torch.long)
        b_a1 = torch.tensor(suit_list, dtype=torch.long)
        b_lp0 = torch.tensor(lp0_list, dtype=torch.float32)
        b_lp1 = torch.tensor(lp1_list, dtype=torch.float32)
        b_adv = torch.tensor(adv_list, dtype=torch.float32)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_inert = torch.tensor(inert_list, dtype=torch.float32)
        b_act = 1.0 - b_inert

        # Take 1 Adam step on the unmasked surrogate to move away from theta_old
        actor_params = [p for p in agent.parameters() if p.requires_grad]
        opt = torch.optim.Adam(actor_params, lr=3e-4, eps=1e-5)
        clip_eps = 0.2
        with torch.no_grad():
            old_logits = agent.policy_logits(b_obs)
            old_p1 = torch.softmax(old_logits[:, NUM_ACTIONS:], dim=-1)
            old_lp1_all = torch.log_softmax(old_logits[:, NUM_ACTIONS:], dim=-1)
        opt.zero_grad()
        l_step = agent.policy_logits(b_obs)
        al_step = l_step[:, :NUM_ACTIONS].masked_fill(~b_mask, -1e9)
        d0_s = Categorical(logits=al_step)
        d1_s = Categorical(logits=l_step[:, NUM_ACTIONS:])
        r_s = torch.exp((d0_s.log_prob(b_a0) - b_lp0) + (d1_s.log_prob(b_a1) - b_lp1))
        loss_s = torch.max(-b_adv * r_s, -b_adv * torch.clamp(r_s, 1.0 - clip_eps, 1.0 + clip_eps)).mean()
        loss_s.backward()
        opt.step()

        # Exact enumeration at drifted theta over all 4 suits on inert steps
        l_cur = agent.policy_logits(b_obs)
        al_cur = l_cur[:, :NUM_ACTIONS].masked_fill(~b_mask, -1e9)
        log_p0 = torch.log_softmax(al_cur, dim=-1).gather(1, b_a0[:, None]).squeeze(1)
        log_p1_all = torch.log_softmax(l_cur[:, NUM_ACTIONS:], dim=-1)
        log_r0 = log_p0 - b_lp0
        log_r1_samp = log_p1_all.gather(1, b_a1[:, None]).squeeze(1) - b_lp1
        log_r1_all = log_p1_all - old_lp1_all

        r_exec = torch.exp(log_r0 + b_act * log_r1_samp)
        r_samp = torch.exp(log_r0 + log_r1_samp)
        loss_exec_vec = torch.max(-b_adv * r_exec, -b_adv * torch.clamp(r_exec, 1.0 - clip_eps, 1.0 + clip_eps))
        loss_samp_vec = torch.max(-b_adv * r_samp, -b_adv * torch.clamp(r_samp, 1.0 - clip_eps, 1.0 + clip_eps))

        r_all = torch.exp(log_r0[:, None] + log_r1_all)
        loss_all = torch.max(-b_adv[:, None] * r_all, -b_adv[:, None] * torch.clamp(r_all, 1.0 - clip_eps, 1.0 + clip_eps))
        loss_marg_inert = (old_p1 * loss_all).sum(dim=-1)
        loss_marg_vec = torch.where(b_inert > 0.5, loss_marg_inert, loss_exec_vec)

        inert_mask = b_inert > 0.5
        jensen_gap = float((loss_marg_vec[inert_mask] - loss_exec_vec[inert_mask]).mean().item()) if bool(inert_mask.any()) else 0.0

        # Compare gradients on actor head/trunk parameters (exclude critic-only params)
        eval_params = [p for n, p in agent.named_parameters() if p.requires_grad and "critic" not in n and "value" not in n]
        g_exec = _flat_grad(eval_params, loss_exec_vec.mean())
        g_marg = _flat_grad(eval_params, loss_marg_vec.mean())
        g_samp = _flat_grad(eval_params, loss_samp_vec.mean())
        cos_me, rl2_me = _grad_metrics(g_exec, g_marg)
        cos_se, rl2_se = _grad_metrics(g_exec, g_samp)
        _, rl2_sm = _grad_metrics(g_marg, g_samp)
        s7_rows.append({
            "seed": float(seed),
            "inert_frac": float(b_inert.mean().item()),
            "jensen_gap": jensen_gap,
            "cos_marg_vs_exec": cos_me,
            "rel_l2_marg_vs_exec": rl2_me,
            "cos_samp_vs_exec": cos_se,
            "rel_l2_samp_vs_exec": rl2_se,
            "rel_l2_samp_vs_marg": rl2_sm,
        })
        print(f"[p1v2-enum] 7g523 A3 seed={seed}: jensen={jensen_gap:+.5f}, rl2(marg,exec)={rl2_me:.3f}, rl2(samp,marg)={rl2_sm:.3f}", flush=True)

    # (b) KeyDoorParamEnv: 5 seeds, 100 updates, exact enumeration over 8 codes on epochs 1..3
    import torch.nn as nn

    class _KDNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head0 = nn.Linear(64, 6)
            self.head1 = nn.Linear(64, 8)
            self.val = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head0(h), self.head1(h), self.val(h).squeeze(-1)

    kd_epoch_rows: dict[int, list[dict[str, float]]] = {1: [], 2: [], 3: []}
    for seed in range(5):
        torch.manual_seed(4100 + seed)
        np.random.seed(4100 + seed)
        env = _KeyDoorParamEnv(num_envs=64, seed=4100 + seed)
        net = _KDNet()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)
        actor_params = list(net.trunk.parameters()) + list(net.head0.parameters()) + list(net.head1.parameters())
        obs_np = env.reset_all()
        num_steps = 32
        clip_eps = 0.1
        gamma, gae_lambda = 0.99, 0.95
        obs_buf = torch.zeros(num_steps, 64, 32)
        a0_buf = torch.zeros(num_steps, 64, dtype=torch.long)
        a1_buf = torch.zeros(num_steps, 64, dtype=torch.long)
        lp0_buf = torch.zeros(num_steps, 64)
        lp1_buf = torch.zeros(num_steps, 64)
        p1_buf = torch.zeros(num_steps, 64, 8)
        lp1_all_buf = torch.zeros(num_steps, 64, 8)
        rew_buf = torch.zeros(num_steps, 64)
        done_buf = torch.zeros(num_steps, 64)
        val_buf = torch.zeros(num_steps, 64)
        act_buf = torch.zeros(num_steps, 64)

        per_seed_ep: dict[int, list[dict[str, float]]] = {1: [], 2: [], 3: []}
        for upd in range(100):
            with torch.no_grad():
                for t in range(num_steps):
                    ot = torch.from_numpy(obs_np)
                    obs_buf[t] = ot
                    l0, l1, v = net(ot)
                    d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                    a0, a1 = d0.sample(), d1.sample()
                    a0_buf[t], a1_buf[t] = a0, a1
                    lp0_buf[t], lp1_buf[t] = d0.log_prob(a0), d1.log_prob(a1)
                    p1_buf[t] = torch.softmax(l1, dim=-1)
                    lp1_all_buf[t] = torch.log_softmax(l1, dim=-1)
                    val_buf[t] = v
                    act_buf[t] = (a0 == 5).float()
                    obs_np, rew_np, done_np, _ = env.step(a0.numpy(), a1.numpy())
                    rew_buf[t] = torch.from_numpy(rew_np)
                    done_buf[t] = torch.from_numpy(done_np.astype(np.float32))
                next_v = net(torch.from_numpy(obs_np))[-1]
                adv = torch.zeros_like(rew_buf)
                lg = torch.zeros(64)
                for t in reversed(range(num_steps)):
                    nnt = 1.0 - done_buf[t]
                    nv = next_v if t == num_steps - 1 else val_buf[t + 1]
                    delta = rew_buf[t] + gamma * nv * nnt - val_buf[t]
                    lg = delta + gamma * gae_lambda * nnt * lg
                    adv[t] = lg
                ret = adv + val_buf

            b_obs = obs_buf.reshape(-1, 32)
            b_a0, b_a1 = a0_buf.reshape(-1), a1_buf.reshape(-1)
            b_lp0, b_lp1 = lp0_buf.reshape(-1), lp1_buf.reshape(-1)
            b_old_p1, b_old_lp1_all = p1_buf.reshape(-1, 8), lp1_all_buf.reshape(-1, 8)
            b_adv = adv.reshape(-1)
            b_adv_norm = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
            b_ret = ret.reshape(-1)
            b_act = act_buf.reshape(-1)
            b_inert = 1.0 - b_act

            n_batch = b_obs.shape[0]
            mb_size = n_batch // 4
            measure = upd in (19, 39, 59, 79, 99)
            for ep in range(4):
                if measure and ep in (1, 2, 3):
                    l0_c, l1_c, _ = net(b_obs)
                    lp0_c = torch.log_softmax(l0_c, dim=-1).gather(1, b_a0[:, None]).squeeze(1)
                    lp1_all_c = torch.log_softmax(l1_c, dim=-1)
                    lr0 = lp0_c - b_lp0
                    lr1_s = lp1_all_c.gather(1, b_a1[:, None]).squeeze(1) - b_lp1
                    lr1_a = lp1_all_c - b_old_lp1_all
                    r_exec = torch.exp(lr0 + b_act * lr1_s)
                    r_samp = torch.exp(lr0 + lr1_s)
                    l_exec = torch.max(-b_adv_norm * r_exec, -b_adv_norm * torch.clamp(r_exec, 1.0 - clip_eps, 1.0 + clip_eps))
                    l_samp = torch.max(-b_adv_norm * r_samp, -b_adv_norm * torch.clamp(r_samp, 1.0 - clip_eps, 1.0 + clip_eps))
                    r_all = torch.exp(lr0[:, None] + lr1_a)
                    l_all = torch.max(-b_adv_norm[:, None] * r_all, -b_adv_norm[:, None] * torch.clamp(r_all, 1.0 - clip_eps, 1.0 + clip_eps))
                    l_marg = torch.where(b_inert > 0.5, (b_old_p1 * l_all).sum(dim=-1), l_exec)
                    im = b_inert > 0.5
                    jg = float((l_marg[im] - l_exec[im]).mean().item()) if bool(im.any()) else 0.0
                    ge = _flat_grad(actor_params, l_exec.mean())
                    gm = _flat_grad(actor_params, l_marg.mean())
                    gs = _flat_grad(actor_params, l_samp.mean())
                    c_me, r_me = _grad_metrics(ge, gm)
                    c_se, r_se = _grad_metrics(ge, gs)
                    _, r_sm = _grad_metrics(gm, gs)
                    per_seed_ep[ep].append({
                        "jensen_gap": jg,
                        "cos_marg_vs_exec": c_me,
                        "rel_l2_marg_vs_exec": r_me,
                        "cos_samp_vs_exec": c_se,
                        "rel_l2_samp_vs_exec": r_se,
                        "rel_l2_samp_vs_marg": r_sm,
                    })
                perm = torch.randperm(n_batch)
                for start in range(0, n_batch, mb_size):
                    idx = perm[start : start + mb_size]
                    ma = b_adv[idx]
                    ma = (ma - ma.mean()) / (ma.std() + 1e-8)
                    l0, l1, v = net(b_obs[idx])
                    d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                    ratio = torch.exp((d0.log_prob(b_a0[idx]) - b_lp0[idx]) + (d1.log_prob(b_a1[idx]) - b_lp1[idx]))
                    pg = torch.max(-ma * ratio, -ma * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)).mean()
                    ent = (d0.entropy() + d1.entropy()).mean()
                    vl = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                    loss = pg - 0.02 * ent + 0.5 * vl
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()

        for ep in (1, 2, 3):
            kd_epoch_rows[ep].append({
                k: statistics.mean(r[k] for r in per_seed_ep[ep]) for k in per_seed_ep[ep][0]
            })

    def _agg_rows(rows: list[dict[str, float]]) -> dict[str, float]:
        if not rows:
            return {}
        return {k: statistics.mean(r[k] for r in rows) for k in rows[0] if k != "seed"}

    kd_agg = {f"epoch_{ep}": _agg_rows(kd_epoch_rows[ep]) for ep in (1, 2, 3)}
    kd_agg["pooled_epochs_1_3"] = _agg_rows([r for ep in (1, 2, 3) for r in kd_epoch_rows[ep]])
    print(f"[p1v2-enum] KeyDoor pooled: jensen={kd_agg['pooled_epochs_1_3']['jensen_gap']:+.5f}, rl2(marg,exec)={kd_agg['pooled_epochs_1_3']['rel_l2_marg_vs_exec']:.3f}, rl2(samp,marg)={kd_agg['pooled_epochs_1_3']['rel_l2_samp_vs_marg']:.3f}", flush=True)
    return {
        "seven523_a3_frozen_batch": {"per_seed": s7_rows, "mean": _agg_rows(s7_rows)},
        "keydoor_frozen_batch": kd_agg,
    }


def _run_one_kd_clip_vs_klpen(task: tuple[str, int]) -> tuple[str, dict[str, float]]:
    """4-epoch 2x2 on KeyDoorParamEnv: {clipped, klpen} x {prop, exec} (ratio-only)."""
    import torch.nn as nn
    from torch.distributions import Categorical

    torch.set_num_threads(1)
    arm_name, seed = task
    use_clip = arm_name.startswith("clipped")
    use_exec = arm_name.endswith("exec")

    class _FactoredNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head0 = nn.Linear(64, 6)
            self.head1 = nn.Linear(64, 8)
            self.val = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head0(h), self.head1(h), self.val(h).squeeze(-1)

    num_envs, num_steps, num_updates = 64, 32, 350
    gamma, gae_lambda, clip_coef, kl_coef, ent_coef, vf_coef = 0.99, 0.95, 0.1, 0.5, 0.02, 0.5

    torch.manual_seed(5100 + seed)
    np.random.seed(5100 + seed)
    env = _KeyDoorParamEnv(num_envs=num_envs, seed=5100 + seed)
    net = _FactoredNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)

    obs_np = env.reset_all()
    obs_buf = torch.zeros(num_steps, num_envs, 32)
    a0_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    a1_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    lp0_buf = torch.zeros(num_steps, num_envs)
    lp1_buf = torch.zeros(num_steps, num_envs)
    old_lp0_all = torch.zeros(num_steps, num_envs, 6)
    old_lp1_all = torch.zeros(num_steps, num_envs, 8)
    rew_buf = torch.zeros(num_steps, num_envs)
    done_buf = torch.zeros(num_steps, num_envs)
    val_buf = torch.zeros(num_steps, num_envs)
    act_buf = torch.zeros(num_steps, num_envs)

    clipfracs, spur_clips, kls = [], [], []
    for _ in range(num_updates):
        with torch.no_grad():
            for t in range(num_steps):
                ot = torch.from_numpy(obs_np)
                obs_buf[t] = ot
                l0, l1, v = net(ot)
                d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                a0, a1 = d0.sample(), d1.sample()
                a0_buf[t], a1_buf[t] = a0, a1
                lp0_buf[t], lp1_buf[t] = d0.log_prob(a0), d1.log_prob(a1)
                old_lp0_all[t] = torch.log_softmax(l0, dim=-1)
                old_lp1_all[t] = torch.log_softmax(l1, dim=-1)
                val_buf[t] = v
                act_buf[t] = (a0 == 5).float()
                obs_np, rew_np, done_np, _ = env.step(a0.numpy(), a1.numpy())
                rew_buf[t] = torch.from_numpy(rew_np)
                done_buf[t] = torch.from_numpy(done_np.astype(np.float32))
            next_v = net(torch.from_numpy(obs_np))[-1]
            adv = torch.zeros_like(rew_buf)
            lg = torch.zeros(num_envs)
            for t in reversed(range(num_steps)):
                nnt = 1.0 - done_buf[t]
                nv = next_v if t == num_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * nv * nnt - val_buf[t]
                lg = delta + gamma * gae_lambda * nnt * lg
                adv[t] = lg
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, 32)
        b_a0, b_a1 = a0_buf.reshape(-1), a1_buf.reshape(-1)
        b_lp0, b_lp1 = lp0_buf.reshape(-1), lp1_buf.reshape(-1)
        b_olp0, b_olp1 = old_lp0_all.reshape(-1, 6), old_lp1_all.reshape(-1, 8)
        b_adv, b_ret, b_act = adv.reshape(-1), ret.reshape(-1), act_buf.reshape(-1)

        n_batch = b_obs.shape[0]
        mb_size = n_batch // 4
        for _ep in range(4):
            perm = torch.randperm(n_batch)
            for start in range(0, n_batch, mb_size):
                idx = perm[start : start + mb_size]
                ma = b_adv[idx]
                ma = (ma - ma.mean()) / (ma.std() + 1e-8)
                l0, l1, v = net(b_obs[idx])
                d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                act_m = b_act[idx]
                inert_m = 1.0 - act_m
                lr0 = d0.log_prob(b_a0[idx]) - b_lp0[idx]
                lr1 = d1.log_prob(b_a1[idx]) - b_lp1[idx]
                r0 = torch.exp(lr0)
                ratio = torch.exp(lr0 + (act_m * lr1 if use_exec else lr1))

                new_lp0_all = torch.log_softmax(l0, dim=-1)
                new_lp1_all = torch.log_softmax(l1, dim=-1)
                old_p0 = torch.exp(b_olp0[idx])
                old_p1 = torch.exp(b_olp1[idx])
                kl0 = (old_p0 * (b_olp0[idx] - new_lp0_all)).sum(dim=-1)
                kl1 = (old_p1 * (b_olp1[idx] - new_lp1_all)).sum(dim=-1)
                kl_exec = (kl0 + old_p0[:, 5] * kl1).mean()
                with torch.no_grad():
                    kls.append(float(kl_exec.item()))
                    clipfracs.append(((ratio - 1.0).abs() > clip_coef).float().mean().item())
                    if not use_exec:
                        pos_sp = (ma > 0) & (r0 <= 1.0 + clip_coef) & (ratio > 1.0 + clip_coef)
                        neg_sp = (ma < 0) & (r0 >= 1.0 - clip_coef) & (ratio < 1.0 - clip_coef)
                        ni = float(inert_m.sum().item())
                        spur_clips.append(float((inert_m.bool() & (pos_sp | neg_sp)).float().sum().item()) / ni if ni > 0 else 0.0)
                    else:
                        spur_clips.append(0.0)

                if use_clip:
                    pg = torch.max(-ma * ratio, -ma * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
                else:
                    pg = -(ma * ratio).mean() + kl_coef * kl_exec
                ent = (d0.entropy() + d1.entropy()).mean()
                vl = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                loss = pg - ent_coef * ent + vf_coef * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

    eval_env = _KeyDoorParamEnv(num_envs=256, seed=9100 + seed)
    e_obs = eval_env.reset_all()
    ep_ret = np.zeros(256, dtype=np.float64)
    ep_sol = np.zeros(256, dtype=np.float64)
    alive = np.ones(256, dtype=np.bool_)
    with torch.no_grad():
        for _t in range(eval_env.MAX_STEPS):
            l0, l1, _ = net(torch.from_numpy(e_obs))
            e_obs, r, d, sol = eval_env.step(l0.argmax(dim=-1).numpy(), l1.argmax(dim=-1).numpy())
            ep_ret[alive] += r[alive]
            ep_sol[alive & sol] = 1.0
            alive &= ~d
    return arm_name, {
        "seed": float(seed),
        "mean_return": float(ep_ret.mean()),
        "solve_rate": float(ep_sol.mean()),
        "kl_exec": float(statistics.mean(kls)),
        "clipfrac": float(statistics.mean(clipfracs)),
        "spurious_inert_clipfrac": float(statistics.mean(spur_clips)),
    }


def _run_one_kd_quotient_bal(task: tuple[str, int]) -> tuple[str, dict[str, float]]:
    """10-seed KeyDoorParamEnv comparing quotient entropy objectives + ratio_mask_only."""
    import torch.nn as nn
    from torch.distributions import Categorical

    torch.set_num_threads(1)
    arm_name, seed = task
    is_quotient = arm_name.startswith("canonical_quotient")

    class _FactoredNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head0 = nn.Linear(64, 6)
            self.head1 = nn.Linear(64, 8)
            self.val = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head0(h), self.head1(h), self.val(h).squeeze(-1)

    class _QuotientNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head_q = nn.Linear(64, 13)
            self.val = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head_q(h), self.val(h).squeeze(-1)

    num_envs, num_steps, num_updates = 64, 32, 350
    gamma, gae_lambda, clip_coef, ent_coef, vf_coef = 0.99, 0.95, 0.1, 0.02, 0.5
    log8 = math.log(8.0)

    torch.manual_seed(2000 + seed)
    np.random.seed(2000 + seed)
    env = _KeyDoorParamEnv(num_envs=num_envs, seed=2000 + seed)
    net = _QuotientNet() if is_quotient else _FactoredNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)

    obs_np = env.reset_all()
    obs_buf = torch.zeros(num_steps, num_envs, 32)
    a0_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    a1_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    aq_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    lp0_buf = torch.zeros(num_steps, num_envs)
    lp1_buf = torch.zeros(num_steps, num_envs)
    lpq_buf = torch.zeros(num_steps, num_envs)
    rew_buf = torch.zeros(num_steps, num_envs)
    done_buf = torch.zeros(num_steps, num_envs)
    val_buf = torch.zeros(num_steps, num_envs)
    act_buf = torch.zeros(num_steps, num_envs)

    for _ in range(num_updates):
        with torch.no_grad():
            for t in range(num_steps):
                ot = torch.from_numpy(obs_np)
                obs_buf[t] = ot
                if is_quotient:
                    lq, v = net(ot)
                    dq = Categorical(logits=lq)
                    aq = dq.sample()
                    aq_buf[t], lpq_buf[t] = aq, dq.log_prob(aq)
                    a0 = torch.clamp(aq, max=5)
                    a1 = torch.where(aq >= 5, aq - 5, torch.zeros_like(aq))
                else:
                    l0, l1, v = net(ot)
                    d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                    a0, a1 = d0.sample(), d1.sample()
                    lp0_buf[t], lp1_buf[t] = d0.log_prob(a0), d1.log_prob(a1)
                a0_buf[t], a1_buf[t], val_buf[t] = a0, a1, v
                act_buf[t] = (a0 == 5).float()
                obs_np, rew_np, done_np, _ = env.step(a0.numpy(), a1.numpy())
                rew_buf[t] = torch.from_numpy(rew_np)
                done_buf[t] = torch.from_numpy(done_np.astype(np.float32))
            next_v = net(torch.from_numpy(obs_np))[-1]
            adv = torch.zeros_like(rew_buf)
            lg = torch.zeros(num_envs)
            for t in reversed(range(num_steps)):
                nnt = 1.0 - done_buf[t]
                nv = next_v if t == num_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * nv * nnt - val_buf[t]
                lg = delta + gamma * gae_lambda * nnt * lg
                adv[t] = lg
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, 32)
        b_a0, b_a1, b_aq = a0_buf.reshape(-1), a1_buf.reshape(-1), aq_buf.reshape(-1)
        b_lp0, b_lp1, b_lpq = lp0_buf.reshape(-1), lp1_buf.reshape(-1), lpq_buf.reshape(-1)
        b_adv, b_ret, b_act = adv.reshape(-1), ret.reshape(-1), act_buf.reshape(-1)

        n_batch = b_obs.shape[0]
        mb_size = n_batch // 4
        for _ep in range(4):
            perm = torch.randperm(n_batch)
            for start in range(0, n_batch, mb_size):
                idx = perm[start : start + mb_size]
                ma = b_adv[idx]
                ma = (ma - ma.mean()) / (ma.std() + 1e-8)
                if is_quotient:
                    lq, v = net(b_obs[idx])
                    dq = Categorical(logits=lq)
                    ratio = torch.exp(dq.log_prob(b_aq[idx]) - b_lpq[idx])
                    probs = torch.softmax(lq, dim=-1)
                    if arm_name == "canonical_quotient_bal_kl":
                        # -KL(pi || u_bal) = H(pi) - p0(a0=5)*log(8) - log(6)
                        p_act = probs[:, 5:].sum(dim=-1)
                        ent = dq.entropy() - p_act * log8
                    elif arm_name == "canonical_quotient_nomult":
                        p_non = probs[:, :5]
                        p_act = probs[:, 5:].sum(dim=-1, keepdim=True)
                        p0 = torch.cat([p_non, p_act], dim=-1).clamp(min=1e-8)
                        h0 = -(p0 * torch.log(p0)).sum(dim=-1)
                        p1 = (probs[:, 5:] / p_act.clamp(min=1e-8)).clamp(min=1e-8)
                        h1 = -(p1 * torch.log(p1)).sum(dim=-1)
                        ent = h0 + p_act.squeeze(-1).detach() * h1
                    else:
                        ent = dq.entropy()
                else:
                    l0, l1, v = net(b_obs[idx])
                    d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                    ratio = torch.exp((d0.log_prob(b_a0[idx]) - b_lp0[idx]) + b_act[idx] * (d1.log_prob(b_a1[idx]) - b_lp1[idx]))
                    ent = d0.entropy() + d1.entropy()
                pg = torch.max(-ma * ratio, -ma * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
                vl = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                loss = pg - ent_coef * ent.mean() + vf_coef * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

    eval_env = _KeyDoorParamEnv(num_envs=256, seed=9200 + seed)
    e_obs = eval_env.reset_all()
    ep_ret = np.zeros(256, dtype=np.float64)
    ep_sol = np.zeros(256, dtype=np.float64)
    alive = np.ones(256, dtype=np.bool_)
    with torch.no_grad():
        for _t in range(eval_env.MAX_STEPS):
            if is_quotient:
                lq, _ = net(torch.from_numpy(e_obs))
                aq = lq.argmax(dim=-1)
                a0 = torch.clamp(aq, max=5).numpy()
                a1 = torch.where(aq >= 5, aq - 5, torch.zeros_like(aq)).numpy()
            else:
                l0, l1, _ = net(torch.from_numpy(e_obs))
                a0, a1 = l0.argmax(dim=-1).numpy(), l1.argmax(dim=-1).numpy()
            e_obs, r, d, sol = eval_env.step(a0, a1)
            ep_ret[alive] += r[alive]
            ep_sol[alive & sol] = 1.0
            alive &= ~d
    return arm_name, {"seed": float(seed), "mean_return": float(ep_ret.mean()), "solve_rate": float(ep_sol.mean())}


def _tied_payoff_branch_mass_check(num_seeds: int = 10) -> dict[str, Any]:
    """1-step tied-payoff bandit on flat 13-way logits verifying equilibrium P(a0=5)."""
    from torch.distributions import Categorical

    log8 = math.log(8.0)
    out: dict[str, list[float]] = {"standard": [], "bal_kl": [], "nomult": []}
    for mode in out:
        for s in range(num_seeds):
            torch.manual_seed(6000 + s)
            logits = torch.nn.Parameter(0.05 * torch.randn(13))
            opt = torch.optim.Adam([logits], lr=0.05)
            for _ in range(400):
                d = Categorical(logits=logits)
                probs = torch.softmax(logits, dim=-1)
                if mode == "standard":
                    obj = d.entropy()
                elif mode == "bal_kl":
                    obj = d.entropy() - probs[5:].sum() * log8
                else:
                    p_act = probs[5:].sum().clamp(min=1e-8)
                    p0 = torch.cat([probs[:5], p_act.unsqueeze(0)]).clamp(min=1e-8)
                    h0 = -(p0 * torch.log(p0)).sum()
                    p1 = (probs[5:] / p_act).clamp(min=1e-8)
                    h1 = -(p1 * torch.log(p1)).sum()
                    obj = h0 + p_act.detach() * h1
                opt.zero_grad()
                (-obj).backward()
                opt.step()
            with torch.no_grad():
                out[mode].append(float(torch.softmax(logits, dim=-1)[5:].sum().item()))
    return {
        mode: {"mean": statistics.mean(v), "sd": statistics.stdev(v)} for mode, v in out.items()
    }


class _PlatformHybridEnv:
    """Discrete-continuous parameterized control (Masson et al. 2016 style).

    Discrete a0 in {0:run, 1:hop, 2:leap}; continuous p = (p0, p1, p2) in R^3.
    Only p_{a0} is executed on any step; the other 2 continuous params are inert.
    """

    OBS_DIM = 8
    MAX_STEPS = 24
    GOAL = 10.0

    def __init__(self, num_envs: int, seed: int = 0) -> None:
        self.num_envs = int(num_envs)
        self.rng = np.random.default_rng(seed)
        self.x = np.zeros(self.num_envs, dtype=np.float32)
        self.v = np.zeros(self.num_envs, dtype=np.float32)
        self.steps = np.zeros(self.num_envs, dtype=np.int64)
        self.gap1 = np.zeros(self.num_envs, dtype=np.float32)
        self.gap2 = np.zeros(self.num_envs, dtype=np.float32)
        self.reset_all()

    def _reset_indices(self, idx: np.ndarray) -> None:
        n = len(idx)
        self.x[idx] = 0.0
        self.v[idx] = 0.0
        self.steps[idx] = 0
        self.gap1[idx] = self.rng.uniform(2.5, 4.0, size=n).astype(np.float32)
        self.gap2[idx] = self.rng.uniform(6.0, 7.5, size=n).astype(np.float32)

    def reset_all(self) -> np.ndarray:
        self._reset_indices(np.arange(self.num_envs))
        return self._obs()

    def _obs(self) -> np.ndarray:
        obs = np.zeros((self.num_envs, self.OBS_DIM), dtype=np.float32)
        obs[:, 0] = self.x / self.GOAL
        obs[:, 1] = self.v / 3.0
        obs[:, 2] = (self.gap1 - self.x) / self.GOAL
        obs[:, 3] = (self.gap2 - self.x) / self.GOAL
        obs[:, 4] = self.steps / float(self.MAX_STEPS)
        obs[:, 5] = ((self.x >= self.gap1 - 0.8) & (self.x <= self.gap1)).astype(np.float32)
        obs[:, 6] = ((self.x >= self.gap2 - 0.8) & (self.x <= self.gap2)).astype(np.float32)
        obs[:, 7] = (self.GOAL - self.x) / self.GOAL
        return obs

    def step(self, a0: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.steps += 1
        old_x = self.x.copy()
        rew = np.full(self.num_envs, -0.02, dtype=np.float32)
        done = np.zeros(self.num_envs, dtype=np.bool_)
        goal = np.zeros(self.num_envs, dtype=np.bool_)

        p0 = np.clip(p[:, 0], -1.0, 1.0)
        p1 = np.clip(p[:, 1], -1.0, 1.0)
        p2 = np.clip(p[:, 2], -1.0, 1.0)

        m0 = a0 == 0
        m1 = a0 == 1
        m2 = a0 == 2

        # Run (a0=0): smooth small progress; falls in gaps
        self.x[m0] += 0.6 + 0.5 * p0[m0]
        # Hop (a0=1): clears gap1 when timed with p1 in [0.1, 0.9]
        self.x[m1] += 1.0 + 0.7 * p1[m1]
        # Leap (a0=2): longer jump, higher reward if clearing gap2 with p2 > 0.0
        self.x[m2] += 1.5 + 0.8 * p2[m2]

        self.v = self.x - old_x
        rew += 0.15 * np.maximum(0.0, self.v)

        # Gap failure checks: crossing gap center with wrong skill/param triggers small fall reset
        in_g1 = (old_x < self.gap1) & (self.x >= self.gap1)
        fail_g1 = in_g1 & ((m0) | (m1 & (p1 < -0.2)))
        in_g2 = (old_x < self.gap2) & (self.x >= self.gap2)
        fail_g2 = in_g2 & ((m0) | (m2 & (p2 < -0.1)))
        fell = fail_g1 | fail_g2
        rew[fell] -= 0.4
        done |= fell

        reached = self.x >= self.GOAL
        rew[reached] += 2.0
        goal |= reached
        done |= reached | (self.steps >= self.MAX_STEPS)
        if np.any(done):
            self._reset_indices(np.where(done)[0])
        return self._obs(), rew, done, goal


def _run_one_platform_seed(task: tuple[str, int]) -> tuple[str, dict[str, float]]:
    import torch.nn as nn
    from torch.distributions import Categorical, Normal

    torch.set_num_threads(1)
    arm_name, seed = task
    use_exec = arm_name == "executed_ratio_hybrid_ppo"

    class _HybridNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(8, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head0 = nn.Linear(64, 3)
            self.mu = nn.Linear(64, 3)
            self.log_std = nn.Parameter(torch.zeros(3))
            self.val = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head0(h), self.mu(h), self.log_std.expand_as(self.mu(h)).exp(), self.val(h).squeeze(-1)

    num_envs, num_steps, num_updates = 64, 32, 250
    gamma, gae_lambda, clip_coef, ent_coef, vf_coef = 0.99, 0.95, 0.1, 0.01, 0.5
    torch.manual_seed(7100 + seed)
    np.random.seed(7100 + seed)
    env = _PlatformHybridEnv(num_envs=num_envs, seed=7100 + seed)
    net = _HybridNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)

    obs_np = env.reset_all()
    obs_buf = torch.zeros(num_steps, num_envs, 8)
    a0_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    p_buf = torch.zeros(num_steps, num_envs, 3)
    lp0_buf = torch.zeros(num_steps, num_envs)
    lpp_buf = torch.zeros(num_steps, num_envs, 3)
    rew_buf = torch.zeros(num_steps, num_envs)
    done_buf = torch.zeros(num_steps, num_envs)
    val_buf = torch.zeros(num_steps, num_envs)

    clipfracs, spur_clips = [], []
    for _ in range(num_updates):
        with torch.no_grad():
            for t in range(num_steps):
                ot = torch.from_numpy(obs_np)
                obs_buf[t] = ot
                l0, mu, std, v = net(ot)
                d0, dp = Categorical(logits=l0), Normal(mu, std)
                a0, p = d0.sample(), dp.sample()
                a0_buf[t], p_buf[t] = a0, p
                lp0_buf[t], lpp_buf[t] = d0.log_prob(a0), dp.log_prob(p)
                val_buf[t] = v
                obs_np, rew_np, done_np, _ = env.step(a0.numpy(), p.numpy())
                rew_buf[t] = torch.from_numpy(rew_np)
                done_buf[t] = torch.from_numpy(done_np.astype(np.float32))
            next_v = net(torch.from_numpy(obs_np))[-1]
            adv = torch.zeros_like(rew_buf)
            lg = torch.zeros(num_envs)
            for t in reversed(range(num_steps)):
                nnt = 1.0 - done_buf[t]
                nv = next_v if t == num_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * nv * nnt - val_buf[t]
                lg = delta + gamma * gae_lambda * nnt * lg
                adv[t] = lg
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, 8)
        b_a0, b_p = a0_buf.reshape(-1), p_buf.reshape(-1, 3)
        b_lp0, b_lpp = lp0_buf.reshape(-1), lpp_buf.reshape(-1, 3)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        n_batch = b_obs.shape[0]
        mb_size = n_batch // 4
        for _ep in range(4):
            perm = torch.randperm(n_batch)
            for start in range(0, n_batch, mb_size):
                idx = perm[start : start + mb_size]
                ma = b_adv[idx]
                ma = (ma - ma.mean()) / (ma.std() + 1e-8)
                l0, mu, std, v = net(b_obs[idx])
                d0, dp = Categorical(logits=l0), Normal(mu, std)
                lr0 = d0.log_prob(b_a0[idx]) - b_lp0[idx]
                lrp_all = dp.log_prob(b_p[idx]) - b_lpp[idx]
                lrp_act = lrp_all.gather(1, b_a0[idx, None]).squeeze(1)
                r_exec = torch.exp(lr0 + lrp_act)
                r_prop = torch.exp(lr0 + lrp_all.sum(dim=-1))
                ratio = r_exec if use_exec else r_prop
                with torch.no_grad():
                    clipfracs.append(((ratio - 1.0).abs() > clip_coef).float().mean().item())
                    if not use_exec:
                        pos_sp = (ma > 0) & (r_exec <= 1.0 + clip_coef) & (r_prop > 1.0 + clip_coef)
                        neg_sp = (ma < 0) & (r_exec >= 1.0 - clip_coef) & (r_prop < 1.0 - clip_coef)
                        spur_clips.append((pos_sp | neg_sp).float().mean().item())
                    else:
                        spur_clips.append(0.0)
                pg = torch.max(-ma * ratio, -ma * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
                ent = (d0.entropy() + dp.entropy().sum(dim=-1)).mean()
                vl = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                loss = pg - ent_coef * ent + vf_coef * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

    eval_env = _PlatformHybridEnv(num_envs=256, seed=9300 + seed)
    e_obs = eval_env.reset_all()
    ep_ret = np.zeros(256, dtype=np.float64)
    ep_goal = np.zeros(256, dtype=np.float64)
    alive = np.ones(256, dtype=np.bool_)
    with torch.no_grad():
        for _t in range(eval_env.MAX_STEPS):
            l0, mu, _, _ = net(torch.from_numpy(e_obs))
            e_obs, r, d, g = eval_env.step(l0.argmax(dim=-1).numpy(), mu.numpy())
            ep_ret[alive] += r[alive]
            ep_goal[alive & g] = 1.0
            alive &= ~d
    return arm_name, {
        "seed": float(seed),
        "mean_return": float(ep_ret.mean()),
        "goal_rate": float(ep_goal.mean()),
        "clipfrac": float(statistics.mean(clipfracs)),
        "spurious_inert_clipfrac": float(statistics.mean(spur_clips)),
    }


def _run_one_kd_noninert_boundary(task: tuple[str, int]) -> tuple[str, dict[str, float]]:
    """Weakly-consequential non-inert boundary: +0.08 bonus when a1 matches visible lane target on a0 != 5."""
    import torch.nn as nn
    from torch.distributions import Categorical

    torch.set_num_threads(1)
    arm_name, seed = task
    mask_ratio = arm_name == "misspecified_ratio_mask"

    class _FactoredNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(40, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head0 = nn.Linear(64, 6)
            self.head1 = nn.Linear(64, 8)
            self.val = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head0(h), self.head1(h), self.val(h).squeeze(-1)

    def _aug_obs(base: np.ndarray, env: _KeyDoorParamEnv) -> tuple[np.ndarray, np.ndarray]:
        target = (env.agent_xy[:, 0] + env.agent_xy[:, 1]) % 8
        oh = np.zeros((env.num_envs, 8), dtype=np.float32)
        oh[np.arange(env.num_envs), target] = 1.0
        return np.concatenate([base, oh], axis=-1), target

    num_envs, num_steps, num_updates = 64, 32, 350
    gamma, gae_lambda, clip_coef, ent_coef, vf_coef = 0.99, 0.95, 0.1, 0.02, 0.5
    torch.manual_seed(8100 + seed)
    np.random.seed(8100 + seed)
    env = _KeyDoorParamEnv(num_envs=num_envs, seed=8100 + seed)
    net = _FactoredNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)

    obs_base = env.reset_all()
    obs_np, lane_t = _aug_obs(obs_base, env)
    obs_buf = torch.zeros(num_steps, num_envs, 40)
    a0_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    a1_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    lp0_buf = torch.zeros(num_steps, num_envs)
    lp1_buf = torch.zeros(num_steps, num_envs)
    rew_buf = torch.zeros(num_steps, num_envs)
    done_buf = torch.zeros(num_steps, num_envs)
    val_buf = torch.zeros(num_steps, num_envs)
    act_buf = torch.zeros(num_steps, num_envs)

    for _ in range(num_updates):
        with torch.no_grad():
            for t in range(num_steps):
                ot = torch.from_numpy(obs_np)
                obs_buf[t] = ot
                l0, l1, v = net(ot)
                d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                a0, a1 = d0.sample(), d1.sample()
                a0_buf[t], a1_buf[t] = a0, a1
                lp0_buf[t], lp1_buf[t] = d0.log_prob(a0), d1.log_prob(a1)
                val_buf[t] = v
                act_buf[t] = (a0 == 5).float()
                a0_n, a1_n = a0.numpy(), a1.numpy()
                bonus = np.where((a0_n != 5) & (a1_n == lane_t), 0.08, 0.0).astype(np.float32)
                obs_base, rew_np, done_np, _ = env.step(a0_n, a1_n)
                obs_np, lane_t = _aug_obs(obs_base, env)
                rew_buf[t] = torch.from_numpy(rew_np + bonus)
                done_buf[t] = torch.from_numpy(done_np.astype(np.float32))
            next_v = net(torch.from_numpy(obs_np))[-1]
            adv = torch.zeros_like(rew_buf)
            lg = torch.zeros(num_envs)
            for t in reversed(range(num_steps)):
                nnt = 1.0 - done_buf[t]
                nv = next_v if t == num_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * nv * nnt - val_buf[t]
                lg = delta + gamma * gae_lambda * nnt * lg
                adv[t] = lg
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, 40)
        b_a0, b_a1 = a0_buf.reshape(-1), a1_buf.reshape(-1)
        b_lp0, b_lp1 = lp0_buf.reshape(-1), lp1_buf.reshape(-1)
        b_adv, b_ret, b_act = adv.reshape(-1), ret.reshape(-1), act_buf.reshape(-1)
        n_batch = b_obs.shape[0]
        mb_size = n_batch // 4
        for _ep in range(4):
            perm = torch.randperm(n_batch)
            for start in range(0, n_batch, mb_size):
                idx = perm[start : start + mb_size]
                ma = b_adv[idx]
                ma = (ma - ma.mean()) / (ma.std() + 1e-8)
                l0, l1, v = net(b_obs[idx])
                d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                lr0 = d0.log_prob(b_a0[idx]) - b_lp0[idx]
                lr1 = d1.log_prob(b_a1[idx]) - b_lp1[idx]
                ratio = torch.exp(lr0 + (b_act[idx] * lr1 if mask_ratio else lr1))
                pg = torch.max(-ma * ratio, -ma * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
                ent = (d0.entropy() + d1.entropy()).mean()
                vl = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                loss = pg - ent_coef * ent + vf_coef * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

    eval_env = _KeyDoorParamEnv(num_envs=256, seed=9400 + seed)
    eb = eval_env.reset_all()
    e_obs, e_lt = _aug_obs(eb, eval_env)
    ep_ret = np.zeros(256, dtype=np.float64)
    ep_sol = np.zeros(256, dtype=np.float64)
    ep_lane = np.zeros(256, dtype=np.float64)
    ep_non5 = np.zeros(256, dtype=np.float64)
    alive = np.ones(256, dtype=np.bool_)
    with torch.no_grad():
        for _t in range(eval_env.MAX_STEPS):
            l0, l1, _ = net(torch.from_numpy(e_obs))
            a0_n, a1_n = l0.argmax(dim=-1).numpy(), l1.argmax(dim=-1).numpy()
            non5 = alive & (a0_n != 5)
            ep_non5[non5] += 1.0
            ep_lane[non5 & (a1_n == e_lt)] += 1.0
            bonus = np.where((a0_n != 5) & (a1_n == e_lt), 0.08, 0.0)
            eb, r, d, sol = eval_env.step(a0_n, a1_n)
            e_obs, e_lt = _aug_obs(eb, eval_env)
            ep_ret[alive] += r[alive] + bonus[alive]
            ep_sol[alive & sol] = 1.0
            alive &= ~d
    return arm_name, {
        "seed": float(seed),
        "mean_return": float(ep_ret.mean()),
        "solve_rate": float(ep_sol.mean()),
        "lane_acc": float((ep_lane / np.maximum(ep_non5, 1.0)).mean()),
    }


def _end_to_end_pipeline_invariance_7g523(
    run_dir: Path, *, steps: int = 20_000_000, num_episodes: int = 256
) -> dict[str, Any]:
    """Verify bit-exact equality across FastCVecEnv.step, obs_v5, oracle_110, critic value, and GAE."""
    from seven523.fastenv import FastCVecEnv
    from seven523.policies import RandomBot
    from seven523.networks import _build_card_action_tables

    ckpt = find_run_checkpoint(run_dir, "F1_full", steps, 1)
    if ckpt is None:
        raise FileNotFoundError(f"Missing F1_full seed=1 checkpoint at steps={steps}")
    agent, _ = load_agent(str(ckpt), device="cpu")
    agent.eval()
    tables = _build_card_action_tables()
    act_elig = tables["act_suit_eligible"].numpy()

    def _make_pair(seed: int) -> tuple[FastCVecEnv, FastCVecEnv]:
        opp_a = [[RandomBot(random.Random(900 + seed)), RandomBot(random.Random(900 + seed))]]
        opp_b = [[RandomBot(random.Random(900 + seed)), RandomBot(random.Random(900 + seed))]]
        ea = FastCVecEnv(DEFAULT_RULES, learner=0, opponents=opp_a, seed=seed)
        eb = FastCVecEnv(DEFAULT_RULES, learner=0, opponents=opp_b, seed=seed)
        return ea, eb

    exact_eps = 0
    total_inert_steps = 0
    rng = random.Random(20261220)
    for ep in range(num_episodes):
        ea, eb = _make_pair(seed=50000 + ep)
        try:
            obs_a, _ = ea.reset(seed=50000 + ep)
            obs_b, _ = eb.reset(seed=50000 + ep)
            ora_a = ea.publish_oracle().copy()
            ora_b = eb.publish_oracle().copy()
            ep_ok = True
            vals_a, vals_b, rews_a, rews_b, dones_a, dones_b = [], [], [], [], [], []
            for _step in range(120):
                if not (np.array_equal(obs_a, obs_b) and np.array_equal(ora_a, ora_b)):
                    ep_ok = False
                    break
                ma = ea.mask_buf
                mb = eb.mask_buf
                if not np.array_equal(ma, mb):
                    ep_ok = False
                    break
                with torch.no_grad():
                    va = float(agent.get_value(torch.from_numpy(obs_a)).squeeze(-1).item())
                    vb = float(agent.get_value(torch.from_numpy(obs_b)).squeeze(-1).item())
                if va != vb:
                    ep_ok = False
                    break
                vals_a.append(va)
                vals_b.append(vb)
                lids = np.where(ma[0, :NUM_ACTIONS])[0].tolist()
                a0 = int(rng.choice(lids))
                # Suit head is inert whenever action is not suit-eligible OR suit_eligible mask has <=1 legal suit (wait: FastCVecEnv always has suit mask=1, so use act_suit_eligible==False for guaranteed inertness)
                is_inert = not bool(act_elig[a0])
                if is_inert:
                    total_inert_steps += 1
                    sa, sb = 0, 3
                else:
                    sa = sb = rng.randrange(4)
                act_a = np.array([[a0, sa]], dtype=np.int64)
                act_b = np.array([[a0, sb]], dtype=np.int64)
                obs_a, rew_a, done_a, trunc_a, _ = ea.step(act_a)
                obs_b, rew_b, done_b, trunc_b, _ = eb.step(act_b)
                ora_a = ea.publish_oracle().copy()
                ora_b = eb.publish_oracle().copy()
                ra, rb = float(rew_a[0]), float(rew_b[0])
                da = 1.0 if (bool(done_a[0]) or bool(trunc_a[0])) else 0.0
                db = 1.0 if (bool(done_b[0]) or bool(trunc_b[0])) else 0.0
                if ra != rb or da != db:
                    ep_ok = False
                    break
                rews_a.append(ra)
                rews_b.append(rb)
                dones_a.append(da)
                dones_b.append(db)
                if da > 0.5:
                    break
            if ep_ok:
                gamma, lam = 0.99, 0.95
                gae_a, gae_b = 0.0, 0.0
                for t in reversed(range(len(vals_a))):
                    nv_a = 0.0 if dones_a[t] > 0.5 else (vals_a[t + 1] if t + 1 < len(vals_a) else 0.0)
                    nv_b = 0.0 if dones_b[t] > 0.5 else (vals_b[t + 1] if t + 1 < len(vals_b) else 0.0)
                    gae_a = (rews_a[t] + gamma * nv_a - vals_a[t]) + gamma * lam * (1.0 - dones_a[t]) * gae_a
                    gae_b = (rews_b[t] + gamma * nv_b - vals_b[t]) + gamma * lam * (1.0 - dones_b[t]) * gae_b
                    if gae_a != gae_b:
                        ep_ok = False
                        break
            if ep_ok:
                exact_eps += 1
        finally:
            ea.close()
            eb.close()
    return {
        "total_episodes": num_episodes,
        "exact_episodes": exact_eps,
        "parity_rate": exact_eps / max(1, num_episodes),
        "total_inert_steps_diverged_suit0_vs_suit3": total_inert_steps,
    }


def run_path1_v2_controls(
    *, run_dir: Path, out_dir: Path, steps: int = 20_000_000, device_str: str = "cpu"
) -> dict[str, Any]:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from research.run_paper_tier2 import student_t_95_ci

    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    num_seeds = 10

    # 1. Frozen-batch exact enumeration
    c_enum = out_dir / "_cache_p1v2_enum.json"
    if c_enum.is_file():
        enum_doc = json.loads(c_enum.read_text(encoding="utf-8"))
    else:
        enum_doc = _frozen_batch_exact_enumeration(run_dir, steps=steps)
        c_enum.write_text(json.dumps(enum_doc, indent=2) + "\n", encoding="utf-8")

    # 2. Matched 4-epoch clipped vs unclipped-KL 2x2
    c_ck = out_dir / "_cache_p1v2_clip_vs_kl.json"
    if c_ck.is_file():
        ck_doc = json.loads(c_ck.read_text(encoding="utf-8"))
    else:
        tasks = [
            (arm, s)
            for arm in ("clipped_prop", "clipped_exec", "klpen_prop", "klpen_exec")
            for s in range(num_seeds)
        ]
        raw: dict[str, list[dict[str, float]]] = {}
        with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
            for arm, row in ex.map(_run_one_kd_clip_vs_klpen, tasks):
                raw.setdefault(arm, []).append(row)
        for rows in raw.values():
            rows.sort(key=lambda r: r["seed"])
        arms_s = {
            arm: {
                "return_t95": student_t_95_ci([r["mean_return"] for r in rows]),
                "solve_t95": student_t_95_ci([r["solve_rate"] for r in rows]),
                "kl_exec_mean": statistics.mean(r["kl_exec"] for r in rows),
                "clipfrac_mean": statistics.mean(r["clipfrac"] for r in rows),
                "spurious_inert_clipfrac_mean": statistics.mean(r["spurious_inert_clipfrac"] for r in rows),
            }
            for arm, rows in raw.items()
        }
        d_clip_ret = [e["mean_return"] - p["mean_return"] for e, p in zip(raw["clipped_exec"], raw["clipped_prop"])]
        d_kl_ret = [e["mean_return"] - p["mean_return"] for e, p in zip(raw["klpen_exec"], raw["klpen_prop"])]
        d_clip_sol = [e["solve_rate"] - p["solve_rate"] for e, p in zip(raw["clipped_exec"], raw["clipped_prop"])]
        d_kl_sol = [e["solve_rate"] - p["solve_rate"] for e, p in zip(raw["klpen_exec"], raw["klpen_prop"])]
        ck_doc = {
            "arms": arms_s,
            "paired_contrasts": {
                "clipped_exec_minus_prop_return": student_t_95_ci(d_clip_ret),
                "clipped_exec_minus_prop_solve": student_t_95_ci(d_clip_sol),
                "klpen_exec_minus_prop_return": student_t_95_ci(d_kl_ret),
                "klpen_exec_minus_prop_solve": student_t_95_ci(d_kl_sol),
                "interaction_return": student_t_95_ci([c - k for c, k in zip(d_clip_ret, d_kl_ret)]),
                "interaction_solve": student_t_95_ci([c - k for c, k in zip(d_clip_sol, d_kl_sol)]),
            },
        }
        c_ck.write_text(json.dumps(ck_doc, indent=2) + "\n", encoding="utf-8")
        print("[p1v2] clip_vs_klpen 40 runs complete.", flush=True)

    # 3. Quotient branch-balanced reference-KL + tied-payoff check
    c_qb = out_dir / "_cache_p1v2_qbal.json"
    if c_qb.is_file():
        qb_doc = json.loads(c_qb.read_text(encoding="utf-8"))
    else:
        tasks = [
            (arm, s)
            for arm in ("canonical_quotient_ppo", "canonical_quotient_bal_kl", "canonical_quotient_nomult", "ratio_mask_only")
            for s in range(num_seeds)
        ]
        raw = {}
        with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
            for arm, row in ex.map(_run_one_kd_quotient_bal, tasks):
                raw.setdefault(arm, []).append(row)
        for rows in raw.values():
            rows.sort(key=lambda r: r["seed"])
        arms_s = {
            arm: {
                "return_t95": student_t_95_ci([r["mean_return"] for r in rows]),
                "solve_t95": student_t_95_ci([r["solve_rate"] for r in rows]),
            }
            for arm, rows in raw.items()
        }
        def _pair(a: str, b: str, key: str) -> dict[str, Any]:
            return student_t_95_ci([x[key] - y[key] for x, y in zip(raw[a], raw[b])])
        qb_doc = {
            "arms": arms_s,
            "direct_contrasts": {
                "bal_kl_minus_standard_return": _pair("canonical_quotient_bal_kl", "canonical_quotient_ppo", "mean_return"),
                "bal_kl_minus_standard_solve": _pair("canonical_quotient_bal_kl", "canonical_quotient_ppo", "solve_rate"),
                "nomult_minus_standard_return": _pair("canonical_quotient_nomult", "canonical_quotient_ppo", "mean_return"),
                "nomult_minus_standard_solve": _pair("canonical_quotient_nomult", "canonical_quotient_ppo", "solve_rate"),
                "bal_kl_minus_nomult_return": _pair("canonical_quotient_bal_kl", "canonical_quotient_nomult", "mean_return"),
                "bal_kl_minus_nomult_solve": _pair("canonical_quotient_bal_kl", "canonical_quotient_nomult", "solve_rate"),
                "bal_kl_minus_ratio_mask_return": _pair("canonical_quotient_bal_kl", "ratio_mask_only", "mean_return"),
                "bal_kl_minus_ratio_mask_solve": _pair("canonical_quotient_bal_kl", "ratio_mask_only", "solve_rate"),
            },
            "tied_payoff_bandit": _tied_payoff_branch_mass_check(num_seeds=10),
        }
        c_qb.write_text(json.dumps(qb_doc, indent=2) + "\n", encoding="utf-8")
        print("[p1v2] quotient_bal_kl 40 runs + tied-payoff check complete.", flush=True)

    # 4. PlatformHybridEnv + non-inert boundary
    c_pb = out_dir / "_cache_p1v2_platform_boundary.json"
    if c_pb.is_file():
        pb_doc = json.loads(c_pb.read_text(encoding="utf-8"))
    else:
        pt_tasks = [(arm, s) for arm in ("unmasked_hybrid_ppo", "executed_ratio_hybrid_ppo") for s in range(num_seeds)]
        pt_raw: dict[str, list[dict[str, float]]] = {}
        with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
            for arm, row in ex.map(_run_one_platform_seed, pt_tasks):
                pt_raw.setdefault(arm, []).append(row)
        for rows in pt_raw.values():
            rows.sort(key=lambda r: r["seed"])

        ni_tasks = [(arm, s) for arm in ("unmasked_ppo", "misspecified_ratio_mask") for s in range(num_seeds)]
        ni_raw: dict[str, list[dict[str, float]]] = {}
        with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
            for arm, row in ex.map(_run_one_kd_noninert_boundary, ni_tasks):
                ni_raw.setdefault(arm, []).append(row)
        for rows in ni_raw.values():
            rows.sort(key=lambda r: r["seed"])

        pb_doc = {
            "platform_hybrid": {
                "arms": {
                    arm: {
                        "return_t95": student_t_95_ci([r["mean_return"] for r in rows]),
                        "goal_t95": student_t_95_ci([r["goal_rate"] for r in rows]),
                        "clipfrac_mean": statistics.mean(r["clipfrac"] for r in rows),
                        "spurious_inert_clipfrac_mean": statistics.mean(r["spurious_inert_clipfrac"] for r in rows),
                    }
                    for arm, rows in pt_raw.items()
                },
                "exec_minus_unmasked_return": student_t_95_ci([e["mean_return"] - u["mean_return"] for e, u in zip(pt_raw["executed_ratio_hybrid_ppo"], pt_raw["unmasked_hybrid_ppo"])]),
                "exec_minus_unmasked_goal": student_t_95_ci([e["goal_rate"] - u["goal_rate"] for e, u in zip(pt_raw["executed_ratio_hybrid_ppo"], pt_raw["unmasked_hybrid_ppo"])]),
            },
            "noninert_boundary": {
                "arms": {
                    arm: {
                        "return_t95": student_t_95_ci([r["mean_return"] for r in rows]),
                        "solve_t95": student_t_95_ci([r["solve_rate"] for r in rows]),
                        "lane_acc_t95": student_t_95_ci([r["lane_acc"] for r in rows]),
                    }
                    for arm, rows in ni_raw.items()
                },
                "misspec_minus_unmasked_return": student_t_95_ci([m["mean_return"] - u["mean_return"] for m, u in zip(ni_raw["misspecified_ratio_mask"], ni_raw["unmasked_ppo"])]),
                "misspec_minus_unmasked_solve": student_t_95_ci([m["solve_rate"] - u["solve_rate"] for m, u in zip(ni_raw["misspecified_ratio_mask"], ni_raw["unmasked_ppo"])]),
                "misspec_minus_unmasked_lane_acc": student_t_95_ci([m["lane_acc"] - u["lane_acc"] for m, u in zip(ni_raw["misspecified_ratio_mask"], ni_raw["unmasked_ppo"])]),
            },
        }
        c_pb.write_text(json.dumps(pb_doc, indent=2) + "\n", encoding="utf-8")
        print("[p1v2] platform_hybrid + noninert_boundary 40 runs complete.", flush=True)

    # 5. End-to-end 7g523 pipeline invariance audit
    e2e = _end_to_end_pipeline_invariance_7g523(run_dir, steps=steps, num_episodes=256)
    print(f"[p1v2] 7g523 end-to-end invariance: {e2e['exact_episodes']}/{e2e['total_episodes']}", flush=True)

    doc = {
        "frozen_batch_exact_enumeration": enum_doc,
        "matched_multiepoch_clip_vs_unclip": ck_doc,
        "quotient_bal_kl_and_tied_payoff": qb_doc,
        "platform_and_noninert_boundary": pb_doc,
        "end_to_end_pipeline_invariance_7g523": e2e,
    }
    (out_dir / "path1_v2_controls.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    s7m = enum_doc["seven523_a3_frozen_batch"]["mean"]
    kdm = enum_doc["keydoor_frozen_batch"]["pooled_epochs_1_3"]
    ckp = ck_doc["paired_contrasts"]
    qdc = qb_doc["direct_contrasts"]
    tp = qb_doc["tied_payoff_bandit"]
    ph = pb_doc["platform_hybrid"]
    nb = pb_doc["noninert_boundary"]
    lines = [
        "# Path 1 v2 Controls Summary",
        "",
        "## 1. Frozen-Batch Exact Enumeration",
        f"- 7g523 A3 (3 seeds, 512 steps): Jensen gap={s7m['jensen_gap']:+.5f}, cos(marg,exec)={s7m['cos_marg_vs_exec']:.4f}, relL2(marg,exec)={s7m['rel_l2_marg_vs_exec']:.3f}, relL2(samp,marg)={s7m['rel_l2_samp_vs_marg']:.3f}",
        f"- KeyDoor (5 seeds, epochs 1-3): Jensen gap={kdm['jensen_gap']:+.5f}, cos(marg,exec)={kdm['cos_marg_vs_exec']:.4f}, relL2(marg,exec)={kdm['rel_l2_marg_vs_exec']:.3f}, relL2(samp,marg)={kdm['rel_l2_samp_vs_marg']:.3f}",
        "",
        "## 2. Matched 4-Epoch Clipped vs. Unclipped-KL 2x2 (KeyDoor, 10 seeds)",
        f"- clipped_exec - clipped_prop: ret={ckp['clipped_exec_minus_prop_return']['mean']:+.3f} [{ckp['clipped_exec_minus_prop_return']['ci_low']:+.3f}, {ckp['clipped_exec_minus_prop_return']['ci_high']:+.3f}], solve={100*ckp['clipped_exec_minus_prop_solve']['mean']:+.1f} pp",
        f"- klpen_exec - klpen_prop: ret={ckp['klpen_exec_minus_prop_return']['mean']:+.3f} [{ckp['klpen_exec_minus_prop_return']['ci_low']:+.3f}, {ckp['klpen_exec_minus_prop_return']['ci_high']:+.3f}], solve={100*ckp['klpen_exec_minus_prop_solve']['mean']:+.1f} pp",
        f"- Interaction: ret={ckp['interaction_return']['mean']:+.3f} [{ckp['interaction_return']['ci_low']:+.3f}, {ckp['interaction_return']['ci_high']:+.3f}]",
        "",
        "## 3. Quotient Branch-Balanced Reference-KL (KeyDoor, 10 seeds)",
        f"- bal_kl - standard: ret={qdc['bal_kl_minus_standard_return']['mean']:+.3f} [{qdc['bal_kl_minus_standard_return']['ci_low']:+.3f}, {qdc['bal_kl_minus_standard_return']['ci_high']:+.3f}], solve={100*qdc['bal_kl_minus_standard_solve']['mean']:+.1f} pp",
        f"- nomult - standard: ret={qdc['nomult_minus_standard_return']['mean']:+.3f} [{qdc['nomult_minus_standard_return']['ci_low']:+.3f}, {qdc['nomult_minus_standard_return']['ci_high']:+.3f}], solve={100*qdc['nomult_minus_standard_solve']['mean']:+.1f} pp",
        f"- bal_kl - nomult: ret={qdc['bal_kl_minus_nomult_return']['mean']:+.3f} [{qdc['bal_kl_minus_nomult_return']['ci_low']:+.3f}, {qdc['bal_kl_minus_nomult_return']['ci_high']:+.3f}], solve={100*qdc['bal_kl_minus_nomult_solve']['mean']:+.1f} pp",
        f"- Tied-payoff P(a0=5): standard={100*tp['standard']['mean']:.1f}%, bal_kl={100*tp['bal_kl']['mean']:.1f}%, nomult={100*tp['nomult']['mean']:.1f}%",
        "",
        "## 4. PlatformHybridEnv & Non-Inert Boundary (10 seeds)",
        f"- Platform exec - unmasked: ret={ph['exec_minus_unmasked_return']['mean']:+.3f} [{ph['exec_minus_unmasked_return']['ci_low']:+.3f}, {ph['exec_minus_unmasked_return']['ci_high']:+.3f}], goal={100*ph['exec_minus_unmasked_goal']['mean']:+.1f} pp",
        f"- Non-inert misspec - unmasked: ret={nb['misspec_minus_unmasked_return']['mean']:+.3f} [{nb['misspec_minus_unmasked_return']['ci_low']:+.3f}, {nb['misspec_minus_unmasked_return']['ci_high']:+.3f}], lane_acc={100*nb['misspec_minus_unmasked_lane_acc']['mean']:+.1f} pp",
        "",
        f"## 5. End-to-End 7g523 Pipeline Invariance: {e2e['exact_episodes']}/{e2e['total_episodes']} ({100*e2e['parity_rate']:.2f}%, {e2e['total_inert_steps_diverged_suit0_vs_suit3']} inert steps diverged)",
    ]
    (out_dir / "path1_v2_controls.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return doc


# ==============================================================================
# Path 1 v3 Polish Controls (final review round)
# ==============================================================================


def _frozen_batch_resampled_enum(
    run_dir: Path, *, steps: int = 20_000_000, n_resamples: int = 32
) -> dict[str, Any]:
    """Held-out fresh batch + M=32 conditional inert resamples + shared ||g_exec||_2 denom."""
    from torch.distributions import Categorical
    from seven523.networks import _build_card_action_tables

    tables = _build_card_action_tables()
    act_tr = tables["act_top_rank"].numpy()
    act_elig = tables["act_suit_eligible"].numpy()
    game = Game(DEFAULT_RULES)

    def _collect_7g523_batch(agent: Any, rng_seed: int, n_steps: int = 512) -> dict[str, torch.Tensor]:
        rng = random.Random(rng_seed)
        obs_l, mask_l, a0_l, a1_l, lp0_l, lp1_l, adv_l, inert_l = [], [], [], [], [], [], [], []
        obs_buf = np.zeros(OBS_DIM, dtype=np.float32)
        st = game.new(rng)
        while len(obs_l) < n_steps:
            if st.done:
                st = game.new(rng)
            seat = st.current
            view = game.view(st, seat)
            encode_observation_into(view, DEFAULT_RULES, obs_buf)
            lids = legal_ids(int(view.mask))
            obs_t = torch.from_numpy(obs_buf).unsqueeze(0)
            with torch.no_grad():
                logits = agent.policy_logits(obs_t)[0]
                m_bool = torch.zeros(NUM_ACTIONS, dtype=torch.bool)
                for lid in lids:
                    m_bool[lid] = True
                act_l = logits[:NUM_ACTIONS].masked_fill(~m_bool, -1e9)
                d0 = Categorical(logits=act_l)
                d1 = Categorical(logits=logits[NUM_ACTIONS:])
                a0 = int(d0.sample().item())
                a1 = int(d1.sample().item())
                lp0 = float(d0.log_prob(torch.tensor(a0)).item())
                lp1 = float(d1.log_prob(torch.tensor(a1)).item())
            rc = [0] * 15
            for c in st.hands[seat]:
                rc[int(c.rank)] += 1
            is_inert = float((not act_elig[a0]) or rc[int(act_tr[a0])] < 2)
            nxt, _ = game.step(st, a0, suit=a1)
            with torch.no_grad():
                vc = float(agent.get_value(obs_t).squeeze(-1).item())
                if nxt.done:
                    vn = 1.0 if nxt.scores[seat] > nxt.scores[1 - seat] else (-1.0 if nxt.scores[seat] < nxt.scores[1 - seat] else 0.0)
                else:
                    nb = np.zeros(OBS_DIM, dtype=np.float32)
                    encode_observation_into(game.view(nxt, nxt.current), DEFAULT_RULES, nb)
                    vr = float(agent.get_value(torch.from_numpy(nb).unsqueeze(0)).squeeze(-1).item())
                    vn = vr if nxt.current == seat else -vr
            obs_l.append(obs_buf.copy())
            mask_l.append(m_bool)
            a0_l.append(a0)
            a1_l.append(a1)
            lp0_l.append(lp0)
            lp1_l.append(lp1)
            adv_l.append(vn - vc)
            inert_l.append(is_inert)
            st = nxt
        b_adv = torch.tensor(adv_l, dtype=torch.float32)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        return {
            "obs": torch.from_numpy(np.stack(obs_l)),
            "mask": torch.stack(mask_l),
            "a0": torch.tensor(a0_l, dtype=torch.long),
            "a1": torch.tensor(a1_l, dtype=torch.long),
            "lp0": torch.tensor(lp0_l, dtype=torch.float32),
            "lp1": torch.tensor(lp1_l, dtype=torch.float32),
            "adv": b_adv,
            "inert": torch.tensor(inert_l, dtype=torch.float32),
        }

    s7_rows: list[dict[str, float]] = []
    for seed in (1, 2, 3):
        ckpt = find_run_checkpoint(run_dir, "A3_no_suitmask", steps, seed)
        if ckpt is None:
            continue
        agent, _ = load_agent(str(ckpt), device="cpu")
        agent.train()
        # Separate step batch (updates params) and held-out eval batch (measures discrepancies)
        sb = _collect_7g523_batch(agent, 61000 + seed, 512)
        eb = _collect_7g523_batch(agent, 62000 + seed, 512)
        with torch.no_grad():
            old_l = agent.policy_logits(eb["obs"])
            old_p1 = torch.softmax(old_l[:, NUM_ACTIONS:], dim=-1)
            old_lp1_all = torch.log_softmax(old_l[:, NUM_ACTIONS:], dim=-1)

        actor_params = [p for p in agent.parameters() if p.requires_grad]
        opt = torch.optim.Adam(actor_params, lr=3e-4, eps=1e-5)
        clip_eps = 0.2
        opt.zero_grad()
        ls = agent.policy_logits(sb["obs"])
        als = ls[:, :NUM_ACTIONS].masked_fill(~sb["mask"], -1e9)
        d0s = Categorical(logits=als)
        d1s = Categorical(logits=ls[:, NUM_ACTIONS:])
        rs = torch.exp((d0s.log_prob(sb["a0"]) - sb["lp0"]) + (d1s.log_prob(sb["a1"]) - sb["lp1"]))
        torch.max(-sb["adv"] * rs, -sb["adv"] * torch.clamp(rs, 1.0 - clip_eps, 1.0 + clip_eps)).mean().backward()
        opt.step()

        # Evaluate on held-out batch eb with shared ||g_exec||_2 denominator & M=32 conditional resamples
        eval_params = [p for n, p in agent.named_parameters() if p.requires_grad and "critic" not in n and "value" not in n]
        lc = agent.policy_logits(eb["obs"])
        alc = lc[:, :NUM_ACTIONS].masked_fill(~eb["mask"], -1e9)
        lp0_c = torch.log_softmax(alc, dim=-1).gather(1, eb["a0"][:, None]).squeeze(1)
        lp1_all_c = torch.log_softmax(lc[:, NUM_ACTIONS:], dim=-1)
        lr0 = lp0_c - eb["lp0"]
        lr1_all = lp1_all_c - old_lp1_all
        b_adv = eb["adv"]
        b_inert = eb["inert"]
        b_act = 1.0 - b_inert
        im = b_inert > 0.5

        r_exec = torch.exp(lr0 + b_act * lr1_all.gather(1, eb["a1"][:, None]).squeeze(1))
        loss_exec_v = torch.max(-b_adv * r_exec, -b_adv * torch.clamp(r_exec, 1.0 - clip_eps, 1.0 + clip_eps))
        r_all = torch.exp(lr0[:, None] + lr1_all)
        loss_all = torch.max(-b_adv[:, None] * r_all, -b_adv[:, None] * torch.clamp(r_all, 1.0 - clip_eps, 1.0 + clip_eps))
        loss_marg_v = torch.where(im, (old_p1 * loss_all).sum(dim=-1), loss_exec_v)
        jg = float((loss_marg_v[im] - loss_exec_v[im]).mean().item()) if bool(im.any()) else 0.0

        g_exec = _flat_grad(eval_params, loss_exec_v.mean())
        g_marg = _flat_grad(eval_params, loss_marg_v.mean())
        norm_e = max(float(g_exec.norm().item()), 1e-12)
        cos_me = float(torch.dot(g_exec, g_marg).item() / max(norm_e * float(g_marg.norm().item()), 1e-12))
        rl2_me = float((g_marg - g_exec).norm().item() / norm_e)

        # Off-init unclipped gradients
        g_u_exec = _flat_grad(eval_params, (-b_adv * r_exec).mean())
        norm_ue = max(float(g_u_exec.norm().item()), 1e-12)

        # Exact conditional resampling M=32 over inert suits from old_p1
        gen = torch.Generator().manual_seed(63000 + seed)
        sq_clip_errs, sq_unclip_errs = [], []
        for _m in range(n_resamples):
            a1_rs = torch.multinomial(old_p1, num_samples=1, generator=gen).squeeze(1)
            a1_eff = torch.where(im, a1_rs, eb["a1"])
            lr1_m = lr1_all.gather(1, a1_eff[:, None]).squeeze(1)
            r_m = torch.exp(lr0 + lr1_m)
            l_m = torch.max(-b_adv * r_m, -b_adv * torch.clamp(r_m, 1.0 - clip_eps, 1.0 + clip_eps))
            g_m = _flat_grad(eval_params, l_m.mean())
            sq_clip_errs.append(float(((g_m - g_marg).norm().item() / norm_e) ** 2))
            g_um = _flat_grad(eval_params, (-b_adv * r_m).mean())
            sq_unclip_errs.append(float(((g_um - g_u_exec).norm().item() / norm_ue) ** 2))

        rms_clip = math.sqrt(statistics.mean(sq_clip_errs))
        rms_unclip = math.sqrt(statistics.mean(sq_unclip_errs))
        s7_rows.append({
            "seed": float(seed),
            "inert_frac": float(b_inert.mean().item()),
            "jensen_gap": jg,
            "cos_marg_vs_exec": cos_me,
            "rel_l2_marg_vs_exec": rl2_me,
            "rms_samp_vs_marg_over_exec": rms_clip,
            "rms_unclip_samp_vs_exec": rms_unclip,
        })
        print(f"[p1v3-enum] 7g523 A3 s={seed}: jg={jg:+.5f} rl2(m,e)={rl2_me:.3f} rms(s,m)/||ge||={rms_clip:.3f} unclip_rms={rms_unclip:.3f}", flush=True)

    # KeyDoorParamEnv: 5 seeds, 100 updates, held-out fresh eval batch + M=32 resamples
    import torch.nn as nn

    class _KDNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head0 = nn.Linear(64, 6)
            self.head1 = nn.Linear(64, 8)
            self.val = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head0(h), self.head1(h), self.val(h).squeeze(-1)

    kd_rows: list[dict[str, float]] = []
    for seed in range(5):
        torch.manual_seed(64100 + seed)
        np.random.seed(64100 + seed)
        env = _KeyDoorParamEnv(num_envs=64, seed=64100 + seed)
        ev_env = _KeyDoorParamEnv(num_envs=64, seed=65100 + seed)
        net = _KDNet()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)
        actor_params = list(net.trunk.parameters()) + list(net.head0.parameters()) + list(net.head1.parameters())
        obs_np = env.reset_all()
        num_steps, clip_eps, gamma, gae_lambda = 32, 0.1, 0.99, 0.95
        per_seed: list[dict[str, float]] = []

        def _rollout_kd(e_obj: _KeyDoorParamEnv, cur_obs: np.ndarray) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
            ob = torch.zeros(num_steps, 64, 32)
            a0b = torch.zeros(num_steps, 64, dtype=torch.long)
            a1b = torch.zeros(num_steps, 64, dtype=torch.long)
            lp0b = torch.zeros(num_steps, 64)
            lp1b = torch.zeros(num_steps, 64)
            p1b = torch.zeros(num_steps, 64, 8)
            olp1b = torch.zeros(num_steps, 64, 8)
            rb = torch.zeros(num_steps, 64)
            db = torch.zeros(num_steps, 64)
            vb = torch.zeros(num_steps, 64)
            ab = torch.zeros(num_steps, 64)
            with torch.no_grad():
                for t in range(num_steps):
                    ot = torch.from_numpy(cur_obs)
                    ob[t] = ot
                    l0, l1, v = net(ot)
                    d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                    a0, a1 = d0.sample(), d1.sample()
                    a0b[t], a1b[t] = a0, a1
                    lp0b[t], lp1b[t] = d0.log_prob(a0), d1.log_prob(a1)
                    p1b[t] = torch.softmax(l1, dim=-1)
                    olp1b[t] = torch.log_softmax(l1, dim=-1)
                    vb[t] = v
                    ab[t] = (a0 == 5).float()
                    cur_obs, rn, dn, _ = e_obj.step(a0.numpy(), a1.numpy())
                    rb[t] = torch.from_numpy(rn)
                    db[t] = torch.from_numpy(dn.astype(np.float32))
                nv = net(torch.from_numpy(cur_obs))[-1]
                adv = torch.zeros_like(rb)
                lg = torch.zeros(64)
                for t in reversed(range(num_steps)):
                    nnt = 1.0 - db[t]
                    nxtv = nv if t == num_steps - 1 else vb[t + 1]
                    lg = (rb[t] + gamma * nxtv * nnt - vb[t]) + gamma * gae_lambda * nnt * lg
                    adv[t] = lg
                ret = adv + vb
            return cur_obs, {
                "obs": ob.reshape(-1, 32), "a0": a0b.reshape(-1), "a1": a1b.reshape(-1),
                "lp0": lp0b.reshape(-1), "lp1": lp1b.reshape(-1),
                "old_p1": p1b.reshape(-1, 8), "old_lp1_all": olp1b.reshape(-1, 8),
                "adv": adv.reshape(-1), "ret": ret.reshape(-1), "act": ab.reshape(-1),
            }

        for upd in range(100):
            obs_np, batch = _rollout_kd(env, obs_np)
            measure = upd in (19, 39, 59, 79, 99)
            ho_batch = None
            if measure:
                ev_obs = ev_env.reset_all()
                _, ho_batch = _rollout_kd(ev_env, ev_obs)
            n_b = batch["obs"].shape[0]
            mb_s = n_b // 4
            for ep in range(4):
                if measure and ep in (1, 2, 3) and ho_batch is not None:
                    hb = ho_batch
                    ma = (hb["adv"] - hb["adv"].mean()) / (hb["adv"].std() + 1e-8)
                    l0c, l1c, _ = net(hb["obs"])
                    lp0c = torch.log_softmax(l0c, dim=-1).gather(1, hb["a0"][:, None]).squeeze(1)
                    lp1ac = torch.log_softmax(l1c, dim=-1)
                    lr0 = lp0c - hb["lp0"]
                    lr1a = lp1ac - hb["old_lp1_all"]
                    im = hb["act"] < 0.5
                    r_e = torch.exp(lr0 + hb["act"] * lr1a.gather(1, hb["a1"][:, None]).squeeze(1))
                    l_e = torch.max(-ma * r_e, -ma * torch.clamp(r_e, 1.0 - clip_eps, 1.0 + clip_eps))
                    r_a = torch.exp(lr0[:, None] + lr1a)
                    l_a = torch.max(-ma[:, None] * r_a, -ma[:, None] * torch.clamp(r_a, 1.0 - clip_eps, 1.0 + clip_eps))
                    l_m = torch.where(im, (hb["old_p1"] * l_a).sum(dim=-1), l_e)
                    jg = float((l_m[im] - l_e[im]).mean().item()) if bool(im.any()) else 0.0
                    ge = _flat_grad(actor_params, l_e.mean())
                    gm = _flat_grad(actor_params, l_m.mean())
                    ne = max(float(ge.norm().item()), 1e-12)
                    c_me = float(torch.dot(ge, gm).item() / max(ne * float(gm.norm().item()), 1e-12))
                    r_me = float((gm - ge).norm().item() / ne)
                    gue = _flat_grad(actor_params, (-ma * r_e).mean())
                    nue = max(float(gue.norm().item()), 1e-12)
                    gen = torch.Generator().manual_seed(66000 + seed * 1000 + upd * 10 + ep)
                    sqc, squ = [], []
                    for _m in range(n_resamples):
                        a1r = torch.multinomial(hb["old_p1"], 1, generator=gen).squeeze(1)
                        a1f = torch.where(im, a1r, hb["a1"])
                        rm = torch.exp(lr0 + lr1a.gather(1, a1f[:, None]).squeeze(1))
                        lm = torch.max(-ma * rm, -ma * torch.clamp(rm, 1.0 - clip_eps, 1.0 + clip_eps))
                        gmm = _flat_grad(actor_params, lm.mean())
                        sqc.append(float(((gmm - gm).norm().item() / ne) ** 2))
                        gum = _flat_grad(actor_params, (-ma * rm).mean())
                        squ.append(float(((gum - gue).norm().item() / nue) ** 2))
                    per_seed.append({
                        "jensen_gap": jg,
                        "cos_marg_vs_exec": c_me,
                        "rel_l2_marg_vs_exec": r_me,
                        "rms_samp_vs_marg_over_exec": math.sqrt(statistics.mean(sqc)),
                        "rms_unclip_samp_vs_exec": math.sqrt(statistics.mean(squ)),
                    })
                perm = torch.randperm(n_b)
                for st_i in range(0, n_b, mb_s):
                    idx = perm[st_i : st_i + mb_s]
                    ma = batch["adv"][idx]
                    ma = (ma - ma.mean()) / (ma.std() + 1e-8)
                    l0, l1, v = net(batch["obs"][idx])
                    d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                    rt = torch.exp((d0.log_prob(batch["a0"][idx]) - batch["lp0"][idx]) + (d1.log_prob(batch["a1"][idx]) - batch["lp1"][idx]))
                    pg = torch.max(-ma * rt, -ma * torch.clamp(rt, 1.0 - clip_eps, 1.0 + clip_eps)).mean()
                    loss = pg - 0.02 * (d0.entropy() + d1.entropy()).mean() + 0.5 * 0.5 * ((v - batch["ret"][idx]) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
        kd_rows.append({"seed": float(seed), **{k: statistics.mean(r[k] for r in per_seed) for k in per_seed[0]}})

    def _ms(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
        keys = [k for k in rows[0] if k != "seed"]
        return {
            k: {"mean": statistics.mean(r[k] for r in rows), "sd": statistics.stdev(r[k] for r in rows) if len(rows) > 1 else 0.0}
            for k in keys
        }

    kdm = _ms(kd_rows)
    print(f"[p1v3-enum] KeyDoor held-out (M={n_resamples}): jg={kdm['jensen_gap']['mean']:+.5f} rl2(m,e)={kdm['rel_l2_marg_vs_exec']['mean']:.3f} rms(s,m)/||ge||={kdm['rms_samp_vs_marg_over_exec']['mean']:.3f} unclip_rms={kdm['rms_unclip_samp_vs_exec']['mean']:.3f}", flush=True)
    return {
        "n_resamples": n_resamples,
        "seven523_a3": {"per_seed": s7_rows, "summary": _ms(s7_rows)},
        "keydoor": {"per_seed": kd_rows, "summary": kdm},
    }


def _run_one_kd_factored_reg(task: tuple[str, int]) -> tuple[str, dict[str, float]]:
    """Same factored two-head policy (identical ratio_mask_only) comparing exact quotient ent vs bal_kl."""
    import torch.nn as nn
    from torch.distributions import Categorical

    torch.set_num_threads(1)
    arm_name, seed = task
    use_bal = arm_name == "factored_bal_kl"
    log8 = math.log(8.0)

    class _FactoredNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head0 = nn.Linear(64, 6)
            self.head1 = nn.Linear(64, 8)
            self.val = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head0(h), self.head1(h), self.val(h).squeeze(-1)

    num_envs, num_steps, num_updates = 64, 32, 350
    gamma, gae_lambda, clip_coef, ent_coef, vf_coef = 0.99, 0.95, 0.1, 0.02, 0.5
    torch.manual_seed(7200 + seed)
    np.random.seed(7200 + seed)
    env = _KeyDoorParamEnv(num_envs=num_envs, seed=7200 + seed)
    net = _FactoredNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)

    obs_np = env.reset_all()
    obs_buf = torch.zeros(num_steps, num_envs, 32)
    a0_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    a1_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    lp0_buf = torch.zeros(num_steps, num_envs)
    lp1_buf = torch.zeros(num_steps, num_envs)
    rew_buf = torch.zeros(num_steps, num_envs)
    done_buf = torch.zeros(num_steps, num_envs)
    val_buf = torch.zeros(num_steps, num_envs)
    act_buf = torch.zeros(num_steps, num_envs)

    for _ in range(num_updates):
        with torch.no_grad():
            for t in range(num_steps):
                ot = torch.from_numpy(obs_np)
                obs_buf[t] = ot
                l0, l1, v = net(ot)
                d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                a0, a1 = d0.sample(), d1.sample()
                a0_buf[t], a1_buf[t] = a0, a1
                lp0_buf[t], lp1_buf[t] = d0.log_prob(a0), d1.log_prob(a1)
                val_buf[t] = v
                act_buf[t] = (a0 == 5).float()
                obs_np, rn, dn, _ = env.step(a0.numpy(), a1.numpy())
                rew_buf[t] = torch.from_numpy(rn)
                done_buf[t] = torch.from_numpy(dn.astype(np.float32))
            nv = net(torch.from_numpy(obs_np))[-1]
            adv = torch.zeros_like(rew_buf)
            lg = torch.zeros(num_envs)
            for t in reversed(range(num_steps)):
                nnt = 1.0 - done_buf[t]
                nxtv = nv if t == num_steps - 1 else val_buf[t + 1]
                lg = (rew_buf[t] + gamma * nxtv * nnt - val_buf[t]) + gamma * gae_lambda * nnt * lg
                adv[t] = lg
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, 32)
        b_a0, b_a1 = a0_buf.reshape(-1), a1_buf.reshape(-1)
        b_lp0, b_lp1 = lp0_buf.reshape(-1), lp1_buf.reshape(-1)
        b_adv, b_ret, b_act = adv.reshape(-1), ret.reshape(-1), act_buf.reshape(-1)
        n_b = b_obs.shape[0]
        mb_s = n_b // 4
        for _ep in range(4):
            perm = torch.randperm(n_b)
            for start in range(0, n_b, mb_s):
                idx = perm[start : start + mb_s]
                ma = b_adv[idx]
                ma = (ma - ma.mean()) / (ma.std() + 1e-8)
                l0, l1, v = net(b_obs[idx])
                d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                ratio = torch.exp((d0.log_prob(b_a0[idx]) - b_lp0[idx]) + b_act[idx] * (d1.log_prob(b_a1[idx]) - b_lp1[idx]))
                p0_act = torch.softmax(l0, dim=-1)[:, 5]
                # Exact current-policy expectation differentiating through p0_act
                ent = d0.entropy() + p0_act * (d1.entropy() - log8 if use_bal else d1.entropy())
                pg = torch.max(-ma * ratio, -ma * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
                vl = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                loss = pg - ent_coef * ent.mean() + vf_coef * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

    eval_env = _KeyDoorParamEnv(num_envs=256, seed=9600 + seed)
    eo = eval_env.reset_all()
    ep_ret = np.zeros(256, dtype=np.float64)
    ep_sol = np.zeros(256, dtype=np.float64)
    alive = np.ones(256, dtype=np.bool_)
    with torch.no_grad():
        for _t in range(eval_env.MAX_STEPS):
            l0, l1, _ = net(torch.from_numpy(eo))
            eo, r, d, sol = eval_env.step(l0.argmax(dim=-1).numpy(), l1.argmax(dim=-1).numpy())
            ep_ret[alive] += r[alive]
            ep_sol[alive & sol] = 1.0
            alive &= ~d
    return arm_name, {"seed": float(seed), "mean_return": float(ep_ret.mean()), "solve_rate": float(ep_sol.mean())}


class _PlatformHardEnv:
    """Non-saturating discrete-continuous PAMDP: 6 skills, 6 Gaussian params (5 inert/step), 3 tight gates."""

    OBS_DIM = 14
    MAX_STEPS = 28
    GOAL = 12.0

    def __init__(self, num_envs: int, seed: int = 0) -> None:
        self.num_envs = int(num_envs)
        self.rng = np.random.default_rng(seed)
        self.x = np.zeros(self.num_envs, dtype=np.float32)
        self.steps = np.zeros(self.num_envs, dtype=np.int64)
        self.gates = np.zeros((self.num_envs, 3), dtype=np.float32)
        self.req_skill = np.zeros((self.num_envs, 3), dtype=np.int64)
        self.req_param = np.zeros((self.num_envs, 3), dtype=np.float32)
        self.reset_all()

    def _reset_indices(self, idx: np.ndarray) -> None:
        n = len(idx)
        self.x[idx] = 0.0
        self.steps[idx] = 0
        self.gates[idx, 0] = self.rng.uniform(2.5, 3.8, size=n).astype(np.float32)
        self.gates[idx, 1] = self.rng.uniform(6.0, 7.3, size=n).astype(np.float32)
        self.gates[idx, 2] = self.rng.uniform(9.2, 10.6, size=n).astype(np.float32)
        self.req_skill[idx] = self.rng.integers(0, 6, size=(n, 3))
        self.req_param[idx] = self.rng.uniform(-0.7, 0.7, size=(n, 3)).astype(np.float32)

    def reset_all(self) -> np.ndarray:
        self._reset_indices(np.arange(self.num_envs))
        return self._obs()

    def _obs(self) -> np.ndarray:
        obs = np.zeros((self.num_envs, self.OBS_DIM), dtype=np.float32)
        obs[:, 0] = self.x / self.GOAL
        obs[:, 1] = self.steps / float(self.MAX_STEPS)
        # Find next upcoming gate
        g_idx = np.zeros(self.num_envs, dtype=np.int64)
        g_idx = np.where(self.x >= self.gates[:, 0], 1, g_idx)
        g_idx = np.where(self.x >= self.gates[:, 1], 2, g_idx)
        ar = np.arange(self.num_envs)
        g_pos = self.gates[ar, g_idx]
        g_sk = self.req_skill[ar, g_idx]
        g_pr = self.req_param[ar, g_idx]
        obs[:, 2] = (g_pos - self.x) / self.GOAL
        obs[:, 3] = g_pr
        obs[ar, 4 + g_sk] = 1.0
        obs[:, 10] = (self.gates[:, 0] - self.x) / self.GOAL
        obs[:, 11] = (self.gates[:, 1] - self.x) / self.GOAL
        obs[:, 12] = (self.gates[:, 2] - self.x) / self.GOAL
        obs[:, 13] = (self.GOAL - self.x) / self.GOAL
        return obs

    def step(self, a0: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.steps += 1
        old_x = self.x.copy()
        rew = np.full(self.num_envs, -0.02, dtype=np.float32)
        done = np.zeros(self.num_envs, dtype=np.bool_)
        goal = np.zeros(self.num_envs, dtype=np.bool_)
        ar = np.arange(self.num_envs)
        p_sel = np.clip(p[ar, a0], -1.0, 1.0)
        self.x += 0.9 + 0.15 * np.abs(p_sel)
        rew += 0.08 * (self.x - old_x)

        for k in range(3):
            crossed = (old_x < self.gates[:, k]) & (self.x >= self.gates[:, k])
            if np.any(crossed):
                ok = crossed & (a0 == self.req_skill[:, k]) & (np.abs(p_sel - self.req_param[:, k]) <= 0.12)
                bad = crossed & (~ok)
                rew[ok] += 0.8
                rew[bad] -= 0.5
                done |= bad

        reached = (self.x >= self.GOAL) & (~done)
        rew[reached] += 2.0
        goal |= reached
        done |= reached | (self.steps >= self.MAX_STEPS)
        if np.any(done):
            self._reset_indices(np.where(done)[0])
        return self._obs(), rew, done, goal


def _run_one_platform_hard(task: tuple[str, int]) -> tuple[str, dict[str, float]]:
    import torch.nn as nn
    from torch.distributions import Categorical, Normal

    torch.set_num_threads(1)
    arm_name, seed = task  # unmasked_hybrid_ppo | executed_ratio_hybrid_ppo | selected_param_only_ppo

    class _HardNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(14, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head0 = nn.Linear(64, 6)
            self.mu = nn.Linear(64, 6)
            self.log_std = nn.Parameter(torch.full((6,), -0.5))
            self.val = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head0(h), torch.tanh(self.mu(h)), self.log_std.expand(h.shape[0], 6).exp(), self.val(h).squeeze(-1)

    num_envs, num_steps, num_updates = 64, 32, 120
    gamma, gae_lambda, clip_coef, ent_coef, vf_coef = 0.99, 0.95, 0.1, 0.01, 0.5
    torch.manual_seed(8500 + seed)
    np.random.seed(8500 + seed)
    env = _PlatformHardEnv(num_envs=num_envs, seed=8500 + seed)
    net = _HardNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)

    obs_np = env.reset_all()
    obs_buf = torch.zeros(num_steps, num_envs, 14)
    a0_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    p_buf = torch.zeros(num_steps, num_envs, 6)
    lp0_buf = torch.zeros(num_steps, num_envs)
    lpp_buf = torch.zeros(num_steps, num_envs, 6)
    rew_buf = torch.zeros(num_steps, num_envs)
    done_buf = torch.zeros(num_steps, num_envs)
    val_buf = torch.zeros(num_steps, num_envs)
    clipfracs, spur_clips = [], []

    for _ in range(num_updates):
        with torch.no_grad():
            for t in range(num_steps):
                ot = torch.from_numpy(obs_np)
                obs_buf[t] = ot
                l0, mu, std, v = net(ot)
                d0, dp = Categorical(logits=l0), Normal(mu, std)
                a0, p = d0.sample(), dp.sample()
                a0_buf[t], p_buf[t] = a0, p
                lp0_buf[t], lpp_buf[t] = d0.log_prob(a0), dp.log_prob(p)
                val_buf[t] = v
                obs_np, rn, dn, _ = env.step(a0.numpy(), p.numpy())
                rew_buf[t] = torch.from_numpy(rn)
                done_buf[t] = torch.from_numpy(dn.astype(np.float32))
            nv = net(torch.from_numpy(obs_np))[-1]
            adv = torch.zeros_like(rew_buf)
            lg = torch.zeros(num_envs)
            for t in reversed(range(num_steps)):
                nnt = 1.0 - done_buf[t]
                nxtv = nv if t == num_steps - 1 else val_buf[t + 1]
                lg = (rew_buf[t] + gamma * nxtv * nnt - val_buf[t]) + gamma * gae_lambda * nnt * lg
                adv[t] = lg
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, 14)
        b_a0, b_p = a0_buf.reshape(-1), p_buf.reshape(-1, 6)
        b_lp0, b_lpp = lp0_buf.reshape(-1), lpp_buf.reshape(-1, 6)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        n_b = b_obs.shape[0]
        mb_s = n_b // 4
        for _ep in range(4):
            perm = torch.randperm(n_b)
            for start in range(0, n_b, mb_s):
                idx = perm[start : start + mb_s]
                ma = b_adv[idx]
                ma = (ma - ma.mean()) / (ma.std() + 1e-8)
                l0, mu, std, v = net(b_obs[idx])
                d0, dp = Categorical(logits=l0), Normal(mu, std)
                lr0 = d0.log_prob(b_a0[idx]) - b_lp0[idx]
                lrp_all = dp.log_prob(b_p[idx]) - b_lpp[idx]
                lrp_act = lrp_all.gather(1, b_a0[idx, None]).squeeze(1)
                r_exec = torch.exp(lr0 + lrp_act)
                r_prop = torch.exp(lr0 + lrp_all.sum(dim=-1))
                if arm_name == "unmasked_hybrid_ppo":
                    ratio = r_prop
                    ent = d0.entropy() + dp.entropy().sum(dim=-1)
                elif arm_name == "executed_ratio_hybrid_ppo":
                    ratio = r_exec
                    ent = d0.entropy() + dp.entropy().sum(dim=-1)
                else:
                    ratio = r_exec
                    p0 = torch.softmax(l0, dim=-1)
                    ent = d0.entropy() + (p0 * dp.entropy()).sum(dim=-1)
                with torch.no_grad():
                    clipfracs.append(((ratio - 1.0).abs() > clip_coef).float().mean().item())
                    if arm_name == "unmasked_hybrid_ppo":
                        pos_sp = (ma > 0) & (r_exec <= 1.0 + clip_coef) & (r_prop > 1.0 + clip_coef)
                        neg_sp = (ma < 0) & (r_exec >= 1.0 - clip_coef) & (r_prop < 1.0 - clip_coef)
                        spur_clips.append((pos_sp | neg_sp).float().mean().item())
                    else:
                        spur_clips.append(0.0)
                pg = torch.max(-ma * ratio, -ma * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
                vl = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                loss = pg - ent_coef * ent.mean() + vf_coef * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

    eval_env = _PlatformHardEnv(num_envs=256, seed=9700 + seed)
    eo = eval_env.reset_all()
    ep_ret = np.zeros(256, dtype=np.float64)
    ep_goal = np.zeros(256, dtype=np.float64)
    alive = np.ones(256, dtype=np.bool_)
    with torch.no_grad():
        for _t in range(eval_env.MAX_STEPS):
            l0, mu, _, _ = net(torch.from_numpy(eo))
            eo, r, d, g = eval_env.step(l0.argmax(dim=-1).numpy(), mu.numpy())
            ep_ret[alive] += r[alive]
            ep_goal[alive & g] = 1.0
            alive &= ~d
    return arm_name, {
        "seed": float(seed),
        "mean_return": float(ep_ret.mean()),
        "goal_rate": float(ep_goal.mean()),
        "clipfrac": float(statistics.mean(clipfracs)),
        "spurious_inert_clipfrac": float(statistics.mean(spur_clips)),
    }


def _pool_two_10seed_blocks(b1: dict[str, Any], b2: dict[str, Any]) -> dict[str, float]:
    """Exact pooled mean, SD, SE, and df=19 Student-t 95% CI from two independent n=10 blocks."""
    m1, s1 = float(b1["mean"]), float(b1["sd"])
    m2, s2 = float(b2["mean"]), float(b2["sd"])
    mean = 0.5 * (m1 + m2)
    ss_tot = 9.0 * s1 * s1 + 9.0 * s2 * s2 + 5.0 * (m1 - m2) ** 2
    sd = math.sqrt(ss_tot / 19.0)
    se = sd / math.sqrt(20.0)
    t_crit = 2.093024054408263  # two-sided 95% Student-t df=19
    return {
        "n": 20, "df": 19, "mean": mean, "sd": sd, "se": se,
        "t_crit": t_crit, "ci_low": mean - t_crit * se, "ci_high": mean + t_crit * se,
    }


def run_path1_v3_polish(
    *, run_dir: Path, out_dir: Path, steps: int = 20_000_000
) -> dict[str, Any]:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from research.run_paper_tier2 import student_t_95_ci

    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    num_seeds = 10

    # (a) Held-out fresh batch + M=32 conditional inert resamples + shared ||g_exec||_2 denom
    c_en = out_dir / "_cache_p1v3_enum.json"
    if c_en.is_file():
        en_doc = json.loads(c_en.read_text(encoding="utf-8"))
    else:
        en_doc = _frozen_batch_resampled_enum(run_dir, steps=steps, n_resamples=32)
        c_en.write_text(json.dumps(en_doc, indent=2) + "\n", encoding="utf-8")

    # (b) Same-architecture factored bal_kl vs factored exact quotient entropy
    c_fr = out_dir / "_cache_p1v3_factored_reg.json"
    if c_fr.is_file():
        fr_doc = json.loads(c_fr.read_text(encoding="utf-8"))
    else:
        tasks = [(arm, s) for arm in ("factored_flat_ent", "factored_bal_kl") for s in range(num_seeds)]
        raw: dict[str, list[dict[str, float]]] = {}
        with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
            for arm, row in ex.map(_run_one_kd_factored_reg, tasks):
                raw.setdefault(arm, []).append(row)
        for rows in raw.values():
            rows.sort(key=lambda r: r["seed"])
        fr_doc = {
            "arms": {
                arm: {
                    "return_t95": student_t_95_ci([r["mean_return"] for r in rows]),
                    "solve_t95": student_t_95_ci([r["solve_rate"] for r in rows]),
                }
                for arm, rows in raw.items()
            },
            "bal_kl_minus_flat_ent_return": student_t_95_ci([b["mean_return"] - f["mean_return"] for b, f in zip(raw["factored_bal_kl"], raw["factored_flat_ent"])]),
            "bal_kl_minus_flat_ent_solve": student_t_95_ci([b["solve_rate"] - f["solve_rate"] for b, f in zip(raw["factored_bal_kl"], raw["factored_flat_ent"])]),
        }
        c_fr.write_text(json.dumps(fr_doc, indent=2) + "\n", encoding="utf-8")
        print("[p1v3] factored_bal_kl vs factored_flat_ent 20 runs complete.", flush=True)

    # (c) Non-saturating PlatformHardEnv 3-arm comparison
    c_ph = out_dir / "_cache_p1v3_platform_hard.json"
    if c_ph.is_file():
        ph_doc = json.loads(c_ph.read_text(encoding="utf-8"))
    else:
        tasks = [(arm, s) for arm in ("unmasked_hybrid_ppo", "executed_ratio_hybrid_ppo", "selected_param_only_ppo") for s in range(num_seeds)]
        raw = {}
        with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
            for arm, row in ex.map(_run_one_platform_hard, tasks):
                raw.setdefault(arm, []).append(row)
        for rows in raw.values():
            rows.sort(key=lambda r: r["seed"])
        ph_doc = {
            "arms": {
                arm: {
                    "return_t95": student_t_95_ci([r["mean_return"] for r in rows]),
                    "goal_t95": student_t_95_ci([r["goal_rate"] for r in rows]),
                    "clipfrac_mean": statistics.mean(r["clipfrac"] for r in rows),
                    "spurious_inert_clipfrac_mean": statistics.mean(r["spurious_inert_clipfrac"] for r in rows),
                }
                for arm, rows in raw.items()
            },
            "exec_minus_unmasked_return": student_t_95_ci([e["mean_return"] - u["mean_return"] for e, u in zip(raw["executed_ratio_hybrid_ppo"], raw["unmasked_hybrid_ppo"])]),
            "exec_minus_unmasked_goal": student_t_95_ci([e["goal_rate"] - u["goal_rate"] for e, u in zip(raw["executed_ratio_hybrid_ppo"], raw["unmasked_hybrid_ppo"])]),
            "selected_only_minus_unmasked_return": student_t_95_ci([s["mean_return"] - u["mean_return"] for s, u in zip(raw["selected_param_only_ppo"], raw["unmasked_hybrid_ppo"])]),
            "selected_only_minus_unmasked_goal": student_t_95_ci([s["goal_rate"] - u["goal_rate"] for s, u in zip(raw["selected_param_only_ppo"], raw["unmasked_hybrid_ppo"])]),
            "exec_minus_selected_only_return": student_t_95_ci([e["mean_return"] - s["mean_return"] for e, s in zip(raw["executed_ratio_hybrid_ppo"], raw["selected_param_only_ppo"])]),
            "exec_minus_selected_only_goal": student_t_95_ci([e["goal_rate"] - s["goal_rate"] for e, s in zip(raw["executed_ratio_hybrid_ppo"], raw["selected_param_only_ppo"])]),
        }
        c_ph.write_text(json.dumps(ph_doc, indent=2) + "\n", encoding="utf-8")
        print("[p1v3] PlatformHardEnv 30 runs complete.", flush=True)

    # (d) Exact pooled 20-seed KeyDoor eps=0.1 clipped ratio-only contrast
    p1_kd = json.loads((out_dir / "_cache_p1_kd.json").read_text(encoding="utf-8"))["ppo_eps_0.1"]["paired_contrasts"]
    p2_ck = json.loads((out_dir / "_cache_p1v2_clip_vs_kl.json").read_text(encoding="utf-8"))["paired_contrasts"]
    pooled_kd = {
        "block_2000_return": p1_kd["ratio_mask_only_minus_unmasked_return"],
        "block_2000_solve": p1_kd["ratio_mask_only_minus_unmasked_solve"],
        "block_5100_return": p2_ck["clipped_exec_minus_prop_return"],
        "block_5100_solve": p2_ck["clipped_exec_minus_prop_solve"],
        "pooled_20seed_return": _pool_two_10seed_blocks(p1_kd["ratio_mask_only_minus_unmasked_return"], p2_ck["clipped_exec_minus_prop_return"]),
        "pooled_20seed_solve": _pool_two_10seed_blocks(p1_kd["ratio_mask_only_minus_unmasked_solve"], p2_ck["clipped_exec_minus_prop_solve"]),
    }

    doc = {
        "frozen_batch_resampled_enum": en_doc,
        "factored_bal_kl_vs_flat_ent": fr_doc,
        "platform_hard_3arm": ph_doc,
        "pooled_20seed_keydoor_eps01": pooled_kd,
    }
    (out_dir / "path1_v3_polish.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    s7 = en_doc["seven523_a3"]["summary"]
    kd = en_doc["keydoor"]["summary"]
    p20s = pooled_kd["pooled_20seed_solve"]
    p20r = pooled_kd["pooled_20seed_return"]
    lines = [
        "# Path 1 v3 Polish Summary",
        "",
        "## 1. Held-Out Frozen-Batch Enumeration (M=32 resamples, shared ||g_exec||_2 denom)",
        f"- 7g523 A3: Jensen={s7['jensen_gap']['mean']:+.5f}±{s7['jensen_gap']['sd']:.5f}, relL2(m,e)={s7['rel_l2_marg_vs_exec']['mean']:.3f}±{s7['rel_l2_marg_vs_exec']['sd']:.3f}, RMS(s,m)/||ge||={s7['rms_samp_vs_marg_over_exec']['mean']:.3f}±{s7['rms_samp_vs_marg_over_exec']['sd']:.3f}, unclip_RMS={s7['rms_unclip_samp_vs_exec']['mean']:.3f}",
        f"- KeyDoor: Jensen={kd['jensen_gap']['mean']:+.5f}±{kd['jensen_gap']['sd']:.5f}, relL2(m,e)={kd['rel_l2_marg_vs_exec']['mean']:.3f}±{kd['rel_l2_marg_vs_exec']['sd']:.3f}, RMS(s,m)/||ge||={kd['rms_samp_vs_marg_over_exec']['mean']:.3f}±{kd['rms_samp_vs_marg_over_exec']['sd']:.3f}, unclip_RMS={kd['rms_unclip_samp_vs_exec']['mean']:.3f}",
        "",
        "## 2. Same-Architecture Factored bal_kl vs. Exact Quotient Entropy (KeyDoor, 10 seeds)",
        f"- bal_kl - flat_ent: ret={fr_doc['bal_kl_minus_flat_ent_return']['mean']:+.3f} [{fr_doc['bal_kl_minus_flat_ent_return']['ci_low']:+.3f}, {fr_doc['bal_kl_minus_flat_ent_return']['ci_high']:+.3f}], solve={100*fr_doc['bal_kl_minus_flat_ent_solve']['mean']:+.1f} pp [{100*fr_doc['bal_kl_minus_flat_ent_solve']['ci_low']:+.1f}, {100*fr_doc['bal_kl_minus_flat_ent_solve']['ci_high']:+.1f}]",
        "",
        "## 3. Non-Saturating PlatformHardEnv 3-Arm (10 seeds)",
        f"- unmasked goal={100*ph_doc['arms']['unmasked_hybrid_ppo']['goal_t95']['mean']:.1f}%, exec goal={100*ph_doc['arms']['executed_ratio_hybrid_ppo']['goal_t95']['mean']:.1f}%, selected_only goal={100*ph_doc['arms']['selected_param_only_ppo']['goal_t95']['mean']:.1f}%",
        f"- exec - unmasked: ret={ph_doc['exec_minus_unmasked_return']['mean']:+.3f} [{ph_doc['exec_minus_unmasked_return']['ci_low']:+.3f}, {ph_doc['exec_minus_unmasked_return']['ci_high']:+.3f}], goal={100*ph_doc['exec_minus_unmasked_goal']['mean']:+.1f} pp",
        f"- selected_only - unmasked: ret={ph_doc['selected_only_minus_unmasked_return']['mean']:+.3f} [{ph_doc['selected_only_minus_unmasked_return']['ci_low']:+.3f}, {ph_doc['selected_only_minus_unmasked_return']['ci_high']:+.3f}], goal={100*ph_doc['selected_only_minus_unmasked_goal']['mean']:+.1f} pp",
        "",
        "## 4. Exact Pooled 20-Seed KeyDoor eps=0.1 Clipped Ratio-Only Contrast (df=19)",
        f"- ret={p20r['mean']:+.3f} [{p20r['ci_low']:+.3f}, {p20r['ci_high']:+.3f}], solve={100*p20s['mean']:+.1f} pp [{100*p20s['ci_low']:+.1f}, {100*p20s['ci_high']:+.1f}]",
    ]
    (out_dir / "path1_v3_polish.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return doc


# ==============================================================================
# Per-Update Learning Curves for Control Benchmarks (Appendix G)
# ==============================================================================


def _run_one_platform_hard_curve(task: tuple[str, int]) -> tuple[str, list[dict[str, float]]]:
    import torch.nn as nn
    from torch.distributions import Categorical, Normal

    torch.set_num_threads(1)
    arm_name, seed = task

    class _HardNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(14, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head0 = nn.Linear(64, 6)
            self.mu = nn.Linear(64, 6)
            self.log_std = nn.Parameter(torch.full((6,), -0.5))
            self.val = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head0(h), torch.tanh(self.mu(h)), self.log_std.expand(h.shape[0], 6).exp(), self.val(h).squeeze(-1)

    num_envs, num_steps, num_updates = 64, 32, 120
    gamma, gae_lambda, clip_coef, ent_coef, vf_coef = 0.99, 0.95, 0.1, 0.01, 0.5
    torch.manual_seed(8500 + seed)
    np.random.seed(8500 + seed)
    env = _PlatformHardEnv(num_envs=num_envs, seed=8500 + seed)
    net = _HardNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)

    def _eval(upd: int) -> dict[str, float]:
        ev = _PlatformHardEnv(num_envs=128, seed=9700 + seed)
        eo = ev.reset_all()
        ep_ret = np.zeros(128, dtype=np.float64)
        ep_goal = np.zeros(128, dtype=np.float64)
        alive = np.ones(128, dtype=np.bool_)
        with torch.no_grad():
            for _t in range(ev.MAX_STEPS):
                l0, mu, _, _ = net(torch.from_numpy(eo))
                eo, r, d, g = ev.step(l0.argmax(dim=-1).numpy(), mu.numpy())
                ep_ret[alive] += r[alive]
                ep_goal[alive & g] = 1.0
                alive &= ~d
        return {"update": float(upd), "mean_return": float(ep_ret.mean()), "goal_rate": float(ep_goal.mean())}

    pts = [_eval(0)]
    obs_np = env.reset_all()
    obs_buf = torch.zeros(num_steps, num_envs, 14)
    a0_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    p_buf = torch.zeros(num_steps, num_envs, 6)
    lp0_buf = torch.zeros(num_steps, num_envs)
    lpp_buf = torch.zeros(num_steps, num_envs, 6)
    rew_buf = torch.zeros(num_steps, num_envs)
    done_buf = torch.zeros(num_steps, num_envs)
    val_buf = torch.zeros(num_steps, num_envs)

    for upd in range(1, num_updates + 1):
        with torch.no_grad():
            for t in range(num_steps):
                ot = torch.from_numpy(obs_np)
                obs_buf[t] = ot
                l0, mu, std, v = net(ot)
                d0, dp = Categorical(logits=l0), Normal(mu, std)
                a0, p = d0.sample(), dp.sample()
                a0_buf[t], p_buf[t] = a0, p
                lp0_buf[t], lpp_buf[t] = d0.log_prob(a0), dp.log_prob(p)
                val_buf[t] = v
                obs_np, rn, dn, _ = env.step(a0.numpy(), p.numpy())
                rew_buf[t] = torch.from_numpy(rn)
                done_buf[t] = torch.from_numpy(dn.astype(np.float32))
            nv = net(torch.from_numpy(obs_np))[-1]
            adv = torch.zeros_like(rew_buf)
            lg = torch.zeros(num_envs)
            for t in reversed(range(num_steps)):
                nnt = 1.0 - done_buf[t]
                nxtv = nv if t == num_steps - 1 else val_buf[t + 1]
                lg = (rew_buf[t] + gamma * nxtv * nnt - val_buf[t]) + gamma * gae_lambda * nnt * lg
                adv[t] = lg
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, 14)
        b_a0, b_p = a0_buf.reshape(-1), p_buf.reshape(-1, 6)
        b_lp0, b_lpp = lp0_buf.reshape(-1), lpp_buf.reshape(-1, 6)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        n_b = b_obs.shape[0]
        mb_s = n_b // 4
        for _ep in range(4):
            perm = torch.randperm(n_b)
            for start in range(0, n_b, mb_s):
                idx = perm[start : start + mb_s]
                ma = b_adv[idx]
                ma = (ma - ma.mean()) / (ma.std() + 1e-8)
                l0, mu, std, v = net(b_obs[idx])
                d0, dp = Categorical(logits=l0), Normal(mu, std)
                lr0 = d0.log_prob(b_a0[idx]) - b_lp0[idx]
                lrp_all = dp.log_prob(b_p[idx]) - b_lpp[idx]
                lrp_act = lrp_all.gather(1, b_a0[idx, None]).squeeze(1)
                if arm_name == "unmasked_hybrid_ppo":
                    ratio = torch.exp(lr0 + lrp_all.sum(dim=-1))
                    ent = d0.entropy() + dp.entropy().sum(dim=-1)
                elif arm_name == "executed_ratio_hybrid_ppo":
                    ratio = torch.exp(lr0 + lrp_act)
                    ent = d0.entropy() + dp.entropy().sum(dim=-1)
                else:
                    ratio = torch.exp(lr0 + lrp_act)
                    p0 = torch.softmax(l0, dim=-1)
                    ent = d0.entropy() + (p0 * dp.entropy()).sum(dim=-1)
                pg = torch.max(-ma * ratio, -ma * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
                vl = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                loss = pg - ent_coef * ent.mean() + vf_coef * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        if upd % 10 == 0:
            pts.append(_eval(upd))
    return arm_name, pts


def _run_one_kd_curve(task: tuple[str, int]) -> tuple[str, list[dict[str, float]]]:
    import torch.nn as nn
    from torch.distributions import Categorical

    torch.set_num_threads(1)
    arm_name, seed = task
    is_quotient = arm_name.startswith("canonical_quotient")
    log8 = math.log(8.0)

    class _FactoredNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head0 = nn.Linear(64, 6)
            self.head1 = nn.Linear(64, 8)
            self.val = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head0(h), self.head1(h), self.val(h).squeeze(-1)

    class _QuotientNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
            self.head_q = nn.Linear(64, 13)
            self.val = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.trunk(x)
            return self.head_q(h), self.val(h).squeeze(-1)

    num_envs, num_steps, num_updates = 64, 32, 350
    gamma, gae_lambda, clip_coef, ent_coef, vf_coef = 0.99, 0.95, 0.1, 0.02, 0.5
    torch.manual_seed(2000 + seed)
    np.random.seed(2000 + seed)
    env = _KeyDoorParamEnv(num_envs=num_envs, seed=2000 + seed)
    net = _QuotientNet() if is_quotient else _FactoredNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-5)

    def _eval(upd: int) -> dict[str, float]:
        ev = _KeyDoorParamEnv(num_envs=128, seed=9200 + seed)
        eo = ev.reset_all()
        ep_ret = np.zeros(128, dtype=np.float64)
        ep_sol = np.zeros(128, dtype=np.float64)
        alive = np.ones(128, dtype=np.bool_)
        with torch.no_grad():
            for _t in range(ev.MAX_STEPS):
                if is_quotient:
                    lq, _ = net(torch.from_numpy(eo))
                    aq = lq.argmax(dim=-1)
                    a0 = torch.clamp(aq, max=5).numpy()
                    a1 = torch.where(aq >= 5, aq - 5, torch.zeros_like(aq)).numpy()
                else:
                    l0, l1, _ = net(torch.from_numpy(eo))
                    a0, a1 = l0.argmax(dim=-1).numpy(), l1.argmax(dim=-1).numpy()
                eo, r, d, sol = ev.step(a0, a1)
                ep_ret[alive] += r[alive]
                ep_sol[alive & sol] = 1.0
                alive &= ~d
        return {"update": float(upd), "mean_return": float(ep_ret.mean()), "solve_rate": float(ep_sol.mean())}

    pts = [_eval(0)]
    obs_np = env.reset_all()
    obs_buf = torch.zeros(num_steps, num_envs, 32)
    a0_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    a1_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    aq_buf = torch.zeros(num_steps, num_envs, dtype=torch.long)
    lp0_buf = torch.zeros(num_steps, num_envs)
    lp1_buf = torch.zeros(num_steps, num_envs)
    lpq_buf = torch.zeros(num_steps, num_envs)
    rew_buf = torch.zeros(num_steps, num_envs)
    done_buf = torch.zeros(num_steps, num_envs)
    val_buf = torch.zeros(num_steps, num_envs)

    for upd in range(1, num_updates + 1):
        with torch.no_grad():
            for t in range(num_steps):
                ot = torch.from_numpy(obs_np)
                obs_buf[t] = ot
                if is_quotient:
                    lq, v = net(ot)
                    dq = Categorical(logits=lq)
                    aq = dq.sample()
                    aq_buf[t], lpq_buf[t] = aq, dq.log_prob(aq)
                    a0 = torch.clamp(aq, max=5)
                    a1 = torch.where(aq >= 5, aq - 5, torch.zeros_like(aq))
                else:
                    l0, l1, v = net(ot)
                    d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                    a0, a1 = d0.sample(), d1.sample()
                    lp0_buf[t], lp1_buf[t] = d0.log_prob(a0), d1.log_prob(a1)
                a0_buf[t], a1_buf[t], val_buf[t] = a0, a1, v
                obs_np, rn, dn, _ = env.step(a0.numpy(), a1.numpy())
                rew_buf[t] = torch.from_numpy(rn)
                done_buf[t] = torch.from_numpy(dn.astype(np.float32))
            nv = net(torch.from_numpy(obs_np))[-1]
            adv = torch.zeros_like(rew_buf)
            lg = torch.zeros(num_envs)
            for t in reversed(range(num_steps)):
                nnt = 1.0 - done_buf[t]
                nxtv = nv if t == num_steps - 1 else val_buf[t + 1]
                lg = (rew_buf[t] + gamma * nxtv * nnt - val_buf[t]) + gamma * gae_lambda * nnt * lg
                adv[t] = lg
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, 32)
        b_a0, b_a1, b_aq = a0_buf.reshape(-1), a1_buf.reshape(-1), aq_buf.reshape(-1)
        b_lp0, b_lp1, b_lpq = lp0_buf.reshape(-1), lp1_buf.reshape(-1), lpq_buf.reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        n_b = b_obs.shape[0]
        mb_s = n_b // 4
        for _ep in range(4):
            perm = torch.randperm(n_b)
            for start in range(0, n_b, mb_s):
                idx = perm[start : start + mb_s]
                ma = b_adv[idx]
                ma = (ma - ma.mean()) / (ma.std() + 1e-8)
                if is_quotient:
                    lq, v = net(b_obs[idx])
                    dq = Categorical(logits=lq)
                    ratio = torch.exp(dq.log_prob(b_aq[idx]) - b_lpq[idx])
                    probs = torch.softmax(lq, dim=-1)
                    if arm_name == "canonical_quotient_bal_kl":
                        ent = dq.entropy() - probs[:, 5:].sum(dim=-1) * log8
                    elif arm_name == "canonical_quotient_nomult":
                        p_act = probs[:, 5:].sum(dim=-1, keepdim=True)
                        p0 = torch.cat([probs[:, :5], p_act], dim=-1).clamp(min=1e-8)
                        h0 = -(p0 * torch.log(p0)).sum(dim=-1)
                        p1 = (probs[:, 5:] / p_act.clamp(min=1e-8)).clamp(min=1e-8)
                        h1 = -(p1 * torch.log(p1)).sum(dim=-1)
                        ent = h0 + p_act.squeeze(-1).detach() * h1
                    else:
                        ent = dq.entropy()
                else:
                    l0, l1, v = net(b_obs[idx])
                    d0, d1 = Categorical(logits=l0), Categorical(logits=l1)
                    ratio = torch.exp((d0.log_prob(b_a0[idx]) - b_lp0[idx]) + (d1.log_prob(b_a1[idx]) - b_lp1[idx]))
                    ent = d0.entropy() + d1.entropy()
                pg = torch.max(-ma * ratio, -ma * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)).mean()
                vl = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                loss = pg - ent_coef * ent.mean() + vf_coef * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        if upd % 25 == 0:
            pts.append(_eval(upd))
    return arm_name, pts


def _agg_curve_series(raw: dict[str, list[list[dict[str, float]]]], metric: str) -> dict[str, list[dict[str, float]]]:
    out: dict[str, list[dict[str, float]]] = {}
    for arm, seed_lists in raw.items():
        n_pts = len(seed_lists[0])
        n_seeds = len(seed_lists)
        series = []
        for i in range(n_pts):
            upd = int(seed_lists[0][i]["update"])
            vals = [sl[i][metric] for sl in seed_lists]
            m = statistics.mean(vals)
            se = (statistics.stdev(vals) / math.sqrt(n_seeds)) if n_seeds > 1 else 0.0
            series.append({"update": upd, "mean": m, "se": se})
        out[arm] = series
    return out


def run_path1_curves(*, out_dir: Path) -> dict[str, Any]:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    num_seeds = 10

    ph_cache = out_dir / "_cache_p1_curves_ph.json"
    if ph_cache.is_file():
        ph_raw = json.loads(ph_cache.read_text(encoding="utf-8"))
    else:
        tasks = [(arm, s) for arm in ("unmasked_hybrid_ppo", "executed_ratio_hybrid_ppo", "selected_param_only_ppo") for s in range(num_seeds)]
        ph_raw: dict[str, list[list[dict[str, float]]]] = {}
        with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
            for arm, pts in ex.map(_run_one_platform_hard_curve, tasks):
                ph_raw.setdefault(arm, []).append(pts)
        ph_cache.write_text(json.dumps(ph_raw) + "\n", encoding="utf-8")
        print("[path1_curves] PlatformHardEnv 30 runs complete.", flush=True)

    kd_cache = out_dir / "_cache_p1_curves_kd.json"
    if kd_cache.is_file():
        kd_raw = json.loads(kd_cache.read_text(encoding="utf-8"))
    else:
        tasks = [(arm, s) for arm in ("unmasked_ppo", "canonical_quotient_ppo", "canonical_quotient_bal_kl", "canonical_quotient_nomult") for s in range(num_seeds)]
        kd_raw: dict[str, list[list[dict[str, float]]]] = {}
        with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
            for arm, pts in ex.map(_run_one_kd_curve, tasks):
                kd_raw.setdefault(arm, []).append(pts)
        kd_cache.write_text(json.dumps(kd_raw) + "\n", encoding="utf-8")
        print("[path1_curves] KeyDoorParamEnv 40 runs complete.", flush=True)

    doc = {
        "platform_hard": {
            "goal_rate": _agg_curve_series(ph_raw, "goal_rate"),
            "mean_return": _agg_curve_series(ph_raw, "mean_return"),
        },
        "keydoor": {
            "solve_rate": _agg_curve_series(kd_raw, "solve_rate"),
            "mean_return": _agg_curve_series(kd_raw, "mean_return"),
        },
    }
    (out_dir / "path1_curves.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


# ==============================================================================
# Zero-Training Universal (N, H) Model Diagnostic (Appendix F / Supplementary)
# ==============================================================================


def _audit_universal_pipeline_invariance(
    agent: Any, episodes_per_regime: int = 64
) -> dict[str, Any]:
    """Verify bit-exact equality across FastUniversalCVecEnv tensors, value, reward, done, and GAE."""
    from seven523.fastenv_nh import FastUniversalCVecEnv
    from seven523.policies import RandomBot
    from seven523.universal import K_MAX, NUM_UNIV_TEMPLATES, all_valid_nh_tables
    from seven523.universal_net import exact_universal_suit_active

    regimes: list[tuple[str, tuple[tuple[int, int], ...]]] = [
        ("(2, 7)", ((2, 7),)),
        ("(3, 7)", ((3, 7),)),
        ("(4, 7)", ((4, 7),)),
        ("(6, 7)", ((6, 7),)),
        ("all_65", all_valid_nh_tables()),
    ]
    obs_keys = (
        "ego",
        "opp_feats",
        "opp_mask",
        "event_records",
        "event_lengths",
        "action_mask",
        "card_loc",
        "opp_hidden_pts",
        "stock_pts",
    )
    per_regime: dict[str, dict[str, Any]] = {}
    tot_eps = 0
    tot_exact = 0
    tot_steps = 0
    tot_inert = 0

    for r_idx, (r_name, tables) in enumerate(regimes):
        exact_eps = 0
        r_steps = 0
        r_inert = 0
        rng = random.Random(20261221 + r_idx)
        for ep in range(episodes_per_regime):
            seed = 80000 + r_idx * 1000 + ep
            opp_a = [[RandomBot(random.Random(seed * 17 + k)) for k in range(K_MAX)]]
            opp_b = [[RandomBot(random.Random(seed * 17 + k)) for k in range(K_MAX)]]
            ea = FastUniversalCVecEnv(1, tables=tables, learner=0, seed=seed, opponent_slots=opp_a)
            eb = FastUniversalCVecEnv(1, tables=tables, learner=0, seed=seed, opponent_slots=opp_b)
            try:
                oa = ea.reset()
                ob = eb.reset()
                ep_ok = True
                va_l, vb_l, ra_l, rb_l, da_l, db_l = [], [], [], [], [], []
                for _t in range(250):
                    if not all(np.array_equal(oa[k], ob[k]) for k in obs_keys):
                        ep_ok = False
                        break
                    ego_t = torch.from_numpy(oa["ego"])
                    with torch.no_grad():
                        _, va, _, _ = agent.forward_with_context(
                            ego_t,
                            torch.from_numpy(oa["opp_feats"]),
                            torch.from_numpy(oa["opp_mask"]),
                            torch.from_numpy(oa["event_records"]),
                            torch.from_numpy(oa["event_lengths"]),
                        )
                        _, vb, _, _ = agent.forward_with_context(
                            torch.from_numpy(ob["ego"]),
                            torch.from_numpy(ob["opp_feats"]),
                            torch.from_numpy(ob["opp_mask"]),
                            torch.from_numpy(ob["event_records"]),
                            torch.from_numpy(ob["event_lengths"]),
                        )
                    v_af, v_bf = float(va.item()), float(vb.item())
                    if v_af != v_bf:
                        ep_ok = False
                        break
                    va_l.append(v_af)
                    vb_l.append(v_bf)
                    lids = np.flatnonzero(oa["action_mask"][0, :NUM_UNIV_TEMPLATES] > 0.5)
                    tpl = int(rng.choice(lids.tolist()))
                    is_active = float(exact_universal_suit_active(ego_t, torch.tensor([tpl])).item()) > 0.5
                    r_steps += 1
                    if is_active:
                        sa = sb = rng.randrange(4)
                    else:
                        r_inert += 1
                        sa, sb = 0, 3
                    oa, ra, da, _ = ea.step(np.array([[tpl, sa]], dtype=np.int64))
                    ob, rb, db, _ = eb.step(np.array([[tpl, sb]], dtype=np.int64))
                    raf, rbf = float(ra[0]), float(rb[0])
                    daf, dbf = (1.0 if bool(da[0]) else 0.0), (1.0 if bool(db[0]) else 0.0)
                    if raf != rbf or daf != dbf:
                        ep_ok = False
                        break
                    ra_l.append(raf)
                    rb_l.append(rbf)
                    da_l.append(daf)
                    db_l.append(dbf)
                    if daf > 0.5:
                        break
                if ep_ok:
                    gamma, lam = 0.99, 0.95
                    ga, gb = 0.0, 0.0
                    for t in reversed(range(len(va_l))):
                        nva = 0.0 if da_l[t] > 0.5 else (va_l[t + 1] if t + 1 < len(va_l) else 0.0)
                        nvb = 0.0 if db_l[t] > 0.5 else (vb_l[t + 1] if t + 1 < len(vb_l) else 0.0)
                        ga = (ra_l[t] + gamma * nva - va_l[t]) + gamma * lam * (1.0 - da_l[t]) * ga
                        gb = (rb_l[t] + gamma * nvb - vb_l[t]) + gamma * lam * (1.0 - db_l[t]) * gb
                        if ga != gb:
                            ep_ok = False
                            break
                if ep_ok:
                    exact_eps += 1
            finally:
                ea.close()
                eb.close()
        per_regime[r_name] = {
            "total_episodes": episodes_per_regime,
            "exact_episodes": exact_eps,
            "parity_rate": exact_eps / max(1, episodes_per_regime),
            "total_steps": r_steps,
            "inert_steps": r_inert,
            "inert_frac": r_inert / max(1, r_steps),
        }
        tot_eps += episodes_per_regime
        tot_exact += exact_eps
        tot_steps += r_steps
        tot_inert += r_inert
        print(f"[univ-diag] inv {r_name}: {exact_eps}/{episodes_per_regime} ({100.0 * r_inert / max(1, r_steps):.1f}% inert, {r_steps} steps)", flush=True)

    return {
        "per_regime": per_regime,
        "pooled": {
            "total_episodes": tot_eps,
            "exact_episodes": tot_exact,
            "parity_rate": tot_exact / max(1, tot_eps),
            "total_steps": tot_steps,
            "inert_steps": tot_inert,
            "inert_frac": tot_inert / max(1, tot_steps),
        },
    }


def _collect_universal_batch(
    agent: Any, tables: tuple[tuple[int, int], ...], seed: int, n_steps: int = 256
) -> dict[str, torch.Tensor]:
    from seven523.fastenv_nh import FastUniversalCVecEnv
    from seven523.policies import RandomBot
    from seven523.universal import K_MAX, NUM_UNIV_TEMPLATES
    from seven523.universal_net import exact_universal_suit_active

    n_envs = 8
    opps = [[RandomBot(random.Random(seed * 100 + i * 17 + k)) for k in range(K_MAX)] for i in range(n_envs)]
    env = FastUniversalCVecEnv(n_envs, tables=tables, learner=0, seed=seed, opponent_slots=opps)
    ego_l, oppf_l, oppm_l, evr_l, evl_l, mask_l = [], [], [], [], [], []
    a0_l, a1_l, lp0_l, lp1_l, old_p1_l, old_lp1_l, adv_l, act_l = [], [], [], [], [], [], [], []
    max_t = 1
    try:
        obs = env.reset()
        collected = 0
        while collected < n_steps:
            ego_t = torch.from_numpy(obs["ego"])
            oppf_t = torch.from_numpy(obs["opp_feats"])
            oppm_t = torch.from_numpy(obs["opp_mask"])
            evr_t = torch.from_numpy(obs["event_records"])
            evl_t = torch.from_numpy(obs["event_lengths"])
            mask_t = torch.from_numpy(obs["action_mask"]).bool()
            with torch.no_grad():
                logits, val, _, _ = agent.forward_with_context(ego_t, oppf_t, oppm_t, evr_t, evl_t)
                l0 = logits[:, :NUM_UNIV_TEMPLATES].masked_fill(~mask_t[:, :NUM_UNIV_TEMPLATES], -1e9)
                l1 = logits[:, NUM_UNIV_TEMPLATES:].masked_fill(~mask_t[:, NUM_UNIV_TEMPLATES:], -1e9)
                d0 = torch.distributions.Categorical(logits=l0)
                d1 = torch.distributions.Categorical(logits=l1)
                a0 = d0.sample()
                a1 = d1.sample()
                lp0 = d0.log_prob(a0)
                lp1 = d1.log_prob(a1)
                p1 = torch.softmax(l1, dim=-1)
                lp1_all = torch.log_softmax(l1, dim=-1)
                sa = exact_universal_suit_active(ego_t, a0)
            nxt_obs, rew_np, done_np, _ = env.step(np.stack([a0.numpy(), a1.numpy()], axis=1))
            with torch.no_grad():
                _, nxt_val, _, _ = agent.forward_with_context(
                    torch.from_numpy(nxt_obs["ego"]),
                    torch.from_numpy(nxt_obs["opp_feats"]),
                    torch.from_numpy(nxt_obs["opp_mask"]),
                    torch.from_numpy(nxt_obs["event_records"]),
                    torch.from_numpy(nxt_obs["event_lengths"]),
                )
            nnt = torch.from_numpy((~done_np).astype(np.float32))
            adv = torch.from_numpy(rew_np.astype(np.float32)) + 0.99 * nnt * nxt_val.squeeze(-1) - val.squeeze(-1)
            max_t = max(max_t, int(evr_t.shape[1]))
            ego_l.append(ego_t)
            oppf_l.append(oppf_t)
            oppm_l.append(oppm_t)
            evr_l.append(evr_t)
            evl_l.append(evl_t)
            mask_l.append(mask_t)
            a0_l.append(a0)
            a1_l.append(a1)
            lp0_l.append(lp0)
            lp1_l.append(lp1)
            old_p1_l.append(p1)
            old_lp1_l.append(lp1_all)
            adv_l.append(adv)
            act_l.append(sa)
            collected += n_envs
            obs = nxt_obs
    finally:
        env.close()

    padded_evr = []
    for ev in evr_l:
        if ev.shape[1] < max_t:
            pad = torch.zeros(ev.shape[0], max_t - ev.shape[1], ev.shape[2], dtype=ev.dtype)
            padded_evr.append(torch.cat([ev, pad], dim=1))
        else:
            padded_evr.append(ev)
    b_adv = torch.cat(adv_l)[:n_steps]
    b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
    return {
        "ego": torch.cat(ego_l)[:n_steps],
        "opp_feats": torch.cat(oppf_l)[:n_steps],
        "opp_mask": torch.cat(oppm_l)[:n_steps],
        "event_records": torch.cat(padded_evr)[:n_steps],
        "event_lengths": torch.cat(evl_l)[:n_steps],
        "action_mask": torch.cat(mask_l)[:n_steps],
        "a0": torch.cat(a0_l)[:n_steps],
        "a1": torch.cat(a1_l)[:n_steps],
        "lp0": torch.cat(lp0_l)[:n_steps],
        "lp1": torch.cat(lp1_l)[:n_steps],
        "old_p1": torch.cat(old_p1_l)[:n_steps],
        "old_lp1_all": torch.cat(old_lp1_l)[:n_steps],
        "adv": b_adv,
        "act": torch.cat(act_l)[:n_steps],
    }


def _universal_frozen_batch_enum(
    ckpt_path: Path, *, batch_steps: int = 256, n_resamples: int = 16
) -> dict[str, Any]:
    """Held-out counterfactual enumeration on univ_core_final_150m across (2,7), (4,7), and all 65 tables."""
    from seven523.universal import NUM_UNIV_TEMPLATES, all_valid_nh_tables
    from seven523.universal_net import load_universal_agent

    regimes: list[tuple[str, tuple[tuple[int, int], ...]]] = [
        ("(2, 7)", ((2, 7),)),
        ("(4, 7)", ((4, 7),)),
        ("all_65", all_valid_nh_tables()),
    ]
    clip_eps = 0.1
    out: dict[str, dict[str, float]] = {}

    for r_idx, (r_name, tables) in enumerate(regimes):
        agent, _ = load_universal_agent(ckpt_path, device="cpu")
        agent.train()
        sb = _collect_universal_batch(agent, tables, seed=91000 + r_idx * 10, n_steps=batch_steps)
        eb = _collect_universal_batch(agent, tables, seed=92000 + r_idx * 10, n_steps=batch_steps)

        # Take 1 unmasked Adam step (lr=3e-4) on step batch sb
        opt = torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5)
        opt.zero_grad()
        ls, _, _, _ = agent.forward_with_context(
            sb["ego"], sb["opp_feats"], sb["opp_mask"], sb["event_records"], sb["event_lengths"]
        )
        l0s = ls[:, :NUM_UNIV_TEMPLATES].masked_fill(~sb["action_mask"][:, :NUM_UNIV_TEMPLATES], -1e9)
        l1s = ls[:, NUM_UNIV_TEMPLATES:].masked_fill(~sb["action_mask"][:, NUM_UNIV_TEMPLATES:], -1e9)
        lr0s = torch.log_softmax(l0s, dim=-1).gather(1, sb["a0"][:, None]).squeeze(1) - sb["lp0"]
        lr1s = torch.log_softmax(l1s, dim=-1).gather(1, sb["a1"][:, None]).squeeze(1) - sb["lp1"]
        rs = torch.exp(lr0s + lr1s)
        torch.max(-sb["adv"] * rs, -sb["adv"] * torch.clamp(rs, 1.0 - clip_eps, 1.0 + clip_eps)).mean().backward()
        opt.step()

        # Evaluate on held-out fresh batch eb (actor/trunk params excluding critic)
        eval_params = [p for n, p in agent.named_parameters() if p.requires_grad and "critic" not in n and "value" not in n]
        lc, _, _, _ = agent.forward_with_context(
            eb["ego"], eb["opp_feats"], eb["opp_mask"], eb["event_records"], eb["event_lengths"]
        )
        l0c = lc[:, :NUM_UNIV_TEMPLATES].masked_fill(~eb["action_mask"][:, :NUM_UNIV_TEMPLATES], -1e9)
        l1c = lc[:, NUM_UNIV_TEMPLATES:].masked_fill(~eb["action_mask"][:, NUM_UNIV_TEMPLATES:], -1e9)
        lr0 = torch.log_softmax(l0c, dim=-1).gather(1, eb["a0"][:, None]).squeeze(1) - eb["lp0"]
        lr1_all = torch.log_softmax(l1c, dim=-1) - eb["old_lp1_all"]
        b_adv = eb["adv"]
        b_act = eb["act"]
        im = b_act < 0.5
        r0 = torch.exp(lr0)
        r_exec = torch.exp(lr0 + b_act * lr1_all.gather(1, eb["a1"][:, None]).squeeze(1))
        r_prop = torch.exp(lr0 + lr1_all.gather(1, eb["a1"][:, None]).squeeze(1))
        with torch.no_grad():
            pos_sp = (b_adv > 0) & (r0 <= 1.0 + clip_eps) & (r_prop > 1.0 + clip_eps)
            neg_sp = (b_adv < 0) & (r0 >= 1.0 - clip_eps) & (r_prop < 1.0 - clip_eps)
            spur_clip = float((im & (pos_sp | neg_sp)).float().sum().item() / max(1.0, float(im.float().sum().item())))

        l_exec_v = torch.max(-b_adv * r_exec, -b_adv * torch.clamp(r_exec, 1.0 - clip_eps, 1.0 + clip_eps))
        r_all = torch.exp(lr0[:, None] + lr1_all)
        l_all = torch.max(-b_adv[:, None] * r_all, -b_adv[:, None] * torch.clamp(r_all, 1.0 - clip_eps, 1.0 + clip_eps))
        l_marg_v = torch.where(im, (eb["old_p1"] * l_all).sum(dim=-1), l_exec_v)
        jg = float((l_marg_v[im] - l_exec_v[im]).mean().item()) if bool(im.any()) else 0.0

        g_exec = _flat_grad(eval_params, l_exec_v.mean())
        g_marg = _flat_grad(eval_params, l_marg_v.mean())
        ne = max(float(g_exec.norm().item()), 1e-12)
        cos_me = float(torch.dot(g_exec, g_marg).item() / max(ne * float(g_marg.norm().item()), 1e-12))
        rl2_me = float((g_marg - g_exec).norm().item() / ne)

        g_ue = _flat_grad(eval_params, (-b_adv * r_exec).mean())
        nue = max(float(g_ue.norm().item()), 1e-12)

        gen = torch.Generator().manual_seed(93000 + r_idx)
        sqc, squ = [], []
        for _m in range(n_resamples):
            a1r = torch.multinomial(eb["old_p1"], 1, generator=gen).squeeze(1)
            a1f = torch.where(im, a1r, eb["a1"])
            rm = torch.exp(lr0 + lr1_all.gather(1, a1f[:, None]).squeeze(1))
            lm = torch.max(-b_adv * rm, -b_adv * torch.clamp(rm, 1.0 - clip_eps, 1.0 + clip_eps))
            gm_s = _flat_grad(eval_params, lm.mean())
            sqc.append(float(((gm_s - g_marg).norm().item() / ne) ** 2))
            gum = _flat_grad(eval_params, (-b_adv * rm).mean())
            squ.append(float(((gum - g_ue).norm().item() / nue) ** 2))

        out[r_name] = {
            "inert_frac": float(im.float().mean().item()),
            "spurious_inert_clipfrac": spur_clip,
            "jensen_gap": jg,
            "cos_marg_vs_exec": cos_me,
            "rel_l2_marg_vs_exec": rl2_me,
            "rms_samp_vs_marg_over_exec": math.sqrt(statistics.mean(sqc)),
            "rms_unclip_samp_vs_exec": math.sqrt(statistics.mean(squ)),
        }
        print(
            f"[univ-diag] enum {r_name}: inert={100*out[r_name]['inert_frac']:.1f}% "
            f"spur={100*spur_clip:.2f}% jg={jg:+.5f} rl2(m,e)={rl2_me:.3f} "
            f"rms={out[r_name]['rms_samp_vs_marg_over_exec']:.3f} unclip={out[r_name]['rms_unclip_samp_vs_exec']:.3f}",
            flush=True,
        )
    return {"batch_steps": batch_steps, "n_resamples": n_resamples, "clip_eps": clip_eps, "regimes": out}


def run_universal_diagnostic(*, out_dir: Path) -> dict[str, Any]:
    from seven523.universal_net import load_universal_agent, set_universal_compile

    set_universal_compile(False)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path("runs/univ_core_final_150m__1__1797639640/agent.pt")
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing universal checkpoint: {ckpt}")
    agent, _ = load_universal_agent(ckpt, device="cpu")
    agent.eval()

    inv = _audit_universal_pipeline_invariance(agent, episodes_per_regime=64)
    enum_doc = _universal_frozen_batch_enum(ckpt, batch_steps=256, n_resamples=16)

    doc = {
        "checkpoint": str(ckpt),
        "pipeline_invariance": inv,
        "frozen_batch_enum": enum_doc,
    }
    (out_dir / "universal_diagnostic.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Universal (N, H) Zero-Training Diagnostic Summary",
        "",
        f"Checkpoint: `{ckpt}` (production 150M model; zero-training diagnostic)",
        "",
        "## 1. Multi-Table End-to-End Pipeline Invariance Audit",
        "| Regime | Exact / Total | Steps | Inert % |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r_name, d in inv["per_regime"].items():
        lines.append(f"| `{r_name}` | {d['exact_episodes']}/{d['total_episodes']} | {d['total_steps']:,} | {100*d['inert_frac']:.1f}% |")
    p = inv["pooled"]
    lines.append(f"| **Pooled** | **{p['exact_episodes']}/{p['total_episodes']}** | **{p['total_steps']:,}** | **{100*p['inert_frac']:.1f}%** |")
    lines.extend([
        "",
        "## 2. Held-Out Counterfactual Enumeration (eps=0.1, M=16 resamples, shared ||g_exec||_2)",
        "| Regime | Inert % | Spurious Clip % | Jensen Gap | cos(g_m, g_e) | relL2(g_m, g_e) | Clip RMS | Unclip RMS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r_name, d in enum_doc["regimes"].items():
        lines.append(
            f"| `{r_name}` | {100*d['inert_frac']:.1f}% | {100*d['spurious_inert_clipfrac']:.2f}% | "
            f"{d['jensen_gap']:+.5f} | {d['cos_marg_vs_exec']:.3f} | {d['rel_l2_marg_vs_exec']:.3f} | "
            f"{d['rms_samp_vs_marg_over_exec']:.3f} | {d['rms_unclip_samp_vs_exec']:.3f} |"
        )
    (out_dir / "universal_diagnostic.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return doc


if __name__ == "__main__":
    raise SystemExit(main())
