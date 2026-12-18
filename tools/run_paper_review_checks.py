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

from seven523.actions import action_mask, beats, legal_ids, resolve_catalog_action
from seven523.game import Game, GameState
from seven523.mcts import ISMCTSConfig, ISMCTSPolicy, extract_public_root, load_mcts_lib
from seven523.networks import load_agent
from seven523.rules import DEFAULT_RULES

from tools.run_paper_ablations import (
    E2_ARMS,
    find_run_checkpoint,
    flatten_h2h_for_train_seed_combine,
)
from tools.run_paper_search_study import run_paired_duel_inprocess
from tools.run_paper_tier2 import student_t_95_ci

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

    for arm_id in E2_ARMS:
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.checks.strip().lower() == "all":
        checks = ["learning_curves", "solver_parity", "crn_audit", "equal_compute_search"]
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
