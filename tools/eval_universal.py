#!/usr/bin/env python3
"""Comprehensive 5-suite CRN evaluation for ``univ_core_40m`` (Experiment E6).

Evaluates a single universal ``UniversalAgent`` checkpoint across:
1. 2x7 Active revision-3 ladder & specialist head-to-head (vs lvl2, lvl4, bres221_9M, F1_full_20m, F1_40m).
2. 3x7 Seat-rotated CRN vs Experiment E4 3-player specialists (3-way round-robin + symmetric 1v2/2v1).
3. All 15 in-distribution ``core`` tables (N=2..4, H=5..9) vs RandomBot + 3.3M->40M self-play scaling.
4. Zero-shot out-of-distribution (N, H) generalization across 12 unseen tables (N>4 / H>9).
5. Training telemetry & legality audit (0 illegal moves across all evaluated turns).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from seven523.duel import combine_duel_seeds, paired_duel_stats
from seven523.elo import PlayedGame
from seven523.fastenv_nh import run_fast_eval_games
from seven523.game import Game, seat_outcome
from seven523.mle import MleConfig, fit_mle
from seven523.networks import NeuralPolicy, load_any_agent
from seven523.policies import RandomBot
from seven523.rules import DEFAULT_RULES, Rules
from seven523.universal import core_nh_tables, rules_for_table
from seven523.universal_net import set_universal_compile

CORE_TABLES: tuple[tuple[int, int], ...] = core_nh_tables()

OOD_TABLES: tuple[tuple[int, int], ...] = (
    (2, 12),
    (2, 16),
    (2, 27),
    (3, 12),
    (3, 18),
    (5, 5),
    (5, 7),
    (6, 7),
    (6, 9),
    (8, 6),
    (10, 5),
    (5, 10),
)

DEFAULT_RUN_DIR = Path("runs/univ_core_40m__1__1797565597")
DEFAULT_OUT_DIR = Path("artifacts/paper/e6_universal")

LADDER_SPECS: tuple[tuple[str, str, float], ...] = (
    ("lvl2", "runs/t17early8k__1__1790439629/agent.pt", 108.04),
    ("lvl4", "runs/t17long__1__1790439615/snapshots/checkpoint_step1024000.pt", 169.13),
    ("bres221_9M", "runs/bres/cont/selected/bres221_cont10m_9M.pt", 197.93),
    ("F1_40m", "runs/innov_exp/F1_actcond_h512_40m__1__1797328958/agent.pt", 265.35),
)


@dataclass(frozen=True, slots=True)
class _SeatGame:
    seed: int
    seats: tuple[str, ...]
    scores: tuple[int, ...]


def _find_glob_ckpt(pattern: str) -> Path:
    matches = sorted(Path(".").glob(pattern))
    if not matches:
        raise FileNotFoundError(f"no checkpoint matching {pattern!r}")
    return matches[0]


def run_batched_games(
    rules: Rules,
    schedule: Sequence[tuple[int, tuple[str, ...]]],
    policies: Mapping[str, NeuralPolicy | None],
    *,
    chunk_size: int = 2048,
    amp: bool = True,
) -> tuple[list[_SeatGame], int]:
    """Run ``schedule`` lockstep in C99+GPU batched chunks, verifying every move's legality."""
    fast = run_fast_eval_games(rules, schedule, policies, chunk_size=chunk_size, amp=amp)
    if fast is not None:
        raw_rows, moves_checked = fast
        return [
            _SeatGame(seed=ds, seats=seats, scores=sc) for ds, seats, sc in raw_rows
        ], moves_checked

    game = Game(rules)
    played: list[_SeatGame] = []
    moves_checked = 0
    n_players = rules.num_players

    for start in range(0, len(schedule), chunk_size):
        chunk = schedule[start : start + chunk_size]
        states = [game.new(random.Random(int(d_seed))) for d_seed, _ in chunk]
        rand_bots: list[list[RandomBot | None]] = [
            [
                RandomBot(random.Random(int(d_seed) * 1009 + seat * 37))
                if policies[pid] is None
                else None
                for seat, pid in enumerate(seats)
            ]
            for d_seed, seats in chunk
        ]
        active = list(range(len(chunk)))

        while active:
            by_pid: dict[str, list[tuple[int, Any]]] = {}
            for gi in active:
                st = states[gi]
                seat = st.current
                pid = chunk[gi][1][seat]
                view = game.view(st, seat)
                by_pid.setdefault(pid, []).append((gi, view))

            next_active: list[int] = []
            for pid, items in by_pid.items():
                pol = policies[pid]
                if pol is None:
                    acts = [
                        rand_bots[gi][states[gi].current].act(view)  # type: ignore[union-attr]
                        for gi, view in items
                    ]
                else:
                    acts = pol.act_batch([view for _, view in items])

                for (gi, view), (aid, suit) in zip(items, acts):
                    if ((view.mask >> aid) & 1) == 0:
                        raise AssertionError(
                            f"Illegal move {aid} on rules={rules!r}, pid={pid}, mask={view.mask}"
                        )
                    moves_checked += 1
                    st_next, _ = game.step(states[gi], aid, suit=suit)
                    states[gi] = st_next
                    if st_next.done:
                        if sum(st_next.scores) != rules.total_points:
                            raise AssertionError(
                                f"Score sum {sum(st_next.scores)} != {rules.total_points} on {rules!r}"
                            )
                    else:
                        next_active.append(gi)
            active = next_active

        for (d_seed, seats), st in zip(chunk, states):
            if len(seats) != n_players or not st.done:
                raise AssertionError("Game did not finish cleanly")
            played.append(_SeatGame(seed=int(d_seed), seats=tuple(seats), scores=tuple(st.scores)))

    return played, moves_checked


def _boot_ci_arr(arr: np.ndarray, rng: np.random.Generator, bootstrap: int) -> dict[str, float]:
    n = len(arr)
    idx = rng.integers(0, n, size=(bootstrap, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(arr.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "se": float(means.std(ddof=1)) if n > 1 else 0.0,
    }


def _pair_elo_from_deals(
    win_arr: np.ndarray, rng: np.random.Generator, bootstrap: int
) -> dict[str, float]:
    n = len(win_arr)
    floor = 1.0 / max(2, 2 * n)
    idx = rng.integers(0, n, size=(bootstrap, n))
    raw_wrs = win_arr[idx].mean(axis=1)
    wrs = np.clip(raw_wrs, floor, 1.0 - floor)
    elos = 400.0 * np.log10(wrs / (1.0 - wrs))
    w_m = float(np.clip(win_arr.mean(), floor, 1.0 - floor))
    e_m = 400.0 * math.log10(w_m / (1.0 - w_m))
    lo, hi = np.percentile(elos, [2.5, 97.5])
    w_lo, w_hi = np.percentile(raw_wrs, [2.5, 97.5])
    return {
        "elo_diff": float(e_m),
        "elo_diff_ci": [float(lo), float(hi)],
        "elo_se": float(elos.std(ddof=1)) if n > 1 else 0.0,
        "winrate": float(win_arr.mean()),
        "winrate_ci": [float(w_lo), float(w_hi)],
    }


def eval_symmetric_2pol_table(
    rules: Rules,
    cand_id: str,
    ref_id: str,
    policies: Mapping[str, NeuralPolicy | None],
    *,
    deals: int,
    seed_base: int,
    bootstrap: int = 2000,
    chunk_size: int = 512,
) -> tuple[dict[str, Any], list[PlayedGame], int]:
    """Symmetric seat-rotated CRN duel between ``cand_id`` and ``ref_id``."""
    n = rules.num_players
    deal_seeds = [seed_base * 1_000_000 + d for d in range(deals)]
    schedule: list[tuple[int, tuple[str, ...]]] = []

    if n == 2:
        for d_seed in deal_seeds:
            schedule.append((d_seed, (cand_id, ref_id)))
            schedule.append((d_seed, (ref_id, cand_id)))
        raw_played, moves = run_batched_games(rules, schedule, policies, chunk_size=chunk_size)
        played = [PlayedGame(seed=g.seed, seats=g.seats, scores=g.scores) for g in raw_played]
        stats = paired_duel_stats(
            played,
            left_id=cand_id,
            right_id=ref_id,
            bootstrap=bootstrap,
            rng=random.Random(seed_base),
        )
        stats["n"] = n
        stats["h"] = rules.hand_size
        return stats, played, moves

    # N >= 3: 1v(N-1) rotated across all N seats + (N-1)v1 rotated across all N seats
    for d_seed in deal_seeds:
        for s in range(n):
            seats_1vn = tuple(cand_id if i == s else ref_id for i in range(n))
            schedule.append((d_seed, seats_1vn))
        for s in range(n):
            seats_nv1 = tuple(ref_id if i == s else cand_id for i in range(n))
            schedule.append((d_seed, seats_nv1))

    raw_played, moves = run_batched_games(rules, schedule, policies, chunk_size=chunk_size)

    by_deal: dict[int, list[_SeatGame]] = {}
    for g in raw_played:
        by_deal.setdefault(g.seed, []).append(g)

    deal_wins: list[float] = []
    deal_margins: list[float] = []
    solo_scores: list[float] = []
    solo_first: list[float] = []

    for d_seed in deal_seeds:
        games_d = by_deal[d_seed]
        w_sum = 0.0
        w_cnt = 0
        m_sum = 0.0
        m_cnt = 0
        s_sc = 0.0
        s_1st = 0.0
        for g in games_d:
            cand_seats = [i for i, p in enumerate(g.seats) if p == cand_id]
            ref_seats = [i for i, p in enumerate(g.seats) if p == ref_id]
            for ci in cand_seats:
                for ri in ref_seats:
                    diff = g.scores[ci] - g.scores[ri]
                    w_sum += 1.0 if diff > 0 else (0.5 if diff == 0 else 0.0)
                    w_cnt += 1
            cand_mean = sum(g.scores[i] for i in cand_seats) / len(cand_seats)
            ref_mean = sum(g.scores[i] for i in ref_seats) / len(ref_seats)
            m_sum += cand_mean - ref_mean
            m_cnt += 1
            if len(cand_seats) == 1:
                ci = cand_seats[0]
                s_sc += g.scores[ci]
                oc = seat_outcome(g.scores, ci)
                s_1st += 1.0 if oc > 0 else (0.5 if oc == 0 else 0.0)
        deal_wins.append(w_sum / w_cnt)
        deal_margins.append(m_sum / m_cnt)
        solo_scores.append(s_sc / n)
        solo_first.append(s_1st / n)

    rng = np.random.default_rng(seed_base)
    win_arr = np.asarray(deal_wins, dtype=np.float64)
    marg_arr = np.asarray(deal_margins, dtype=np.float64)
    elo_res = _pair_elo_from_deals(win_arr, rng, bootstrap)
    marg_res = _boot_ci_arr(marg_arr, rng, bootstrap)
    solo_sc_res = _boot_ci_arr(np.asarray(solo_scores, dtype=np.float64), rng, bootstrap)
    solo_1st_res = _boot_ci_arr(np.asarray(solo_first, dtype=np.float64), rng, bootstrap)

    return (
        {
            "left_id": cand_id,
            "right_id": ref_id,
            "n": n,
            "h": rules.hand_size,
            "deals": deals,
            "games": len(raw_played),
            "winrate": elo_res["winrate"],
            "winrate_ci": elo_res["winrate_ci"],
            "mean_score_diff": marg_res["mean"],
            "mean_score_diff_ci": [marg_res["ci_lo"], marg_res["ci_hi"]],
            "elo_diff": elo_res["elo_diff"],
            "elo_diff_ci": elo_res["elo_diff_ci"],
            "solo_1vN1_score": solo_sc_res["mean"],
            "solo_1vN1_score_ci": [solo_sc_res["ci_lo"], solo_sc_res["ci_hi"]],
            "solo_1vN1_first_place": solo_1st_res["mean"],
            "solo_1vN1_first_place_ci": [solo_1st_res["ci_lo"], solo_1st_res["ci_hi"]],
        },
        [],
        moves,
    )


def eval_vs_random_table(
    rules: Rules,
    cand_id: str,
    policies: Mapping[str, NeuralPolicy | None],
    *,
    deals: int,
    seed_base: int,
    bootstrap: int = 2000,
    chunk_size: int = 512,
) -> tuple[dict[str, Any], int]:
    """Seat-rotated ``1 vs (N-1) RandomBot`` evaluation on ``rules``."""
    n = rules.num_players
    deal_seeds = [seed_base * 1_000_000 + d for d in range(deals)]
    schedule: list[tuple[int, tuple[str, ...]]] = []
    for d_seed in deal_seeds:
        for s in range(n):
            schedule.append((d_seed, tuple(cand_id if i == s else "random" for i in range(n))))

    played, moves = run_batched_games(rules, schedule, policies, chunk_size=chunk_size)
    by_deal: dict[int, list[_SeatGame]] = {}
    for g in played:
        by_deal.setdefault(g.seed, []).append(g)

    deal_scores: list[float] = []
    deal_first: list[float] = []
    for d_seed in deal_seeds:
        sc_sum = 0.0
        f_sum = 0.0
        for g in by_deal[d_seed]:
            ci = g.seats.index(cand_id)
            sc_sum += g.scores[ci]
            oc = seat_outcome(g.scores, ci)
            f_sum += 1.0 if oc > 0 else (0.5 if oc == 0 else 0.0)
        deal_scores.append(sc_sum / n)
        deal_first.append(f_sum / n)

    rng = np.random.default_rng(seed_base)
    sc_res = _boot_ci_arr(np.asarray(deal_scores, dtype=np.float64), rng, bootstrap)
    f_res = _boot_ci_arr(np.asarray(deal_first, dtype=np.float64), rng, bootstrap)
    base_score = 100.0 / n
    base_first = 1.0 / n
    pairwise_margin = sc_res["mean"] - (100.0 - sc_res["mean"]) / (n - 1)
    return (
        {
            "n": n,
            "h": rules.hand_size,
            "deals": deals,
            "games": len(played),
            "mean_score": sc_res["mean"],
            "mean_score_ci": [sc_res["ci_lo"], sc_res["ci_hi"]],
            "score_lift": sc_res["mean"] - base_score,
            "first_place_rate": f_res["mean"],
            "first_place_ci": [f_res["ci_lo"], f_res["ci_hi"]],
            "win_rate_lift": f_res["mean"] / base_first,
            "pairwise_margin": float(pairwise_margin),
        },
        moves,
    )


def _pool_3seed_elo(per_seed: Sequence[dict[str, Any]], z: float = 1.96) -> dict[str, Any]:
    elos = [float(s["elo_diff"]) for s in per_seed]
    wrs = [float(s["winrate"]) for s in per_seed]
    margs = [float(s["mean_score_diff"]) for s in per_seed]

    def _pool(vals: list[float], cis: list[list[float]]) -> dict[str, float]:
        k = len(vals)
        boot_se = math.sqrt(sum(((hi - lo) / (2.0 * z)) ** 2 for lo, hi in cis) / k)
        seed_sd = statistics.stdev(vals) if k > 1 else 0.0
        se = max(boot_se, seed_sd) / math.sqrt(k)
        mean = sum(vals) / k
        return {
            "mean": mean,
            "ci_lo": mean - z * se,
            "ci_hi": mean + z * se,
            "seed_sd": seed_sd,
        }

    return {
        "elo_diff": _pool(elos, [list(s["elo_diff_ci"]) for s in per_seed]),
        "winrate": _pool(wrs, [list(s["winrate_ci"]) for s in per_seed]),
        "mean_score_diff": _pool(margs, [list(s["mean_score_diff_ci"]) for s in per_seed]),
    }


def _eval_3p_round_robin_seed(
    rules3: Rules,
    policies: Mapping[str, NeuralPolicy | None],
    arm_ids: tuple[str, str, str],
    *,
    deals: int,
    seed_base: int,
    bootstrap: int = 2000,
    chunk_size: int = 512,
) -> tuple[dict[str, Any], int]:
    perms = list(itertools.permutations(arm_ids))
    deal_seeds = [seed_base * 1_000_000 + d for d in range(deals)]
    schedule: list[tuple[int, tuple[str, ...]]] = [
        (d_seed, perm) for d_seed in deal_seeds for perm in perms
    ]
    raw_played, moves = run_batched_games(rules3, schedule, policies, chunk_size=chunk_size)
    played = [PlayedGame(seed=g.seed, seats=g.seats, scores=g.scores) for g in raw_played]

    by_deal: dict[int, list[PlayedGame]] = {}
    for g in played:
        by_deal.setdefault(g.seed, []).append(g)

    deal_scores: dict[str, list[float]] = {aid: [] for aid in arm_ids}
    deal_wins: dict[str, list[float]] = {aid: [] for aid in arm_ids}
    pair_win: dict[str, list[float]] = {f"{arm_ids[0]}_vs_{aid}": [] for aid in arm_ids[1:]}
    pair_diff: dict[str, list[float]] = {f"{arm_ids[0]}_vs_{aid}": [] for aid in arm_ids[1:]}

    for d_seed in deal_seeds:
        acc_sc = {aid: 0.0 for aid in arm_ids}
        acc_w = {aid: 0.0 for aid in arm_ids}
        acc_pw = {aid: 0.0 for aid in arm_ids[1:]}
        acc_pd = {aid: 0.0 for aid in arm_ids[1:]}
        for g in by_deal[d_seed]:
            by_aid = {aid: g.scores[i] for i, aid in enumerate(g.seats)}
            for i, aid in enumerate(g.seats):
                acc_sc[aid] += g.scores[i]
                oc = seat_outcome(g.scores, i)
                acc_w[aid] += 1.0 if oc > 0 else (0.5 if oc == 0 else 0.0)
            s0 = by_aid[arm_ids[0]]
            for aid in arm_ids[1:]:
                sa = by_aid[aid]
                acc_pd[aid] += s0 - sa
                acc_pw[aid] += 1.0 if s0 > sa else (0.5 if s0 == sa else 0.0)
        for aid in arm_ids:
            deal_scores[aid].append(acc_sc[aid] / 6.0)
            deal_wins[aid].append(acc_w[aid] / 6.0)
        for aid in arm_ids[1:]:
            pair_win[f"{arm_ids[0]}_vs_{aid}"].append(acc_pw[aid] / 6.0)
            pair_diff[f"{arm_ids[0]}_vs_{aid}"].append(acc_pd[aid] / 6.0)

    fit = fit_mle(played, anchors={arm_ids[1]: 0.0}, config=MleConfig())
    rng = np.random.default_rng(seed_base)
    pair_stats: dict[str, Any] = {}
    for k in pair_win:
        er = _pair_elo_from_deals(np.asarray(pair_win[k], dtype=np.float64), rng, bootstrap)
        mr = _boot_ci_arr(np.asarray(pair_diff[k], dtype=np.float64), rng, bootstrap)
        er["mean_score_diff"] = mr["mean"]
        er["mean_score_diff_ci"] = [mr["ci_lo"], mr["ci_hi"]]
        pair_stats[k] = er

    return (
        {
            "deals": deals,
            "games": len(played),
            "mle_converged": bool(fit.converged),
            "mle_mu_vs_ours3p": {
                aid: {"mu": float(fit.ratings[aid].mu), "sigma": float(fit.ratings[aid].sigma)}
                for aid in arm_ids
            },
            "mean_score": {aid: float(np.mean(deal_scores[aid])) for aid in arm_ids},
            "first_place_rate": {aid: float(np.mean(deal_wins[aid])) for aid in arm_ids},
            "pairwise": pair_stats,
        },
        moves,
    )


def _summarize_metrics_csv(metrics_path: Path) -> dict[str, Any]:
    rows = list(csv.DictReader(metrics_path.open("r", encoding="utf-8")))
    tail = rows[-50:] if len(rows) >= 50 else rows
    def _mean(col: str) -> float:
        return float(np.mean([float(r[col]) for r in tail]))

    return {
        "updates": len(rows),
        "final_step": int(rows[-1]["global_step"]),
        "max_spurious_inert_clipfrac": max(float(r["spurious_inert_clipfrac"]) for r in rows),
        "tail50": {
            "sps": _mean("sps"),
            "explained_variance": _mean("explained_variance"),
            "ent_tpl": _mean("ent_tpl"),
            "ent_suit": _mean("ent_suit"),
            "suit_active_frac": _mean("suit_active_frac"),
            "clipfrac": _mean("clipfrac"),
            "spurious_inert_clipfrac": _mean("spurious_inert_clipfrac"),
            "belief_loss": _mean("belief_loss"),
        },
    }


def format_report_e6(doc: dict[str, Any]) -> str:
    run_name = Path(doc["meta"]["run_dir"]).name.split("__")[0] or "univ_core"
    steps_m = doc["meta"].get("total_steps", 0) / 1_000_000.0
    short_tag = f"univ_{steps_m:.0f}m" if steps_m >= 1.0 else run_name
    lines = [
        f"# Experiment E6: Universal `(N, H)`-Invariant Agent Evaluation (`{run_name}`)",
        "",
        f"- Checkpoint: `{doc['meta']['run_dir']}/agent.pt` (`{doc['meta']['total_steps']:,}` steps, `core` 15-table grid `N in 2..4, H in 5..9`)",
        f"- Total evaluated games: `{doc['audit']['total_games']:,}` | Legal moves verified: `{doc['audit']['total_moves']:,}` | Illegal moves: **`{doc['audit']['illegal_moves']}`**",
        f"- Training telemetry (tail-50): `EV={doc['telemetry']['tail50']['explained_variance']:.3f}`, `bel_loss={doc['telemetry']['tail50']['belief_loss']:.3f}`, `suit_active={doc['telemetry']['tail50']['suit_active_frac']:.4f}`, `max_spurious_clip={doc['telemetry']['max_spurious_inert_clipfrac']:.4f}`, `sps={doc['telemetry']['tail50']['sps']:.0f}`",
        "",
    ]

    if "suite1_2x7_ladder" in doc:
        s1 = doc["suite1_2x7_ladder"]
        lines.extend([
            "## 1. Suite 1: `2x7` Active `revision 3` Ladder & Specialist Head-to-Head",
            "",
            f"- Joint `2x7` probit-MLE rating (anchored to published ladder): **`mu = {s1['mle_mu']:.1f} ± {s1['mle_sigma']:.1f}`** (converged={s1['mle_converged']})",
            f"*(Note: `{run_name}` trained jointly across all 15 `core` tables over `{steps_m:.1f}M` total learner steps under `sqrt_n` table weighting.)*",
            "",
            "| Opponent (`2x7`) | Anchor `\\mu` | Deals | $\\Delta$ Elo (95% CI) | Win Rate | Mean Score Diff |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for row in s1["duels"]:
            ci = row["elo_diff_ci"]
            lines.append(
                f"| `{row['opponent']}` | {row['anchor_mu']} | {row['deals']} | "
                f"**`{row['elo_diff']:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]`** | "
                f"{100.0 * row['winrate']:.1f}% | {row['mean_score_diff']:+.2f} |"
            )
        lines.append("")

    if "suite2_3x7_vs_e4" in doc:
        s2 = doc["suite2_3x7_vs_e4"]
        lines.extend([
            "## 2. Suite 2: `3x7` Seat-Rotated CRN vs. E4 3-Player Specialists (3 Seeds)",
            "",
            f"- 3-way round-robin (`{s2['round_robin']['games_total']:,}` games): `{run_name}` mean score **`{s2['round_robin']['mean_score']['univ_core_40m']:.2f}`** (`{100*s2['round_robin']['first_place_rate']['univ_core_40m']:.1f}%` 1st) vs `ours_3p` `{s2['round_robin']['mean_score']['ours_3p']:.2f}` (`{100*s2['round_robin']['first_place_rate']['ours_3p']:.1f}%` 1st) vs `no_actcond_3p` `{s2['round_robin']['mean_score']['no_actcond_3p']:.2f}` (`{100*s2['round_robin']['first_place_rate']['no_actcond_3p']:.1f}%` 1st)",
            f"- Joint 3p probit `\\Delta\\mu` vs `ours_3p`: **`{s2['round_robin']['mle_mu_vs_ours3p_mean']['univ_core_40m']:+.1f}`**",
            f"- Pairwise in 3-way vs `ours_3p`: **`{s2['round_robin']['pairwise_pooled']['univ_core_40m_vs_ours_3p']['elo_diff']['mean']:+.1f} [{s2['round_robin']['pairwise_pooled']['univ_core_40m_vs_ours_3p']['elo_diff']['ci_lo']:+.1f}, {s2['round_robin']['pairwise_pooled']['univ_core_40m_vs_ours_3p']['elo_diff']['ci_hi']:+.1f}]` Elo**",
            f"- Symmetric `1v2 + 2v1` vs `ours_3p` (`{s2['symmetric_1v2']['games_total']:,}` games): **`{s2['symmetric_1v2']['pooled']['elo_diff']['mean']:+.1f} [{s2['symmetric_1v2']['pooled']['elo_diff']['ci_lo']:+.1f}, {s2['symmetric_1v2']['pooled']['elo_diff']['ci_hi']:+.1f}]` Elo** (`{100*s2['symmetric_1v2']['pooled']['winrate']['mean']:.1f}%` WR, `{s2['symmetric_1v2']['pooled']['mean_score_diff']['mean']:+.2f}` pts)",
            "",
        ])

    if "suite3_core_15" in doc:
        s3 = doc["suite3_core_15"]
        lines.extend([
            "## 3. Suite 3: All 15 In-Distribution `core` Tables & Snapshot Scaling",
            "",
            f"| Table `(N, H)` | Mean Score vs Random | 1st-Place % (Lift) | `{short_tag}` vs `univ_3.3m` $\\Delta$ Elo (95% CI) |",
            "|---|---:|---:|---:|",
        ])
        sp_map = {(r["n"], r["h"]): r for r in s3["selfplay_vs_3_3m"]}
        for r in s3["vs_random"]:
            sp = sp_map.get((r["n"], r["h"]))
            sp_s = (
                f"**`{sp['elo_diff']:+.1f} [{sp['elo_diff_ci'][0]:+.1f}, {sp['elo_diff_ci'][1]:+.1f}]`**"
                if sp is not None
                else "—"
            )
            lines.append(
                f"| `({r['n']}, {r['h']})` | {r['mean_score']:.2f} (base {100/r['n']:.1f}) | "
                f"{100*r['first_place_rate']:.1f}% (`{r['win_rate_lift']:.2f}x`) | {sp_s} |"
            )
        if s3.get("scaling_mid"):
            lines.extend(["", f"### Snapshot Progression (`{short_tag}` vs Intermediate Checkpoints)", ""])
            for row in s3["scaling_mid"]:
                ci = row["elo_diff_ci"]
                lines.append(
                    f"- `({row['n']}, {row['h']})` vs `{row['ref']}`: **`{row['elo_diff']:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]` Elo** (`{100*row['winrate']:.1f}%` WR)"
                )
        lines.append("")

    if "suite4_ood" in doc:
        s4 = doc["suite4_ood"]
        lines.extend([
            "## 4. Suite 4: Zero-Shot Out-of-Distribution `(N, H)` Generalization (`N > 4` / `H > 9`)",
            "",
            f"| OOD Table `(N, H)` | Mean Score vs Random | 1st-Place % (Lift) | `{short_tag}` vs `univ_3.3m` $\\Delta$ Elo (95% CI) |",
            "|---|---:|---:|---:|",
        ])
        sp_ood = {(r["n"], r["h"]): r for r in s4["selfplay_vs_3_3m"]}
        for r in s4["vs_random"]:
            sp = sp_ood.get((r["n"], r["h"]))
            sp_s = (
                f"**`{sp['elo_diff']:+.1f} [{sp['elo_diff_ci'][0]:+.1f}, {sp['elo_diff_ci'][1]:+.1f}]`**"
                if sp is not None
                else "—"
            )
            lines.append(
                f"| `({r['n']}, {r['h']})` | {r['mean_score']:.2f} (base {100/r['n']:.1f}) | "
                f"{100*r['first_place_rate']:.1f}% (`{r['win_rate_lift']:.2f}x`) | {sp_s} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--chunk-size", type=int, default=2048)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--smoke", action="store_true", help="Fast 2-deal smoke evaluation")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_universal_compile(False)
    t0 = time.perf_counter()

    ckpt_path = args.run_dir / "agent.pt"
    univ_40m_ag, _ = load_any_agent(ckpt_path, device=args.device)
    univ_40m_pol = NeuralPolicy(univ_40m_ag, DEFAULT_RULES, device=args.device, sample=False)

    total_moves = 0
    total_games = 0
    doc: dict[str, Any] = {
        "meta": {
            "run_dir": str(args.run_dir),
            "device": args.device,
            "smoke": bool(args.smoke),
        }
    }

    metrics_csv = args.run_dir / "metrics.csv"
    if metrics_csv.is_file():
        doc["telemetry"] = _summarize_metrics_csv(metrics_csv)
        doc["meta"]["total_steps"] = doc["telemetry"]["final_step"]
    else:
        doc["telemetry"] = {
            "updates": 0,
            "final_step": 0,
            "max_spurious_inert_clipfrac": 0.0,
            "tail50": {
                "sps": 0.0,
                "explained_variance": 0.0,
                "ent_tpl": 0.0,
                "ent_suit": 0.0,
                "suit_active_frac": 0.0,
                "clipfrac": 0.0,
                "spurious_inert_clipfrac": 0.0,
                "belief_loss": 0.0,
            },
        }
        doc["meta"]["total_steps"] = 0

    policies: dict[str, NeuralPolicy | None] = {
        "univ_core_40m": univ_40m_pol,
        "random": None,
    }

    if args.smoke:
        vs_rand_core: list[dict[str, Any]] = []
        for idx, (n, h) in enumerate([(2, 7), (3, 7)]):
            res, mv = eval_vs_random_table(
                rules_for_table(n, h),
                "univ_core_40m",
                policies,
                deals=2,
                seed_base=10 + idx,
                bootstrap=100,
                chunk_size=args.chunk_size,
            )
            vs_rand_core.append(res)
            total_moves += mv
            total_games += int(res["games"])

        vs_rand_ood: list[dict[str, Any]] = []
        for idx, (n, h) in enumerate([(5, 5), (2, 12)]):
            res, mv = eval_vs_random_table(
                rules_for_table(n, h),
                "univ_core_40m",
                policies,
                deals=2,
                seed_base=20 + idx,
                bootstrap=100,
                chunk_size=args.chunk_size,
            )
            vs_rand_ood.append(res)
            total_moves += mv
            total_games += int(res["games"])

        doc["suite3_core_15"] = {"vs_random": vs_rand_core, "selfplay_vs_3_3m": []}
        doc["suite4_ood"] = {"vs_random": vs_rand_ood, "selfplay_vs_3_3m": []}
    else:
        r2 = rules_for_table(2, 7)
        r3 = rules_for_table(3, 7)

        # --- Suite 1: 2x7 Ladder & Specialist H2H ---
        print("[Suite 1] 2x7 Ladder & Specialist Head-to-Head...", flush=True)
        all_ladder_games: list[PlayedGame] = []
        duels_s1: list[dict[str, Any]] = []
        anchors: dict[str, float] = {}

        for opp_idx, (opp_id, ckpt_str, mu_anchor) in enumerate(LADDER_SPECS):
            ag_opp, _ = load_any_agent(ckpt_str, device=args.device)
            policies[opp_id] = NeuralPolicy(ag_opp, r2, device=args.device, sample=False)
            anchors[opp_id] = mu_anchor
            per_seed: list[dict[str, Any]] = []
            for s_idx in range(3):
                st, g_list, mv = eval_symmetric_2pol_table(
                    r2,
                    "univ_core_40m",
                    opp_id,
                    policies,
                    deals=400,
                    seed_base=1000 + opp_idx * 10 + s_idx,
                    bootstrap=args.bootstrap,
                    chunk_size=args.chunk_size,
                )
                per_seed.append(st)
                all_ladder_games.extend(g_list)
                total_moves += mv
                total_games += len(g_list)
            comb = combine_duel_seeds(per_seed, seeds=[0, 1, 2])["combined"]
            duels_s1.append(
                {
                    "opponent": opp_id,
                    "anchor_mu": f"{mu_anchor:.2f}",
                    "deals": 1200,
                    "elo_diff": comb["elo_diff"]["mean"],
                    "elo_diff_ci": comb["elo_diff"]["ci"],
                    "winrate": comb["winrate"]["mean"],
                    "mean_score_diff": comb["mean_score_diff"]["mean"],
                    "per_seed": per_seed,
                }
            )

        # F1_full_20m (3 E2 seeds)
        f1_per_seed: list[dict[str, Any]] = []
        for s_num in (1, 2, 3):
            f1_path = _find_glob_ckpt(f"runs/paper_e2/F1_full_20m__{s_num}__*/agent.pt")
            f1_ag, _ = load_any_agent(f1_path, device=args.device)
            policies["F1_full_20m"] = NeuralPolicy(f1_ag, r2, device=args.device, sample=False)
            st, g_list, mv = eval_symmetric_2pol_table(
                r2,
                "univ_core_40m",
                "F1_full_20m",
                policies,
                deals=400,
                seed_base=1100 + s_num,
                bootstrap=args.bootstrap,
                chunk_size=args.chunk_size,
            )
            f1_per_seed.append(st)
            total_moves += mv
            total_games += len(g_list)
        f1_comb = combine_duel_seeds(f1_per_seed, seeds=[1, 2, 3])["combined"]
        duels_s1.append(
            {
                "opponent": "F1_full_20m (3 seeds)",
                "anchor_mu": "—",
                "deals": 1200,
                "elo_diff": f1_comb["elo_diff"]["mean"],
                "elo_diff_ci": f1_comb["elo_diff"]["ci"],
                "winrate": f1_comb["winrate"]["mean"],
                "mean_score_diff": f1_comb["mean_score_diff"]["mean"],
                "per_seed": f1_per_seed,
            }
        )

        fit_s1 = fit_mle(all_ladder_games, anchors=anchors, config=MleConfig())
        doc["suite1_2x7_ladder"] = {
            "mle_converged": bool(fit_s1.converged),
            "mle_mu": float(fit_s1.ratings["univ_core_40m"].mu),
            "mle_sigma": float(fit_s1.ratings["univ_core_40m"].sigma),
            "duels": duels_s1,
        }

        # --- Suite 2: 3x7 vs E4 3-player specialists ---
        print("[Suite 2] 3x7 Seat-Rotated CRN vs E4 3-player baselines...", flush=True)
        rr_seeds: list[dict[str, Any]] = []
        sym_seeds: list[dict[str, Any]] = []
        rr_games_tot = 0
        sym_games_tot = 0
        for s_num in (1, 2, 3):
            ours_p = _find_glob_ckpt(f"runs/paper_e4_3p/ours_3p_500k__{s_num}__*/agent.pt")
            noac_p = _find_glob_ckpt(f"runs/paper_e4_3p/no_actcond_3p_500k__{s_num}__*/agent.pt")
            ours_ag, _ = load_any_agent(ours_p, device=args.device)
            noac_ag, _ = load_any_agent(noac_p, device=args.device)
            policies["ours_3p"] = NeuralPolicy(ours_ag, r3, device=args.device, sample=False)
            policies["no_actcond_3p"] = NeuralPolicy(noac_ag, r3, device=args.device, sample=False)

            rr_res, mv_rr = _eval_3p_round_robin_seed(
                r3,
                policies,
                ("univ_core_40m", "ours_3p", "no_actcond_3p"),
                deals=200,
                seed_base=2000 + s_num,
                bootstrap=args.bootstrap,
                chunk_size=args.chunk_size,
            )
            rr_seeds.append(rr_res)
            total_moves += mv_rr
            total_games += int(rr_res["games"])
            rr_games_tot += int(rr_res["games"])

            sym_res, _, mv_sym = eval_symmetric_2pol_table(
                r3,
                "univ_core_40m",
                "ours_3p",
                policies,
                deals=150,
                seed_base=2100 + s_num,
                bootstrap=args.bootstrap,
                chunk_size=args.chunk_size,
            )
            sym_seeds.append(sym_res)
            total_moves += mv_sym
            total_games += int(sym_res["games"])
            sym_games_tot += int(sym_res["games"])

        doc["suite2_3x7_vs_e4"] = {
            "round_robin": {
                "games_total": rr_games_tot,
                "mean_score": {
                    aid: float(np.mean([r["mean_score"][aid] for r in rr_seeds]))
                    for aid in ("univ_core_40m", "ours_3p", "no_actcond_3p")
                },
                "first_place_rate": {
                    aid: float(np.mean([r["first_place_rate"][aid] for r in rr_seeds]))
                    for aid in ("univ_core_40m", "ours_3p", "no_actcond_3p")
                },
                "mle_mu_vs_ours3p_mean": {
                    aid: float(np.mean([r["mle_mu_vs_ours3p"][aid]["mu"] for r in rr_seeds]))
                    for aid in ("univ_core_40m", "ours_3p", "no_actcond_3p")
                },
                "pairwise_pooled": {
                    k: _pool_3seed_elo([r["pairwise"][k] for r in rr_seeds])
                    for k in ("univ_core_40m_vs_ours_3p", "univ_core_40m_vs_no_actcond_3p")
                },
                "per_seed": rr_seeds,
            },
            "symmetric_1v2": {
                "games_total": sym_games_tot,
                "pooled": _pool_3seed_elo(sym_seeds),
                "per_seed": sym_seeds,
            },
        }

        # --- Suite 3: All 15 core tables + snapshot scaling ---
        print("[Suite 3] 15 core tables vs RandomBot & snapshot scaling...", flush=True)
        snap_dir = args.run_dir / "snapshots"
        mid_refs: list[str] = []
        for s_id, s_file, required in [
            ("univ_3.3m", "checkpoint_step3276800.pt", True),
            ("univ_13.1m", "checkpoint_step13107200.pt", True),
            ("univ_26.2m", "checkpoint_step26214400.pt", True),
            ("univ_39.3m", "checkpoint_step39321600.pt", False),
            ("univ_78.6m", "checkpoint_step78643200.pt", False),
            ("univ_118.0m", "checkpoint_step117964800.pt", False),
        ]:
            s_path = snap_dir / s_file
            if required or s_path.is_file():
                s_ag, _ = load_any_agent(s_path, device=args.device)
                policies[s_id] = NeuralPolicy(s_ag, DEFAULT_RULES, device=args.device, sample=False)
                if s_id != "univ_3.3m":
                    mid_refs.append(s_id)

        core_vs_rand: list[dict[str, Any]] = []
        for idx, (n, h) in enumerate(CORE_TABLES):
            res, mv = eval_vs_random_table(
                rules_for_table(n, h),
                "univ_core_40m",
                policies,
                deals=120,
                seed_base=3000 + idx,
                bootstrap=args.bootstrap,
                chunk_size=args.chunk_size,
            )
            core_vs_rand.append(res)
            total_moves += mv
            total_games += int(res["games"])

        sp_3_3m: list[dict[str, Any]] = []
        for idx, (n, h) in enumerate(
            [(2, 5), (2, 7), (2, 9), (3, 5), (3, 7), (3, 9), (4, 5), (4, 7), (4, 9)]
        ):
            res, _, mv = eval_symmetric_2pol_table(
                rules_for_table(n, h),
                "univ_core_40m",
                "univ_3.3m",
                policies,
                deals=120,
                seed_base=3200 + idx,
                bootstrap=args.bootstrap,
                chunk_size=args.chunk_size,
            )
            sp_3_3m.append(res)
            total_moves += mv
            total_games += int(res["games"])

        scaling_mid: list[dict[str, Any]] = []
        for idx, (n, h) in enumerate([(2, 7), (3, 7), (4, 7)]):
            for r_idx, ref_id in enumerate(mid_refs):
                res, _, mv = eval_symmetric_2pol_table(
                    rules_for_table(n, h),
                    "univ_core_40m",
                    ref_id,
                    policies,
                    deals=120,
                    seed_base=3400 + idx * 10 + r_idx,
                    bootstrap=args.bootstrap,
                    chunk_size=args.chunk_size,
                )
                res["ref"] = ref_id
                scaling_mid.append(res)
                total_moves += mv
                total_games += int(res["games"])

        doc["suite3_core_15"] = {
            "vs_random": core_vs_rand,
            "selfplay_vs_3_3m": sp_3_3m,
            "scaling_mid": scaling_mid,
        }

        # --- Suite 4: Zero-shot OOD generalization ---
        print("[Suite 4] 12 unseen OOD tables (N>4 / H>9)...", flush=True)
        ood_vs_rand: list[dict[str, Any]] = []
        for idx, (n, h) in enumerate(OOD_TABLES):
            res, mv = eval_vs_random_table(
                rules_for_table(n, h),
                "univ_core_40m",
                policies,
                deals=100,
                seed_base=4000 + idx,
                bootstrap=args.bootstrap,
                chunk_size=args.chunk_size,
            )
            ood_vs_rand.append(res)
            total_moves += mv
            total_games += int(res["games"])

        ood_sp: list[dict[str, Any]] = []
        for idx, (n, h) in enumerate([(2, 12), (3, 12), (5, 7), (6, 7), (5, 10)]):
            res, _, mv = eval_symmetric_2pol_table(
                rules_for_table(n, h),
                "univ_core_40m",
                "univ_3.3m",
                policies,
                deals=100,
                seed_base=4200 + idx,
                bootstrap=args.bootstrap,
                chunk_size=args.chunk_size,
            )
            ood_sp.append(res)
            total_moves += mv
            total_games += int(res["games"])

        doc["suite4_ood"] = {"vs_random": ood_vs_rand, "selfplay_vs_3_3m": ood_sp}

    doc["audit"] = {
        "total_games": total_games,
        "total_moves": total_moves,
        "illegal_moves": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "REPORT.md").write_text(format_report_e6(doc), encoding="utf-8")
    print(
        f"Done in {doc['audit']['elapsed_sec']}s: {total_games} games, {total_moves} legal moves, 0 illegal -> {args.out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
