"""Experiment E4: 3-Player `7g523` Boundary-Condition Generalization Study.

Tests Theorems 1 & 2 (`--arch actcond` + `--mask-inert-suit`) in **3-player**
`7g523` (`Rules(num_players=3)`, `obs_dim=182`), where emptying the draw pile
(`draw_count == 0`) does **not** collapse the game to perfect information
because two opponents still hold hidden private hands.

Compares 3 arms across 3 training seeds (`1, 2, 3`) at matched `500k` steps:
* `ours_3p`: `--arch actcond --hidden-size 128 --mask-inert-suit true` (171,020 params)
* `no_actcond_3p`: `--arch deep_lnres --hidden-size 222 --mask-inert-suit true` (172,115 params, +0.64%)
* `no_suitmask_3p`: `--arch actcond --hidden-size 128 --mask-inert-suit false` (171,020 params)

Evaluation runs a seat-rotated 3-player CRN round-robin: every deal is played
across all `3! = 6` seat permutations of `(ours_3p, no_actcond_3p, no_suitmask_3p)`
so seat-order bias cancels identically, reporting 3-player joint probit-MLE
ratings (`seven523.mle.fit_mle`), deal-clustered bootstrap CIs, mean scores,
win rates, and mechanism telemetry (`suit_active_frac`, `spurious_inert_clipfrac`).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import queue
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from seven523.actions import nvec_for
from seven523.elo import PlayedGame
from seven523.env import OBS_VERSION, observation_dim
from seven523.game import Game, seat_outcome
from seven523.match import Match
from seven523.mle import MleConfig, fit_mle
from seven523.networks import Agent, NeuralPolicy, load_agent
from seven523.rules import RULES_REVISION, Rules, rules_id


RULES_3P = Rules(num_players=3)


@dataclass(frozen=True)
class Arm3P:
    arm_id: str
    arch: str
    hidden_size: int
    mask_inert_suit: bool
    description: str


E4_ARMS: tuple[Arm3P, ...] = (
    Arm3P(
        arm_id="ours_3p",
        arch="actcond",
        hidden_size=128,
        mask_inert_suit=True,
        description="ActCond h=128 + inert suit masking (Theorems 1 & 2)",
    ),
    Arm3P(
        arm_id="no_actcond_3p",
        arch="deep_lnres",
        hidden_size=222,
        mask_inert_suit=True,
        description="Parameter-matched flat Pre-Norm ResNet (deep_lnres h=222, +0.64% params)",
    ),
    Arm3P(
        arm_id="no_suitmask_3p",
        arch="actcond",
        hidden_size=128,
        mask_inert_suit=False,
        description="ActCond h=128 without inert suit masking (--mask-inert-suit false)",
    ),
)


def param_count_3p(arm: Arm3P) -> int:
    ag = Agent(
        observation_dim(3),
        nvec_for(RULES_3P),
        hidden=arm.hidden_size,
        activation="silu",
        arch=arm.arch,
        num_players=3,
    )
    return int(sum(p.numel() for p in ag.parameters()))


def build_train_cmd_3p(
    arm: Arm3P,
    *,
    seed: int,
    total_timesteps: int,
    run_dir: Path,
    cuda: bool = True,
) -> list[str]:
    exp_name = f"{arm.arm_id}_{total_timesteps // 1000}k"
    return [
        sys.executable,
        "-u",
        "-m",
        "seven523.train",
        "--exp-name",
        exp_name,
        "--run-dir",
        str(run_dir),
        "--num-players",
        "3",
        "--seed",
        str(seed),
        "--total-timesteps",
        str(total_timesteps),
        "--num-envs",
        "32",
        "--num-steps",
        "64",
        "--num-minibatches",
        "4",
        "--update-epochs",
        "4",
        "--learning-rate",
        "0.0005",
        "--lr-schedule",
        "cosine",
        "--lr-floor",
        "2e-05",
        "--clip-coef",
        "0.1",
        "--ent-coef",
        "0.01",
        "--vf-coef",
        "0.5",
        "--reward-shaping",
        "arcsin",
        "--arcsin-mix",
        "0.5",
        "--win-jump",
        "1.0",
        "--activation",
        "silu",
        "--arch",
        arm.arch,
        "--hidden-size",
        str(arm.hidden_size),
        "--mask-inert-suit",
        "true" if arm.mask_inert_suit else "false",
        "--opponent",
        "league",
        "--league-slots",
        "6",
        "--league-snapshot-every",
        "15",
        "--league-latest-frac",
        "0.5",
        "--league-random-frac",
        "0.05",
        "--league-pfsp",
        "true",
        "--eval-interval",
        "0",
        "--log-interval",
        "50",
        "--tensorboard",
        "false",
        "--cuda",
        "true" if cuda else "false",
    ]


def find_ckpt_3p(
    run_dir: Path, arm_id: str, total_timesteps: int, seed: int
) -> Path | None:
    prefix = f"{arm_id}_{total_timesteps // 1000}k__{seed}__"
    if not run_dir.is_dir():
        return None
    matches = sorted(
        (p for p in run_dir.iterdir() if p.is_dir() and p.name.startswith(prefix)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for m in matches:
        ckpt = m / "agent.pt"
        if ckpt.is_file():
            return ckpt
    return None


def read_telemetry_3p(run_folder: Path) -> dict[str, float]:
    path = run_folder / "metrics.csv"
    if not path.is_file():
        return {}
    rows = list(csv.DictReader(path.open("r", encoding="utf-8")))
    if not rows:
        return {}
    tail = rows[-20:]
    out: dict[str, float] = {}
    for k in ("entropy", "ent_tpl", "ent_suit", "explained_variance", "sps"):
        vals = [float(r[k]) for r in tail if r.get(k) not in ("", None)]
        if vals:
            out[k] = sum(vals) / len(vals)
    for k in ("clipfrac", "spurious_inert_clipfrac", "suit_active_frac"):
        vals = [float(r[k]) for r in rows if r.get(k) not in ("", None)]
        if vals:
            out[f"mean_{k}"] = sum(vals) / len(vals)
    return out


def eval_3p_seed(
    ckpts: dict[str, Path],
    *,
    train_seed: int,
    deals: int = 200,
    eval_seed: int = 9000,
    bootstrap: int = 2000,
) -> dict[str, Any]:
    """Seat-rotated 3-player CRN evaluation: all 6 seat permutations per deal."""
    arm_ids = [a.arm_id for a in E4_ARMS]
    policies: dict[str, NeuralPolicy] = {}
    for aid in arm_ids:
        ag, _ = load_agent(ckpts[aid], device="cpu")
        policies[aid] = NeuralPolicy(ag, RULES_3P, device="cpu", sample=False)

    perms = list(itertools.permutations(arm_ids))  # 6 permutations
    games: list[PlayedGame] = []
    # Per-deal cluster aggregates for bootstrap
    deal_scores: dict[str, list[float]] = {aid: [] for aid in arm_ids}
    deal_wins: dict[str, list[float]] = {aid: [] for aid in arm_ids}
    # Direct pairwise score/win advantage within the exact same 3-player games
    pair_diff: dict[str, list[float]] = {
        "ours_vs_no_actcond": [],
        "ours_vs_no_suitmask": [],
    }
    pair_win: dict[str, list[float]] = {
        "ours_vs_no_actcond": [],
        "ours_vs_no_suitmask": [],
    }

    for d_idx in range(deals):
        deal_seed = eval_seed * 1000 + train_seed * 10000 + d_idx
        acc_sc = {aid: 0.0 for aid in arm_ids}
        acc_win = {aid: 0.0 for aid in arm_ids}
        acc_pdiff_a1 = 0.0
        acc_pdiff_a3 = 0.0
        acc_pwin_a1 = 0.0
        acc_pwin_a3 = 0.0
        for perm in perms:
            pol_list = [policies[aid] for aid in perm]
            final = Match(RULES_3P, pol_list, rng=random.Random(deal_seed)).run_to_end()
            games.append(PlayedGame(seed=deal_seed, seats=perm, scores=final.scores))
            by_aid = {aid: final.scores[i] for i, aid in enumerate(perm)}
            for i, aid in enumerate(perm):
                acc_sc[aid] += final.scores[i]
                oc = seat_outcome(final.scores, i)
                acc_win[aid] += 1.0 if oc > 0 else (0.5 if oc == 0 else 0.0)
            s_ours = by_aid["ours_3p"]
            s_a1 = by_aid["no_actcond_3p"]
            s_a3 = by_aid["no_suitmask_3p"]
            acc_pdiff_a1 += s_ours - s_a1
            acc_pdiff_a3 += s_ours - s_a3
            acc_pwin_a1 += 1.0 if s_ours > s_a1 else (0.5 if s_ours == s_a1 else 0.0)
            acc_pwin_a3 += 1.0 if s_ours > s_a3 else (0.5 if s_ours == s_a3 else 0.0)
        for aid in arm_ids:
            deal_scores[aid].append(acc_sc[aid] / 6.0)
            deal_wins[aid].append(acc_win[aid] / 6.0)
        pair_diff["ours_vs_no_actcond"].append(acc_pdiff_a1 / 6.0)
        pair_diff["ours_vs_no_suitmask"].append(acc_pdiff_a3 / 6.0)
        pair_win["ours_vs_no_actcond"].append(acc_pwin_a1 / 6.0)
        pair_win["ours_vs_no_suitmask"].append(acc_pwin_a3 / 6.0)

    # Joint 3-player probit-MLE anchored at ours_3p = 0.0
    fit = fit_mle(games, anchors={"ours_3p": 0.0}, config=MleConfig())

    rng = np.random.default_rng(eval_seed + train_seed)

    def _boot_ci(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        idx = rng.integers(0, len(arr), size=(bootstrap, len(arr)))
        means = arr[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        return {
            "mean": float(arr.mean()),
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "se": float(means.std(ddof=1)),
        }

    # Pairwise logistic Elo implied by head-to-head ordering inside the 3p games
    def _pair_elo(win_vals: list[float]) -> dict[str, float]:
        arr = np.asarray(win_vals, dtype=np.float64)
        idx = rng.integers(0, len(arr), size=(bootstrap, len(arr)))
        wrs = np.clip(arr[idx].mean(axis=1), 1e-4, 1.0 - 1e-4)
        elos = 400.0 * np.log10(wrs / (1.0 - wrs))
        w_m = float(np.clip(arr.mean(), 1e-4, 1.0 - 1e-4))
        e_m = 400.0 * math.log10(w_m / (1.0 - w_m))
        lo, hi = np.percentile(elos, [2.5, 97.5])
        return {
            "elo": float(e_m),
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "se": float(elos.std(ddof=1)),
            "winrate": float(arr.mean()),
        }

    return {
        "train_seed": train_seed,
        "deals": deals,
        "games": len(games),
        "mle_converged": bool(fit.converged),
        "mle_mu_vs_ours": {
            aid: {
                "mu": float(fit.ratings[aid].mu),
                "sigma": float(fit.ratings[aid].sigma),
            }
            for aid in arm_ids
        },
        "mean_score": {aid: _boot_ci(deal_scores[aid]) for aid in arm_ids},
        "first_place_rate": {aid: _boot_ci(deal_wins[aid]) for aid in arm_ids},
        "pairwise_score_diff": {
            k: _boot_ci(v) for k, v in pair_diff.items()
        },
        "pairwise_elo": {k: _pair_elo(v) for k, v in pair_win.items()},
    }


def format_report_3p(doc: dict[str, Any]) -> str:
    lines = [
        "# Experiment E4: 3-Player `7g523` Boundary-Condition Generalization Study",
        "",
        f"- Rules: `num_players=3`, `rules_id={doc['meta']['rules_id']}` (rev {doc['meta']['rules_revision']}), `obs_dim=182`",
        f"- Budget: `{doc['meta']['total_timesteps']:,}` steps/run × seeds `{doc['meta']['seeds']}` (Python `FastVecEnv`, league self-play)",
        f"- Eval: `{doc['meta']['deals']}` deals × `6` seat permutations = `{doc['meta']['deals'] * 6}` 3-player games per training seed",
        "",
        "## 1. Combined 3-Player Strength (`ours_3p` Advantage Over Ablated Arms)",
        "",
        "| Comparison | k (seeds) | Pairwise $\\Delta$ Elo (95% CI) | Pairwise Win Rate | Mean Score Diff (pts) | Joint 3p Probit $\\Delta\\mu$ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label, ab_id in (
        ("ours_vs_no_actcond", "`ours_3p` vs. `no_actcond_3p` (`deep_lnres h=222`)", "no_actcond_3p"),
        ("ours_vs_no_suitmask", "`ours_3p` vs. `no_suitmask_3p` (`mask_inert_suit=False`)", "no_suitmask_3p"),
    ):
        c = doc["combined"][key]
        lines.append(
            f"| {label} | {c['k']} | **{c['elo_mean']:+.1f} [{c['elo_ci'][0]:+.1f}, {c['elo_ci'][1]:+.1f}]** | "
            f"{100.0 * c['winrate_mean']:.1f}% | {c['score_diff_mean']:+.2f} | "
            f"{-c['probit_mu_ab_mean']:+.1f} (per-seed: {', '.join(f'{x:+.1f}' for x in c['per_seed_elo'])}) |"
        )

    lines.extend(
        [
            "",
            "## 2. 3-Player Mechanism Telemetry (Mean Across Seeds)",
            "",
            "| Arm | Params | `entropy` | `ent_tpl` | `ent_suit` | `suit_active` | Mean Clip | **Spurious Inert Clip** | Critic EV |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in doc["arms"]:
        aid = arm["arm_id"]
        tlist = [t for t in doc["telemetry"].get(aid, []) if t]

        def _m(k: str, fmt: str = ".3f") -> str:
            vs = [x[k] for x in tlist if k in x]
            return f"{sum(vs)/len(vs):{fmt}}" if vs else "—"

        lines.append(
            f"| `{aid}` | {arm['param_count']:,} | {_m('entropy')} | {_m('ent_tpl')} | "
            f"{_m('ent_suit')} | {_m('mean_suit_active_frac', '.4f')} | "
            f"{_m('mean_clipfrac', '.4f')} | **{_m('mean_spurious_inert_clipfrac', '.4f')}** | "
            f"{_m('explained_variance')} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=str, default="1,2,3")
    p.add_argument("--total-timesteps", type=int, default=500_000)
    p.add_argument("--deals", type=int, default=200)
    p.add_argument("--slots", type=int, default=2)
    p.add_argument("--run-dir", type=Path, default=Path("runs/paper_e4_3p"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/paper/e4_3p"))
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-cuda", action="store_true")
    args = p.parse_args(argv)

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # 1. Train missing 3p runs across `--slots` concurrent workers
    jobs: list[tuple[Arm3P, int]] = []
    for s in seeds:
        for arm in E4_ARMS:
            ckpt = find_ckpt_3p(args.run_dir, arm.arm_id, args.total_timesteps, s)
            if ckpt is not None and not args.force:
                print(f"[skip] {arm.arm_id} s{s}: {ckpt}", flush=True)
            else:
                jobs.append((arm, s))

    if jobs:
        slot_q: queue.Queue[int] = queue.Queue()
        for i in range(max(1, args.slots)):
            slot_q.put(i)

        def _run_job(item: tuple[Arm3P, int]) -> None:
            arm, s = item
            slot = slot_q.get()
            try:
                cmd = build_train_cmd_3p(
                    arm,
                    seed=s,
                    total_timesteps=args.total_timesteps,
                    run_dir=args.run_dir,
                    cuda=not args.no_cuda,
                )
                env = dict(os.environ)
                env["OMP_NUM_THREADS"] = "2"
                env["MKL_NUM_THREADS"] = "2"
                log_path = log_dir / f"{arm.arm_id}_s{s}.log"
                print(f"[train-3p] {arm.arm_id} s{s} (slot {slot})", flush=True)
                t0 = time.perf_counter()
                with log_path.open("w", encoding="utf-8") as fh:
                    subprocess.run(
                        cmd, check=True, env=env, stdout=fh, stderr=subprocess.STDOUT
                    )
                print(
                    f"[done-3p]  {arm.arm_id} s{s} in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
            finally:
                slot_q.put(slot)

        with ThreadPoolExecutor(max_workers=max(1, args.slots)) as pool:
            futs = [pool.submit(_run_job, j) for j in jobs]
            for fut in futs:
                fut.result()

    # 2. Seat-rotated 3-player CRN evaluation per training seed
    per_seed = []
    telemetry: dict[str, list[dict[str, float]]] = {a.arm_id: [] for a in E4_ARMS}
    for s in seeds:
        ckpts: dict[str, Path] = {}
        for arm in E4_ARMS:
            c = find_ckpt_3p(args.run_dir, arm.arm_id, args.total_timesteps, s)
            assert c is not None, f"Missing 3p checkpoint for {arm.arm_id} s{s}"
            ckpts[arm.arm_id] = c
            telemetry[arm.arm_id].append(read_telemetry_3p(c.parent))
        print(f"[eval-3p] seed {s}: {args.deals} deals x 6 permutations", flush=True)
        per_seed.append(eval_3p_seed(ckpts, train_seed=s, deals=args.deals))

    # 3. Combine across training seeds using conservative max(boot_SE, seed_SD)/sqrt(k)
    combined: dict[str, Any] = {}
    for key, ab_id in (
        ("ours_vs_no_actcond", "no_actcond_3p"),
        ("ours_vs_no_suitmask", "no_suitmask_3p"),
    ):
        elos = [r["pairwise_elo"][key]["elo"] for r in per_seed]
        boot_ses = [r["pairwise_elo"][key]["se"] for r in per_seed]
        wrs = [r["pairwise_elo"][key]["winrate"] for r in per_seed]
        sdiffs = [r["pairwise_score_diff"][key]["mean"] for r in per_seed]
        mus = [r["mle_mu_vs_ours"][ab_id]["mu"] for r in per_seed]
        k = len(elos)
        elo_mean = float(np.mean(elos))
        rms_boot = math.sqrt(sum(se * se for se in boot_ses) / k)
        seed_sd = float(np.std(elos, ddof=1)) if k > 1 else 0.0
        se_comb = max(rms_boot, seed_sd) / math.sqrt(k)
        combined[key] = {
            "k": k,
            "elo_mean": elo_mean,
            "elo_ci": [elo_mean - 1.96 * se_comb, elo_mean + 1.96 * se_comb],
            "elo_se": se_comb,
            "seed_sd": seed_sd,
            "winrate_mean": float(np.mean(wrs)),
            "score_diff_mean": float(np.mean(sdiffs)),
            "probit_mu_ab_mean": float(np.mean(mus)),
            "per_seed_elo": elos,
        }

    doc = {
        "meta": {
            "rules_revision": RULES_REVISION,
            "rules_id": rules_id(RULES_3P),
            "obs_version": OBS_VERSION,
            "total_timesteps": args.total_timesteps,
            "seeds": seeds,
            "deals": args.deals,
        },
        "arms": [{**asdict(a), "param_count": param_count_3p(a)} for a in E4_ARMS],
        "telemetry": telemetry,
        "per_seed": per_seed,
        "combined": combined,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf-8"
    )
    report_md = format_report_3p(doc)
    (args.out_dir / "REPORT.md").write_text(report_md, encoding="utf-8")
    print(report_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
