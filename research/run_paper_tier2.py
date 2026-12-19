"""Tier-2 orthogonal ablation runner and aggregator for ICML reviewer controls.

Covers the 4 targeted 20M control arms registered in ``run_paper_ablations.py``:
  - ``C1_flat_no_suitmask``: completes 2x2 factorial {flat, actcond} x {no_mask, mask}
  - ``C2_ratio_mask_only``: isolates PPO ratio masking from inert entropy masking
  - ``C3_combo_only_no_res``: isolates static combo embeddings from post-play residual lookahead
  - ``C4_legal_lambda1``: isolates ``gae_lambda=1.0`` from privileged oracle critic in ``B2``

Training is intended for multi-GPU cloud execution (see ``research/cloud_run_tier2.sh``);
paired H2H evaluation and factorial aggregation run locally on CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from seven523.duel import combine_duel_seeds

from research.run_paper_ablations import (
    ALL_ARMS,
    E2_ARMS,
    TIER2_ARM_ORDER,
    TIER2_ARMS,
    build_h2h_command,
    build_manifest,
    find_run_checkpoint,
    flatten_h2h_for_train_seed_combine,
    format_dry_run,
    read_metrics_summary,
    run_train_stage,
)

# Exact two-sided 95% Student-t critical values for df = 1..10 (seed counts 2..11).
_T_CRIT_95: dict[int, float] = {
    1: 12.706204736432095,
    2: 4.302652729696142,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
}

# Bridge duels (left_id, right_id, label) isolating each causal mechanism.
TIER2_BRIDGE_DUELS: tuple[tuple[str, str, str], ...] = (
    ("C1_flat_no_suitmask", "A1_no_actcond", "SuitMask effect on flat trunk (C1 vs. A1)"),
    ("C1_flat_no_suitmask", "A3_no_suitmask", "ActCond effect without SuitMask (C1 vs. A3)"),
    ("C2_ratio_mask_only", "A3_no_suitmask", "Pure PPO ratio masking (C2 vs. A3)"),
    ("C3_combo_only_no_res", "A1_no_actcond", "Static combo embedding vs flat (C3 vs. A1)"),
    ("C4_legal_lambda1", "A4_no_belief", "GAE lambda=1.0 without oracle (C4 vs. A4)"),
    ("B2_oracle_critic", "C4_legal_lambda1", "Pure privileged critic at lambda=1 (B2 vs. C4)"),
    ("C5_oracle_lambda095", "A4_no_belief", "Pure privileged critic at lambda=0.95 (C5 vs. A4)"),
    ("B2_oracle_critic", "C5_oracle_lambda095", "GAE lambda=1.0 vs 0.95 on oracle critic (B2 vs. C5)"),
    ("C6_raw_hand_move_res", "C3_combo_only_no_res", "Raw hand+move dyn_proj vs static combo (C6 vs. C3)"),
    ("C6_raw_hand_move_res", "A1_no_actcond", "Raw hand+move shared scorer vs flat (C6 vs. A1)"),
    ("C7_canonical_quotient", "A3_no_suitmask", "Canonical quotient PPO vs unmasked (C7 vs. A3)"),
)


def student_t_95_ci(values: list[float]) -> dict[str, float]:
    """Compute sample mean, sample SD, SE, and two-sided Student-t 95% CI."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean = sum(values) / n
    if n == 1:
        return {
            "n": 1,
            "mean": mean,
            "sd": 0.0,
            "se": 0.0,
            "ci_low": mean,
            "ci_high": mean,
        }
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    t_crit = _T_CRIT_95.get(n - 1, 1.959963984540054)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "t_crit": t_crit,
        "ci_low": mean - t_crit * se,
        "ci_high": mean + t_crit * se,
    }


def compute_factorial_2x2(
    *,
    c1_vs_f1: list[float],
    a1_vs_f1: list[float],
    a3_vs_f1: list[float],
) -> dict[str, Any]:
    """Compute 2x2 factorial {flat, actcond} x {no_mask, mask} effects relative to F1."""
    n = min(len(c1_vs_f1), len(a1_vs_f1), len(a3_vs_f1))
    main_actcond: list[float] = []
    main_suitmask: list[float] = []
    interaction: list[float] = []
    for i in range(n):
        y_00 = c1_vs_f1[i]  # (flat, no_mask) - F1
        y_01 = a1_vs_f1[i]  # (flat, mask) - F1
        y_10 = a3_vs_f1[i]  # (actcond, no_mask) - F1
        y_11 = 0.0          # (actcond, mask) - F1
        main_actcond.append(0.5 * ((y_11 - y_01) + (y_10 - y_00)))
        main_suitmask.append(0.5 * ((y_11 - y_10) + (y_01 - y_00)))
        interaction.append((y_11 - y_10) - (y_01 - y_00))
    res_act = student_t_95_ci(main_actcond)
    res_act["per_seed"] = [float(v) for v in main_actcond]
    res_suit = student_t_95_ci(main_suitmask)
    res_suit["per_seed"] = [float(v) for v in main_suitmask]
    res_inter = student_t_95_ci(interaction)
    res_inter["per_seed"] = [float(v) for v in interaction]
    return {
        "cells_vs_f1": {
            "flat_no_mask_C1": student_t_95_ci(c1_vs_f1[:n]),
            "flat_mask_A1": student_t_95_ci(a1_vs_f1[:n]),
            "actcond_no_mask_A3": student_t_95_ci(a3_vs_f1[:n]),
            "actcond_mask_F1": student_t_95_ci([0.0] * n),
        },
        "main_effect_actcond": res_act,
        "main_effect_suitmask": res_suit,
        "interaction_actcond_x_suitmask": res_inter,
    }


def compute_ctde_2x2(
    *,
    a4_vs_f1: list[float],
    c4_vs_f1: list[float],
    c5_vs_f1: list[float],
    b2_vs_f1: list[float],
) -> dict[str, Any]:
    """Compute 2x2 CTDE factorial {obs, oracle} x {lambda=0.95, lambda=1.0} (belief=0)."""
    n = min(len(a4_vs_f1), len(c4_vs_f1), len(c5_vs_f1), len(b2_vs_f1))
    main_oracle: list[float] = []
    main_lambda1: list[float] = []
    interaction: list[float] = []
    for i in range(n):
        y_00 = a4_vs_f1[i]  # (obs, 0.95) - F1
        y_01 = c4_vs_f1[i]  # (obs, 1.0) - F1
        y_10 = c5_vs_f1[i]  # (oracle, 0.95) - F1
        y_11 = b2_vs_f1[i]  # (oracle, 1.0) - F1
        main_oracle.append(0.5 * ((y_10 - y_00) + (y_11 - y_01)))
        main_lambda1.append(0.5 * ((y_01 - y_00) + (y_11 - y_10)))
        interaction.append((y_11 - y_10) - (y_01 - y_00))
    res_or = student_t_95_ci(main_oracle)
    res_or["per_seed"] = [float(v) for v in main_oracle]
    res_lam = student_t_95_ci(main_lambda1)
    res_lam["per_seed"] = [float(v) for v in main_lambda1]
    res_inter = student_t_95_ci(interaction)
    res_inter["per_seed"] = [float(v) for v in interaction]
    return {
        "cells_vs_f1": {
            "obs_095_A4": student_t_95_ci(a4_vs_f1[:n]),
            "obs_100_C4": student_t_95_ci(c4_vs_f1[:n]),
            "oracle_095_C5": student_t_95_ci(c5_vs_f1[:n]),
            "oracle_100_B2": student_t_95_ci(b2_vs_f1[:n]),
        },
        "main_effect_oracle": res_or,
        "main_effect_lambda1": res_lam,
        "interaction_oracle_x_lambda1": res_inter,
    }


def _find_ckpt(
    arm_id: str,
    seed: int,
    steps: int,
    run_dir: Path,
    baseline_run_dir: Path,
) -> Path | None:
    ckpt = find_run_checkpoint(run_dir, arm_id, steps, seed)
    if ckpt is not None:
        return ckpt
    if baseline_run_dir != run_dir:
        return find_run_checkpoint(baseline_run_dir, arm_id, steps, seed)
    return None


def _run_or_load_duel(
    left_id: str,
    right_id: str,
    *,
    seeds: list[int],
    steps: int,
    run_dir: Path,
    baseline_run_dir: Path,
    h2h_dir: Path,
    deal_seeds: str,
    pairs: int,
    eval_workers: int,
    force: bool,
) -> dict[str, Any]:
    per_seed_raw: list[dict[str, Any]] = []
    per_seed_flat: list[dict[str, Any]] = []
    eval_env = dict(os.environ)
    eval_env["CUDA_VISIBLE_DEVICES"] = ""
    eval_env.setdefault("OMP_NUM_THREADS", "1")

    for seed in seeds:
        left_ckpt = _find_ckpt(left_id, seed, steps, run_dir, baseline_run_dir)
        right_ckpt = _find_ckpt(right_id, seed, steps, run_dir, baseline_run_dir)
        if left_ckpt is None or right_ckpt is None:
            raise FileNotFoundError(
                f"Missing checkpoint for {left_id} vs {right_id} seed={seed}: "
                f"left={left_ckpt}, right={right_ckpt}"
            )
        duel_json = h2h_dir / f"{left_id}_vs_{right_id}_s{seed}.json"
        games_out = h2h_dir / f"{left_id}_vs_{right_id}_s{seed}_games.jsonl"
        if duel_json.is_file() and not force:
            raw = json.loads(duel_json.read_text(encoding="utf-8"))
        else:
            cmd = build_h2h_command(
                left_id,
                left_ckpt,
                right_id,
                right_ckpt,
                deal_seeds=deal_seeds,
                pairs=pairs,
                workers=eval_workers,
                games_out=games_out,
            )
            proc = subprocess.run(
                cmd, capture_output=True, text=True, check=False, env=eval_env
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"head_to_head failed for {left_id} vs {right_id} seed={seed}: "
                    f"{proc.stderr}"
                )
            raw = json.loads(proc.stdout)
            duel_json.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        per_seed_raw.append(raw)
        flat = flatten_h2h_for_train_seed_combine(raw)
        flat["left_id"] = left_id
        flat["right_id"] = right_id
        per_seed_flat.append(flat)
        print(
            f"[Tier-2 H2H] {left_id} vs {right_id} s{seed}: "
            f"{per_seed_flat[-1]['elo_diff']:+.1f} Elo",
            flush=True,
        )

    combined = combine_duel_seeds(per_seed_flat)
    seed_elos = [float(d["elo_diff"]) for d in per_seed_flat]
    return {
        "left_id": left_id,
        "right_id": right_id,
        "per_seed": per_seed_raw,
        "per_seed_elo_diff": seed_elos,
        "combined_bootstrap": combined,
        "student_t_95": student_t_95_ci(seed_elos),
    }


def _load_e2_vs_f1(
    e2_summary_path: Path,
    arm_id: str,
    *,
    seeds: list[int],
    steps: int,
    run_dir: Path,
    baseline_run_dir: Path,
    h2h_dir: Path,
    deal_seeds: str,
    pairs: int,
    eval_workers: int,
    force: bool,
) -> list[float]:
    if e2_summary_path.is_file():
        doc = json.loads(e2_summary_path.read_text(encoding="utf-8"))
        comp = doc.get("comparisons", {}).get(f"{arm_id}_vs_F1_full")
        if isinstance(comp, dict) and "per_seed" in comp:
            vals = [
                float(flatten_h2h_for_train_seed_combine(entry)["elo_diff"])
                for entry in comp["per_seed"]
            ]
            if len(vals) >= len(seeds):
                return vals[: len(seeds)]
        duels = doc.get("duels_vs_f1", {})
        if arm_id in duels and "per_seed" in duels[arm_id]:
            vals = [
                float(flatten_h2h_for_train_seed_combine(entry)["elo_diff"])
                for entry in duels[arm_id]["per_seed"]
            ]
            if len(vals) >= len(seeds):
                return vals[: len(seeds)]
    res = _run_or_load_duel(
        arm_id,
        "F1_full",
        seeds=seeds,
        steps=steps,
        run_dir=run_dir,
        baseline_run_dir=baseline_run_dir,
        h2h_dir=h2h_dir,
        deal_seeds=deal_seeds,
        pairs=pairs,
        eval_workers=eval_workers,
        force=force,
    )
    return res["per_seed_elo_diff"]


def run_tier2_eval(
    *,
    arm_ids: list[str],
    seeds: list[int],
    steps: int,
    run_dir: Path,
    baseline_run_dir: Path,
    out_dir: Path,
    e2_summary_path: Path,
    deal_seeds: str,
    pairs: int,
    eval_workers: int,
    force: bool,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h2h_dir = out_dir / "h2h"
    h2h_dir.mkdir(parents=True, exist_ok=True)

    duels_vs_f1: dict[str, Any] = {}
    telemetry: dict[str, Any] = {}
    for arm_id in arm_ids:
        duels_vs_f1[arm_id] = _run_or_load_duel(
            arm_id,
            "F1_full",
            seeds=seeds,
            steps=steps,
            run_dir=run_dir,
            baseline_run_dir=baseline_run_dir,
            h2h_dir=h2h_dir,
            deal_seeds=deal_seeds,
            pairs=pairs,
            eval_workers=eval_workers,
            force=force,
        )
        per_seed_tel: list[dict[str, float]] = []
        for s in seeds:
            ckpt = _find_ckpt(arm_id, s, steps, run_dir, baseline_run_dir)
            if ckpt is not None:
                per_seed_tel.append(read_metrics_summary(ckpt.parent))
        telemetry[arm_id] = per_seed_tel

    from research.run_paper_ablations import TIER2_ARMS as _T2_ARMS

    arm_set = set(arm_ids)
    bridge_duels: dict[str, Any] = {}
    for left_id, right_id, label in TIER2_BRIDGE_DUELS:
        if (left_id in _T2_ARMS and left_id not in arm_set) or (
            right_id in _T2_ARMS and right_id not in arm_set
        ):
            continue
        key = f"{left_id}__vs__{right_id}"
        res = _run_or_load_duel(
            left_id,
            right_id,
            seeds=seeds,
            steps=steps,
            run_dir=run_dir,
            baseline_run_dir=baseline_run_dir,
            h2h_dir=h2h_dir,
            deal_seeds=deal_seeds,
            pairs=pairs,
            eval_workers=eval_workers,
            force=force,
        )
        res["label"] = label
        bridge_duels[key] = res

    factorial: dict[str, Any] | None = None
    if "C1_flat_no_suitmask" in duels_vs_f1:
        c1_elos = duels_vs_f1["C1_flat_no_suitmask"]["per_seed_elo_diff"]
        a1_elos = _load_e2_vs_f1(
            e2_summary_path,
            "A1_no_actcond",
            seeds=seeds,
            steps=steps,
            run_dir=run_dir,
            baseline_run_dir=baseline_run_dir,
            h2h_dir=h2h_dir,
            deal_seeds=deal_seeds,
            pairs=pairs,
            eval_workers=eval_workers,
            force=force,
        )
        a3_elos = _load_e2_vs_f1(
            e2_summary_path,
            "A3_no_suitmask",
            seeds=seeds,
            steps=steps,
            run_dir=run_dir,
            baseline_run_dir=baseline_run_dir,
            h2h_dir=h2h_dir,
            deal_seeds=deal_seeds,
            pairs=pairs,
            eval_workers=eval_workers,
            force=force,
        )
        factorial = compute_factorial_2x2(
            c1_vs_f1=c1_elos,
            a1_vs_f1=a1_elos,
            a3_vs_f1=a3_elos,
        )

    ctde_factorial: dict[str, Any] | None = None
    if "C4_legal_lambda1" in duels_vs_f1 and "C5_oracle_lambda095" in duels_vs_f1:
        a4_elos = _load_e2_vs_f1(
            e2_summary_path,
            "A4_no_belief",
            seeds=seeds,
            steps=steps,
            run_dir=run_dir,
            baseline_run_dir=baseline_run_dir,
            h2h_dir=h2h_dir,
            deal_seeds=deal_seeds,
            pairs=pairs,
            eval_workers=eval_workers,
            force=force,
        )
        b2_elos = _load_e2_vs_f1(
            e2_summary_path,
            "B2_oracle_critic",
            seeds=seeds,
            steps=steps,
            run_dir=run_dir,
            baseline_run_dir=baseline_run_dir,
            h2h_dir=h2h_dir,
            deal_seeds=deal_seeds,
            pairs=pairs,
            eval_workers=eval_workers,
            force=force,
        )
        ctde_factorial = compute_ctde_2x2(
            a4_vs_f1=a4_elos,
            c4_vs_f1=duels_vs_f1["C4_legal_lambda1"]["per_seed_elo_diff"],
            c5_vs_f1=duels_vs_f1["C5_oracle_lambda095"]["per_seed_elo_diff"],
            b2_vs_f1=b2_elos,
        )

    summary = {
        "arms": arm_ids,
        "seeds": seeds,
        "total_timesteps": steps,
        "duels_vs_f1": duels_vs_f1,
        "bridge_duels": bridge_duels,
        "factorial_2x2": factorial,
        "ctde_2x2": ctde_factorial,
        "telemetry": telemetry,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(
        format_summary_markdown(summary), encoding="utf-8"
    )
    return summary


def format_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Tier-2 Orthogonal Control Summary",
        "",
        "## 1. Tier-2 Arms vs F1_full (Paired H2H, Student-t 95% CI, df=2)",
        "| Arm | Seed Elos | Mean Elo vs F1 | SD | 95% Student-t CI |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for arm_id, d in summary.get("duels_vs_f1", {}).items():
        st = d["student_t_95"]
        seeds_str = ", ".join(f"{x:+.1f}" for x in d["per_seed_elo_diff"])
        lines.append(
            f"| `{arm_id}` | {seeds_str} | {st['mean']:+.1f} | {st['sd']:.1f} | "
            f"[{st['ci_low']:+.1f}, {st['ci_high']:+.1f}] |"
        )
    lines.extend(
        [
            "",
            "## 2. Orthogonal Bridge Duels",
            "| Contrast | Seed Elos | Mean Elo | SD | 95% Student-t CI |",
            "| --- | --- | ---: | ---: | --- |",
        ]
    )
    for d in summary.get("bridge_duels", {}).values():
        st = d["student_t_95"]
        seeds_str = ", ".join(f"{x:+.1f}" for x in d["per_seed_elo_diff"])
        lines.append(
            f"| {d.get('label', d['left_id'] + ' vs ' + d['right_id'])} | {seeds_str} | "
            f"{st['mean']:+.1f} | {st['sd']:.1f} | [{st['ci_low']:+.1f}, {st['ci_high']:+.1f}] |"
        )
    fac = summary.get("factorial_2x2")
    if fac:
        lines.extend(
            [
                "",
                "## 3. 2x2 Factorial ({Flat, ActCond} x {NoMask, Mask})",
                "| Term | Mean Elo | SD | 95% Student-t CI |",
                "| --- | ---: | ---: | --- |",
            ]
        )
        for name, key in [
            ("Main effect: ActCond", "main_effect_actcond"),
            ("Main effect: SuitMask", "main_effect_suitmask"),
            ("Interaction: ActCond x SuitMask", "interaction_actcond_x_suitmask"),
        ]:
            st = fac[key]
            lines.append(
                f"| {name} | {st['mean']:+.1f} | {st['sd']:.1f} | "
                f"[{st['ci_low']:+.1f}, {st['ci_high']:+.1f}] |"
            )
    ctde = summary.get("ctde_2x2")
    if ctde:
        lines.extend(
            [
                "",
                "## 4. 2x2 CTDE Factorial ({Obs, Oracle} x {lambda=0.95, lambda=1.0})",
                "| Term | Mean Elo | SD | 95% Student-t CI |",
                "| --- | ---: | ---: | --- |",
            ]
        )
        for name, key in [
            ("Main effect: Oracle critic", "main_effect_oracle"),
            ("Main effect: GAE lambda=1.0", "main_effect_lambda1"),
            ("Interaction: Oracle x lambda=1.0", "interaction_oracle_x_lambda1"),
        ]:
            st = ctde[key]
            lines.append(
                f"| {name} | {st['mean']:+.1f} | {st['sd']:.1f} | "
                f"[{st['ci_low']:+.1f}, {st['ci_high']:+.1f}] |"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tier-2 orthogonal control runner.")
    p.add_argument(
        "--stage",
        choices=("train", "eval", "all"),
        default="all",
        help="Run cloud training, local H2H evaluation, or both.",
    )
    p.add_argument(
        "--arms",
        default="tier2",
        help=f"'tier2' (default: {list(TIER2_ARM_ORDER)}) or comma-separated IDs from {list(ALL_ARMS.keys())}",
    )
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--total-timesteps", type=int, default=20_000_000)
    p.add_argument("--run-dir", type=Path, default=Path("runs/paper_e2"))
    p.add_argument(
        "--baseline-run-dir",
        type=Path,
        default=None,
        help="Optional fallback directory holding E2 baselines (F1, A1, A3, A4, B2) if --run-dir only holds Tier-2.",
    )
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/paper/tier2"))
    p.add_argument(
        "--e2-summary",
        type=Path,
        default=Path("artifacts/paper/e2_ablations/summary.json"),
        help="Optional E2 summary.json to reuse A1/A3 vs F1 seed Elos in the 2x2 factorial.",
    )
    p.add_argument("--gpus", default="0")
    p.add_argument("--slots-per-gpu", type=int, default=1)
    p.add_argument("--no-cuda", action="store_true")
    p.add_argument("--deal-seeds", default="0,1,2")
    p.add_argument("--pairs", type=int, default=400)
    p.add_argument("--eval-workers", type=int, default=4)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.arms.strip().lower() == "tier2":
        arm_ids = list(TIER2_ARM_ORDER)
    else:
        arm_ids = [x.strip() for x in args.arms.split(",") if x.strip()]
    unknown = [a for a in arm_ids if a not in ALL_ARMS]
    if unknown:
        raise SystemExit(f"Unknown arm IDs: {unknown}; valid: {list(ALL_ARMS.keys())}")
    arms = [ALL_ARMS[a] for a in arm_ids]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    gpus = [x.strip() for x in args.gpus.split(",") if x.strip()] or ["0"]
    baseline_run_dir = args.baseline_run_dir or args.run_dir

    manifest = build_manifest(
        arms,
        seeds=seeds,
        total_timesteps=args.total_timesteps,
        run_dir=args.run_dir,
        out_dir=args.out_dir,
        deal_seeds=args.deal_seeds,
        pairs=args.pairs,
        gpus=gpus,
        slots_per_gpu=args.slots_per_gpu,
        cuda=not args.no_cuda,
        eval_workers=args.eval_workers,
    )

    if args.dry_run:
        print(format_dry_run(manifest))
        print("\n=== Tier-2 Bridge Duels (per seed) ===")
        for left_id, right_id, label in TIER2_BRIDGE_DUELS:
            print(f"  {left_id} vs {right_id}: {label}")
        print(f"Baseline run dir: {baseline_run_dir}")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    if args.stage in ("train", "all"):
        run_train_stage(manifest, force=args.force)
    if args.stage in ("eval", "all"):
        run_tier2_eval(
            arm_ids=arm_ids,
            seeds=seeds,
            steps=args.total_timesteps,
            run_dir=args.run_dir,
            baseline_run_dir=baseline_run_dir,
            out_dir=args.out_dir,
            e2_summary_path=args.e2_summary,
            deal_seeds=args.deal_seeds,
            pairs=args.pairs,
            eval_workers=args.eval_workers,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
