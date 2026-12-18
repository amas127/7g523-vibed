"""Unified Anchored Probit-MLE Master Rating Ladder (`revision 3`, `Random = 0`).

Bridges the active `revision 3` (`rules_id = 2e36dbea44893696`) historical
calibration bank (`19,600` games), the `F1_full_20m` <-> `bres221_9M` /
`F1_actcond_h512_40m` paired H2H bridge (`14,400` games across 3 training seeds),
and the full E2 8-arm × 3-seed ablation bank (`50,400` games) onto one
drift-free `Random = 0.0` probit-MLE scale via `tools/refit_mle.py` (never
mutating `traces/study/manifest.json`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from seven523.duel import combine_duel_seeds
from seven523.rules import DEFAULT_RULES, RULES_REVISION, rules_id


EXPECTED_RULES_ID = rules_id(DEFAULT_RULES)  # "2e36dbea44893696"
E2_ARM_ORDER: tuple[str, ...] = (
    "F1_full",
    "A1_no_actcond",
    "A2_no_direct",
    "A3_no_suitmask",
    "A4_no_belief",
    "A5_no_pfsp",
    "B1_rnad",
    "B2_oracle_critic",
)
LADDER_MILESTONES: tuple[str, ...] = (
    "random",
    "lvl1",
    "lvl2",
    "lvl3",
    "lvl4",
    "bres221_9M",
    "F1_full_20m",
    "F1_actcond_h512_40m",
    "search_F1_actcond_h512_40m",
)
ANCHOR_SPECS: dict[str, str] = {
    "bres221_9M": "runs/bres/cont/selected/bres221_cont10m_9M.pt",
    "F1_actcond_h512_40m": "runs/innov_exp/F1_actcond_h512_40m__1__1797328958/agent.pt",
}


def find_f1_20m_ckpt(run_dir: Path, seed: int) -> Path:
    prefix = f"F1_full_20m__{seed}__"
    matches = sorted(
        (p for p in run_dir.iterdir() if p.is_dir() and p.name.startswith(prefix)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for m in matches:
        ckpt = m / "agent.pt"
        if ckpt.is_file():
            return ckpt
    raise FileNotFoundError(f"Missing F1_full 20M checkpoint for seed {seed} in {run_dir}")


def flatten_h2h_for_combine(
    raw: dict[str, Any], *, left_id_override: str | None = None
) -> dict[str, Any]:
    if "combined" not in raw:
        out = dict(raw)
        if left_id_override is not None:
            out["left_id"] = left_id_override
        return out
    comb = raw["combined"]
    return {
        "left_id": left_id_override or raw["left_id"],
        "right_id": raw["right_id"],
        "deals": int(raw["deals"]),
        "games": int(raw["games"]),
        "bootstrap": int(raw["bootstrap"]),
        "confidence": float(raw["confidence"]),
        "elo_diff": float(comb["elo_diff"]["mean"]),
        "elo_diff_ci": list(comb["elo_diff"]["ci"]),
        "winrate": float(comb["winrate"]["mean"]),
        "winrate_ci": list(comb["winrate"]["ci"]),
        "mean_score_diff": float(comb["mean_score_diff"]["mean"]),
        "mean_score_diff_ci": list(comb["mean_score_diff"]["ci"]),
        "deal_sign": dict(comb["deal_sign"]),
    }


def remap_jsonl_bank(
    src_paths: list[Path],
    dst_path: Path,
    id_map: dict[str, str] | None = None,
    *,
    expected_rules_id: str = EXPECTED_RULES_ID,
) -> int:
    """Validate `rules_id` on every row and optionally remap seat/subject/opponent IDs."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with dst_path.open("w", encoding="utf-8") as out_fh:
        for src in src_paths:
            if not src.is_file():
                raise FileNotFoundError(f"Missing game bank file: {src}")
            with src.open("r", encoding="utf-8") as in_fh:
                for line_no, raw_line in enumerate(in_fh, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    rid = row.get("rules_id")
                    if rid != expected_rules_id:
                        raise ValueError(
                            f"{src}:{line_no} has rules_id={rid!r}, expected {expected_rules_id!r}"
                        )
                    if id_map:
                        row["seats"] = [id_map.get(s, s) for s in row["seats"]]
                        if "subject" in row:
                            row["subject"] = id_map.get(row["subject"], row["subject"])
                        if "opponent" in row:
                            row["opponent"] = id_map.get(row["opponent"], row["opponent"])
                    out_fh.write(json.dumps(row, separators=(",", ":")) + "\n")
                    count += 1
    return count


def _run_bridge_duel(
    *,
    left_id: str,
    left_ckpt: Path,
    right_id: str,
    right_ckpt: Path,
    deal_seeds: str,
    pairs: int,
    json_out: Path,
    games_base: Path,
    force: bool,
) -> dict[str, Any]:
    seed_list = [int(x) for x in deal_seeds.split(",") if x.strip()]
    expected_games = [
        games_base.with_name(f"{games_base.stem}_seed{s}{games_base.suffix}")
        for s in seed_list
    ]
    if not force and json_out.is_file() and all(p.is_file() for p in expected_games):
        print(f"[skip] bridge {json_out.name}", flush=True)
        return json.loads(json_out.read_text(encoding="utf-8"))

    cmd = [
        sys.executable,
        "tools/head_to_head.py",
        "--left",
        f"{left_id}=ckpt:{left_ckpt}",
        "--right",
        f"{right_id}=ckpt:{right_ckpt}",
        "--seeds",
        deal_seeds,
        "--pairs",
        str(pairs),
        "--workers",
        "1",
        "--device",
        "cpu",
        "--games-out",
        str(games_base),
        "--json",
    ]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    print(f"[bridge] {left_id} vs {right_id} ({deal_seeds}, {pairs}p)...", flush=True)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def run_master_ladder(
    *,
    seeds: list[int],
    deal_seeds: str,
    pairs: int,
    workers: int,
    bootstrap: int,
    e2_run_dir: Path,
    e2_h2h_dir: Path,
    manifest_path: Path,
    out_dir: Path,
    force: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    bridge_dir = out_dir / "bridge"
    banks_dir = out_dir / "banks"
    bridge_dir.mkdir(parents=True, exist_ok=True)
    banks_dir.mkdir(parents=True, exist_ok=True)

    f1_ckpts = {s: find_f1_20m_ckpt(e2_run_dir, s) for s in seeds}
    anchor_ckpts = {aid: Path(spec) for aid, spec in ANCHOR_SPECS.items()}

    # 1. Run 6 paired seat-swapped CRN bridge duels (3 F1_20m seeds x 2 anchors)
    jobs: list[tuple[str, int, Path, str, Path, Path, Path]] = []
    for aid, r_ckpt in anchor_ckpts.items():
        for s in seeds:
            lid = f"F1_full_20m_s{s}"
            j_out = bridge_dir / f"{lid}_vs_{aid}.json"
            g_base = bridge_dir / f"{lid}_vs_{aid}.games.jsonl"
            jobs.append((aid, s, f1_ckpts[s], lid, r_ckpt, j_out, g_base))

    bridge_raw: dict[tuple[str, int], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 3))) as ex:
        fut_map = {
            ex.submit(
                _run_bridge_duel,
                left_id=lid,
                left_ckpt=l_ckpt,
                right_id=aid,
                right_ckpt=r_ckpt,
                deal_seeds=deal_seeds,
                pairs=pairs,
                json_out=j_out,
                games_base=g_base,
                force=force,
            ): (aid, s)
            for aid, s, l_ckpt, lid, r_ckpt, j_out, g_base in jobs
        }
        for fut in as_completed(fut_map):
            aid, s = fut_map[fut]
            bridge_raw[(aid, s)] = fut.result()

    bridge_h2h: dict[str, Any] = {}
    for aid in ANCHOR_SPECS:
        per_seed_flat = [
            flatten_h2h_for_combine(bridge_raw[(aid, s)], left_id_override="F1_full_20m")
            for s in seeds
        ]
        comb = combine_duel_seeds(per_seed_flat, seeds=seeds)
        bridge_h2h[f"F1_full_20m_vs_{aid}"] = comb

    # 2. Stage unified revision-3 game banks (historical + bridge + E2)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hist_sources = [Path(p.strip()) for p in manifest["estimator"]["source"].split(",") if p.strip()]
    hist_bank = banks_dir / "historical_rev3.jsonl"
    n_hist = remap_jsonl_bank(hist_sources, hist_bank)

    seed_list = [int(x) for x in deal_seeds.split(",") if x.strip()]
    bridge_files = [
        bridge_dir / f"F1_full_20m_s{s}_vs_{aid}.games_seed{ds}.jsonl"
        for aid in ANCHOR_SPECS
        for s in seeds
        for ds in seed_list
    ]
    # Pooled bridge maps F1_full_20m_s{1,2,3} -> F1_full_20m
    bridge_pooled_map = {f"F1_full_20m_s{s}": "F1_full_20m" for s in seeds}
    bridge_pooled_bank = banks_dir / "bridge_pooled.jsonl"
    bridge_per_seed_bank = banks_dir / "bridge_per_seed.jsonl"
    n_bridge = remap_jsonl_bank(bridge_files, bridge_pooled_bank, bridge_pooled_map)
    remap_jsonl_bank(bridge_files, bridge_per_seed_bank)

    # E2 H2H files: <ARM>_vs_F1_full_s{1,2,3}.games_seed{0,1,2}.jsonl
    e2_files = sorted(e2_h2h_dir.glob("*.games_seed*.jsonl"))
    if len(e2_files) != 63:
        raise FileNotFoundError(
            f"Expected 63 E2 H2H JSONL files in {e2_h2h_dir}, found {len(e2_files)}"
        )
    e2_pooled_map = {arm: f"{arm}_20m" for arm in E2_ARM_ORDER}
    e2_pooled_bank = banks_dir / "e2_pooled.jsonl"
    n_e2 = remap_jsonl_bank(e2_files, e2_pooled_bank, e2_pooled_map)

    # Per-seed E2 bank: parse seed from filename `_s(\d+)\.games_seed`
    e2_per_seed_bank = banks_dir / "e2_per_seed.jsonl"
    e2_per_seed_bank.parent.mkdir(parents=True, exist_ok=True)
    seed_pat = re.compile(r"_s(\d+)\.games_seed\d+\.jsonl$")
    with e2_per_seed_bank.open("w", encoding="utf-8") as out_fh:
        for src in e2_files:
            m = seed_pat.search(src.name)
            if not m:
                raise ValueError(f"Cannot infer training seed from {src.name}")
            tr_seed = int(m.group(1))
            s_map = {arm: f"{arm}_20m_s{tr_seed}" for arm in E2_ARM_ORDER}
            with src.open("r", encoding="utf-8") as in_fh:
                for raw_line in in_fh:
                    line = raw_line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if row.get("rules_id") != EXPECTED_RULES_ID:
                        raise ValueError(f"{src} has wrong rules_id {row.get('rules_id')!r}")
                    row["seats"] = [s_map.get(x, x) for x in row["seats"]]
                    out_fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    # 3. Run tools/refit_mle.py (never passing --manifest-out!)
    mle_pooled_path = out_dir / "mle_pooled.json"
    mle_per_seed_path = out_dir / "mle_per_seed.json"
    env_cpu = dict(os.environ)
    env_cpu["CUDA_VISIBLE_DEVICES"] = ""
    env_cpu["OMP_NUM_THREADS"] = "1"

    if not force and mle_pooled_path.is_file():
        print(f"[skip] {mle_pooled_path.name}", flush=True)
    else:
        subprocess.run(
            [
                sys.executable,
                "tools/refit_mle.py",
                "--games",
                str(hist_bank),
                "--games",
                str(bridge_pooled_bank),
                "--games",
                str(e2_pooled_bank),
                "--anchors",
                "random=0",
                "--bootstrap",
                str(bootstrap),
                "--bootstrap-workers",
                "4",
                "--seed",
                "0",
                "--out",
                str(mle_pooled_path),
                "--json",
            ],
            env=env_cpu,
            check=True,
        )
    if not force and mle_per_seed_path.is_file():
        print(f"[skip] {mle_per_seed_path.name}", flush=True)
    else:
        subprocess.run(
            [
                sys.executable,
                "tools/refit_mle.py",
                "--games",
                str(hist_bank),
                "--games",
                str(bridge_per_seed_bank),
                "--games",
                str(e2_per_seed_bank),
                "--anchors",
                "random=0",
                "--bootstrap",
                "0",
                "--out",
                str(mle_per_seed_path),
                "--json",
            ],
            env=env_cpu,
            check=True,
        )

    mle_pooled = json.loads(mle_pooled_path.read_text(encoding="utf-8"))
    mle_per_seed = json.loads(mle_per_seed_path.read_text(encoding="utf-8"))
    if not mle_pooled.get("converged"):
        raise RuntimeError("Pooled probit-MLE fit did not converge!")
    if mle_pooled.get("separation"):
        raise RuntimeError(f"Pooled probit-MLE separation detected: {mle_pooled['separation']}")

    # Compute per-arm seed SD from per-seed MLE fit
    arm_seed_stats: dict[str, Any] = {}
    for arm in E2_ARM_ORDER:
        mus = [float(mle_per_seed["levels"][f"{arm}_20m_s{s}"]) for s in seeds]
        mean_mu = sum(mus) / len(mus)
        sd_mu = math.sqrt(sum((x - mean_mu) ** 2 for x in mus) / max(len(mus) - 1, 1))
        arm_seed_stats[f"{arm}_20m"] = {
            "per_seed_mu": mus,
            "seed_mean_mu": mean_mu,
            "seed_sd_mu": sd_mu,
        }

    doc = {
        "meta": {
            "rules_revision": RULES_REVISION,
            "rules_id": EXPECTED_RULES_ID,
            "total_games": n_hist + n_bridge + n_e2,
            "historical_games": n_hist,
            "bridge_games": n_bridge,
            "e2_games": n_e2,
            "bootstrap": bootstrap,
            "elapsed_seconds": round(time.perf_counter() - t0, 1),
        },
        "bridge_h2h": bridge_h2h,
        "mle_pooled": mle_pooled,
        "arm_seed_stats": arm_seed_stats,
    }
    (out_dir / "summary.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    report = format_master_report(doc)
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)
    return doc


def format_master_report(doc: dict[str, Any]) -> str:
    m = doc["meta"]
    mle = doc["mle_pooled"]
    levels = mle["levels"]
    sigmas = mle["sigmas"]
    ci95 = mle.get("ci") or mle.get("ci95") or {}
    n_games = mle["n"]
    draw_margin = mle.get("draw_margin") or mle.get("estimator", {}).get("draw_margin", 0.0)
    lines = [
        "# Unified Anchored Probit-MLE Master Ladder (`revision 3`, `Random = 0`)",
        "",
        f"- Contract: `rules_id={m['rules_id']}` (rev {m['rules_revision']}), `converged={mle['converged']}`, `separation={mle['separation']}`, `draw_margin={draw_margin:.2f}`",
        f"- Pooled Games: `{m['total_games']:,}` (`{m['historical_games']:,}` historical + `{m['bridge_games']:,}` bridge + `{m['e2_games']:,}` E2) in `{m['elapsed_seconds']}s`",
        "",
        "## 1. Bridge Head-to-Head (`F1_full_20m` 3 Seeds × 1,200 Paired Deals = 3,600 Deals Each)",
        "",
        "| Matchup | $\\Delta$ Elo (95% CI) | Win Rate | Score Diff (pts) | Seed SD (Elo) | Sign $p$-val |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("F1_full_20m_vs_bres221_9M", "`F1_full_20m` vs. `bres221_9M` (flat plateau)"),
        ("F1_full_20m_vs_F1_actcond_h512_40m", "`F1_full_20m` vs. `F1_actcond_h512_40m` (40M)"),
    ):
        c = doc["bridge_h2h"][key]["combined"]
        e = c["elo_diff"]
        w = c["winrate"]
        sd_diff = c["mean_score_diff"]
        seed_sd = e.get("between_seed_sd", e.get("seed_sd", 0.0))
        lines.append(
            f"| {label} | **{e['mean']:+.1f} [{e['ci'][0]:+.1f}, {e['ci'][1]:+.1f}]** | "
            f"{100.0 * w['mean']:.1f}% | {sd_diff['mean']:+.2f} | {seed_sd:.1f} | {c['deal_sign']['p_value']:.3g} |"
        )

    lines.extend(
        [
            "",
            "## 2. Unified Master Ladder (`Random = 0.0`, Anchored Probit-MLE $\\beta=100$)",
            "",
            "| ID | Probit $\\mu$ | Laplace $\\sigma$ | Deal-Clustered 95% CI | Games $n$ | Seed SD ($\\mu$) |",
            "|---|---:|---:|---|---:|---:|",
        ]
    )
    all_ids = list(LADDER_MILESTONES) + [f"{a}_20m" for a in E2_ARM_ORDER if f"{a}_20m" != "F1_full_20m"]
    for pid in sorted(all_ids, key=lambda x: levels.get(x, -999.0), reverse=True):
        if pid not in levels:
            continue
        mu = levels[pid]
        sig = sigmas.get(pid, 0.0)
        lo, hi = ci95.get(pid, [mu, mu])
        ng = n_games.get(pid, 0)
        ssd = doc["arm_seed_stats"].get(pid, {}).get("seed_sd_mu")
        ssd_str = f"{ssd:.1f}" if ssd is not None else "—"
        lines.append(
            f"| `{pid}` | **{mu:.2f}** | {sig:.2f} | `[{lo:.2f}, {hi:.2f}]` | {ng:,} | {ssd_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=str, default="1,2,3")
    p.add_argument("--deal-seeds", type=str, default="0,1,2")
    p.add_argument("--pairs", type=int, default=400)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--e2-run-dir", type=Path, default=Path("runs/paper_e2"))
    p.add_argument("--e2-h2h-dir", type=Path, default=Path("artifacts/paper/e2_ablations/h2h"))
    p.add_argument("--manifest", type=Path, default=Path("traces/study/manifest.json"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/paper/master_ladder"))
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    run_master_ladder(
        seeds=[int(x) for x in args.seeds.split(",") if x.strip()],
        deal_seeds=args.deal_seeds,
        pairs=args.pairs,
        workers=args.workers,
        bootstrap=args.bootstrap,
        e2_run_dir=args.e2_run_dir,
        e2_h2h_dir=args.e2_h2h_dir,
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
