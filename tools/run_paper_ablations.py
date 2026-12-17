"""Pre-registered Experiment E2 ablation runner & H2H aggregator for `7g523`.

Manages the multi-seed leave-one-out ablation matrix (`docs/publication-plan.md`
§4.2) under the frozen repository statistical contract (`RULES_REVISION=3`,
`OBS_VERSION=5`, paired seat-swapped CRN head-to-head via `tools/head_to_head.py`
and `seven523.duel.combine_duel_seeds`).

Resource safety:
* Training runs strictly sequentially (1 GPU process at a time).
* CPU head-to-head evaluation defaults to `--eval-workers 4` with
  `CUDA_VISIBLE_DEVICES=""` to stay well inside a 15 GB RAM envelope.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from seven523.actions import nvec_for
from seven523.duel import combine_duel_seeds
from seven523.env import OBS_VERSION, observation_dim
from seven523.networks import Agent
from seven523.rules import DEFAULT_RULES, RULES_REVISION, rules_id


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    description: str
    arch: str
    hidden_size: int
    activation: str = "silu"
    actcond_no_direct: bool = False
    mask_inert_suit: bool = True
    belief_aux_coef: float = 0.15
    opponent: str = "league"
    league_pfsp: bool = True
    rnad_coef: float = 0.0
    oracle_critic: bool = False
    hypothesis: str = ""


# Pre-registered E2 arms inheriting F1_actcond_h512_40m's exact recipe.
# A1_no_actcond uses hidden_size=883 to match F1_full's 1,830,284 parameters
# within +0.11% (1,832,364 params), eliminating capacity confounds.
E2_ARMS: dict[str, ArmSpec] = {
    "F1_full": ArmSpec(
        arm_id="F1_full",
        description="Full breakthrough recipe (ActCond + direct + inert-suit mask + belief-aux + PFSP league)",
        arch="actcond",
        hidden_size=512,
        hypothesis="Headline model",
    ),
    "A1_no_actcond": ArmSpec(
        arm_id="A1_no_actcond",
        description="Parameter-matched flat-head Pre-Norm ResNet baseline (deep_lnres h=883)",
        arch="deep_lnres",
        hidden_size=883,
        hypothesis="Isolates ActCondTrunk + ActionConditionedHead (Theorem 2.1-2.2)",
    ),
    "A2_no_direct": ArmSpec(
        arm_id="A2_no_direct",
        description="ActCond without full-rank direct_head residual (--actcond-no-direct)",
        arch="actcond",
        hidden_size=512,
        actcond_no_direct=True,
        hypothesis="Isolates full-rank direct residual vs. pure FiLM afterstate scorer (Theorem 2.2)",
    ),
    "A3_no_suitmask": ArmSpec(
        arm_id="A3_no_suitmask",
        description="Standard MultiDiscrete suit loss/entropy (--mask-inert-suit False)",
        arch="actcond",
        hidden_size=512,
        mask_inert_suit=False,
        hypothesis="Isolates inert sub-action gradient variance & spurious clipping (Theorem 1)",
    ),
    "A4_no_belief": ArmSpec(
        arm_id="A4_no_belief",
        description="No training-only belief auxiliary supervision (--belief-aux-coef 0.0)",
        arch="actcond",
        hidden_size=512,
        belief_aux_coef=0.0,
        hypothesis="Isolates proper-scoring-rule belief supervision (Proposition 2.3)",
    ),
    "A5_no_pfsp": ArmSpec(
        arm_id="A5_no_pfsp",
        description="Uniform historical league sampling (--league-pfsp False)",
        arch="actcond",
        hidden_size=512,
        league_pfsp=False,
        hypothesis="Isolates PFSP frontier opponent weighting",
    ),
    "B1_rnad": ArmSpec(
        arm_id="B1_rnad",
        description="F1_full + R-NaD magnetic mirror descent reverse-KL (--rnad-coef 0.02)",
        arch="actcond",
        hidden_size=512,
        rnad_coef=0.02,
        hypothesis="Game-theoretic regularized Nash dynamics baseline",
    ),
    "B2_oracle_critic": ArmSpec(
        arm_id="B2_oracle_critic",
        description="A4_no_belief + asymmetric CTDE oracle critic (--oracle-critic)",
        arch="actcond",
        hidden_size=512,
        belief_aux_coef=0.0,
        oracle_critic=True,
        hypothesis="Compares privileged oracle critic baseline vs. belief-aux (Proposition 2.3)",
    ),
}

CORE_ARM_ORDER: tuple[str, ...] = (
    "F1_full",
    "A1_no_actcond",
    "A2_no_direct",
    "A3_no_suitmask",
    "A4_no_belief",
    "A5_no_pfsp",
)


def git_head_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def arm_param_count(arm: ArmSpec) -> int:
    obs_dim = observation_dim(DEFAULT_RULES.num_players)
    nvec = nvec_for(DEFAULT_RULES)
    agent = Agent(
        obs_dim,
        nvec,
        hidden=arm.hidden_size,
        activation=arm.activation,
        arch=arm.arch,
        actcond_no_direct=arm.actcond_no_direct,
    )
    return int(sum(p.numel() for p in agent.parameters()))


def build_train_command(
    arm: ArmSpec,
    *,
    seed: int,
    total_timesteps: int,
    run_dir: Path,
    python_exe: str = sys.executable,
    cuda: bool = True,
) -> list[str]:
    """Build exact `seven523.train` CLI command matching F1_actcond_h512_40m recipe."""
    exp_name = f"{arm.arm_id}_{total_timesteps // 1_000_000}m"
    cmd = [
        python_exe,
        "-m",
        "seven523.train",
        "--exp-name",
        exp_name,
        "--run-dir",
        str(run_dir),
        "--seed",
        str(seed),
        "--total-timesteps",
        str(total_timesteps),
        "--num-envs",
        "256",
        "--num-steps",
        "64",
        "--num-minibatches",
        "8",
        "--update-epochs",
        "4",
        "--learning-rate",
        "0.0008",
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
        arm.activation,
        "--arch",
        arm.arch,
        "--hidden-size",
        str(arm.hidden_size),
        "--actcond-no-direct",
        "true" if arm.actcond_no_direct else "false",
        "--mask-inert-suit",
        "true" if arm.mask_inert_suit else "false",
        "--belief-aux-coef",
        str(arm.belief_aux_coef),
        "--opponent",
        arm.opponent,
        "--league-slots",
        "6",
        "--league-snapshot-every",
        "30",
        "--league-latest-frac",
        "0.5",
        "--league-random-frac",
        "0.05",
        "--league-pfsp",
        "true" if arm.league_pfsp else "false",
        "--rnad-coef",
        str(arm.rnad_coef),
        "--oracle-critic",
        "true" if arm.oracle_critic else "false",
        "--snapshot-steps",
        "10000000",
        "--eval-interval",
        "0",
        "--log-interval",
        "100",
        "--tensorboard",
        "false",
        "--cuda",
        "true" if cuda else "false",
    ]
    return cmd


def find_run_checkpoint(
    run_dir: Path, arm_id: str, total_timesteps: int, seed: int
) -> Path | None:
    """Locate the newest completed `agent.pt` matching `<arm>_<N>m__<seed>__*`."""
    prefix = f"{arm_id}_{total_timesteps // 1_000_000}m__{seed}__"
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


def read_last_metrics(run_folder: Path) -> dict[str, float]:
    """Read final-row telemetry from `metrics.csv` if present."""
    path = run_folder / "metrics.csv"
    if not path.is_file():
        return {}
    last: dict[str, str] | None = None
    with path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            last = row
    if not last:
        return {}
    out: dict[str, float] = {}
    for k, v in last.items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            pass
    return out


def build_h2h_command(
    left_id: str,
    left_ckpt: Path,
    right_id: str,
    right_ckpt: Path,
    *,
    deal_seeds: str,
    pairs: int,
    workers: int,
    games_out: Path,
    python_exe: str = sys.executable,
) -> list[str]:
    return [
        python_exe,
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
        str(workers),
        "--device",
        "cpu",
        "--games-out",
        str(games_out),
        "--json",
    ]


def flatten_h2h_for_train_seed_combine(raw: dict[str, Any]) -> dict[str, Any]:
    """Adapt a multi-deal-seed `head_to_head.py --json` dict for `combine_duel_seeds`.

    Matches the repository's F5 training-seed aggregation contract
    (`docs/depth-normalization-plan.md` §4.3): each training seed produces one
    reading whose point estimate and CI come from its combined deal-seed run.
    """
    if "combined" not in raw:
        # Single-deal-seed `paired_duel_stats` output is already flat.
        return dict(raw)
    comb = raw["combined"]
    return {
        "left_id": raw["left_id"],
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


def build_manifest(
    arms: list[ArmSpec],
    *,
    seeds: list[int],
    total_timesteps: int,
    run_dir: Path,
    out_dir: Path,
    deal_seeds: str,
    pairs: int,
    eval_workers: int,
    cuda: bool,
) -> dict[str, Any]:
    f1_params = arm_param_count(E2_ARMS["F1_full"])
    arm_entries = []
    for arm in arms:
        n_params = arm_param_count(arm)
        runs = []
        for s in seeds:
            ckpt = find_run_checkpoint(run_dir, arm.arm_id, total_timesteps, s)
            runs.append(
                {
                    "seed": s,
                    "existing_ckpt": str(ckpt) if ckpt is not None else None,
                    "train_cmd": build_train_command(
                        arm,
                        seed=s,
                        total_timesteps=total_timesteps,
                        run_dir=run_dir,
                        cuda=cuda,
                    ),
                }
            )
        arm_entries.append(
            {
                **asdict(arm),
                "param_count": n_params,
                "param_diff_vs_f1": n_params - f1_params,
                "param_rel_diff_pct": 100.0 * (n_params - f1_params) / f1_params,
                "runs": runs,
            }
        )
    return {
        "schema": "seven523.paper-e2-manifest.v1",
        "git_sha": git_head_sha(),
        "rules_revision": RULES_REVISION,
        "rules_id": rules_id(DEFAULT_RULES),
        "obs_version": OBS_VERSION,
        "total_timesteps": total_timesteps,
        "seeds": seeds,
        "deal_seeds": deal_seeds,
        "pairs_per_deal_seed": pairs,
        "eval_workers": eval_workers,
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "arms": arm_entries,
    }


def format_dry_run(manifest: dict[str, Any]) -> str:
    lines = [
        "# Experiment E2 Pre-Registered Ablation Manifest (Dry Run)",
        "",
        f"- Git SHA: `{manifest['git_sha']}` | `rules_id={manifest['rules_id']}` (rev {manifest['rules_revision']}) | `obs_version={manifest['obs_version']}`",
        f"- Budget: `{manifest['total_timesteps']:,}` steps/run × seeds `{manifest['seeds']}` | Eval: `{manifest['deal_seeds']}` × `{manifest['pairs_per_deal_seed']}` pairs (`workers={manifest['eval_workers']}`)",
        "",
        "| Arm | Arch | Hidden | Params | Δ vs F1 | Inert Mask | Belief Aux | PFSP | R-NaD | Oracle Critic | Existing Ckpts |",
        "|---|---|---:|---:|---:|---|---:|---|---:|---|---:|",
    ]
    for a in manifest["arms"]:
        n_exist = sum(1 for r in a["runs"] if r["existing_ckpt"] is not None)
        arch_lbl = f"{a['arch']}(no_dir)" if a["actcond_no_direct"] else a["arch"]
        lines.append(
            f"| `{a['arm_id']}` | `{arch_lbl}` | {a['hidden_size']} | "
            f"{a['param_count']:,} | {a['param_rel_diff_pct']:+.2f}% | "
            f"{a['mask_inert_suit']} | {a['belief_aux_coef']:.2f} | "
            f"{a['league_pfsp']} | {a['rnad_coef']:.2f} | "
            f"{a['oracle_critic']} | {n_exist}/{len(a['runs'])} |"
        )
    lines.extend(["", "## Sample Commands (seed 1)", ""])
    for a in manifest["arms"]:
        lines.append(f"- `{a['arm_id']}`: `{' '.join(a['runs'][0]['train_cmd'])}`")
    return "\n".join(lines) + "\n"


def run_train_stage(
    manifest: dict[str, Any], *, force: bool = False
) -> None:
    run_dir = Path(manifest["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    for arm in manifest["arms"]:
        for r in arm["runs"]:
            if r["existing_ckpt"] is not None and not force:
                print(
                    f"[skip] {arm['arm_id']} seed={r['seed']} already exists: {r['existing_ckpt']}"
                )
                continue
            print(
                f"[train] {arm['arm_id']} seed={r['seed']} ({manifest['total_timesteps']:,} steps)"
            )
            t0 = time.perf_counter()
            subprocess.run(r["train_cmd"], check=True)
            dt = time.perf_counter() - t0
            print(f"[done]  {arm['arm_id']} seed={r['seed']} in {dt:.1f}s")


def run_eval_stage(
    manifest: dict[str, Any], *, reference_arm: str = "F1_full", force: bool = False
) -> dict[str, Any]:
    run_dir = Path(manifest["run_dir"])
    out_dir = Path(manifest["out_dir"])
    h2h_dir = out_dir / "h2h"
    h2h_dir.mkdir(parents=True, exist_ok=True)
    steps = int(manifest["total_timesteps"])
    seeds = list(manifest["seeds"])

    env_cpu = dict(os.environ)
    env_cpu["CUDA_VISIBLE_DEVICES"] = ""

    # Gather telemetry for every arm/seed
    telemetry: dict[str, list[dict[str, Any]]] = {}
    for arm in manifest["arms"]:
        aid = arm["arm_id"]
        telemetry[aid] = []
        for s in seeds:
            ckpt = find_run_checkpoint(run_dir, aid, steps, s)
            telemetry[aid].append(
                {
                    "seed": s,
                    "ckpt": str(ckpt) if ckpt is not None else None,
                    "metrics": read_last_metrics(ckpt.parent) if ckpt is not None else {},
                }
            )

    comparisons: dict[str, Any] = {}
    for arm in manifest["arms"]:
        aid = arm["arm_id"]
        if aid == reference_arm:
            continue
        per_seed_docs: list[dict[str, Any]] = []
        used_seeds: list[int] = []
        for s in seeds:
            left_ckpt = find_run_checkpoint(run_dir, aid, steps, s)
            right_ckpt = find_run_checkpoint(run_dir, reference_arm, steps, s)
            if left_ckpt is None or right_ckpt is None:
                continue
            out_json = h2h_dir / f"{aid}_vs_{reference_arm}_s{s}.json"
            games_out = h2h_dir / f"{aid}_vs_{reference_arm}_s{s}.games.jsonl"
            if force or not out_json.is_file():
                cmd = build_h2h_command(
                    aid,
                    left_ckpt,
                    reference_arm,
                    right_ckpt,
                    deal_seeds=manifest["deal_seeds"],
                    pairs=int(manifest["pairs_per_deal_seed"]),
                    workers=int(manifest["eval_workers"]),
                    games_out=games_out,
                )
                print(f"[h2h] {aid} vs {reference_arm} (train seed {s})")
                proc = subprocess.run(
                    cmd, check=True, env=env_cpu, capture_output=True, text=True
                )
                out_json.write_text(proc.stdout.strip() + "\n", encoding="utf-8")
            raw = json.loads(out_json.read_text(encoding="utf-8"))
            per_seed_docs.append(flatten_h2h_for_train_seed_combine(raw))
            used_seeds.append(s)
        if len(per_seed_docs) >= 2:
            comparisons[f"{aid}_vs_{reference_arm}"] = combine_duel_seeds(
                per_seed_docs, seeds=used_seeds
            )
        elif len(per_seed_docs) == 1:
            comparisons[f"{aid}_vs_{reference_arm}"] = {
                "single_seed": used_seeds[0],
                "result": per_seed_docs[0],
            }

    summary = {
        "manifest": manifest,
        "reference_arm": reference_arm,
        "telemetry": telemetry,
        "comparisons": comparisons,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arms",
        type=str,
        default=",".join(CORE_ARM_ORDER),
        help=(
            "comma-separated arm IDs from "
            f"{list(E2_ARMS.keys())} (or 'all' for all 8 arms)"
        ),
    )
    p.add_argument("--seeds", type=str, default="1,2,3")
    p.add_argument("--total-timesteps", type=int, default=20_000_000)
    p.add_argument("--run-dir", type=Path, default=Path("runs/paper_e2"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/paper/e2_ablations"))
    p.add_argument("--deal-seeds", type=str, default="0,1,2")
    p.add_argument("--pairs", type=int, default=400)
    p.add_argument("--eval-workers", type=int, default=4)
    p.add_argument("--reference-arm", type=str, default="F1_full")
    p.add_argument("--stage", choices=["train", "eval", "all"], default="all")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-cuda", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.arms.strip().lower() == "all":
        arm_ids = list(E2_ARMS.keys())
    else:
        arm_ids = [x.strip() for x in args.arms.split(",") if x.strip()]
    unknown = [a for a in arm_ids if a not in E2_ARMS]
    if unknown:
        raise SystemExit(f"Unknown arm IDs: {unknown}; valid: {list(E2_ARMS.keys())}")
    arms = [E2_ARMS[a] for a in arm_ids]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    manifest = build_manifest(
        arms,
        seeds=seeds,
        total_timesteps=args.total_timesteps,
        run_dir=args.run_dir,
        out_dir=args.out_dir,
        deal_seeds=args.deal_seeds,
        pairs=args.pairs,
        eval_workers=args.eval_workers,
        cuda=not args.no_cuda,
    )
    if args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "manifest_e2.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        print(format_dry_run(manifest))
        return 0

    if args.stage in ("train", "all"):
        run_train_stage(manifest, force=args.force)
    if args.stage in ("eval", "all"):
        run_eval_stage(
            manifest, reference_arm=args.reference_arm, force=args.force
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
