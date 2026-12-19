"""Pre-registered Experiment E2 ablation runner & H2H aggregator for `7g523`.

Manages the multi-seed leave-one-out ablation matrix (`docs/publication-plan.md`
§4.2) under the frozen repository statistical contract (`RULES_REVISION=3`,
`OBS_VERSION=5`, paired seat-swapped CRN head-to-head via `tools/head_to_head.py`
and `seven523.duel.combine_duel_seeds`).

Multi-GPU & cloud-ready orchestration:
* Pass ``--gpus 0,1,2,3 --slots-per-gpu 2`` to run up to 8 concurrent jobs
  across 4 rented GPUs (each worker gets ``CUDA_VISIBLE_DEVICES=<gpu>`` and
  ``OMP_NUM_THREADS=2 MKL_NUM_THREADS=2``).
* Writes per-run stdout/stderr to ``<run_dir>/logs/<arm>_<N>m_s<seed>.log`` and
  appends every completed run (with final mechanism telemetry) to a persistent
  JSONL ledger ``<out_dir>/train_ledger.jsonl``.
* Automatically skips any ``(arm, seed)`` whose final ``agent.pt`` already
  exists, so interrupted cloud runs resume seamlessly.
* CPU head-to-head evaluation defaults to ``--eval-workers 4`` with
  ``CUDA_VISIBLE_DEVICES=""`` to stay well inside a 15 GB RAM envelope.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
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
    actcond_no_residual: bool = False
    actcond_raw_hand_move: bool = False
    canonical_quotient: bool = False
    mask_inert_suit: bool = True
    mask_inert_entropy: bool | None = None
    belief_aux_coef: float = 0.15
    opponent: str = "league"
    league_pfsp: bool = True
    rnad_coef: float = 0.0
    oracle_critic: bool = False
    gae_lambda: float | None = None
    oracle_gae_lambda: float | None = None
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

TIER2_ARMS: dict[str, ArmSpec] = {
    "C1_flat_no_suitmask": ArmSpec(
        arm_id="C1_flat_no_suitmask",
        description="A1_no_actcond (deep_lnres h=883) without suit-head masking (--mask-inert-suit false)",
        arch="deep_lnres",
        hidden_size=883,
        mask_inert_suit=False,
        hypothesis="Completes 2x2 factorial {flat, actcond} x {no_mask, mask} to separate main effects and interaction",
    ),
    "C2_ratio_mask_only": ArmSpec(
        arm_id="C2_ratio_mask_only",
        description="Zero inert suit-head PPO logprob ratio only (--mask-inert-suit true --mask-inert-entropy false)",
        arch="actcond",
        hidden_size=512,
        mask_inert_suit=True,
        mask_inert_entropy=False,
        hypothesis="Isolates PPO ratio variance reduction from inert entropy bonus masking (A3 -> C2 -> F1)",
    ),
    "C3_combo_only_no_res": ArmSpec(
        arm_id="C3_combo_only_no_res",
        description="ActionConditionedHead without post-play dynamic residual features (--actcond-no-residual true)",
        arch="actcond",
        hidden_size=512,
        actcond_no_residual=True,
        hypothesis="Separates static combo embeddings from post-play residual lookahead (A1 -> C3 -> F1)",
    ),
    "C4_legal_lambda1": ArmSpec(
        arm_id="C4_legal_lambda1",
        description="A4_no_belief with gae_lambda=1.0 (--gae-lambda 1.0) without oracle critic",
        arch="actcond",
        hidden_size=512,
        belief_aux_coef=0.0,
        gae_lambda=1.0,
        hypothesis="Separates gae_lambda=1.0 from privileged critic in B2_oracle_critic (A4 -> C4 -> B2)",
    ),
    "C5_oracle_lambda095": ArmSpec(
        arm_id="C5_oracle_lambda095",
        description="Asymmetric CTDE oracle critic at gae_lambda=0.95 (--oracle-critic true --oracle-gae-lambda 0.95)",
        arch="actcond",
        hidden_size=512,
        belief_aux_coef=0.0,
        oracle_critic=True,
        oracle_gae_lambda=0.95,
        hypothesis="Completes 2x2 CTDE {obs, oracle} x {lambda=0.95, lambda=1.0} factorial (A4, C4, C5, B2)",
    ),
    "C6_raw_hand_move_res": ArmSpec(
        arm_id="C6_raw_hand_move_res",
        description="Same-MAC ActionConditionedHead feeding raw pre-play hand + move into dyn_proj (--actcond-raw-hand-move true)",
        arch="actcond",
        hidden_size=512,
        actcond_raw_hand_move=True,
        hypothesis="Isolates post-play residual representation from dyn_proj capacity/MACs at matched 2.569M MACs",
    ),
    "C7_canonical_quotient": ArmSpec(
        arm_id="C7_canonical_quotient",
        description="Canonical quotient-policy PPO baseline over executed equivalence classes (--canonical-quotient true)",
        arch="actcond",
        hidden_size=512,
        canonical_quotient=True,
        hypothesis="Compares flat quotient categorical directly against factored executed-action ratio masking",
    ),
}

ALL_ARMS: dict[str, ArmSpec] = {**E2_ARMS, **TIER2_ARMS}

TIER2_ARM_ORDER: tuple[str, ...] = (
    "C1_flat_no_suitmask",
    "C2_ratio_mask_only",
    "C3_combo_only_no_res",
    "C4_legal_lambda1",
    "C5_oracle_lambda095",
    "C6_raw_hand_move_res",
    "C7_canonical_quotient",
)

CORE_ARM_ORDER: tuple[str, ...] = (
    "F1_full",
    "A1_no_actcond",
    "A2_no_direct",
    "A3_no_suitmask",
    "A4_no_belief",
    "A5_no_pfsp",
)

TELEMETRY_KEYS: tuple[str, ...] = (
    "entropy",
    "ent_tpl",
    "ent_suit",
    "suit_active_frac",
    "clipfrac",
    "spurious_inert_clipfrac",
    "explained_variance",
    "value_loss",
    "belief_loss",
    "rnad_loss",
    "oracle_v_loss",
    "sps",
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
        actcond_no_residual=arm.actcond_no_residual,
        actcond_raw_hand_move=arm.actcond_raw_hand_move,
        canonical_quotient=arm.canonical_quotient,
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
        "-u",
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
    if arm.actcond_no_residual:
        cmd.extend(["--actcond-no-residual", "true"])
    if arm.actcond_raw_hand_move:
        cmd.extend(["--actcond-raw-hand-move", "true"])
    if arm.canonical_quotient:
        cmd.extend(["--canonical-quotient", "true"])
    if arm.mask_inert_entropy is not None:
        cmd.extend(
            ["--mask-inert-entropy", "true" if arm.mask_inert_entropy else "false"]
        )
    if arm.gae_lambda is not None:
        cmd.extend(["--gae-lambda", str(arm.gae_lambda)])
    if arm.oracle_gae_lambda is not None:
        cmd.extend(["--oracle-gae-lambda", str(arm.oracle_gae_lambda)])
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


def read_metrics_summary(run_folder: Path, *, tail_rows: int = 25) -> dict[str, float]:
    """Read tail-averaged telemetry + peak/mean clipfrac from `metrics.csv`."""
    path = run_folder / "metrics.csv"
    if not path.is_file():
        return {}
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    if not rows:
        return {}
    tail = rows[-tail_rows:]
    out: dict[str, float] = {}
    for key in TELEMETRY_KEYS:
        vals = []
        for r in tail:
            raw = r.get(key, "")
            if raw not in ("", None):
                try:
                    v = float(raw)
                    if v == v:  # finite / non-NaN
                        vals.append(v)
                except ValueError:
                    pass
        if vals:
            out[key] = sum(vals) / len(vals)
    # Also compute full-run mean for clipfrac / spurious_inert_clipfrac / suit_active_frac
    for key in ("clipfrac", "spurious_inert_clipfrac", "suit_active_frac"):
        vals = []
        for r in rows:
            raw = r.get(key, "")
            if raw not in ("", None):
                try:
                    v = float(raw)
                    if v == v:
                        vals.append(v)
                except ValueError:
                    pass
        if vals:
            out[f"mean_{key}"] = sum(vals) / len(vals)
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
    """Adapt a multi-deal-seed `head_to_head.py --json` dict for `combine_duel_seeds`."""
    if "combined" not in raw:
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
    gpus: list[str],
    slots_per_gpu: int,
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
        "gpus": gpus,
        "slots_per_gpu": slots_per_gpu,
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "arms": arm_entries,
    }


def format_dry_run(manifest: dict[str, Any]) -> str:
    n_slots = max(1, len(manifest["gpus"]) * int(manifest["slots_per_gpu"]))
    lines = [
        "# Experiment E2 Pre-Registered Ablation Manifest (Dry Run)",
        "",
        f"- Git SHA: `{manifest['git_sha']}` | `rules_id={manifest['rules_id']}` (rev {manifest['rules_revision']}) | `obs_version={manifest['obs_version']}`",
        f"- Budget: `{manifest['total_timesteps']:,}` steps/run × seeds `{manifest['seeds']}` | GPUs: `{manifest['gpus']}` × `{manifest['slots_per_gpu']}` slot(s)/GPU (`{n_slots}` parallel workers)",
        f"- Eval: deal seeds `{manifest['deal_seeds']}` × `{manifest['pairs_per_deal_seed']}` pairs (`eval_workers={manifest['eval_workers']}`)",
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
    lines.extend(
        [
            "",
            "## Cloud Multi-GPU Quickstart Example (e.g. 4 rented GPUs × 2 slots = 8 concurrent)",
            "",
            "```bash",
            "uv sync --group train",
            ".venv/bin/python -u research/run_paper_ablations.py --arms all --seeds 1,2,3 --gpus 0,1,2,3 --slots-per-gpu 2 --stage all",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def run_train_stage(
    manifest: dict[str, Any], *, force: bool = False
) -> None:
    run_dir = Path(manifest["run_dir"])
    out_dir = Path(manifest["out_dir"])
    log_dir = run_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "train_ledger.jsonl"

    steps = int(manifest["total_timesteps"])
    jobs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    # Interleave by seed first so seed-1 of all arms finishes early, then seed-2, then seed-3.
    for s in manifest["seeds"]:
        for arm in manifest["arms"]:
            for r in arm["runs"]:
                if r["seed"] != s:
                    continue
                if r["existing_ckpt"] is not None and not force:
                    print(
                        f"[skip] {arm['arm_id']} seed={s} already exists: {r['existing_ckpt']}",
                        flush=True,
                    )
                    continue
                jobs.append((arm, r))

    if not jobs:
        print("[train] all requested checkpoints already exist.", flush=True)
        return

    gpus = list(manifest.get("gpus") or ["0"])
    slots_per_gpu = max(1, int(manifest.get("slots_per_gpu", 1)))
    slot_queue: queue.Queue[tuple[str, int]] = queue.Queue()
    for slot_idx in range(slots_per_gpu):
        for g in gpus:
            slot_queue.put((g, slot_idx))
    max_workers = len(gpus) * slots_per_gpu
    ledger_lock = threading.Lock()

    def _run_one(item: tuple[dict[str, Any], dict[str, Any]]) -> None:
        arm, r = item
        aid = arm["arm_id"]
        seed = int(r["seed"])
        gpu_id, slot_idx = slot_queue.get()
        try:
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env.setdefault("OMP_NUM_THREADS", "2")
            env.setdefault("MKL_NUM_THREADS", "2")
            log_path = log_dir / f"{aid}_{steps // 1_000_000}m_s{seed}.log"
            print(
                f"[start] {aid} seed={seed} on GPU {gpu_id} (slot {slot_idx}) -> {log_path}",
                flush=True,
            )
            t0 = time.perf_counter()
            with log_path.open("w", encoding="utf-8") as log_fh:
                log_fh.write(
                    f"# cmd: {' '.join(r['train_cmd'])}\n"
                    f"# gpu={gpu_id} slot={slot_idx} git_sha={manifest['git_sha']} "
                    f"started_utc={datetime.now(timezone.utc).isoformat()}\n"
                )
                log_fh.flush()
                subprocess.run(
                    r["train_cmd"],
                    check=True,
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )
            dt = time.perf_counter() - t0
            ckpt = find_run_checkpoint(run_dir, aid, steps, seed)
            metrics = (
                read_metrics_summary(ckpt.parent) if ckpt is not None else {}
            )
            record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_sha": manifest["git_sha"],
                "rules_id": manifest["rules_id"],
                "arm_id": aid,
                "seed": seed,
                "total_timesteps": steps,
                "param_count": arm["param_count"],
                "gpu_id": gpu_id,
                "wall_seconds": round(dt, 2),
                "ckpt": str(ckpt) if ckpt is not None else None,
                "log_path": str(log_path),
                "metrics": metrics,
            }
            with ledger_lock:
                with ledger_path.open("a", encoding="utf-8") as lfh:
                    lfh.write(json.dumps(record) + "\n")
            sps = metrics.get("sps", float("nan"))
            ent = metrics.get("entropy", float("nan"))
            spur = metrics.get("mean_spurious_inert_clipfrac", float("nan"))
            print(
                f"[done]  {aid} seed={seed} on GPU {gpu_id} in {dt:.1f}s "
                f"(sps={sps:.0f}, ent={ent:.3f}, spur_clip={spur:.4f})",
                flush=True,
            )
        finally:
            slot_queue.put((gpu_id, slot_idx))

    if max_workers == 1:
        for job in jobs:
            _run_one(job)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_one, job) for job in jobs]
            for fut in futs:
                fut.result()


def format_eval_report(summary: dict[str, Any]) -> str:
    manifest = summary["manifest"]
    ref = summary["reference_arm"]
    lines = [
        "# Experiment E2: Multi-Seed Leave-One-Out Ablation Report",
        "",
        f"- Git SHA: `{manifest['git_sha']}` | `rules_id={manifest['rules_id']}` (rev {manifest['rules_revision']}) | `obs_version={manifest['obs_version']}`",
        f"- Budget: `{manifest['total_timesteps']:,}` steps/run × seeds `{manifest['seeds']}` | Reference: `{ref}`",
        f"- H2H protocol: paired seat-swapped CRN, deal seeds `{manifest['deal_seeds']}` × `{manifest['pairs_per_deal_seed']}` pairs per training seed",
        "",
        f"## 1. Paired Head-to-Head Elo vs. `{ref}` (Negative = Weaker than `{ref}`)",
        "",
        "| Arm | Params | k (seeds) | Total Deals | Δ Elo (95% z-CI) | Win Rate | Seed SD | Sign p-val |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_id = {a["arm_id"]: a for a in manifest["arms"]}
    for key, comp in summary["comparisons"].items():
        arm_id = key.split("_vs_")[0]
        p_cnt = by_id.get(arm_id, {}).get("param_count", 0)
        if "combined" in comp:
            c = comp["combined"]
            ed = c["elo_diff"]
            wr = c["winrate"]
            pv = c["deal_sign"]["p_value"]
            lines.append(
                f"| `{arm_id}` | {p_cnt:,} | {comp['k']} | {comp['deals']} | "
                f"{ed['mean']:+.1f} [{ed['ci'][0]:+.1f}, {ed['ci'][1]:+.1f}] | "
                f"{100.0 * wr['mean']:.1f}% | {ed['between_seed_sd']:.1f} | {pv:.3g} |"
            )
        elif "result" in comp:
            r = comp["result"]
            lo, hi = r["elo_diff_ci"]
            pv = r["deal_sign"]["p_value"]
            lines.append(
                f"| `{arm_id}` | {p_cnt:,} | 1 (s{comp['single_seed']}) | {r['deals']} | "
                f"{r['elo_diff']:+.1f} [{lo:+.1f}, {hi:+.1f}] | "
                f"{100.0 * r['winrate']:.1f}% | — | {pv:.3g} |"
            )

    lines.extend(
        [
            "",
            "## 2. Mechanism Telemetry (Mean Across Available Seeds)",
            "",
            "| Arm | Ckpts | Entropy | `ent_tpl` | `ent_suit` | `suit_active` | Mean Clip | Spurious Inert Clip | Critic EV | Belief Loss | SPS |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in manifest["arms"]:
        aid = arm["arm_id"]
        entries = [e for e in summary["telemetry"].get(aid, []) if e.get("metrics")]

        def _avg(k: str) -> str:
            vals = [e["metrics"][k] for e in entries if k in e["metrics"]]
            if not vals:
                return "—"
            return f"{sum(vals) / len(vals):.4f}" if "clip" in k or "active" in k else f"{sum(vals) / len(vals):.3f}"

        sps_vals = [e["metrics"]["sps"] for e in entries if "sps" in e["metrics"]]
        sps_s = f"{sum(sps_vals) / len(sps_vals):.0f}" if sps_vals else "—"
        lines.append(
            f"| `{aid}` | {len(entries)}/{len(manifest['seeds'])} | "
            f"{_avg('entropy')} | {_avg('ent_tpl')} | {_avg('ent_suit')} | "
            f"{_avg('mean_suit_active_frac')} | {_avg('mean_clipfrac')} | "
            f"{_avg('mean_spurious_inert_clipfrac')} | {_avg('explained_variance')} | "
            f"{_avg('belief_loss')} | {sps_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_eval_stage(
    manifest: dict[str, Any],
    *,
    reference_arm: str = "F1_full",
    force: bool = False,
    report_only: bool = False,
) -> dict[str, Any]:
    run_dir = Path(manifest["run_dir"])
    out_dir = Path(manifest["out_dir"])
    h2h_dir = out_dir / "h2h"
    h2h_dir.mkdir(parents=True, exist_ok=True)
    steps = int(manifest["total_timesteps"])
    seeds = list(manifest["seeds"])

    env_cpu = dict(os.environ)
    env_cpu["CUDA_VISIBLE_DEVICES"] = ""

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
                    "metrics": (
                        read_metrics_summary(ckpt.parent) if ckpt is not None else {}
                    ),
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
            if not report_only and (force or not out_json.is_file()):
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
                print(f"[h2h] {aid} vs {reference_arm} (train seed {s})", flush=True)
                proc = subprocess.run(
                    cmd, check=True, env=env_cpu, capture_output=True, text=True
                )
                out_json.write_text(proc.stdout.strip() + "\n", encoding="utf-8")
            if out_json.is_file():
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
    report_md = format_eval_report(summary)
    (out_dir / "REPORT.md").write_text(report_md, encoding="utf-8")
    print(report_md, flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arms",
        type=str,
        default=",".join(CORE_ARM_ORDER),
        help=(
            "comma-separated arm IDs from "
            f"{list(ALL_ARMS.keys())} (or 'all' for E2 8 arms, 'tier2' for 4 Tier-2 arms, 'all12' for all 12)"
        ),
    )
    p.add_argument("--seeds", type=str, default="1,2,3")
    p.add_argument("--total-timesteps", type=int, default=20_000_000)
    p.add_argument("--run-dir", type=Path, default=Path("runs/paper_e2"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/paper/e2_ablations"))
    p.add_argument("--deal-seeds", type=str, default="0,1,2")
    p.add_argument("--pairs", type=int, default=400)
    p.add_argument("--eval-workers", type=int, default=4)
    p.add_argument(
        "--gpus",
        type=str,
        default="0",
        help="comma-separated CUDA device IDs to schedule across (e.g. '0,1,2,3')",
    )
    p.add_argument(
        "--slots-per-gpu",
        type=int,
        default=1,
        help="concurrent training jobs per GPU (default 1; 2 fits easily on 8GB+ GPUs)",
    )
    p.add_argument("--reference-arm", type=str, default="F1_full")
    p.add_argument(
        "--stage", choices=["train", "eval", "report", "all"], default="all"
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-cuda", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    arms_arg = args.arms.strip().lower()
    if arms_arg == "all":
        arm_ids = list(E2_ARMS.keys())
    elif arms_arg == "tier2":
        arm_ids = list(TIER2_ARMS.keys())
    elif arms_arg == "all12":
        arm_ids = list(ALL_ARMS.keys())
    else:
        arm_ids = [x.strip() for x in args.arms.split(",") if x.strip()]
    unknown = [a for a in arm_ids if a not in ALL_ARMS]
    if unknown:
        raise SystemExit(f"Unknown arm IDs: {unknown}; valid: {list(ALL_ARMS.keys())}")
    arms = [ALL_ARMS[a] for a in arm_ids]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    gpus = [x.strip() for x in args.gpus.split(",") if x.strip()] or ["0"]

    manifest = build_manifest(
        arms,
        seeds=seeds,
        total_timesteps=args.total_timesteps,
        run_dir=args.run_dir,
        out_dir=args.out_dir,
        deal_seeds=args.deal_seeds,
        pairs=args.pairs,
        eval_workers=args.eval_workers,
        gpus=gpus,
        slots_per_gpu=args.slots_per_gpu,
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
    if args.stage in ("eval", "report", "all"):
        run_eval_stage(
            manifest,
            reference_arm=args.reference_arm,
            force=args.force,
            report_only=(args.stage == "report"),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
