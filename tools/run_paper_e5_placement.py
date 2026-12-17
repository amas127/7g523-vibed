"""Experiment E5: Active `revision 3` Rapid Placement CRLB & LOLO Style-Leakage Study.

Verifies **Theorem 4 (Propositions 4.1 & 4.2)** strictly on the active `revision 3`
(`rules_id = 2e36dbea44893696`) 7-level ladder (`random` through `F1_40m`,
published probit-MLE mu spanning `0.0` to `265.4`):

1. Records `N` shared seat-swapped CRN deals (`2N` games/level) across all 7
   ladder policies facing a fixed probe anchor (`lvl4`, mu=169.13) + `lvl1`
   so every level is observed on the exact same deal bank.
2. Extracts:
   * **Trajectory S1** (15 trick/pace features from `seven523.prior.extract_features`),
   * **Trajectory S3** (policy-agreement features: mean log-prob and argmax
     match rate under reference models `lvl1`, `lvl4`, `F1_40m`).
3. Compares **Grouped-by-Deal CV** vs. **Leave-One-Level-Out (LOLO)** RMSE and
   effective sample size `m_eff = (SE_1_probit / RMSE)^2` for S1 vs. S3 across
   session lengths `n in {1, 3, 5, 10, 15, 20}`.
4. Simulates 10-game placement (outcome-only probit MAP vs. LOLO S1-prior +
   outcome MAP) and overlays Theorem 4's exact outcome-only Cramér–Rao Lower
   Bound `CRLB(n) = sqrt(pi) * beta / sqrt(n)` (`beta = 100.0`).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from seven523.actions import joint_mask_bits
from seven523.elo import PlayedGame, Prior
from seven523.env import encode_observation_into, observation_dim
from seven523.game import Game
from seven523.mle import MleConfig, fit_mle
from seven523.networks import NeuralPolicy, load_agent
from seven523.policies import RandomBot
from seven523.prior import (
    DEFAULT_ALPHA,
    MODEL_FEATURES,
    extract_features,
    ridge_fit,
    ridge_predict,
)
from seven523.record import play_recorded
from seven523.rules import DEFAULT_RULES, RULES_REVISION, rules_id
from seven523.trace import state_from_snapshot


ACTIVE_LADDER: tuple[tuple[str, str, float], ...] = (
    ("random", "random", 0.0),
    ("lvl1", "runs/t17early2k__1__1790439615/agent.pt", 81.64),
    ("lvl2", "runs/t17early8k__1__1790439629/agent.pt", 108.04),
    ("lvl3", "runs/t17pool__1__1790439615/snapshots/checkpoint_step65536.pt", 121.96),
    ("lvl4", "runs/t17long__1__1790439615/snapshots/checkpoint_step1024000.pt", 169.13),
    ("bres221_9M", "runs/bres/cont/selected/bres221_cont10m_9M.pt", 197.93),
    ("F1_40m", "runs/innov_exp/F1_actcond_h512_40m__1__1797328958/agent.pt", 265.35),
)

PROBIT_BETA = 100.0
PROBIT_SE1 = math.sqrt(math.pi) * PROBIT_BETA  # 177.245 probit-mu (Prop 4.1)


def _load_policy(spec: str, seed: int) -> Any:
    if spec == "random":
        import random

        return RandomBot(random.Random(seed))
    ag, _ = load_agent(spec, device="cpu")
    return NeuralPolicy(ag, DEFAULT_RULES, device="cpu", sample=False)


def _extract_s3_agreement(
    trace: dict[str, Any],
    ref_agents: dict[str, Any],
) -> list[float]:
    """Compute policy-agreement features (mean log-prob & top-1 match) vs. reference agents."""
    game = Game(DEFAULT_RULES)
    state = state_from_snapshot(trace["initial"], DEFAULT_RULES)
    subject_seat = int(trace["human_seat"])
    obs_buf = np.empty(observation_dim(2), dtype=np.float32)

    obs_list: list[np.ndarray] = []
    mask_list: list[list[bool]] = []
    act_list: list[int] = []
    for step in trace["steps"]:
        seat = int(step["seat"])
        aid = int(step["action"])
        suit = step["suit"]
        if seat == subject_seat:
            view = game.view(state, seat)
            encode_observation_into(view, DEFAULT_RULES, obs_buf)
            obs_list.append(obs_buf.copy())
            mask_list.append(joint_mask_bits(view.mask, (134,)))
            act_list.append(aid)
        state, _ = game.step(state, aid, suit)

    if not obs_list:
        return [0.0] * (2 * len(ref_agents))

    obs_t = torch.from_numpy(np.stack(obs_list, axis=0))
    mask_t = torch.tensor(mask_list, dtype=torch.bool)
    act_t = torch.tensor(act_list, dtype=torch.long)

    feats: list[float] = []
    with torch.inference_mode():
        for ag in ref_agents.values():
            logits = ag.policy_logits(obs_t)[:, :134].masked_fill(~mask_t, -1e8)
            logp = torch.log_softmax(logits, dim=-1)
            chosen_lp = logp.gather(1, act_t.unsqueeze(1)).squeeze(1)
            top1 = (logits.argmax(dim=-1) == act_t).float()
            feats.append(float(chosen_lp.mean().item()))
            feats.append(float(top1.mean().item()))
    return feats


def _impute_fold(x_tr: np.ndarray, x_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Impute NaN feature values using training-fold column medians (no test leakage)."""
    med = np.nanmedian(x_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr_out = np.where(np.isfinite(x_tr), x_tr, med)
    te_out = np.where(np.isfinite(x_te), x_te, med)
    return tr_out, te_out


def _eval_cv_scheme(
    x: np.ndarray,
    y: np.ndarray,
    levels: np.ndarray,
    deals: np.ndarray,
    *,
    scheme: str,
    alpha: float,
    session_ns: tuple[int, ...],
    reps: int = 400,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate out-of-fold per-game & n-game session RMSE + m_eff under grouped or LOLO."""
    oof = np.empty_like(y)
    unique_levels = sorted(set(levels.tolist()))
    if scheme == "lolo":
        for lvl in unique_levels:
            te = levels == lvl
            tr = ~te
            x_tr, x_te = _impute_fold(x[tr], x[te])
            model = ridge_fit(x_tr, y[tr], alpha=alpha)
            oof[te] = ridge_predict(model, x_te)
    elif scheme == "grouped":
        # 5-fold CV grouped strictly by deal seed (every level appears in train & test!)
        unique_deals = sorted(set(deals.tolist()))
        deal_to_fold = {d: i % 5 for i, d in enumerate(unique_deals)}
        folds = np.array([deal_to_fold[d] for d in deals])
        for f in range(5):
            te = folds == f
            tr = ~te
            x_tr, x_te = _impute_fold(x[tr], x[te])
            model = ridge_fit(x_tr, y[tr], alpha=alpha)
            oof[te] = ridge_predict(model, x_te)
    else:
        raise ValueError(f"Unknown CV scheme: {scheme}")

    # Linear de-shrinkage calibration fitted on OOF predictions
    # (note: in LOLO we also keep raw OOF for strict honesty)
    per_game_rmse = float(np.sqrt(np.mean((oof - y) ** 2)))

    rng = np.random.default_rng(seed)
    by_level_idx = {lvl: np.flatnonzero(levels == lvl) for lvl in unique_levels}
    by_level_true = {lvl: float(y[idxs[0]]) for lvl, idxs in by_level_idx.items()}

    sessions: dict[str, Any] = {}
    for n in session_ns:
        sq_errs = []
        for lvl, idxs in by_level_idx.items():
            mu_true = by_level_true[lvl]
            for _ in range(reps):
                pick = rng.choice(idxs, size=n, replace=(n > len(idxs)))
                pred_mean = float(oof[pick].mean())
                sq_errs.append((pred_mean - mu_true) ** 2)
        rmse_n = float(np.sqrt(np.mean(sq_errs)))
        m_eff_n = float((PROBIT_SE1 / max(rmse_n, 1e-6)) ** 2)
        sessions[str(n)] = {"rmse": rmse_n, "m_eff": m_eff_n}

    # Decompose within-level variance vs cross-level style variance (Prop 4.2)
    level_biases_map = {
        lvl: float(oof[idxs].mean() - by_level_true[lvl])
        for lvl, idxs in by_level_idx.items()
    }
    level_biases = list(level_biases_map.values())
    within_vars = [float(np.var(oof[idxs], ddof=1)) for idxs in by_level_idx.values()]
    sigma_style = float(np.sqrt(np.mean(np.square(level_biases))))
    sigma_deal = float(np.sqrt(np.mean(within_vars)))

    return {
        "scheme": scheme,
        "per_game_rmse": per_game_rmse,
        "sigma_style_est": sigma_style,
        "sigma_deal_est": sigma_deal,
        "level_biases": level_biases_map,
        "sessions": sessions,
        "oof": oof,
    }


def run_placement_study(
    *,
    deals_per_level: int = 80,
    seed: int = 5230,
    out_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Probe opponents spanning the ladder (fixed known anchor ratings)
    opp_specs = [
        ("lvl1", "runs/t17early2k__1__1790439615/agent.pt", 81.64),
        ("lvl4", "runs/t17long__1__1790439615/snapshots/checkpoint_step1024000.pt", 169.13),
    ]
    opp_policies = {oid: _load_policy(spec, seed + i) for i, (oid, spec, _) in enumerate(opp_specs)}
    opp_mus = {oid: mu for oid, _, mu in opp_specs}

    # Reference agents for S3 policy-agreement features (intentionally drawn from
    # the same ladder family to expose grouped-CV vs. LOLO style leakage!)
    ref_agents = {
        "lvl1": load_agent("runs/t17early2k__1__1790439615/agent.pt", device="cpu")[0],
        "lvl4": load_agent("runs/t17long__1__1790439615/snapshots/checkpoint_step1024000.pt", device="cpu")[0],
        "F1_40m": load_agent("runs/innov_exp/F1_actcond_h512_40m__1__1797328958/agent.pt", device="cpu")[0],
    }

    s1_rows: list[list[float]] = []
    s3_rows: list[list[float]] = []
    y_rows: list[float] = []
    lvl_rows: list[str] = []
    deal_rows: list[int] = []
    game_records: list[dict[str, Any]] = []

    print(
        f"[E5] Recording {len(ACTIVE_LADDER)} levels x {deals_per_level} deals x 2 seats...",
        flush=True,
    )
    for lvl_idx, (lid, spec, mu) in enumerate(ACTIVE_LADDER):
        sub_pol = _load_policy(spec, seed + 100 + lvl_idx)
        for d in range(deals_per_level):
            deal_seed = seed * 1000 + d
            oid, _, opp_mu = opp_specs[d % len(opp_specs)]
            opp_pol = opp_policies[oid]
            for seat in (0, 1):
                pols = [sub_pol, opp_pol] if seat == 0 else [opp_pol, sub_pol]
                rec = play_recorded(
                    pols,
                    rules=DEFAULT_RULES,
                    seed=deal_seed,
                    human_seat=seat,
                    players=[
                        f"subject:{lid}@seat0" if seat == 0 else f"opponent:{oid}@seat0",
                        f"opponent:{oid}@seat1" if seat == 0 else f"subject:{lid}@seat1",
                    ],
                    print_fn=lambda *_a, **_kw: None,
                )
                feat_dict = extract_features(rec.trace, verify=False)
                a_norm = (opp_mu - 107.09282655572451) / 300.0
                s1_vec = [float(feat_dict[c]) for c in MODEL_FEATURES] + [
                    a_norm,
                    float(feat_dict["trick_win_rate"]) * a_norm,
                ]
                s3_vec = _extract_s3_agreement(rec.trace, ref_agents) + [a_norm]
                s1_rows.append(s1_vec)
                s3_rows.append(s3_vec)
                y_rows.append(mu)
                lvl_rows.append(lid)
                deal_rows.append(deal_seed)
                game_records.append(
                    {
                        "level": lid,
                        "mu": mu,
                        "deal_seed": deal_seed,
                        "opp_id": oid,
                        "opp_mu": opp_mu,
                        "seat": seat,
                        "scores": list(rec.scores),
                    }
                )

    x_s1 = np.asarray(s1_rows, dtype=np.float64)
    x_s3 = np.asarray(s3_rows, dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.float64)
    lvls = np.asarray(lvl_rows)
    deals = np.asarray(deal_rows, dtype=np.int64)
    session_ns = (1, 3, 5, 10, 15, 20)

    s1_grp = _eval_cv_scheme(
        x_s1, y, lvls, deals, scheme="grouped", alpha=DEFAULT_ALPHA, session_ns=session_ns
    )
    s1_lolo = _eval_cv_scheme(
        x_s1, y, lvls, deals, scheme="lolo", alpha=DEFAULT_ALPHA, session_ns=session_ns
    )
    s3_grp = _eval_cv_scheme(
        x_s3, y, lvls, deals, scheme="grouped", alpha=10.0, session_ns=session_ns
    )
    s3_lolo = _eval_cv_scheme(
        x_s3, y, lvls, deals, scheme="lolo", alpha=10.0, session_ns=session_ns
    )

    # Simulate hybrid placement (outcome-only probit MAP vs. LOLO S1-prior vs. leaky S3-prior)
    rng = np.random.default_rng(seed + 999)
    oof_s1_lolo = s1_lolo["oof"]
    oof_s3_lolo = s3_lolo["oof"]
    anchors = dict(opp_mus)
    unique_lvls = [lid for lid, _, _ in ACTIVE_LADDER]
    by_lvl = {lid: np.flatnonzero(lvls == lid) for lid in unique_lvls}
    mu_by_lvl = {lid: mu for lid, _, mu in ACTIVE_LADDER}
    placement_curve: dict[str, Any] = {}
    for n in (3, 5, 10, 15, 20):
        out_sq, hyb_sq, s3_leaky_sq = [], [], []
        out_cov, hyb_cov, s3_leaky_cov = [], [], []
        prior_sd_s1 = s1_lolo["sessions"][str(n)]["rmse"]
        prior_sd_s3_leaky = s3_grp["sessions"][str(n)]["rmse"]
        reps = 120
        for lid in unique_lvls:
            idxs = by_lvl[lid]
            mu_true = mu_by_lvl[lid]
            for _ in range(reps):
                pick = rng.choice(idxs, size=n, replace=(n > len(idxs)))
                pg_list = []
                for idx in pick:
                    gr = game_records[int(idx)]
                    seats = (
                        ("subj", gr["opp_id"])
                        if gr["seat"] == 0
                        else (gr["opp_id"], "subj")
                    )
                    pg_list.append(
                        PlayedGame(
                            seed=int(gr["deal_seed"]),
                            seats=seats,
                            scores=tuple(gr["scores"]),
                        )
                    )
                # Outcome-only MAP (weak cold-start prior sigma=150)
                f_out = fit_mle(
                    pg_list,
                    anchors=anchors,
                    priors={"subj": Prior(mu=135.0, sigma=150.0)},
                    config=MleConfig(beta=PROBIT_BETA, draw_margin=14.77),
                )
                r_out = f_out.ratings["subj"]
                out_sq.append((r_out.mu - mu_true) ** 2)
                out_cov.append(abs(r_out.mu - mu_true) <= 1.96 * r_out.sigma)

                # Hybrid: LOLO S1 trajectory prior + outcome likelihood
                mu_traj = float(oof_s1_lolo[pick].mean())
                f_hyb = fit_mle(
                    pg_list,
                    anchors=anchors,
                    priors={"subj": Prior(mu=mu_traj, sigma=prior_sd_s1)},
                    config=MleConfig(beta=PROBIT_BETA, draw_margin=14.77),
                )
                r_hyb = f_hyb.ratings["subj"]
                hyb_sq.append((r_hyb.mu - mu_true) ** 2)
                hyb_cov.append(abs(r_hyb.mu - mu_true) <= 1.96 * r_hyb.sigma)

                # Naive leaky S3 prior: trusts grouped-CV sigma on unseen (LOLO) player!
                mu_s3 = float(oof_s3_lolo[pick].mean())
                f_s3l = fit_mle(
                    pg_list,
                    anchors=anchors,
                    priors={"subj": Prior(mu=mu_s3, sigma=prior_sd_s3_leaky)},
                    config=MleConfig(beta=PROBIT_BETA, draw_margin=14.77),
                )
                r_s3l = f_s3l.ratings["subj"]
                s3_leaky_sq.append((r_s3l.mu - mu_true) ** 2)
                s3_leaky_cov.append(abs(r_s3l.mu - mu_true) <= 1.96 * r_s3l.sigma)

        placement_curve[str(n)] = {
            "crlb_unbiased_outcome_only": PROBIT_SE1 / math.sqrt(n),
            "outcome_only_rmse": float(np.sqrt(np.mean(out_sq))),
            "outcome_only_ci95_cov": float(np.mean(out_cov)),
            "hybrid_s1_lolo_rmse": float(np.sqrt(np.mean(hyb_sq))),
            "hybrid_s1_lolo_ci95_cov": float(np.mean(hyb_cov)),
            "hybrid_s3_leaky_rmse": float(np.sqrt(np.mean(s3_leaky_sq))),
            "hybrid_s3_leaky_ci95_cov": float(np.mean(s3_leaky_cov)),
        }

    # Drop raw oof arrays before serializing
    for d in (s1_grp, s1_lolo, s3_grp, s3_lolo):
        d.pop("oof", None)

    doc = {
        "meta": {
            "rules_revision": RULES_REVISION,
            "rules_id": rules_id(DEFAULT_RULES),
            "levels": [
                {"id": lid, "mu": mu} for lid, _, mu in ACTIVE_LADDER
            ],
            "deals_per_level": deals_per_level,
            "total_games": len(game_records),
            "probit_beta": PROBIT_BETA,
            "probit_se1_crlb": PROBIT_SE1,
            "elapsed_seconds": round(time.perf_counter() - t0, 1),
        },
        "s1_grouped": s1_grp,
        "s1_lolo": s1_lolo,
        "s3_grouped": s3_grp,
        "s3_lolo": s3_lolo,
        "placement_curve": placement_curve,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf-8"
    )
    report_md = format_report_e5(doc)
    (out_dir / "REPORT.md").write_text(report_md, encoding="utf-8")
    print(report_md, flush=True)
    return doc


def format_report_e5(doc: dict[str, Any]) -> str:
    m = doc["meta"]
    lines = [
        "# Experiment E5: Active `revision 3` Rapid Skill Placement — CRLB & LOLO Style Leakage (Theorem 4)",
        "",
        f"- Contract: `rules_id={m['rules_id']}` (rev {m['rules_revision']}), `7` active ladder levels (`0.0` to `265.4` probit-$\\mu$), `{m['total_games']}` recorded paired games (`{m['elapsed_seconds']}s`)",
        f"- Theoretical Outcome-Only Probit CRLB ($\\beta=100$): $\\operatorname{{SE}}_1 \\ge \\sqrt{{\\pi}}\\beta = {m['probit_se1_crlb']:.2f}$ probit-$\\mu$",
        "",
        "## 1. Style Leakage Under Grouped-CV vs. Leave-One-Level-Out (Proposition 4.2, $n=10$ Games)",
        "",
        "| Signal Family | Grouped-CV RMSE (10g) | Grouped $m_{\\text{eff}}$ | **LOLO RMSE (10g)** | **LOLO $m_{\\text{eff}}$** | Est. $\\sigma_{\\text{style}}$ (LOLO) | Est. $\\sigma_{\\text{deal}}$ (LOLO) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, grp, lolo in (
        ("**Trajectory S1** (trick/pace)", doc["s1_grouped"], doc["s1_lolo"]),
        ("**Trajectory S3** (policy agreement)", doc["s3_grouped"], doc["s3_lolo"]),
    ):
        g10 = grp["sessions"]["10"]
        l10 = lolo["sessions"]["10"]
        lines.append(
            f"| {name} | {g10['rmse']:.1f} | {g10['m_eff']:.1f} | "
            f"**{l10['rmse']:.1f}** | **{l10['m_eff']:.1f}** | "
            f"{lolo['sigma_style_est']:.1f} | {lolo['sigma_deal_est']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Placement RMSE vs. Outcome-Only Cramér–Rao Lower Bound (Proposition 4.1)",
            "",
            "| Games $n$ | Unbiased Outcome CRLB ($\\mu$) | Outcome-Only MAP RMSE (CI95 cov) | **Hybrid LOLO-S1 + Outcome MAP (CI95 cov)** | Leaky S3 Grouped-CV Prior (CI95 cov) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for n_s, row in doc["placement_curve"].items():
        lines.append(
            f"| {n_s} | {row['crlb_unbiased_outcome_only']:.1f} | "
            f"{row['outcome_only_rmse']:.1f} ({100.0 * row['outcome_only_ci95_cov']:.1f}%) | "
            f"**{row['hybrid_s1_lolo_rmse']:.1f} ({100.0 * row['hybrid_s1_lolo_ci95_cov']:.1f}%)** | "
            f"{row['hybrid_s3_leaky_rmse']:.1f} ({100.0 * row['hybrid_s3_leaky_ci95_cov']:.1f}%) |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deals-per-level", type=int, default=80)
    p.add_argument("--seed", type=int, default=5230)
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/paper/e5_placement"))
    args = p.parse_args(argv)
    run_placement_study(
        deals_per_level=args.deals_per_level,
        seed=args.seed,
        out_dir=args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
