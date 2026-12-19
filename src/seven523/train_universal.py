"""C99-accelerated PPO trainer for the universal (N, H)-invariant ``UniversalAgent``."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .cards import NUM_CARDS
from .fastenv_nh import FastUniversalCVecEnv
from .networks import NeuralPolicy
from .policies import EpisodeMixturePolicy, Policy, RandomBot
from .ppo import compute_gae
from .rules import DEFAULT_RULES
from .universal import (
    EGO_DIM,
    K_MAX,
    NUM_UNIV_TEMPLATES,
    OPP_FEAT_DIM,
    T_MAX,
    UniversalPfspTracker,
    parse_nh_tables,
)
from .universal_net import (
    UniversalAgent,
    UniversalBeliefAuxHead,
    UniversalEventCache,
    save_universal_agent,
    set_universal_compile,
)
from .universal_ppo import UniversalPPOConfig, UniversalRolloutBatch, universal_ppo_update


def _str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    low = v.strip().lower()
    if low in ("1", "true", "yes", "y", "on"):
        return True
    if low in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value {v!r}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp-name", type=str, default="univ_nh")
    p.add_argument("--run-dir", type=Path, default=Path("runs"))
    p.add_argument(
        "--nh-tables",
        type=str,
        default="core",
        help="'core' (N=2..4,H=5..9), 'all', or e.g. '3x7' / '2..4x5..9'",
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-timesteps", type=int, default=150_000_000)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-steps", type=int, default=64)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=8e-4)
    p.add_argument("--lr-schedule", type=str, default="cosine", choices=("constant", "cosine"))
    p.add_argument("--lr-floor", type=float, default=2e-5)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.1)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=None)
    p.add_argument("--hidden-size", type=int, default=512)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--event-dim", type=int, default=64)
    p.add_argument("--opp-dim", type=int, default=128)
    p.add_argument("--act-dim", type=int, default=64)
    p.add_argument(
        "--nh-table-weights",
        type=str,
        default="sqrt_n",
        choices=("sqrt_n", "linear_n", "uniform"),
        help="Sampling weight distribution across (N, H) tables",
    )
    p.add_argument("--use-direct", type=_str2bool, default=True)
    p.add_argument("--allow-low-rank-direct", type=_str2bool, default=False)
    p.add_argument("--mask-inert-suit", type=_str2bool, default=True)
    p.add_argument("--belief-aux-coef", type=float, default=0.15)
    p.add_argument("--win-jump", type=float, default=1.0)
    p.add_argument(
        "--reward-shaping",
        type=str,
        default="arcsin_nzs",
        choices=("terminal_win_nzs", "arcsin_nzs"),
    )
    p.add_argument("--arcsin-mix", type=float, default=0.5)
    p.add_argument("--opponent", type=str, default="league", choices=("random", "league"))
    p.add_argument("--league-slots", type=int, default=6)
    p.add_argument("--league-snapshot-every", type=int, default=30)
    p.add_argument(
        "--self-play-refresh",
        type=int,
        default=25,
        help="Updates between latest self-play opponent weight refreshes",
    )
    p.add_argument(
        "--league-cohort-size",
        type=int,
        default=0,
        help="Active historical snapshots per rollout update (0 = all league-slots)",
    )
    p.add_argument(
        "--league-cohort-rotate",
        type=int,
        default=20,
        help="Updates between PFSP cohort re-draws",
    )
    p.add_argument("--league-latest-frac", type=float, default=0.5)
    p.add_argument("--league-random-frac", type=float, default=0.05)
    p.add_argument("--snapshot-interval", type=int, default=200)
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--cuda", type=_str2bool, default=True)
    p.add_argument("--amp", type=_str2bool, default=True)
    p.add_argument(
        "--compile",
        type=_str2bool,
        default=True,
        help="Enable torch.compile Triton fusion for ActCond kernels on CUDA",
    )
    return p.parse_args(argv)


def _build_persistent_opponent_slots(
    num_envs: int,
    opponent: str,
    seed: int,
    latest_pol: NeuralPolicy | None = None,
    hist_pols: list[NeuralPolicy] | None = None,
    slot_snap_ids: list[str] | None = None,
    random_frac: float = 0.05,
) -> list[list[Policy]]:
    """Build persistent per-(env, seat) ``EpisodeMixturePolicy`` instances once at startup."""
    if opponent == "random" or latest_pol is None:
        return [
            [RandomBot(random.Random(seed + i * 100 + k)) for k in range(K_MAX)]
            for i in range(num_envs)
        ]
    h_pols = list(hist_pols or [])
    h_ids = list(slot_snap_ids or [f"init_{s}" for s in range(len(h_pols))])
    l_init = max(1e-6, 1.0 - float(random_frac))
    slots: list[list[Policy]] = []
    for i in range(num_envs):
        row: list[Policy] = []
        for k in range(K_MAX):
            rng = random.Random(seed + i * 97 + k)
            members: list[tuple[float, Policy, str]] = [
                (float(random_frac), RandomBot(random.Random(seed + i * 1000 + k)), "random"),
                (l_init, latest_pol, "latest"),
            ]
            for s, hp in enumerate(h_pols):
                members.append((0.0, hp, h_ids[s]))
            ep_mix = EpisodeMixturePolicy(members, rng=rng)
            ep_mix.start_episode()
            row.append(ep_mix)
        slots.append(row)
    return slots


def _update_persistent_league_weights(
    opp_slots: list[list[Policy]],
    slot_snap_ids: list[str],
    filled_slots: int,
    pfsp: UniversalPfspTracker,
    *,
    latest_frac: float,
    random_frac: float,
    cohort_size: int,
    seed: int,
) -> list[float]:
    """Update ``EpisodeMixturePolicy`` weights in-place without disturbing active episodes."""
    n_hist = len(slot_snap_ids)
    r_w = float(random_frac)
    if filled_slots <= 0 or n_hist <= 0:
        weights_vec = [r_w, max(1e-6, 1.0 - r_w)] + [0.0] * n_hist
    else:
        active_ids = slot_snap_ids[:filled_slots]
        raw_w = pfsp.weights_smoothed(active_ids)
        tot_w = sum(raw_w)
        full_probs = np.array([w / tot_w for w in raw_w], dtype=np.float64)
        slot_probs = np.zeros((n_hist,), dtype=np.float64)
        if 0 < cohort_size < filled_slots:
            rng_c = np.random.default_rng(seed)
            chosen = rng_c.choice(filled_slots, size=int(cohort_size), replace=False, p=full_probs)
            sub_w = full_probs[chosen]
            sub_sum = float(sub_w.sum())
            if sub_sum > 0.0:
                slot_probs[chosen] = sub_w / sub_sum
            else:
                slot_probs[chosen] = 1.0 / float(len(chosen))
        else:
            slot_probs[:filled_slots] = full_probs
        hist_frac = max(0.0, 1.0 - float(latest_frac) - r_w)
        weights_vec = [r_w, float(latest_frac)] + [hist_frac * float(p) for p in slot_probs]

    for row in opp_slots:
        for pol in row:
            if isinstance(pol, EpisodeMixturePolicy):
                pol.set_weights(weights_vec)
    return weights_vec


def train_universal(args: argparse.Namespace) -> Path:
    tables = parse_nh_tables(args.nh_tables)
    run_folder = args.run_dir / f"{args.exp_name}__{args.seed}__{int(time.time())}"
    run_folder.mkdir(parents=True, exist_ok=True)
    snap_dir = run_folder / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    eff_arcsin_mix = float(args.arcsin_mix) if args.reward_shaping == "arcsin_nzs" else 0.0
    args_doc = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
    }
    args_doc["reward_shaping"] = args.reward_shaping
    args_doc["arcsin_mix"] = eff_arcsin_mix
    args_doc["tables"] = [list(t) for t in tables]
    (run_folder / "args.json").write_text(json.dumps(args_doc, indent=2) + "\n", encoding="utf-8")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    set_universal_compile(bool(args.compile and device.type == "cuda"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    agent = UniversalAgent(
        hidden=args.hidden_size,
        blocks=args.blocks,
        event_dim=args.event_dim,
        opp_dim=args.opp_dim,
        act_dim=args.act_dim,
        use_direct=args.use_direct,
        allow_low_rank_direct=args.allow_low_rank_direct,
    ).to(device)
    agent.reward_shaping = args.reward_shaping
    agent.win_jump = float(args.win_jump)
    agent.arcsin_mix = eff_arcsin_mix

    belief_head: UniversalBeliefAuxHead | None = (
        UniversalBeliefAuxHead(opp_dim=agent.opp_dim, trunk_dim=agent.hidden).to(device)
        if args.belief_aux_coef > 0.0
        else None
    )

    opt_params = list(agent.parameters())
    if belief_head is not None:
        opt_params.extend(belief_head.parameters())
    optimizer = torch.optim.Adam(
        opt_params,
        lr=args.learning_rate,
        eps=1e-5,
        fused=(device.type == "cuda"),
    )

    pfsp = UniversalPfspTracker()
    latest_pol: NeuralPolicy | None = None
    n_hist = max(0, int(args.league_slots)) if args.opponent == "league" else 0
    hist_pols: list[NeuralPolicy] = []
    slot_snap_ids: list[str] = [f"init_{s}" for s in range(n_hist)]
    filled_slots = 0
    league_reservoir: list[tuple[str, dict[str, torch.Tensor]]] = []
    league_rng = random.Random(args.seed + 99991)
    if args.opponent == "league":
        latest_agent = copy.deepcopy(agent).eval()
        latest_pol = NeuralPolicy(latest_agent, DEFAULT_RULES, device=device, sample=True, seed=args.seed)
        for s in range(n_hist):
            h_ag = copy.deepcopy(agent).eval()
            hist_pols.append(
                NeuralPolicy(h_ag, DEFAULT_RULES, device=device, sample=True, seed=args.seed + 100 + s)
            )

    opp_slots = _build_persistent_opponent_slots(
        args.num_envs,
        args.opponent,
        args.seed,
        latest_pol=latest_pol,
        hist_pols=hist_pols,
        slot_snap_ids=slot_snap_ids,
        random_frac=args.league_random_frac,
    )
    if args.opponent == "league":
        _update_persistent_league_weights(
            opp_slots,
            slot_snap_ids,
            filled_slots,
            pfsp,
            latest_frac=args.league_latest_frac,
            random_frac=args.league_random_frac,
            cohort_size=args.league_cohort_size,
            seed=args.seed,
        )
    vec = FastUniversalCVecEnv(
        args.num_envs,
        tables=tables,
        seed=args.seed,
        win_jump=args.win_jump,
        arcsin_mix=eff_arcsin_mix,
        opponent_slots=opp_slots,
        pfsp=pfsp,
        table_weight_mode=args.nh_table_weights,
    )
    if latest_pol is not None:
        vec.set_latest_policy(latest_pol)

    batch_size = args.num_envs * args.num_steps
    num_updates = max(1, math.ceil(args.total_timesteps / batch_size))
    ppo_cfg = UniversalPPOConfig(
        num_minibatches=args.num_minibatches,
        update_epochs=args.update_epochs,
        clip_coef=args.clip_coef,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        target_kl=args.target_kl,
        mask_inert_suit=args.mask_inert_suit,
        belief_aux_coef=args.belief_aux_coef,
        amp=args.amp,
    )
    active_tpl_t = torch.from_numpy(vec.active_tpl_idx_np).to(device)
    cache = UniversalEventCache(args.num_envs, event_dim=agent.event_dim, device=device)

    vec.reset()
    next_done = torch.zeros(args.num_envs, dtype=torch.float32, device=device)
    ep_rets: deque[float] = deque(maxlen=100)
    ep_lens: deque[int] = deque(maxlen=100)
    global_step = 0
    t_start = time.perf_counter()

    csv_file = (run_folder / "metrics.csv").open("w", newline="", encoding="utf-8")
    csv_cols = [
        "update", "global_step", "sps", "ep_return", "ep_length",
        "pg_loss", "v_loss", "entropy", "ent_tpl", "ent_suit",
        "suit_active_frac", "clipfrac", "spurious_inert_clipfrac",
        "approx_kl", "old_approx_kl", "explained_variance", "belief_loss",
    ]
    writer = csv.DictWriter(csv_file, fieldnames=csv_cols)
    writer.writeheader()

    try:
        for update in range(1, num_updates + 1):
            if args.lr_schedule == "cosine":
                frac = float(update - 1) / float(max(1, num_updates))
                lr_now = args.lr_floor + 0.5 * (args.learning_rate - args.lr_floor) * (
                    1.0 + math.cos(math.pi * frac)
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

            rollout = vec.collect_rollout(
                agent,
                args.num_steps,
                device,
                cache=cache,
                next_done=next_done,
                amp=args.amp,
                mask_inert_suit=args.mask_inert_suit,
            )
            global_step += batch_size
            for info in rollout["finished_infos"]:
                ep_rets.append(float(info["ep_return"]))
                ep_lens.append(int(info["ep_length"]))

            next_done = rollout["next_done"]
            advantages, returns = compute_gae(
                rollout["rewards"],
                rollout["values"],
                rollout["dones"],
                rollout["next_value"],
                next_done,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
            )

            max_t_rollout = int(rollout["max_t"])
            flat_batch = UniversalRolloutBatch(
                ego=rollout["ego"].reshape(-1, EGO_DIM),
                opp_feats=rollout["opp_feats"].reshape(-1, vec.max_opps, OPP_FEAT_DIM),
                opp_mask=rollout["opp_mask"].reshape(-1, vec.max_opps),
                event_records=rollout["event_records"].reshape(-1, max_t_rollout, 2),
                event_lengths=rollout["event_lengths"].reshape(-1),
                actions=rollout["actions"].reshape(-1, 2),
                logprobs=rollout["logprobs"].reshape(-1),
                advantages=advantages.reshape(-1),
                returns=returns.reshape(-1),
                values=rollout["values"].reshape(-1),
                action_masks=rollout["action_masks"].reshape(-1, NUM_UNIV_TEMPLATES + 4),
                card_loc=rollout["card_loc"].reshape(-1, NUM_CARDS),
                opp_hidden_pts=rollout["opp_hidden_pts"].reshape(-1, K_MAX),
                stock_pts=rollout["stock_pts"].reshape(-1),
            )

            metrics = universal_ppo_update(
                agent,
                optimizer,
                flat_batch,
                ppo_cfg,
                belief_head=belief_head,
                active_tpl_idx=active_tpl_t,
            )

            if args.opponent == "league" and latest_pol is not None:
                if args.self_play_refresh > 0 and update % args.self_play_refresh == 0:
                    latest_pol.agent.load_state_dict(agent.state_dict())
                    vec.reset_policy_cursors(latest_pol, cache=cache)

                added_snap = False
                if (
                    n_hist > 0
                    and args.league_snapshot_every > 0
                    and update % args.league_snapshot_every == 0
                ):
                    snap_id = f"snap_{update}"
                    cpu_sd = {
                        k: v.detach().cpu().clone() for k, v in agent.state_dict().items()
                    }
                    league_reservoir.append((snap_id, cpu_sd))
                    # Bound reservoir CPU RAM (~550 MB max) on 150M+ runs while preserving
                    # both early/mid historical milestones and the recent 24-snapshot frontier.
                    if len(league_reservoir) > 64:
                        active_set = set(slot_snap_ids)
                        older_limit = len(league_reservoir) - 24
                        thin_candidates = [
                            idx
                            for idx in range(1, older_limit, 2)
                            if league_reservoir[idx][0] not in active_set
                        ]
                        if not thin_candidates:
                            thin_candidates = [
                                idx
                                for idx in range(0, older_limit)
                                if league_reservoir[idx][0] not in active_set
                            ]
                        if thin_candidates:
                            del league_reservoir[league_rng.choice(thin_candidates)]
                    modified_slots: list[int] = []
                    if filled_slots < n_hist:
                        s = filled_slots
                        filled_slots += 1
                        hist_pols[s].agent.load_state_dict(cpu_sd)
                        pfsp.reset_member(snap_id)
                        slot_snap_ids[s] = snap_id
                        modified_slots.append(s)
                    else:
                        # Slot-0 historical milestone guard: keep a permanent old/mid anchor
                        if n_hist >= 2 and len(league_reservoir) >= 4:
                            id0 = slot_snap_ids[0]
                            if (
                                pfsp.total_games(id0) >= 80.0
                                and pfsp.smoothed_win_rate(id0) > 0.72
                            ) or (len(league_reservoir) % 3 == 0):
                                active_frontier = set(slot_snap_ids[1:])
                                older_pool = league_reservoir[: max(1, len(league_reservoir) // 2)]
                                cand_older = [
                                    item for item in older_pool if item[0] not in active_frontier
                                ] or older_pool
                                m_id, m_sd = league_rng.choice(cand_older)
                                if m_id != id0:
                                    hist_pols[0].agent.load_state_dict(m_sd)
                                    pfsp.reset_member(m_id)
                                    slot_snap_ids[0] = m_id
                                    modified_slots.append(0)

                        # Frontier easiest-slot eviction (never evict toughest low-wr slots)
                        frontier = list(range(1, n_hist)) if n_hist >= 2 else [0]
                        evict_idx = -1
                        best_wr = 0.70
                        for idx_s in frontier:
                            hid = slot_snap_ids[idx_s]
                            if pfsp.total_games(hid) >= 80.0:
                                wr = pfsp.smoothed_win_rate(hid)
                                if wr > best_wr:
                                    best_wr = wr
                                    evict_idx = idx_s
                        if evict_idx < 0:
                            ready = [
                                (pfsp.smoothed_win_rate(slot_snap_ids[idx_s]), idx_s)
                                for idx_s in frontier
                                if pfsp.total_games(slot_snap_ids[idx_s]) >= 80.0
                            ]
                            if ready:
                                evict_idx = max(ready)[1]
                            else:
                                evict_idx = league_rng.choice(frontier)

                        if league_rng.random() < 0.75:
                            pick_id, pick_sd = snap_id, cpu_sd
                        else:
                            lo = int(len(league_reservoir) * 0.65)
                            active_ids = set(slot_snap_ids)
                            recent_pool = [
                                item
                                for item in league_reservoir[lo:]
                                if item[0] not in active_ids
                            ]
                            pick_id, pick_sd = (
                                league_rng.choice(recent_pool)
                                if recent_pool
                                else (snap_id, cpu_sd)
                            )
                        hist_pols[evict_idx].agent.load_state_dict(pick_sd)
                        pfsp.reset_member(pick_id)
                        slot_snap_ids[evict_idx] = pick_id
                        modified_slots.append(evict_idx)

                    for s in modified_slots:
                        new_sid = slot_snap_ids[s]
                        hp = hist_pols[s]
                        for row in opp_slots:
                            for pol in row:
                                if isinstance(pol, EpisodeMixturePolicy):
                                    old_w = pol.members[2 + s][0]
                                    pol.members[2 + s] = (old_w, hp, new_sid)
                        vec.reset_policy_cursors(hp, cache=cache)

                    pfsp.decay(0.85)
                    added_snap = True

                rotate_cohort = (
                    args.league_cohort_size > 0
                    and filled_slots > args.league_cohort_size
                    and args.league_cohort_rotate > 0
                    and update % args.league_cohort_rotate == 0
                )
                if added_snap or rotate_cohort:
                    _update_persistent_league_weights(
                        opp_slots,
                        slot_snap_ids,
                        filled_slots,
                        pfsp,
                        latest_frac=args.league_latest_frac,
                        random_frac=args.league_random_frac,
                        cohort_size=args.league_cohort_size,
                        seed=args.seed + update * 7919,
                    )

            sps = global_step / max(1e-6, time.perf_counter() - t_start)
            mean_ret = float(np.mean(ep_rets)) if ep_rets else 0.0
            mean_len = float(np.mean(ep_lens)) if ep_lens else 0.0
            row = {
                "update": update,
                "global_step": global_step,
                "sps": round(sps, 1),
                "ep_return": round(mean_ret, 4),
                "ep_length": round(mean_len, 2),
                **{k: round(v, 5) for k, v in metrics.items()},
            }
            writer.writerow(row)
            csv_file.flush()

            if args.log_interval > 0 and (update % args.log_interval == 0 or update == num_updates):
                print(
                    f"update {update}/{num_updates}  step {global_step}  "
                    f"ep_ret {mean_ret:+.3f}  v_loss {metrics['v_loss']:.3f}  "
                    f"bel_loss {metrics['belief_loss']:.3f}  sp_clip {metrics['spurious_inert_clipfrac']:.4f}  "
                    f"sps {sps:.0f}",
                    flush=True,
                )

            if args.snapshot_interval > 0 and update % args.snapshot_interval == 0:
                snap_extra: dict[str, Any] = {"args": args_doc, "step": global_step}
                save_universal_agent(
                    snap_dir / f"checkpoint_step{global_step}.pt",
                    agent,
                    extra=snap_extra,
                )
                rolling_extra = dict(snap_extra)
                if belief_head is not None:
                    rolling_extra["belief_state_dict"] = belief_head.state_dict()
                tmp_ckpt = run_folder / "agent.pt.tmp"
                save_universal_agent(tmp_ckpt, agent, extra=rolling_extra)
                tmp_ckpt.replace(run_folder / "agent.pt")

        extra_out: dict[str, Any] = {"args": args_doc, "step": global_step}
        if belief_head is not None:
            extra_out["belief_state_dict"] = belief_head.state_dict()
        save_universal_agent(run_folder / "agent.pt", agent, extra=extra_out)
    finally:
        csv_file.close()
        vec.close()

    return run_folder


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_folder = train_universal(args)
    print(f"universal run written to {run_folder}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
