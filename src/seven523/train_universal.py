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
    p.add_argument("--nh-tables", type=str, default="all", help="'all' or e.g. '3x7' / '2x7,3x7,4x9'")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-timesteps", type=int, default=1_000_000)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--num-steps", type=int, default=64)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=3e-4)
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
    p.add_argument("--use-direct", type=_str2bool, default=True)
    p.add_argument("--allow-low-rank-direct", type=_str2bool, default=False)
    p.add_argument("--mask-inert-suit", type=_str2bool, default=True)
    p.add_argument("--belief-aux-coef", type=float, default=0.1)
    p.add_argument("--win-jump", type=float, default=1.0)
    p.add_argument("--opponent", type=str, default="league", choices=("random", "league"))
    p.add_argument("--league-slots", type=int, default=6)
    p.add_argument("--league-snapshot-every", type=int, default=15)
    p.add_argument(
        "--league-cohort-size",
        type=int,
        default=2,
        help="Active historical snapshots per rollout update (0 = all league-slots)",
    )
    p.add_argument(
        "--league-cohort-rotate",
        type=int,
        default=1,
        help="Updates between PFSP cohort re-draws",
    )
    p.add_argument("--league-latest-frac", type=float, default=0.5)
    p.add_argument("--league-random-frac", type=float, default=0.05)
    p.add_argument("--snapshot-interval", type=int, default=50)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--cuda", type=_str2bool, default=True)
    p.add_argument("--amp", type=_str2bool, default=True)
    return p.parse_args(argv)


def _build_opponent_slots(
    num_envs: int,
    opponent: str,
    seed: int,
    latest_pol: NeuralPolicy | None = None,
    hist_pols: list[NeuralPolicy] | list[tuple[str, NeuralPolicy]] | None = None,
    pfsp: UniversalPfspTracker | None = None,
    latest_frac: float = 0.5,
    random_frac: float = 0.05,
    cohort_size: int = 2,
) -> list[list[Policy]]:
    if opponent == "random" or latest_pol is None:
        return [
            [RandomBot(random.Random(seed + i * 100 + k)) for k in range(K_MAX)]
            for i in range(num_envs)
        ]
    raw_entries = list(hist_pols or [])
    hist_entries: list[tuple[str, NeuralPolicy]] = []
    for j, item in enumerate(raw_entries):
        if isinstance(item, tuple):
            hist_entries.append((str(item[0]), item[1]))
        else:
            hist_entries.append((f"hist_{j}", item))

    hist_ids = [hid for hid, _ in hist_entries]
    if hist_entries and pfsp is not None:
        raw_w = pfsp.weights(hist_ids)
        tot_w = sum(raw_w)
        full_probs = np.array([w / tot_w for w in raw_w], dtype=np.float64)
    elif hist_entries:
        full_probs = np.full((len(hist_entries),), 1.0 / len(hist_entries), dtype=np.float64)
    else:
        full_probs = np.empty((0,), dtype=np.float64)

    if 0 < cohort_size < len(hist_entries):
        rng_c = np.random.default_rng(seed)
        chosen = rng_c.choice(len(hist_entries), size=int(cohort_size), replace=False, p=full_probs)
        active_entries = [hist_entries[int(idx)] for idx in chosen]
        sub_w = full_probs[chosen]
        sub_sum = float(sub_w.sum())
        hist_weights = (sub_w / sub_sum).tolist() if sub_sum > 0.0 else [1.0 / len(active_entries)] * len(active_entries)
    else:
        active_entries = hist_entries
        hist_weights = full_probs.tolist()

    hist_frac = max(0.0, 1.0 - latest_frac - random_frac) if active_entries else 0.0
    l_frac = latest_frac + ((1.0 - latest_frac - random_frac) if not active_entries else 0.0)

    # Table-level historical challenger assignment: each env i draws 1 PFSP challenger
    # from the active cohort so opponent GPU batches stay large.
    slots: list[list[Policy]] = []
    for i in range(num_envs):
        row: list[Policy] = []
        if active_entries:
            rng_i = random.Random(seed + i * 131)
            challenger_idx = rng_i.choices(range(len(active_entries)), weights=hist_weights, k=1)[0]
            ch_id, ch_pol = active_entries[challenger_idx]
        else:
            ch_pol = latest_pol
            ch_id = "latest"
        for k in range(K_MAX):
            rng = random.Random(seed + i * 97 + k)
            members: list[tuple[float, Policy, str]] = [
                (random_frac, RandomBot(random.Random(seed + i * 1000 + k)), "random"),
                (l_frac, latest_pol, "latest"),
            ]
            if active_entries and hist_frac > 0.0:
                members.append((hist_frac, ch_pol, ch_id))
            ep_mix = EpisodeMixturePolicy(members, rng=rng)
            ep_mix.start_episode()
            row.append(ep_mix)
        slots.append(row)
    return slots


def train_universal(args: argparse.Namespace) -> Path:
    tables = parse_nh_tables(args.nh_tables)
    run_folder = args.run_dir / f"{args.exp_name}__{args.seed}__{int(time.time())}"
    run_folder.mkdir(parents=True, exist_ok=True)
    snap_dir = run_folder / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    args_doc = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
    }
    args_doc["reward_shaping"] = "terminal_win_nzs"
    args_doc["tables"] = [list(t) for t in tables]
    (run_folder / "args.json").write_text(json.dumps(args_doc, indent=2) + "\n", encoding="utf-8")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    agent = UniversalAgent(
        hidden=args.hidden_size,
        blocks=args.blocks,
        use_direct=args.use_direct,
        allow_low_rank_direct=args.allow_low_rank_direct,
    ).to(device)
    agent.reward_shaping = "terminal_win_nzs"
    agent.win_jump = float(args.win_jump)

    belief_head: UniversalBeliefAuxHead | None = (
        UniversalBeliefAuxHead(opp_dim=agent.opp_dim, trunk_dim=agent.hidden).to(device)
        if args.belief_aux_coef > 0.0
        else None
    )

    opt_params = list(agent.parameters())
    if belief_head is not None:
        opt_params.extend(belief_head.parameters())
    optimizer = torch.optim.Adam(opt_params, lr=args.learning_rate, eps=1e-5)

    pfsp = UniversalPfspTracker()
    latest_pol: NeuralPolicy | None = None
    hist_entries: list[tuple[str, NeuralPolicy]] = []
    if args.opponent == "league":
        latest_agent = copy.deepcopy(agent).eval()
        latest_pol = NeuralPolicy(latest_agent, DEFAULT_RULES, device=device, sample=True, seed=args.seed)

    opp_slots = _build_opponent_slots(
        args.num_envs,
        args.opponent,
        args.seed,
        latest_pol=latest_pol,
        hist_pols=hist_entries,
        pfsp=pfsp,
        latest_frac=args.league_latest_frac,
        random_frac=args.league_random_frac,
        cohort_size=args.league_cohort_size,
    )
    vec = FastUniversalCVecEnv(
        args.num_envs,
        tables=tables,
        seed=args.seed,
        win_jump=args.win_jump,
        opponent_slots=opp_slots,
        pfsp=pfsp,
    )
    if latest_pol is not None:
        vec.set_latest_policy(latest_pol)

    batch_size = args.num_envs * args.num_steps
    num_updates = max(1, args.total_timesteps // batch_size)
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
                latest_pol.agent.load_state_dict(agent.state_dict())
                added_snap = False
                if args.league_snapshot_every > 0 and update % args.league_snapshot_every == 0:
                    snap_ag = copy.deepcopy(agent).eval()
                    snap_pol = NeuralPolicy(
                        snap_ag, DEFAULT_RULES, device=device, sample=True, seed=args.seed + update
                    )
                    hist_entries.append((f"snap_{update}", snap_pol))
                    if len(hist_entries) > args.league_slots:
                        hist_entries.pop(0)
                    added_snap = True
                rotate_cohort = (
                    args.league_cohort_size > 0
                    and len(hist_entries) > args.league_cohort_size
                    and args.league_cohort_rotate > 0
                    and update % args.league_cohort_rotate == 0
                )
                if added_snap or rotate_cohort:
                    new_slots = _build_opponent_slots(
                        args.num_envs,
                        args.opponent,
                        args.seed + update * 7919,
                        latest_pol=latest_pol,
                        hist_pols=hist_entries,
                        pfsp=pfsp,
                        latest_frac=args.league_latest_frac,
                        random_frac=args.league_random_frac,
                        cohort_size=args.league_cohort_size,
                    )
                    vec.refresh_opponents(new_slots)
                    for pid_k in list(vec._pid_to_policy):
                        if pid_k >= 2:
                            vec.reset_pid_cursors(pid_k, cache=cache)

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
                save_universal_agent(
                    snap_dir / f"checkpoint_step{global_step}.pt",
                    agent,
                    extra={"args": args_doc, "step": global_step},
                )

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
