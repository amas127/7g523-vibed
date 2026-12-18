"""Single-pass PPO update for ``UniversalAgent`` + ``UniversalBeliefAuxHead``."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .universal_net import UniversalAgent, UniversalBeliefAuxHead

__all__ = [
    "UniversalPPOConfig",
    "UniversalRolloutBatch",
    "universal_ppo_update",
]


@dataclass(frozen=True, slots=True)
class UniversalPPOConfig:
    num_minibatches: int = 16
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.1
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None
    mask_inert_suit: bool = True
    belief_aux_coef: float = 0.15
    amp: bool = True


@dataclass(frozen=True, slots=True)
class UniversalRolloutBatch:
    ego: torch.Tensor
    opp_feats: torch.Tensor
    opp_mask: torch.Tensor
    event_records: torch.Tensor
    event_lengths: torch.Tensor
    actions: torch.Tensor
    logprobs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    values: torch.Tensor
    action_masks: torch.Tensor
    card_loc: torch.Tensor
    opp_hidden_pts: torch.Tensor
    stock_pts: torch.Tensor

    @property
    def size(self) -> int:
        return int(self.ego.shape[0])


def universal_ppo_update(
    agent: UniversalAgent,
    optimizer: torch.optim.Optimizer,
    batch: UniversalRolloutBatch,
    config: UniversalPPOConfig,
    *,
    belief_head: UniversalBeliefAuxHead | None = None,
    active_tpl_idx: torch.Tensor | None = None,
) -> dict[str, float]:
    """Run clipped PPO + optional ``UniversalBeliefAuxHead`` in a single trunk pass."""
    n = batch.size
    mb_size = max(1, n // config.num_minibatches)
    device = batch.ego.device
    inds = np.arange(n, dtype=np.int64)
    ev_lens_cpu = batch.event_lengths.detach().cpu().numpy()

    n_mb_done = 0
    clipfrac_sum = torch.zeros((), dtype=torch.float32, device=device)
    spurious_clip_sum = torch.zeros((), dtype=torch.float32, device=device)
    suit_active_sum = torch.zeros((), dtype=torch.float32, device=device)
    ent_tpl_sum = torch.zeros((), dtype=torch.float32, device=device)
    ent_suit_sum = torch.zeros((), dtype=torch.float32, device=device)
    belief_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
    has_diag = False
    has_belief = belief_head is not None and config.belief_aux_coef > 0.0

    pg_loss = torch.zeros((), dtype=torch.float32, device=device)
    v_loss = torch.zeros((), dtype=torch.float32, device=device)
    entropy_loss = torch.zeros((), dtype=torch.float32, device=device)
    approx_kl = torch.zeros((), dtype=torch.float32, device=device)
    old_approx_kl = torch.zeros((), dtype=torch.float32, device=device)

    params: list[nn.Parameter] = list(agent.parameters())
    if has_belief:
        assert belief_head is not None
        params.extend(belief_head.parameters())

    use_amp = bool(config.amp and device.type == "cuda")
    for _epoch in range(config.update_epochs):
        np.random.shuffle(inds)
        inds_gpu = torch.from_numpy(inds).to(device, non_blocking=True)
        for start in range(0, n, mb_size):
            end = min(start + mb_size, n)
            mb_np = inds[start:end]
            mb = inds_gpu[start:end]
            t_mb = max(1, int(ev_lens_cpu[mb_np].max()))
            mb_ev_len = batch.event_lengths[mb]
            mb_ev_rec = batch.event_records[mb, :t_mb]
            mb_ego = batch.ego[mb]
            mb_oppf = batch.opp_feats[mb]
            mb_oppm = batch.opp_mask[mb]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                _, newlogprob, entropy, newvalue, u_tilde, trunk_h = (
                    agent.get_action_and_value_universal(
                        mb_ego,
                        mb_oppf,
                        mb_oppm,
                        mb_ev_rec,
                        mb_ev_len,
                        batch.action_masks[mb],
                        batch.actions[mb].T,
                        mask_inert_suit=config.mask_inert_suit,
                        active_tpl_idx=active_tpl_idx,
                    )
                )

                logratio = newlogprob - batch.logprobs[mb]
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    clipped = (ratio - 1.0).abs() > config.clip_coef
                    clipfrac_sum = clipfrac_sum + clipped.float().mean()
                    n_mb_done += 1

                    diag = agent._last_diag
                    if diag is not None:
                        has_diag = True
                        ent_tpl_sum = ent_tpl_sum + diag["ent_tpl"].float()
                        ent_suit_sum = ent_suit_sum + diag["ent_suit"].float()
                        sa = diag["suit_active"]
                        suit_active_sum = suit_active_sum + sa.float().mean()
                        if not config.mask_inert_suit:
                            spurious_clip_sum = spurious_clip_sum + (clipped & (sa < 0.5)).float().mean()

                mb_adv = batch.advantages[mb]
                if config.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                mb_ret = batch.returns[mb]
                if config.clip_vloss:
                    mb_val = batch.values[mb]
                    v_unclipped = (newvalue - mb_ret) ** 2
                    v_clipped = mb_val + torch.clamp(
                        newvalue - mb_val, -config.clip_coef, config.clip_coef
                    )
                    v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - mb_ret) ** 2).mean()
                else:
                    v_loss = 0.5 * ((newvalue - mb_ret) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - config.ent_coef * entropy_loss + config.vf_coef * v_loss

                if has_belief:
                    assert belief_head is not None
                    b_loss = belief_head.loss(
                        u_tilde,
                        trunk_h,
                        mb_ego,
                        mb_oppf,
                        mb_oppm,
                        batch.card_loc[mb],
                        batch.opp_hidden_pts[mb],
                        batch.stock_pts[mb],
                    )
                    belief_loss_sum = belief_loss_sum + b_loss.detach().float()
                    loss = loss + config.belief_aux_coef * b_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, config.max_grad_norm)
            optimizer.step()

        if config.target_kl is not None and approx_kl.item() > config.target_kl:
            break

    with torch.no_grad():
        y_pred = batch.values.detach().float()
        y_true = batch.returns.detach().float()
        var_y = torch.var(y_true, correction=0)
        var_diff = torch.var(y_true - y_pred, correction=0)
        denom = float(max(1, n_mb_done))
        packed_stats = torch.stack(
            [
                pg_loss.detach().float(),
                v_loss.detach().float(),
                entropy_loss.detach().float(),
                ent_tpl_sum / denom if has_diag else torch.zeros((), device=device),
                ent_suit_sum / denom if has_diag else torch.zeros((), device=device),
                suit_active_sum / denom if has_diag else torch.zeros((), device=device),
                clipfrac_sum / denom if n_mb_done > 0 else torch.zeros((), device=device),
                spurious_clip_sum / denom if has_diag else torch.zeros((), device=device),
                approx_kl.detach().float(),
                old_approx_kl.detach().float(),
                belief_loss_sum / denom if (has_belief and n_mb_done > 0) else torch.zeros((), device=device),
                var_y,
                var_diff,
            ]
        ).cpu().tolist()

    var_y_f = float(packed_stats[11])
    explained_var = float("nan") if var_y_f == 0.0 else float(1.0 - float(packed_stats[12]) / var_y_f)

    return {
        "pg_loss": float(packed_stats[0]),
        "v_loss": float(packed_stats[1]),
        "entropy": float(packed_stats[2]),
        "ent_tpl": float(packed_stats[3]),
        "ent_suit": float(packed_stats[4]),
        "suit_active_frac": float(packed_stats[5]),
        "clipfrac": float(packed_stats[6]),
        "spurious_inert_clipfrac": float(packed_stats[7]),
        "approx_kl": float(packed_stats[8]),
        "old_approx_kl": float(packed_stats[9]),
        "explained_variance": explained_var,
        "belief_loss": float(packed_stats[10]),
    }
