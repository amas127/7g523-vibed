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
    inds = np.arange(n)

    clipfracs: list[float] = []
    spurious_clipfracs: list[float] = []
    suit_active_fracs: list[float] = []
    ent_tpls: list[float] = []
    ent_suits: list[float] = []
    belief_losses: list[float] = []

    pg_loss = torch.tensor(0.0)
    v_loss = torch.tensor(0.0)
    entropy_loss = torch.tensor(0.0)
    approx_kl = torch.tensor(0.0)
    old_approx_kl = torch.tensor(0.0)

    params: list[nn.Parameter] = list(agent.parameters())
    if belief_head is not None and config.belief_aux_coef > 0.0:
        params.extend(belief_head.parameters())

    use_amp = bool(config.amp and batch.ego.device.type == "cuda")
    for _epoch in range(config.update_epochs):
        np.random.shuffle(inds)
        for start in range(0, n, mb_size):
            mb = inds[start : start + mb_size]
            mb_ev_len = batch.event_lengths[mb]
            t_mb = max(1, int(mb_ev_len.max().item()))
            mb_ev_rec = batch.event_records[mb, :t_mb]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                _, newlogprob, entropy, newvalue, u_tilde, trunk_h = (
                    agent.get_action_and_value_universal(
                        batch.ego[mb],
                        batch.opp_feats[mb],
                        batch.opp_mask[mb],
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
                    clipfracs.append(float(clipped.float().mean().item()))

                    diag = agent._last_diag
                    if diag is not None:
                        ent_tpls.append(float(diag["ent_tpl"].item()))
                        ent_suits.append(float(diag["ent_suit"].item()))
                        sa = diag["suit_active"]
                        suit_active_fracs.append(float(sa.mean().item()))
                        inert = sa < 0.5
                        if config.mask_inert_suit:
                            spurious_clipfracs.append(0.0)
                        else:
                            spurious_clipfracs.append(float((clipped & inert).float().mean().item()))

                mb_adv = batch.advantages[mb]
                if config.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                if config.clip_vloss:
                    v_unclipped = (newvalue - batch.returns[mb]) ** 2
                    v_clipped = batch.values[mb] + torch.clamp(
                        newvalue - batch.values[mb], -config.clip_coef, config.clip_coef
                    )
                    v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - batch.returns[mb]) ** 2).mean()
                else:
                    v_loss = 0.5 * ((newvalue - batch.returns[mb]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - config.ent_coef * entropy_loss + config.vf_coef * v_loss

                if belief_head is not None and config.belief_aux_coef > 0.0:
                    b_loss = belief_head.loss(
                        u_tilde,
                        trunk_h,
                        batch.ego[mb],
                        batch.opp_feats[mb],
                        batch.opp_mask[mb],
                        batch.card_loc[mb],
                        batch.opp_hidden_pts[mb],
                        batch.stock_pts[mb],
                    )
                    belief_losses.append(float(b_loss.detach().item()))
                    loss = loss + config.belief_aux_coef * b_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, config.max_grad_norm)
            optimizer.step()

        if config.target_kl is not None and approx_kl.item() > config.target_kl:
            break

    y_pred = batch.values.detach().cpu().numpy()
    y_true = batch.returns.detach().cpu().numpy()
    var_y = float(np.var(y_true))
    explained_var = float("nan") if var_y == 0.0 else float(1.0 - np.var(y_true - y_pred) / var_y)

    return {
        "pg_loss": float(pg_loss.item()),
        "v_loss": float(v_loss.item()),
        "entropy": float(entropy_loss.item()),
        "ent_tpl": float(np.mean(ent_tpls)) if ent_tpls else 0.0,
        "ent_suit": float(np.mean(ent_suits)) if ent_suits else 0.0,
        "suit_active_frac": float(np.mean(suit_active_fracs)) if suit_active_fracs else 0.0,
        "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
        "spurious_inert_clipfrac": float(np.mean(spurious_clipfracs)) if spurious_clipfracs else 0.0,
        "approx_kl": float(approx_kl.item()),
        "old_approx_kl": float(old_approx_kl.item()),
        "explained_variance": explained_var,
        "belief_loss": float(np.mean(belief_losses)) if belief_losses else 0.0,
    }
