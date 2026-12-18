"""Universal (N, H)-invariant neural architecture and training-only belief head.

Implements ``UniversalAgent``, ``UniversalActionConditionedHead``,
``exact_universal_suit_active``, ``UniversalBeliefAuxHead``, and checkpoint
helpers (``save_universal_agent``, ``load_universal_agent``, ``load_any_agent``).

See ``docs/intent/universal-nh-spec.md`` for full architectural details.
"""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cards import CARD_ORDER, NATURAL_INDEX, NUM_CARDS, POINT_VALUE, Rank
from .combos import FAMILY, ComboKind
from .universal import (
    EGO_DIM,
    H_MAX,
    K_MAX,
    NUM_UNIV_TEMPLATES,
    OPP_FEAT_DIM,
    SUIT_N,
    UNIVERSAL_CATALOG,
    UNIVERSAL_SCHEMA,
    UNIV_NVEC,
)

__all__ = [
    "UniversalActionConditionedHead",
    "UniversalAgent",
    "UniversalBeliefAuxHead",
    "UniversalEventCache",
    "UniversalPolicyBank",
    "exact_universal_suit_active",
    "is_universal_checkpoint",
    "load_any_agent",
    "load_universal_agent",
    "save_universal_agent",
    "set_universal_compile",
    "universal_compile_enabled",
]

_UNIVERSAL_COMPILE_ENABLED: bool = True
_COMPILE_DIRS_READY: bool = False
_COMPILED_DYN_FEAT: Any = None
_COMPILED_ACTCOND_CORE: Any = None
_COMPILED_BANK_ACTCOND: Any = None


def set_universal_compile(enabled: bool) -> None:
    """Enable or disable ``torch.compile`` Triton fusion for CUDA ActCond kernels."""
    global _UNIVERSAL_COMPILE_ENABLED
    _UNIVERSAL_COMPILE_ENABLED = bool(enabled)


def universal_compile_enabled() -> bool:
    """True iff ``torch.compile`` Triton fusion is enabled for CUDA ActCond kernels."""
    return _UNIVERSAL_COMPILE_ENABLED


def _ensure_compile_cache_dirs() -> None:
    global _COMPILE_DIRS_READY
    if _COMPILE_DIRS_READY:
        return
    uid = os.getuid() if hasattr(os, "getuid") else 0
    if "TRITON_CACHE_DIR" not in os.environ:
        home = Path.home()
        home_triton = home / ".triton"
        writable = (
            os.access(home_triton, os.W_OK)
            if home_triton.exists()
            else os.access(home, os.W_OK)
        )
        if not writable:
            os.environ["TRITON_CACHE_DIR"] = f"/tmp/triton_cache_{uid}"
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/tmp/torchinductor_{uid}")
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    _COMPILE_DIRS_READY = True


def _compute_universal_dyn_feat(
    ego_dt: torch.Tensor,
    c2r: torch.Tensor,
    rank_pts: torch.Tensor,
    act_need: torch.Tensor,
    act_size: torch.Tensor,
    act_is_pass: torch.Tensor,
    act_family: torch.Tensor,
    act_is_non_bomb: torch.Tensor,
    act_is_non_big_bomb: torch.Tensor,
    act_is_single_joker: torch.Tensor,
) -> torch.Tensor:
    bsz = ego_dt.shape[0]
    m_act = act_need.shape[0]
    dt = ego_dt.dtype
    hand54 = ego_dt[:, :54]
    hand_counts = hand54 @ c2r
    hand_size = hand54.sum(dim=1, keepdim=True)
    h_table = (ego_dt[:, 141:142] * float(H_MAX)).clamp(min=1.0)
    draw_empty = (ego_dt[:, 80:81] <= 1e-6).to(dt)

    res_counts = (hand_counts.unsqueeze(1) - act_need.unsqueeze(0)).clamp(min=0.0)
    act_sz = act_size.view(1, m_act, 1)
    cards_left = (hand_size.unsqueeze(1) - act_sz).clamp(min=0.0)

    non_pass_mask = (~act_is_pass).to(dt).view(1, m_act, 1)
    empties_hand = (
        (hand_size.unsqueeze(1) > 0.5).to(dt)
        * (cards_left <= 0.5).to(dt)
        * non_pass_mask
    )
    triggers_dig = empties_hand * draw_empty.unsqueeze(1)
    pts_left = torch.matmul(res_counts, rank_pts).unsqueeze(-1)

    pairs_before = (hand_counts >= 1.5).to(dt).sum(dim=-1, keepdim=True).unsqueeze(1)
    pairs_after = (res_counts >= 1.5).to(dt).sum(dim=-1, keepdim=True)
    bombs3_before = (hand_counts >= 2.5).to(dt).sum(dim=-1, keepdim=True).unsqueeze(1)
    bombs3_after = (res_counts >= 2.5).to(dt).sum(dim=-1, keepdim=True)
    bombs4_before = (hand_counts >= 3.5).to(dt).sum(dim=-1, keepdim=True).unsqueeze(1)
    bombs4_after = (res_counts >= 3.5).to(dt).sum(dim=-1, keepdim=True)

    joker_before = ((hand_counts[:, 12:13] >= 0.5) & (hand_counts[:, 13:14] >= 0.5)).to(dt).unsqueeze(1)
    joker_after = ((res_counts[:, :, 12:13] >= 0.5) & (res_counts[:, :, 13:14] >= 0.5)).to(dt)

    breaks_pair = ((pairs_before - pairs_after) > 0.5).to(dt) * (act_family == 0).to(dt).view(1, m_act, 1)
    breaks_bomb3 = ((bombs3_before - bombs3_after) > 0.5).to(dt) * act_is_non_bomb.to(dt).view(1, m_act, 1)
    breaks_bomb4 = ((bombs4_before - bombs4_after) > 0.5).to(dt) * act_is_non_big_bomb.to(dt).view(1, m_act, 1)
    breaks_joker = ((joker_before - joker_after) > 0.5).to(dt) * act_is_single_joker.to(dt).view(1, m_act, 1)
    singletons_after = ((res_counts > 0.5) & (res_counts < 1.5)).to(dt).sum(dim=-1, keepdim=True)

    h_b = h_table.unsqueeze(1)
    half_h = (0.5 * h_b).clamp(min=1.0)
    return torch.cat(
        [
            res_counts * 0.25,
            act_sz.expand(bsz, -1, -1) / h_b,
            cards_left / h_b,
            cards_left / float(H_MAX),
            empties_hand,
            triggers_dig,
            pts_left,
            pairs_after / half_h,
            pairs_after / 13.0,
            bombs3_after / 6.0,
            bombs4_after / 6.0,
            joker_after,
            breaks_pair,
            breaks_bomb3,
            breaks_bomb4,
            breaks_joker,
            singletons_after / h_b,
            singletons_after / 15.0,
        ],
        dim=-1,
    )


def _actcond_core(
    hidden: torch.Tensor,
    ego: torch.Tensor,
    c2r: torch.Tensor,
    rank_pts: torch.Tensor,
    act_need: torch.Tensor,
    act_size: torch.Tensor,
    act_static: torch.Tensor,
    act_family: torch.Tensor,
    act_is_pass: torch.Tensor,
    act_is_non_bomb: torch.Tensor,
    act_is_non_big_bomb: torch.Tensor,
    act_is_single_joker: torch.Tensor,
    static_w: torch.Tensor,
    static_b: torch.Tensor,
    dyn_w: torch.Tensor,
    ao_w: torch.Tensor,
    ao_b: torch.Tensor,
    film_w: torch.Tensor,
    film_b: torch.Tensor,
    score_w: torch.Tensor,
    score_b: torch.Tensor,
) -> torch.Tensor:
    with torch.set_grad_enabled(ego.requires_grad):
        dyn_feat = _compute_universal_dyn_feat(
            ego,
            c2r.to(ego.dtype),
            rank_pts.to(ego.dtype),
            act_need.to(ego.dtype),
            act_size.to(ego.dtype),
            act_is_pass,
            act_family,
            act_is_non_bomb,
            act_is_non_big_bomb,
            act_is_single_joker,
        )
    st = F.linear(act_static, static_w, static_b).unsqueeze(0)
    dy = F.linear(dyn_feat.to(dyn_w.dtype), dyn_w)
    h_act = F.silu(st + dy)
    act_emb = F.linear(h_act, ao_w, ao_b)
    gate, bias = F.linear(hidden, film_w, film_b).chunk(2, dim=-1)
    fused = F.silu(act_emb * (1.0 + gate.unsqueeze(1)) + bias.unsqueeze(1))
    return F.linear(fused, score_w, score_b).squeeze(-1)


def _bank_actcond_core(
    df_g: torch.Tensor,
    st_emb_sub: torch.Tensor,
    dyn_w: torch.Tensor,
    ao_w: torch.Tensor,
    ao_b: torch.Tensor,
    th: torch.Tensor,
    flm_w: torch.Tensor,
    flm_b: torch.Tensor,
    sc_w: torch.Tensor,
    sc_b: torch.Tensor,
) -> torch.Tensor:
    pa, bp, m_act, _ = st_emb_sub.shape[0], th.shape[1], st_emb_sub.shape[2], 0
    act_dim = st_emb_sub.shape[3]
    h_act = F.silu(st_emb_sub + torch.bmm(df_g, dyn_w).view(pa, bp, m_act, act_dim))
    a_emb = torch.baddbmm(ao_b, h_act.view(pa, bp * m_act, act_dim), ao_w).view(
        pa, bp, m_act, act_dim
    )
    gate, bias = torch.baddbmm(flm_b, th, flm_w).chunk(2, dim=-1)
    fused = F.silu(a_emb * (1.0 + gate.unsqueeze(2)) + bias.unsqueeze(2))
    return torch.baddbmm(sc_b, fused.view(pa, bp * m_act, act_dim), sc_w).view(pa, bp, m_act)


def _run_dyn_feat(ego_dt: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
    global _COMPILED_DYN_FEAT, _UNIVERSAL_COMPILE_ENABLED
    if _UNIVERSAL_COMPILE_ENABLED and ego_dt.is_cuda:
        try:
            if _COMPILED_DYN_FEAT is None:
                _ensure_compile_cache_dirs()
                _COMPILED_DYN_FEAT = torch.compile(_compute_universal_dyn_feat, dynamic=True)
            return _COMPILED_DYN_FEAT(ego_dt, *args)
        except Exception:
            _UNIVERSAL_COMPILE_ENABLED = False
    return _compute_universal_dyn_feat(ego_dt, *args)


def _run_actcond_core(hidden: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
    global _COMPILED_ACTCOND_CORE, _UNIVERSAL_COMPILE_ENABLED
    if _UNIVERSAL_COMPILE_ENABLED and hidden.is_cuda:
        try:
            if _COMPILED_ACTCOND_CORE is None:
                _ensure_compile_cache_dirs()
                _COMPILED_ACTCOND_CORE = torch.compile(_actcond_core, dynamic=True)
            return _COMPILED_ACTCOND_CORE(hidden, *args)
        except Exception:
            _UNIVERSAL_COMPILE_ENABLED = False
    return _actcond_core(hidden, *args)


def _run_bank_actcond_core(df_g: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
    global _COMPILED_BANK_ACTCOND, _UNIVERSAL_COMPILE_ENABLED
    if _UNIVERSAL_COMPILE_ENABLED and df_g.is_cuda:
        try:
            if _COMPILED_BANK_ACTCOND is None:
                _ensure_compile_cache_dirs()
                _COMPILED_BANK_ACTCOND = torch.compile(_bank_actcond_core, dynamic=True)
            return _COMPILED_BANK_ACTCOND(df_g, *args)
        except Exception:
            _UNIVERSAL_COMPILE_ENABLED = False
    return _bank_actcond_core(df_g, *args)


def _layer_init(layer: nn.Linear, std: float = 2.0**0.5, bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


def _build_universal_action_tables() -> dict[str, torch.Tensor]:
    """Static lookup tensors for 54 cards and 318 universal templates."""
    card_to_rank = torch.zeros(NUM_CARDS, 15, dtype=torch.float32)
    card_to_nat = torch.zeros(NUM_CARDS, 13, dtype=torch.float32)
    rank_suit_cids = torch.zeros(15, 4, dtype=torch.long)
    for cid, card in enumerate(CARD_ORDER):
        r_idx = int(card.rank)
        card_to_rank[cid, r_idx] = 1.0
        if card.rank in NATURAL_INDEX:
            card_to_nat[cid, NATURAL_INDEX[card.rank]] = 1.0
        if card.suit is not None:
            rank_suit_cids[r_idx, int(card.suit)] = cid

    rank_pts = torch.zeros(15, dtype=torch.float32)
    for rank, pts in POINT_VALUE.items():
        rank_pts[int(rank)] = float(pts) / 100.0

    m = NUM_UNIV_TEMPLATES
    act_need = torch.zeros(m, 15, dtype=torch.float32)
    act_size = torch.zeros(m, dtype=torch.float32)
    act_static = torch.zeros(m, 25, dtype=torch.float32)
    act_top_rank = torch.zeros(m, dtype=torch.long)
    act_top_need = torch.zeros(m, dtype=torch.float32)
    act_family = torch.full((m,), -1, dtype=torch.long)
    act_is_pass = torch.zeros(m, dtype=torch.bool)
    act_is_non_bomb = torch.zeros(m, dtype=torch.bool)
    act_is_non_big_bomb = torch.zeros(m, dtype=torch.bool)
    act_is_single_joker = torch.zeros(m, dtype=torch.bool)
    act_suit_eligible = torch.zeros(m, dtype=torch.bool)

    kind_map = {
        ComboKind.SINGLE: 0,
        ComboKind.PAIR: 1,
        ComboKind.STRAIGHT: 2,
        ComboKind.CONSECUTIVE_PAIRS: 3,
        ComboKind.SMALL_BOMB: 4,
        ComboKind.BIG_BOMB: 5,
        None: 6,
    }

    for i, action in enumerate(UNIVERSAL_CATALOG):
        k = action.kind
        act_static[i, kind_map[k]] = 1.0
        if k is None:
            act_is_pass[i] = True
            act_is_non_bomb[i] = True
            act_is_non_big_bomb[i] = True
            continue
        tot = 0
        pts_spent = 0.0
        for rank, count in action.need:
            act_need[i, int(rank)] = float(count)
            tot += count
            pts_spent += POINT_VALUE.get(rank, 0) * count
            if rank in NATURAL_INDEX:
                act_static[i, 12 + NATURAL_INDEX[rank]] = 1.0
        act_size[i] = float(tot)
        is_bomb = k in (ComboKind.SMALL_BOMB, ComboKind.BIG_BOMB)
        is_joker_bomb = k is ComboKind.SMALL_BOMB and len(action.ranks) == 2
        if is_bomb:
            tr_int = max(int(r) for r in action.ranks)
            act_top_rank[i] = tr_int
            act_top_need[i] = 0.0
        else:
            tr_int = max(int(r) for r in action.ranks)
            act_top_rank[i] = tr_int
            act_top_need[i] = 2.0 if k in (ComboKind.PAIR, ComboKind.CONSECUTIVE_PAIRS) else 1.0
            act_family[i] = int(FAMILY[k])
            act_is_non_bomb[i] = True
            if tr_int not in (int(Rank.SMALL_JOKER), int(Rank.BIG_JOKER)):
                act_suit_eligible[i] = True
            if k is ComboKind.SINGLE and tr_int in (int(Rank.SMALL_JOKER), int(Rank.BIG_JOKER)):
                act_is_single_joker[i] = True
        if k is not ComboKind.BIG_BOMB:
            act_is_non_big_bomb[i] = True

        act_static[i, 7] = float(tot) / float(H_MAX)
        act_static[i, 8] = float(tr_int) / 14.0
        act_static[i, 9] = pts_spent / 50.0
        act_static[i, 10] = 1.0 if is_bomb else 0.0
        act_static[i, 11] = 1.0 if is_joker_bomb else 0.0

    return {
        "card_to_rank": card_to_rank,
        "card_to_nat": card_to_nat,
        "rank_suit_cids": rank_suit_cids,
        "rank_pts": rank_pts,
        "act_need": act_need,
        "act_size": act_size,
        "act_static": act_static,
        "act_top_rank": act_top_rank,
        "act_top_need": act_top_need,
        "act_family": act_family,
        "act_is_pass": act_is_pass,
        "act_is_non_bomb": act_is_non_bomb,
        "act_is_non_big_bomb": act_is_non_big_bomb,
        "act_is_single_joker": act_is_single_joker,
        "act_suit_eligible": act_suit_eligible,
    }


_UNIV_SUIT_CACHE: dict[torch.device, dict[str, torch.Tensor]] = {}


def _univ_suit_tables(device: torch.device) -> dict[str, torch.Tensor]:
    cached = _UNIV_SUIT_CACHE.get(device)
    if cached is None:
        raw = _build_universal_action_tables()
        cached = {
            "card_to_rank": raw["card_to_rank"].to(device),
            "rank_suit_cids": raw["rank_suit_cids"].to(device),
            "act_top_rank": raw["act_top_rank"].to(device),
            "act_top_need": raw["act_top_need"].to(device),
            "act_family": raw["act_family"].to(device),
            "act_size": raw["act_size"].to(device),
            "act_suit_eligible": raw["act_suit_eligible"].to(device),
        }
        _UNIV_SUIT_CACHE[device] = cached
    return cached


def exact_universal_suit_active(
    ego: torch.Tensor,
    tpl: torch.Tensor,
    tables: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact Quotient-MDP suit-active indicator over the 318 universal templates."""
    if tables is None:
        tables = _univ_suit_tables(ego.device)
    hand54 = ego[:, :54]
    hand_counts = hand54 @ tables["card_to_rank"]  # (B, 15)
    top_r = tables["act_top_rank"][tpl]  # (B,)
    top_need = tables["act_top_need"][tpl]  # (B,)
    elig = tables["act_suit_eligible"][tpl]  # (B,)

    held_top = hand_counts.gather(1, top_r.unsqueeze(1)).squeeze(1)
    has_choice = held_top > (top_need + 0.5)

    # Check if facing a same-(family, size, top_rank) non-bomb incumbent
    inc_present = ego[:, 73:79].sum(dim=-1) > 0.5
    inc_non_bomb = ego[:, 77:79].sum(dim=-1) < 0.5
    inc_is_pair_fam = (ego[:, 74] + ego[:, 76]) > 0.5
    inc_family = inc_is_pair_fam.long()
    inc_size = torch.round(ego[:, 143] * float(H_MAX)).long()
    inc_top_rank = ego[:, 54:69].argmax(dim=-1)
    inc_top_suit = ego[:, 69:73].argmax(dim=-1)

    tpl_family = tables["act_family"][tpl]
    tpl_size = tables["act_size"][tpl].long()
    same_rank_inc = (
        inc_present
        & inc_non_bomb
        & (inc_family == tpl_family)
        & (inc_size == tpl_size)
        & (inc_top_rank == top_r)
    )

    # Gather held 4-suit flags for top_r: shape (B, 4)
    cids = tables["rank_suit_cids"][top_r]  # (B, 4)
    held_suits = hand54.gather(1, cids)  # (B, 4)
    suit_idx = torch.arange(4, device=ego.device).unsqueeze(0)
    avail_above = (held_suits * (suit_idx > inc_top_suit.unsqueeze(1)).to(ego.dtype)).sum(dim=-1)
    beating_choice = (~same_rank_inc) | (avail_above > 1.5)

    return (elig & has_choice & beating_choice).to(ego.dtype)


class UniversalActionConditionedHead(nn.Module):
    """Catalog-general FiLM afterstate scorer + full-rank direct head over 318 templates."""

    def __init__(
        self,
        hidden: int,
        act_dim: int = 64,
        use_direct: bool = True,
        actor_out_std: float = 0.01,
    ) -> None:
        super().__init__()
        tables = _build_universal_action_tables()
        self.register_buffer("card_to_rank", tables["card_to_rank"], persistent=False)
        self.register_buffer("rank_pts", tables["rank_pts"], persistent=False)
        self.register_buffer("act_need", tables["act_need"], persistent=False)
        self.register_buffer("act_size", tables["act_size"], persistent=False)
        self.register_buffer("act_static", tables["act_static"], persistent=False)
        self.register_buffer("act_family", tables["act_family"], persistent=False)
        self.register_buffer("act_is_pass", tables["act_is_pass"], persistent=False)
        self.register_buffer("act_is_non_bomb", tables["act_is_non_bomb"], persistent=False)
        self.register_buffer("act_is_non_big_bomb", tables["act_is_non_big_bomb"], persistent=False)
        self.register_buffer("act_is_single_joker", tables["act_is_single_joker"], persistent=False)

        self.n_tpl = NUM_UNIV_TEMPLATES
        self.n_extra = UNIV_NVEC[1]
        self.act_dim = int(act_dim)
        self.use_direct = bool(use_direct)

        self.static_proj = _layer_init(nn.Linear(25, self.act_dim))
        self.dyn_proj = _layer_init(nn.Linear(32, self.act_dim, bias=False))
        self.act_out = _layer_init(nn.Linear(self.act_dim, self.act_dim))
        self.state_film = _layer_init(nn.Linear(hidden, self.act_dim * 2), std=0.5)
        self.score_out = _layer_init(nn.Linear(self.act_dim, 1), std=actor_out_std)
        self.direct_head: nn.Module | None = (
            _layer_init(nn.Linear(hidden, self.n_tpl), std=actor_out_std)
            if self.use_direct
            else None
        )
        self.extra_head = _layer_init(nn.Linear(hidden, self.n_extra), std=actor_out_std)

    def forward(
        self,
        hidden: torch.Tensor,
        ego: torch.Tensor,
        active_tpl_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        slice_active = active_tpl_idx is not None and active_tpl_idx.numel() < self.n_tpl
        if slice_active:
            assert active_tpl_idx is not None
            act_need = self.act_need[active_tpl_idx]
            act_size = self.act_size[active_tpl_idx]
            act_static = self.act_static[active_tpl_idx]
            act_is_pass = self.act_is_pass[active_tpl_idx]
            act_family = self.act_family[active_tpl_idx]
            act_is_non_bomb = self.act_is_non_bomb[active_tpl_idx]
            act_is_non_big_bomb = self.act_is_non_big_bomb[active_tpl_idx]
            act_is_single_joker = self.act_is_single_joker[active_tpl_idx]
        else:
            act_need = self.act_need
            act_size = self.act_size
            act_static = self.act_static
            act_is_pass = self.act_is_pass
            act_family = self.act_family
            act_is_non_bomb = self.act_is_non_bomb
            act_is_non_big_bomb = self.act_is_non_big_bomb
            act_is_single_joker = self.act_is_single_joker

        sub_logits = _run_actcond_core(
            hidden,
            ego,
            self.card_to_rank,
            self.rank_pts,
            act_need,
            act_size,
            act_static,
            act_family,
            act_is_pass,
            act_is_non_bomb,
            act_is_non_big_bomb,
            act_is_single_joker,
            self.static_proj.weight,
            self.static_proj.bias,
            self.dyn_proj.weight,
            self.act_out.weight,
            self.act_out.bias,
            self.state_film.weight,
            self.state_film.bias,
            self.score_out.weight,
            self.score_out.bias,
        )
        if self.direct_head is not None:
            if slice_active:
                assert active_tpl_idx is not None
                sub_logits = sub_logits + F.linear(
                    hidden, self.direct_head.weight[active_tpl_idx], self.direct_head.bias[active_tpl_idx]
                )
            else:
                sub_logits = sub_logits + self.direct_head(hidden)

        if slice_active:
            assert active_tpl_idx is not None
            tpl_logits = sub_logits.new_full((ego.shape[0], self.n_tpl), -1e8)
            tpl_logits[:, active_tpl_idx] = sub_logits
        else:
            tpl_logits = sub_logits
        return torch.cat([tpl_logits, self.extra_head(hidden)], dim=-1).float()


class _CategoricalMasked(torch.distributions.Categorical):
    def __init__(self, logits: torch.Tensor, mask: torch.Tensor) -> None:
        self.mask = mask
        super().__init__(logits=logits.masked_fill(~mask, -1e8))

    def entropy(self) -> torch.Tensor:
        p_log_p = self.logits * self.probs
        p_log_p = p_log_p.masked_fill(~self.mask, 0.0)
        return -p_log_p.sum(-1)


class UniversalEventCache:
    """GPU incremental event cache indexed by ``slot_id = env_idx * 10 + seat``."""

    def __init__(
        self,
        num_envs: int,
        *,
        max_players: int = 10,
        event_dim: int = 64,
        device: str | torch.device = "cpu",
    ) -> None:
        n_slots = int(num_envs) * int(max_players)
        self.num_envs = int(num_envs)
        self.max_players = int(max_players)
        self.event_dim = int(event_dim)
        self.device = torch.device(device)
        self.initialized = torch.zeros(n_slots, dtype=torch.bool, device=self.device)
        self.h_gru = torch.zeros(n_slots, self.event_dim, dtype=torch.float32, device=self.device)
        self.ev_sum = torch.zeros(
            n_slots, K_MAX, self.event_dim, dtype=torch.float32, device=self.device
        )
        self.ev_last = torch.zeros(
            n_slots, K_MAX, self.event_dim, dtype=torch.float32, device=self.device
        )
        self.ev_cnt = torch.zeros(n_slots, K_MAX, dtype=torch.int64, device=self.device)

    def reset_env(self, env_idx: int) -> None:
        start = int(env_idx) * self.max_players
        self.initialized[start : start + self.max_players] = False

    def reset_slots(self, slot_ids: torch.Tensor) -> None:
        if slot_ids.numel() > 0:
            self.initialized[slot_ids] = False


class UniversalAgent(nn.Module):
    """Stateless (N, H)-invariant actor-critic generalizing ``obs_v5`` + ``ActCond``."""

    is_universal: bool = True

    def __init__(
        self,
        hidden: int = 512,
        activation: str = "silu",
        blocks: int = 3,
        event_dim: int = 64,
        opp_dim: int = 128,
        act_dim: int = 64,
        use_direct: bool = True,
        allow_low_rank_direct: bool = False,
        actor_out_std: float = 0.01,
    ) -> None:
        super().__init__()
        if use_direct and not allow_low_rank_direct and int(hidden) < NUM_UNIV_TEMPLATES:
            raise ValueError(
                f"UniversalAgent with use_direct=True requires hidden >= {NUM_UNIV_TEMPLATES} "
                f"(Proposition 2.2 full rank), got hidden={hidden}"
            )
        if activation not in ("silu", "relu", "gelu"):
            raise ValueError(f"unsupported activation {activation!r}")
        act_cls = {"silu": nn.SiLU, "relu": nn.ReLU, "gelu": nn.GELU}[activation]

        self.hidden = int(hidden)
        self.activation = str(activation)
        self.blocks_n = int(blocks)
        self.event_dim = int(event_dim)
        self.opp_dim = int(opp_dim)
        self.act_dim = int(act_dim)
        self.use_direct = bool(use_direct)
        self.allow_low_rank_direct = bool(allow_low_rank_direct)
        self.actor_out_std = float(actor_out_std)
        self.nvec = torch.as_tensor(list(UNIV_NVEC), dtype=torch.long)
        self._nvec_list = list(UNIV_NVEC)
        self._last_diag: dict[str, torch.Tensor] | None = None

        # Static tables for ego card enrichment + event expansion
        tables = _build_universal_action_tables()
        self.register_buffer("card_to_rank", tables["card_to_rank"], persistent=False)
        self.register_buffer("card_to_nat", tables["card_to_nat"], persistent=False)
        bit_shifts = torch.arange(NUM_CARDS, dtype=torch.int64)
        self.register_buffer("bit_shifts", bit_shifts, persistent=False)

        # 1. Causal public-event GRU_global
        self.event_mlp = nn.Sequential(
            _layer_init(nn.Linear(72, self.event_dim)),
            nn.SiLU(),
            _layer_init(nn.Linear(self.event_dim, self.event_dim)),
        )
        self.gru_global = nn.GRU(self.event_dim, self.event_dim, batch_first=True)
        for name, param in self.gru_global.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0.0)
            else:
                nn.init.orthogonal_(param, 1.0)
        self.z_global_init = nn.Parameter(torch.zeros(self.event_dim))
        self.z_no_event = nn.Parameter(torch.zeros(self.event_dim))

        # 2. Seat-relative opponent ring GRUs (involution-reverse avoids pack_padded_sequence)
        opp_in = OPP_FEAT_DIM + 2 * self.event_dim + 1  # 54 + 128 + 1 = 183
        self.opp_proj = _layer_init(nn.Linear(opp_in, self.opp_dim))
        self.gru_opp_fwd = nn.GRU(self.opp_dim, self.opp_dim // 2, batch_first=True)
        self.gru_opp_rev = nn.GRU(self.opp_dim, self.opp_dim // 2, batch_first=True)
        for gru in (self.gru_opp_fwd, self.gru_opp_rev):
            for name, param in gru.named_parameters():
                if "bias" in name:
                    nn.init.constant_(param, 0.0)
                else:
                    nn.init.orthogonal_(param, 1.0)

        # 3. Shared Pre-Norm residual trunk: ego_enriched(210) + z_global(64) + u_pool(256) = 530
        trunk_in = (EGO_DIM + 45) + self.event_dim + (2 * self.opp_dim)
        self.trunk_in = nn.Sequential(
            _layer_init(nn.Linear(trunk_in, self.hidden)),
            act_cls(),
        )
        self.trunk_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(self.hidden),
                    _layer_init(nn.Linear(self.hidden, self.hidden)),
                    act_cls(),
                    _layer_init(nn.Linear(self.hidden, self.hidden), std=0.5),
                )
                for _ in range(self.blocks_n)
            ]
        )
        self.trunk_norm = nn.LayerNorm(self.hidden)

        self.critic = _layer_init(nn.Linear(self.hidden, 1), std=1.0)
        self.actor = UniversalActionConditionedHead(
            self.hidden,
            act_dim=self.act_dim,
            use_direct=self.use_direct,
            actor_out_std=self.actor_out_std,
        )

    def _expand_events(
        self,
        event_records: torch.Tensor,
        event_lengths: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expand int64[B, T, 2] into NaN-safe float32[B, T, 72] zeroed on pads."""
        bsz, t_mb, _ = event_records.shape
        device = event_records.device
        t_idx = torch.arange(t_mb, device=device).unsqueeze(0)  # (1, T_mb)
        valid_mask = t_idx < event_lengths.unsqueeze(1)  # (B, T_mb)

        word0 = event_records[:, :, 0]  # (B, T_mb)
        word1 = event_records[:, :, 1]  # (B, T_mb)

        cards = ((word0.unsqueeze(-1) >> self.bit_shifts.view(1, 1, NUM_CARDS)) & 1).to(dtype)
        rel_seat = word1 & 0xF
        n_raw = (word1 >> 4) & 0xF
        n_safe = n_raw.clamp(min=2).to(dtype)
        kind_id = (word1 >> 8) & 0x7
        size_f = ((word1 >> 11) & 0x3F).to(dtype) / float(H_MAX)
        is_pass = ((word1 >> 17) & 1).to(dtype)
        opens_trick = ((word1 >> 18) & 1).to(dtype)
        went_out = ((word1 >> 19) & 1).to(dtype)

        kind_oh = F.one_hot(kind_id.clamp(0, 6), 7)[:, :, :6].to(dtype)

        r_f = rel_seat.to(dtype)
        ang = (2.0 * torch.pi) * r_f / n_safe
        geom = torch.stack(
            [
                (rel_seat == 0).to(dtype),
                (rel_seat == 1).to(dtype),
                (rel_seat == (n_raw - 1)).to(dtype),
                r_f / n_safe,
                (n_safe - r_f) / n_safe,
                torch.sin(ang),
                torch.cos(ang),
                1.0 / n_safe,
            ],
            dim=-1,
        )

        ev = torch.cat(
            [
                cards,
                kind_oh,
                size_f.unsqueeze(-1),
                is_pass.unsqueeze(-1),
                opens_trick.unsqueeze(-1),
                went_out.unsqueeze(-1),
                geom,
            ],
            dim=-1,
        )
        ev = ev * valid_mask.unsqueeze(-1).to(dtype)
        return ev, valid_mask, rel_seat

    def _encode_opp_and_trunk(
        self,
        ego: torch.Tensor,
        opp_feats: torch.Tensor,
        opp_mask: torch.Tensor,
        z_global: torch.Tensor,
        z_last: torch.Tensor,
        z_mean: torch.Tensor,
        has_acted: torch.Tensor,
        *,
        active_tpl_idx: torch.Tensor | None = None,
        compute_actor: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = ego.shape[0]
        dtype = ego.dtype
        device = ego.device
        k_w = opp_feats.shape[1]
        d_half = self.opp_dim // 2

        opp_in = torch.cat([opp_feats, z_last[:, :k_w], z_mean[:, :k_w], has_acted[:, :k_w]], dim=-1)
        opp_emb = F.silu(self.opp_proj(opp_in)) * opp_mask[:, :k_w].unsqueeze(-1).to(dtype)
        opp_lens = opp_mask[:, :k_w].sum(dim=1).clamp(min=1)

        uf, _ = self.gru_opp_fwd(opp_emb)
        hf_last = uf.gather(1, (opp_lens - 1).view(bsz, 1, 1).expand(bsz, 1, d_half)).squeeze(1)

        k_idx = torch.arange(k_w, device=device).unsqueeze(0)
        rev_idx_1d = (opp_lens.unsqueeze(1) - 1 - k_idx).clamp(min=0)
        opp_emb_rev = opp_emb.gather(1, rev_idx_1d.unsqueeze(-1).expand(bsz, k_w, self.opp_dim))
        ur_rev, _ = self.gru_opp_rev(opp_emb_rev)
        ur = ur_rev.gather(1, rev_idx_1d.unsqueeze(-1).expand(bsz, k_w, d_half))
        hr_first = ur[:, 0]

        opp_mask_f = opp_mask[:, :k_w].unsqueeze(-1).to(uf.dtype)
        u_local = torch.cat([uf, ur], dim=-1) * opp_mask_f
        u_mean = u_local.sum(dim=1) / opp_lens.unsqueeze(1).to(u_local.dtype)
        u_pool = torch.cat([hf_last, hr_first, u_mean], dim=-1)
        u_tilde = F.pad(u_local, (0, 0, 0, K_MAX - k_w)) if k_w < K_MAX else u_local

        hand54 = ego[:, :54]
        unseen54 = ego[:, 85:139]
        hand_ranks = (hand54 @ self.card_to_rank) / 4.0
        unseen_ranks = (unseen54 @ self.card_to_rank) / 4.0
        hand_nat = ((hand54 @ self.card_to_nat) > 0.5).to(dtype)
        hand_size_abs = hand54.sum(dim=1, keepdim=True) / float(H_MAX)
        draw_empty = (ego[:, 80:81] <= 1e-6).to(dtype)

        trunk_in = torch.cat(
            [
                ego,
                hand_ranks,
                unseen_ranks,
                hand_nat,
                hand_size_abs,
                draw_empty,
                z_global.to(dtype),
                u_pool.to(dtype),
            ],
            dim=-1,
        )
        h = self.trunk_in(trunk_in)
        for blk in self.trunk_blocks:
            h = h + blk(h)
        trunk_h = self.trunk_norm(h)

        value = self.critic(trunk_h).float()
        logits = (
            self.actor(trunk_h, ego, active_tpl_idx=active_tpl_idx)
            if compute_actor
            else trunk_h.new_empty((bsz, 0))
        )
        return logits, value, u_tilde.float(), trunk_h.float()

    def _encode_event_chunk(
        self,
        event_records: torch.Tensor,
        event_lengths: torch.Tensor,
        k_w: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = event_records.shape[0]
        device = event_records.device
        ev_raw, valid_mask, rel_seat = self._expand_events(event_records, event_lengths, dtype)
        ev_emb = self.event_mlp(ev_raw) * valid_mask.unsqueeze(-1).to(dtype)
        t_mb = ev_emb.shape[1]

        h0 = (
            self.z_global_init.to(ev_emb.dtype)
            .view(1, 1, self.event_dim)
            .expand(1, bsz, self.event_dim)
            .contiguous()
        )
        h_raw, _ = self.gru_global(ev_emb, h0)
        h_seq = h_raw * valid_mask.unsqueeze(-1).to(h_raw.dtype)
        z_init_col = self.z_global_init.to(h_seq.dtype).view(1, 1, self.event_dim).expand(
            bsz, 1, self.event_dim
        )
        z_global = (
            torch.cat([z_init_col, h_seq], dim=1)
            .gather(1, event_lengths.view(bsz, 1, 1).expand(bsz, 1, self.event_dim))
            .squeeze(1)
        )

        t_idx = torch.arange(1, t_mb + 1, device=device).view(1, 1, t_mb)
        k_vals = torch.arange(1, k_w + 1, device=device).view(1, k_w, 1)
        m_bk = valid_mask.unsqueeze(1) & (rel_seat.unsqueeze(1) == k_vals)
        counts_bk = m_bk.sum(dim=-1, keepdim=True)
        has_acted = counts_bk > 0

        m_f = m_bk.to(h_seq.dtype)
        z_sum = torch.bmm(m_f, h_seq)
        z_mean = z_sum / counts_bk.clamp(min=1).to(h_seq.dtype)

        last_pos = (m_bk.to(torch.int64) * t_idx).argmax(dim=-1)
        z_last = h_seq.gather(
            1, last_pos.unsqueeze(-1).expand(bsz, k_w, self.event_dim)
        )

        no_ev = self.z_no_event.to(h_seq.dtype).view(1, 1, self.event_dim).expand(
            bsz, k_w, self.event_dim
        )
        z_mean = torch.where(has_acted, z_mean, no_ev)
        z_last = torch.where(has_acted, z_last, no_ev)
        return z_global, z_last, z_mean, has_acted.to(z_global.dtype)

    def forward_with_context(
        self,
        ego: torch.Tensor,
        opp_feats: torch.Tensor,
        opp_mask: torch.Tensor,
        event_records: torch.Tensor,
        event_lengths: torch.Tensor,
        *,
        active_tpl_idx: torch.Tensor | None = None,
        compute_actor: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run zero-sync universal encoder + trunk, returning ``(logits, value, u_tilde, trunk_h)``."""
        bsz = ego.shape[0]
        dtype = ego.dtype
        k_w = opp_feats.shape[1]
        t_mb = event_records.shape[1]
        t_split = 40

        if bsz >= 64 and t_mb > 48:
            idx_short = torch.nonzero(event_lengths <= t_split, as_tuple=False).squeeze(-1)
            idx_long = torch.nonzero(event_lengths > t_split, as_tuple=False).squeeze(-1)
            if idx_short.numel() > 0 and idx_long.numel() > 0:
                zg_s, zl_s, zm_s, ha_s = self._encode_event_chunk(
                    event_records[idx_short, :t_split], event_lengths[idx_short], k_w, dtype
                )
                zg_l, zl_l, zm_l, ha_l = self._encode_event_chunk(
                    event_records[idx_long], event_lengths[idx_long], k_w, dtype
                )
                z_global = zg_s.new_empty((bsz, self.event_dim))
                z_last = zl_s.new_empty((bsz, k_w, self.event_dim))
                z_mean = zm_s.new_empty((bsz, k_w, self.event_dim))
                has_acted_f = ha_s.new_empty((bsz, k_w, 1))
                z_global[idx_short] = zg_s
                z_global[idx_long] = zg_l.to(z_global.dtype)
                z_last[idx_short] = zl_s
                z_last[idx_long] = zl_l.to(z_last.dtype)
                z_mean[idx_short] = zm_s
                z_mean[idx_long] = zm_l.to(z_mean.dtype)
                has_acted_f[idx_short] = ha_s
                has_acted_f[idx_long] = ha_l.to(has_acted_f.dtype)
            else:
                z_global, z_last, z_mean, has_acted_f = self._encode_event_chunk(
                    event_records, event_lengths, k_w, dtype
                )
        else:
            z_global, z_last, z_mean, has_acted_f = self._encode_event_chunk(
                event_records, event_lengths, k_w, dtype
            )

        return self._encode_opp_and_trunk(
            ego, opp_feats, opp_mask, z_global, z_last, z_mean, has_acted_f,
            active_tpl_idx=active_tpl_idx,
            compute_actor=compute_actor,
        )

    def forward_cached(
        self,
        slot_ids: torch.Tensor,
        ego: torch.Tensor,
        opp_feats: torch.Tensor,
        opp_mask: torch.Tensor,
        delta_records: torch.Tensor,
        delta_lengths: torch.Tensor,
        cache: "UniversalEventCache",
        *,
        max_delta_len: int,
        active_tpl_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Incremental rollout forward stepping only over ``delta_records`` since last turn."""
        bsz = ego.shape[0]
        dtype = ego.dtype
        device = ego.device
        k_w = opp_feats.shape[1]

        init_mask = ~cache.initialized[slot_ids]
        h_cur = torch.where(
            init_mask.unsqueeze(-1),
            self.z_global_init.unsqueeze(0).expand(bsz, self.event_dim),
            cache.h_gru[slot_ids],
        )
        sum_cur = torch.where(init_mask.view(bsz, 1, 1), 0.0, cache.ev_sum[slot_ids, :k_w])
        last_cur = torch.where(init_mask.view(bsz, 1, 1), 0.0, cache.ev_last[slot_ids, :k_w])
        cnt_cur = torch.where(init_mask.view(bsz, 1), 0, cache.ev_cnt[slot_ids, :k_w])
        cache.initialized[slot_ids] = True

        if max_delta_len > 0:
            ev_raw, valid_mask, rel_seat = self._expand_events(
                delta_records[:, :max_delta_len], delta_lengths, dtype
            )
            ev_emb = self.event_mlp(ev_raw) * valid_mask.unsqueeze(-1).to(dtype)
            h_raw, _ = self.gru_global(ev_emb, h_cur.to(ev_emb.dtype).unsqueeze(0))
            h_seq = h_raw * valid_mask.unsqueeze(-1).to(h_raw.dtype)
            h_cur = (
                torch.cat([h_cur.to(h_seq.dtype).unsqueeze(1), h_seq], dim=1)
                .gather(1, delta_lengths.view(bsz, 1, 1).expand(bsz, 1, self.event_dim))
                .squeeze(1)
                .float()
            )

            t_idx = torch.arange(1, max_delta_len + 1, device=device).view(1, 1, max_delta_len)
            k_vals = torch.arange(1, k_w + 1, device=device).view(1, k_w, 1)
            m_bk = valid_mask.unsqueeze(1) & (rel_seat.unsqueeze(1) == k_vals)  # (B, k_w, T_d)
            d_cnt = m_bk.sum(dim=-1)  # (B, k_w)
            d_has = d_cnt > 0

            sum_cur = sum_cur + torch.bmm(m_bk.to(h_seq.dtype), h_seq).float()
            cnt_cur = cnt_cur + d_cnt
            d_last_pos = (m_bk.to(torch.int64) * t_idx).argmax(dim=-1)
            d_last = h_seq.gather(
                1, d_last_pos.unsqueeze(-1).expand(bsz, k_w, self.event_dim)
            ).float()
            last_cur = torch.where(d_has.unsqueeze(-1), d_last, last_cur)

        h_cur = h_cur.float()
        sum_cur = sum_cur.float()
        last_cur = last_cur.float()
        cache.h_gru[slot_ids] = h_cur
        cache.ev_sum[slot_ids, :k_w] = sum_cur
        cache.ev_last[slot_ids, :k_w] = last_cur
        cache.ev_cnt[slot_ids, :k_w] = cnt_cur

        has_acted = cnt_cur > 0
        no_ev = self.z_no_event.view(1, 1, self.event_dim).expand(bsz, k_w, self.event_dim)
        z_mean = torch.where(
            has_acted.unsqueeze(-1), sum_cur / cnt_cur.clamp(min=1).unsqueeze(-1).float(), no_ev
        )
        z_last = torch.where(has_acted.unsqueeze(-1), last_cur, no_ev)

        logits, value, _, _ = self._encode_opp_and_trunk(
            ego,
            opp_feats,
            opp_mask,
            h_cur.to(dtype),
            z_last.to(dtype),
            z_mean.to(dtype),
            has_acted.unsqueeze(-1).to(dtype),
            active_tpl_idx=active_tpl_idx,
        )
        return logits, value

    def policy_logits(
        self,
        ego: torch.Tensor,
        opp_feats: torch.Tensor,
        opp_mask: torch.Tensor,
        event_records: torch.Tensor,
        event_lengths: torch.Tensor,
        *,
        active_tpl_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits, _, _, _ = self.forward_with_context(
            ego, opp_feats, opp_mask, event_records, event_lengths,
            active_tpl_idx=active_tpl_idx,
        )
        return logits

    def get_value(
        self,
        ego: torch.Tensor,
        opp_feats: torch.Tensor,
        opp_mask: torch.Tensor,
        event_records: torch.Tensor,
        event_lengths: torch.Tensor,
    ) -> torch.Tensor:
        _, value, _, _ = self.forward_with_context(
            ego, opp_feats, opp_mask, event_records, event_lengths, compute_actor=False
        )
        return value

    def get_action_and_value_universal(
        self,
        ego: torch.Tensor,
        opp_feats: torch.Tensor,
        opp_mask: torch.Tensor,
        event_records: torch.Tensor,
        event_lengths: torch.Tensor,
        action_masks: torch.Tensor,
        action: torch.Tensor | None = None,
        *,
        mask_inert_suit: bool = True,
        active_tpl_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, u_tilde, trunk_h = self.forward_with_context(
            ego, opp_feats, opp_mask, event_records, event_lengths,
            active_tpl_idx=active_tpl_idx,
        )
        split_logits = torch.split(logits, self._nvec_list, dim=1)
        split_masks = torch.split(action_masks.bool(), self._nvec_list, dim=1)
        cats = [_CategoricalMasked(l, m) for l, m in zip(split_logits, split_masks)]
        if action is None:
            action = torch.stack([c.sample() for c in cats])
        else:
            action = action.long()

        tpl = action[0]
        suit_active = exact_universal_suit_active(ego, tpl)
        lp0 = cats[0].log_prob(tpl)
        lp1_raw = cats[1].log_prob(action[1])
        ent0_raw = cats[0].entropy()
        ent1_raw = cats[1].entropy()

        self._last_diag = {
            "ent_tpl": ent0_raw.detach().mean(),
            "ent_suit": ent1_raw.detach().mean(),
            "suit_active": suit_active.detach(),
            "lp0": lp0.detach(),
        }
        if mask_inert_suit:
            logprob = lp0 + lp1_raw * suit_active
            entropy = ent0_raw + ent1_raw * suit_active
        else:
            logprob = lp0 + lp1_raw
            entropy = ent0_raw + ent1_raw

        return action, logprob, entropy, value, u_tilde, trunk_h


class UniversalPolicyBank:
    """Batched inference bank stacking multiple homogeneous ``UniversalAgent`` models."""

    @staticmethod
    def is_compatible(base: UniversalAgent, candidate: Any) -> bool:
        """True iff ``candidate`` is a ``UniversalAgent`` with identical structural dims."""
        return isinstance(candidate, UniversalAgent) and (
            candidate.hidden,
            candidate.blocks_n,
            candidate.event_dim,
            candidate.opp_dim,
            candidate.act_dim,
            candidate.use_direct,
            candidate.activation,
        ) == (
            base.hidden,
            base.blocks_n,
            base.event_dim,
            base.opp_dim,
            base.act_dim,
            base.use_direct,
            base.activation,
        )

    def __init__(
        self,
        models: Sequence[UniversalAgent],
        *,
        device: torch.device,
        amp: bool = True,
    ) -> None:
        if not models:
            raise ValueError("UniversalPolicyBank requires at least one UniversalAgent")
        self.models = list(models)
        self.num_models = len(self.models)
        self.device = device
        self.use_amp = bool(amp and device.type == "cuda")
        self.work_dtype = torch.bfloat16 if self.use_amp else torch.float32
        m0 = self.models[0]
        self.act_fn = {"silu": F.silu, "relu": F.relu, "gelu": F.gelu}[m0.activation]

        if self.num_models == 1:
            return

        dt = self.work_dtype

        def sw(fn: Any) -> torch.Tensor:
            return torch.stack([fn(m).detach().to(dt).t() for m in self.models], dim=0).contiguous()

        def sb(fn: Any) -> torch.Tensor:
            return torch.stack([fn(m).detach().to(dt) for m in self.models], dim=0).unsqueeze(1).contiguous()

        self.ev0_w = sw(lambda m: m.event_mlp[0].weight)
        self.ev0_b = sb(lambda m: m.event_mlp[0].bias)
        self.ev2_w = sw(lambda m: m.event_mlp[2].weight)
        self.ev2_b = sb(lambda m: m.event_mlp[2].bias)
        self.z_init = torch.stack([m.z_global_init.detach().float() for m in self.models], dim=0).contiguous()
        self.z_noev = torch.stack([m.z_no_event.detach().float() for m in self.models], dim=0).contiguous()

        self.opp_w = sw(lambda m: m.opp_proj.weight)
        self.opp_b = sb(lambda m: m.opp_proj.bias)
        self.tin_w = sw(lambda m: m.trunk_in[0].weight)
        self.tin_b = sb(lambda m: m.trunk_in[0].bias)
        self.blks = [
            (
                sb(lambda m, i=i: m.trunk_blocks[i][0].weight),
                sb(lambda m, i=i: m.trunk_blocks[i][0].bias),
                sw(lambda m, i=i: m.trunk_blocks[i][1].weight),
                sb(lambda m, i=i: m.trunk_blocks[i][1].bias),
                sw(lambda m, i=i: m.trunk_blocks[i][3].weight),
                sb(lambda m, i=i: m.trunk_blocks[i][3].bias),
            )
            for i in range(m0.blocks_n)
        ]
        self.tn_w = sb(lambda m: m.trunk_norm.weight)
        self.tn_b = sb(lambda m: m.trunk_norm.bias)
        self.cr_w = sw(lambda m: m.critic.weight)
        self.cr_b = sb(lambda m: m.critic.bias)

        with torch.no_grad():
            self.st_emb = torch.stack(
                [m.actor.static_proj(m.actor.act_static).detach().to(dt) for m in self.models], dim=0
            ).unsqueeze(1).contiguous()
        self.dyn_w = sw(lambda m: m.actor.dyn_proj.weight)
        self.ao_w = sw(lambda m: m.actor.act_out.weight)
        self.ao_b = sb(lambda m: m.actor.act_out.bias)
        self.flm_w = sw(lambda m: m.actor.state_film.weight)
        self.flm_b = sb(lambda m: m.actor.state_film.bias)
        self.sc_w = sw(lambda m: m.actor.score_out.weight)
        self.sc_b = sb(lambda m: m.actor.score_out.bias)
        self.ext_w = sw(lambda m: m.actor.extra_head.weight)
        self.ext_b = sb(lambda m: m.actor.extra_head.bias)
        if m0.use_direct:
            self.dir_w: torch.Tensor | None = sw(lambda m: m.actor.direct_head.weight)
            self.dir_b: torch.Tensor | None = sb(lambda m: m.actor.direct_head.bias)
        else:
            self.dir_w = None
            self.dir_b = None

    def forward_cached(
        self,
        bank_idx_np: np.ndarray,
        slot_ids: torch.Tensor,
        ego: torch.Tensor,
        opp_feats: torch.Tensor,
        opp_mask: torch.Tensor,
        delta_records: torch.Tensor,
        delta_lengths: torch.Tensor,
        cache: UniversalEventCache,
        *,
        max_delta_len: int,
        active_tpl_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run grouped multi-model cached inference across active models in ``bank_idx_np``."""
        counts = np.bincount(bank_idx_np, minlength=self.num_models)
        act_p = [p for p in range(self.num_models) if counts[p] > 0]
        if len(act_p) == 1:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                return self.models[act_p[0]].forward_cached(
                    slot_ids,
                    ego,
                    opp_feats,
                    opp_mask,
                    delta_records,
                    delta_lengths,
                    cache,
                    max_delta_len=max_delta_len,
                    active_tpl_idx=active_tpl_idx,
                )

        m0 = self.models[0]
        bsz = ego.shape[0]
        k_w = opp_feats.shape[1]
        dt = self.work_dtype
        dev = self.device
        ev_dim = m0.event_dim
        opp_dim = m0.opp_dim
        d_half = opp_dim // 2
        hid = m0.hidden
        act_dim = m0.act_dim

        pa = len(act_p)
        bp = int(counts.max())
        groups = [np.flatnonzero(bank_idx_np == p) for p in act_p]
        pad_idx_np = np.zeros((pa, bp), dtype=np.int64)
        unpad_pos_np = np.empty(bsz, dtype=np.int64)
        for gi, g in enumerate(groups):
            pad_idx_np[gi, : len(g)] = g
            unpad_pos_np[g] = gi * bp + np.arange(len(g))

        p_t = torch.from_numpy(np.asarray(bank_idx_np, dtype=np.int64)).to(dev)
        pad_t = torch.from_numpy(pad_idx_np.reshape(-1)).to(dev)
        unpad_t = torch.from_numpy(unpad_pos_np).to(dev)
        act_p_t = torch.tensor(act_p, dtype=torch.long, device=dev)

        init_mask = ~cache.initialized[slot_ids]
        h_cur = torch.where(init_mask.unsqueeze(-1), self.z_init[p_t], cache.h_gru[slot_ids])
        sum_cur = torch.where(init_mask.view(bsz, 1, 1), 0.0, cache.ev_sum[slot_ids, :k_w])
        last_cur = torch.where(init_mask.view(bsz, 1, 1), 0.0, cache.ev_last[slot_ids, :k_w])
        cnt_cur = torch.where(init_mask.view(bsz, 1), 0, cache.ev_cnt[slot_ids, :k_w])
        cache.initialized[slot_ids] = True

        if max_delta_len > 0:
            ev_raw, valid_mask, rel_seat = m0._expand_events(
                delta_records[:, :max_delta_len], delta_lengths, dt
            )
            td = ev_raw.shape[1]
            ev_g = ev_raw[pad_t].view(pa, bp * td, 72)
            ev_h = F.silu(torch.baddbmm(self.ev0_b[act_p_t], ev_g, self.ev0_w[act_p_t]))
            ev_emb_g = torch.baddbmm(self.ev2_b[act_p_t], ev_h, self.ev2_w[act_p_t]).view(
                pa, bp, td, ev_dim
            )
            ev_emb_g = ev_emb_g * valid_mask[pad_t].view(pa, bp, td, 1).to(dt)
            h0_g = h_cur[pad_t].view(pa, bp, ev_dim).to(dt)

            h_seq_list: list[torch.Tensor] = []
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                for gi, p in enumerate(act_p):
                    n_g = len(groups[gi])
                    hr, _ = self.models[p].gru_global(ev_emb_g[gi, :n_g], h0_g[gi, :n_g].unsqueeze(0))
                    hr = hr.to(dt)
                    if n_g < bp:
                        hr = F.pad(hr, (0, 0, 0, 0, 0, bp - n_g))
                    h_seq_list.append(hr)
            h_seq = torch.stack(h_seq_list, dim=0).view(pa * bp, td, ev_dim)[unpad_t]
            h_seq = h_seq * valid_mask.unsqueeze(-1).to(dt)

            h_cur = (
                torch.cat([h_cur.to(dt).unsqueeze(1), h_seq], dim=1)
                .gather(1, delta_lengths.view(bsz, 1, 1).expand(bsz, 1, ev_dim))
                .squeeze(1)
                .float()
            )
            t_idx = torch.arange(1, td + 1, device=dev).view(1, 1, td)
            k_vals = torch.arange(1, k_w + 1, device=dev).view(1, k_w, 1)
            m_bk = valid_mask.unsqueeze(1) & (rel_seat.unsqueeze(1) == k_vals)
            d_cnt = m_bk.sum(dim=-1)
            sum_cur = sum_cur + torch.bmm(m_bk.to(dt), h_seq).float()
            cnt_cur = cnt_cur + d_cnt
            d_last_pos = (m_bk.to(torch.int64) * t_idx).argmax(dim=-1)
            d_last = h_seq.gather(1, d_last_pos.unsqueeze(-1).expand(bsz, k_w, ev_dim)).float()
            last_cur = torch.where((d_cnt > 0).unsqueeze(-1), d_last, last_cur)

        h_cur = h_cur.float()
        sum_cur = sum_cur.float()
        last_cur = last_cur.float()
        cache.h_gru[slot_ids] = h_cur
        cache.ev_sum[slot_ids, :k_w] = sum_cur
        cache.ev_last[slot_ids, :k_w] = last_cur
        cache.ev_cnt[slot_ids, :k_w] = cnt_cur

        has_acted = cnt_cur > 0
        no_ev = self.z_noev[p_t].unsqueeze(1).expand(bsz, k_w, ev_dim)
        z_mean = torch.where(
            has_acted.unsqueeze(-1), sum_cur / cnt_cur.clamp(min=1).unsqueeze(-1).float(), no_ev
        )
        z_last = torch.where(has_acted.unsqueeze(-1), last_cur, no_ev)

        opp_in = torch.cat(
            [opp_feats.to(dt), z_last.to(dt), z_mean.to(dt), has_acted.unsqueeze(-1).to(dt)],
            dim=-1,
        )
        opp_g = F.silu(
            torch.baddbmm(
                self.opp_b[act_p_t], opp_in[pad_t].view(pa, bp * k_w, opp_in.shape[-1]), self.opp_w[act_p_t]
            )
        ).view(pa, bp, k_w, opp_dim)
        opp_g = opp_g * opp_mask[pad_t].view(pa, bp, k_w, 1).to(dt)
        opp_lens = opp_mask.sum(dim=1).clamp(min=1)
        k_idx = torch.arange(k_w, device=dev).unsqueeze(0)
        rev_1d = (opp_lens.unsqueeze(1) - 1 - k_idx).clamp(min=0)

        uf_l: list[torch.Tensor] = []
        ur_l: list[torch.Tensor] = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
            for gi, p in enumerate(act_p):
                g_np = groups[gi]
                n_g = len(g_np)
                og = opp_g[gi, :n_g]
                rg = rev_1d[torch.from_numpy(g_np).to(dev)].unsqueeze(-1).expand(n_g, k_w, opp_dim)
                uf_p, _ = self.models[p].gru_opp_fwd(og)
                urr_p, _ = self.models[p].gru_opp_rev(og.gather(1, rg))
                uf_p = uf_p.to(dt)
                ur_p = urr_p.to(dt).gather(
                    1, rev_1d[torch.from_numpy(g_np).to(dev)].unsqueeze(-1).expand(n_g, k_w, d_half)
                )
                if n_g < bp:
                    uf_p = F.pad(uf_p, (0, 0, 0, 0, 0, bp - n_g))
                    ur_p = F.pad(ur_p, (0, 0, 0, 0, 0, bp - n_g))
                uf_l.append(uf_p)
                ur_l.append(ur_p)
        uf = torch.stack(uf_l, dim=0).view(pa * bp, k_w, d_half)[unpad_t]
        ur = torch.stack(ur_l, dim=0).view(pa * bp, k_w, d_half)[unpad_t]
        hf_last = uf.gather(1, (opp_lens - 1).view(bsz, 1, 1).expand(bsz, 1, d_half)).squeeze(1)
        hr_first = ur[:, 0]
        u_local = torch.cat([uf, ur], dim=-1) * opp_mask.unsqueeze(-1).to(dt)
        u_mean = u_local.sum(dim=1) / opp_lens.unsqueeze(1).to(dt)
        u_pool = torch.cat([hf_last, hr_first, u_mean], dim=-1)

        ego_dt = ego.to(dt)
        hand54 = ego_dt[:, :54]
        unseen54 = ego_dt[:, 85:139]
        c2r = m0.card_to_rank.to(dt)
        c2n = m0.card_to_nat.to(dt)
        trunk_in = torch.cat(
            [
                ego_dt,
                (hand54 @ c2r) * 0.25,
                (unseen54 @ c2r) * 0.25,
                ((hand54 @ c2n) > 0.5).to(dt),
                hand54.sum(dim=1, keepdim=True) / float(H_MAX),
                (ego_dt[:, 80:81] <= 1e-6).to(dt),
                h_cur.to(dt),
                u_pool,
            ],
            dim=-1,
        )
        hg = self.act_fn(
            torch.baddbmm(self.tin_b[act_p_t], trunk_in[pad_t].view(pa, bp, -1), self.tin_w[act_p_t])
        )
        for lnw, lnb, w1, b1, w2, b2 in self.blks:
            xn = F.layer_norm(hg, (hid,)) * lnw[act_p_t] + lnb[act_p_t]
            xn = self.act_fn(torch.baddbmm(b1[act_p_t], xn, w1[act_p_t]))
            hg = hg + torch.baddbmm(b2[act_p_t], xn, w2[act_p_t])
        th = F.layer_norm(hg, (hid,)) * self.tn_w[act_p_t] + self.tn_b[act_p_t]
        val = torch.baddbmm(self.cr_b[act_p_t], th, self.cr_w[act_p_t]).view(pa * bp, 1)[unpad_t].float()

        ac = m0.actor
        slice_active = active_tpl_idx is not None and active_tpl_idx.numel() < NUM_UNIV_TEMPLATES
        if slice_active:
            assert active_tpl_idx is not None
            act_need = ac.act_need[active_tpl_idx].to(dt)
            act_size = ac.act_size[active_tpl_idx].to(dt)
            act_is_pass = ac.act_is_pass[active_tpl_idx]
            act_family = ac.act_family[active_tpl_idx]
            act_is_non_bomb = ac.act_is_non_bomb[active_tpl_idx]
            act_is_non_big_bomb = ac.act_is_non_big_bomb[active_tpl_idx]
            act_is_single_joker = ac.act_is_single_joker[active_tpl_idx]
            st_emb_sub = self.st_emb[act_p_t][:, :, active_tpl_idx]
            m_act = int(active_tpl_idx.numel())
        else:
            act_need = ac.act_need.to(dt)
            act_size = ac.act_size.to(dt)
            act_is_pass = ac.act_is_pass
            act_family = ac.act_family
            act_is_non_bomb = ac.act_is_non_bomb
            act_is_non_big_bomb = ac.act_is_non_big_bomb
            act_is_single_joker = ac.act_is_single_joker
            st_emb_sub = self.st_emb[act_p_t]
            m_act = NUM_UNIV_TEMPLATES

        dyn_feat = _run_dyn_feat(
            ego_dt,
            c2r,
            ac.rank_pts.to(dt),
            act_need,
            act_size,
            act_is_pass,
            act_family,
            act_is_non_bomb,
            act_is_non_big_bomb,
            act_is_single_joker,
        )

        df_g = dyn_feat[pad_t].view(pa, bp * m_act, 32)
        sub_g = _run_bank_actcond_core(
            df_g,
            st_emb_sub,
            self.dyn_w[act_p_t],
            self.ao_w[act_p_t],
            self.ao_b[act_p_t],
            th,
            self.flm_w[act_p_t],
            self.flm_b[act_p_t],
            self.sc_w[act_p_t],
            self.sc_b[act_p_t],
        )
        if self.dir_w is not None and self.dir_b is not None:
            if slice_active:
                assert active_tpl_idx is not None
                dw = self.dir_w[act_p_t][:, :, active_tpl_idx]
                db = self.dir_b[act_p_t][:, :, active_tpl_idx]
            else:
                dw = self.dir_w[act_p_t]
                db = self.dir_b[act_p_t]
            sub_g = sub_g + torch.baddbmm(db, th, dw)

        sub_logits = sub_g.view(pa * bp, m_act)[unpad_t]
        if slice_active:
            assert active_tpl_idx is not None
            tpl_logits = sub_logits.new_full((bsz, NUM_UNIV_TEMPLATES), -1e8)
            tpl_logits[:, active_tpl_idx] = sub_logits
        else:
            tpl_logits = sub_logits

        ext_logits = torch.baddbmm(self.ext_b[act_p_t], th, self.ext_w[act_p_t]).view(pa * bp, SUIT_N)[
            unpad_t
        ]
        logits = torch.cat([tpl_logits, ext_logits], dim=-1).float()
        return logits, val


class UniversalBeliefAuxHead(nn.Module):
    """Training-only auxiliary head predicting per-opponent & stock card locations + hidden points."""

    def __init__(self, opp_dim: int = 128, trunk_dim: int = 512) -> None:
        super().__init__()
        self.card_opp_head = _layer_init(nn.Linear(opp_dim, NUM_CARDS), std=0.1)
        self.card_stock_head = _layer_init(nn.Linear(trunk_dim, NUM_CARDS), std=0.1)
        self.pts_opp_head = _layer_init(nn.Linear(opp_dim, 1), std=0.1)
        self.pts_stock_head = _layer_init(nn.Linear(trunk_dim, 1), std=0.1)

    def loss(
        self,
        u_tilde: torch.Tensor,
        trunk_h: torch.Tensor,
        ego: torch.Tensor,
        opp_feats: torch.Tensor,
        opp_mask: torch.Tensor,
        card_loc: torch.Tensor,
        opp_hidden_pts: torch.Tensor,
        stock_pts: torch.Tensor,
    ) -> torch.Tensor:
        opp_logits = self.card_opp_head(u_tilde).transpose(1, 2)  # (B, 54, 9)
        stock_logits = self.card_stock_head(trunk_h).unsqueeze(-1)  # (B, 54, 1)
        logits = torch.cat([opp_logits, stock_logits], dim=-1)  # (B, 54, 10)

        pred_opp_pts = self.pts_opp_head(u_tilde).squeeze(-1)  # (B, 9)
        pred_stock_pts = self.pts_stock_head(trunk_h).squeeze(-1)  # (B,)

        k_w = opp_feats.shape[1]
        opp_valid = opp_mask & (opp_feats[:, :, 21] > 1e-6)
        if k_w < K_MAX:
            opp_valid = F.pad(opp_valid, (0, K_MAX - k_w), value=False)
        active = torch.nonzero(card_loc >= 0, as_tuple=True)
        if active[0].numel() == 0:
            card_loss = logits.sum() * 0.0
        else:
            b_idx, c_idx = active
            stock_valid = (ego[:, 80] > 1e-6).unsqueeze(-1)
            dest_valid = torch.cat([opp_valid, stock_valid], dim=-1)  # (B, 10)
            sel_logits = logits[b_idx, c_idx].masked_fill(~dest_valid[b_idx], -1e9)
            targets = card_loc[b_idx, c_idx].long()
            card_loss = F.cross_entropy(sel_logits, targets)

        opp_m = opp_mask.to(pred_opp_pts.dtype)
        if k_w < K_MAX:
            opp_m = F.pad(opp_m, (0, K_MAX - k_w), value=0.0)
        opp_pts_loss = ((pred_opp_pts - opp_hidden_pts) ** 2 * opp_m).sum() / opp_m.sum().clamp(
            min=1.0
        )
        stock_pts_loss = ((pred_stock_pts - stock_pts) ** 2).mean()
        return card_loss + opp_pts_loss + stock_pts_loss


def save_universal_agent(
    path: str | Path,
    agent: UniversalAgent,
    *,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save a ``UniversalAgent`` under ``schema='universal_nh_v1'``."""
    payload: dict[str, Any] = {
        "schema": UNIVERSAL_SCHEMA,
        "model": agent.state_dict(),
        "hidden": agent.hidden,
        "activation": agent.activation,
        "blocks": agent.blocks_n,
        "event_dim": agent.event_dim,
        "opp_dim": agent.opp_dim,
        "act_dim": agent.act_dim,
        "use_direct": agent.use_direct,
        "allow_low_rank_direct": agent.allow_low_rank_direct,
        "actor_out_std": agent.actor_out_std,
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


def load_universal_agent(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[UniversalAgent, dict[str, Any]]:
    """Load a ``schema='universal_nh_v1'`` checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, Mapping) or payload.get("schema") != UNIVERSAL_SCHEMA:
        raise ValueError(
            f"expected schema={UNIVERSAL_SCHEMA!r}, got {getattr(payload, 'get', lambda *_: None)('schema')!r}"
        )
    agent = UniversalAgent(
        hidden=int(payload["hidden"]),
        activation=str(payload.get("activation", "silu")),
        blocks=int(payload.get("blocks", 3)),
        event_dim=int(payload.get("event_dim", 64)),
        opp_dim=int(payload.get("opp_dim", 128)),
        act_dim=int(payload.get("act_dim", 64)),
        use_direct=bool(payload.get("use_direct", True)),
        allow_low_rank_direct=bool(payload.get("allow_low_rank_direct", False)),
        actor_out_std=float(payload.get("actor_out_std", 0.01)),
    )
    agent.load_state_dict(payload["model"])
    extra = dict(payload.get("extra", {}))
    args = extra.get("args")
    if isinstance(args, dict):
        agent.reward_shaping = args.get("reward_shaping")
        agent.win_jump = args.get("win_jump")
        agent.arcsin_mix = args.get("arcsin_mix")
    agent.to(device).eval()
    return agent, extra


def is_universal_checkpoint(path: str | Path) -> bool:
    """True iff ``path`` is a ``schema='universal_nh_v1'`` checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return isinstance(payload, Mapping) and payload.get("schema") == UNIVERSAL_SCHEMA


def load_any_agent(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[Any, dict[str, Any]]:
    """Load either a universal ``universal_nh_v1`` checkpoint or a legacy ``obs_v5`` checkpoint."""
    payload = torch.load(path, map_location=device, weights_only=True)
    if isinstance(payload, Mapping) and "schema" in payload:
        schema = payload["schema"]
        if schema == UNIVERSAL_SCHEMA:
            return load_universal_agent(path, device=device)
        raise ValueError(f"unsupported checkpoint schema {schema!r}")
    import seven523.networks as _networks

    return _networks.load_agent(path, device=device)
