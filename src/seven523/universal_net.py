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
_COMPILED_EXPAND_EVENTS: dict[tuple[bool, torch.dtype, bool], Any] = {}
_COMPILED_BANK_BODY: dict[tuple[int, int, int, bool, torch.dtype], Any] = {}
_COMPILED_AGENT_TRUNK: dict[str, Any] = {}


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


def _expand_events_core(
    event_records: torch.Tensor,
    event_lengths: torch.Tensor,
    bit_shifts: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand int64[B, T, 2] into NaN-safe [B, T, 72] zeroed on pads."""
    t_mb = event_records.shape[1]
    t_idx = torch.arange(t_mb, device=event_records.device).unsqueeze(0)
    valid_mask = t_idx < event_lengths.unsqueeze(1)

    word0 = event_records[:, :, 0]
    word1 = event_records[:, :, 1]

    cards = ((word0.unsqueeze(-1) >> bit_shifts.view(1, 1, NUM_CARDS)) & 1).to(dtype)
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


def _run_expand_events(
    event_records: torch.Tensor,
    event_lengths: torch.Tensor,
    bit_shifts: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    global _UNIVERSAL_COMPILE_ENABLED
    # Only compile on large sequences (PPO minibatches); tiny rollout deltas are faster eager.
    if _UNIVERSAL_COMPILE_ENABLED and event_records.is_cuda and (
        event_records.shape[0] * event_records.shape[1] >= 4096
    ):
        is_t1 = event_records.shape[1] == 1
        key = (bool(torch.is_inference_mode_enabled()), dtype, is_t1)
        fn = _COMPILED_EXPAND_EVENTS.get(key)
        try:
            if fn is None:
                _ensure_compile_cache_dirs()
                fn = torch.compile(_expand_events_core, dynamic=True)
                _COMPILED_EXPAND_EVENTS[key] = fn
            with torch.amp.autocast("cuda", enabled=False):
                return fn(event_records, event_lengths, bit_shifts, dtype)
        except Exception:
            _UNIVERSAL_COMPILE_ENABLED = False
    return _expand_events_core(event_records, event_lengths, bit_shifts, dtype)


def _batched_gru_eager(
    x: torch.Tensor,
    h0: torch.Tensor,
    w_ih_t: torch.Tensor,
    b_ih: torch.Tensor,
    w_hh_t: torch.Tensor,
    b_hh: torch.Tensor,
) -> torch.Tensor:
    """Zero-Dynamo-overhead multi-model GRU via stacked ``torch.baddbmm``."""
    p_n, b_n, t_n, d_in = x.shape
    d_h = int(w_hh_t.shape[1])
    gi = torch.baddbmm(b_ih, x.reshape(p_n, b_n * t_n, d_in), w_ih_t).view(
        p_n, b_n, t_n, 3 * d_h
    )
    h = h0
    if t_n == 1:
        gi_t = gi[:, :, 0, :]
        gh_t = torch.baddbmm(b_hh, h, w_hh_t)
        i_r, i_z, i_n = gi_t.chunk(3, dim=-1)
        h_r, h_z, h_n = gh_t.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        return (n + z * (h - n)).unsqueeze(2)
    outs: list[torch.Tensor] = []
    for t in range(t_n):
        gi_t = gi[:, :, t, :]
        gh_t = torch.baddbmm(b_hh, h, w_hh_t)
        i_r, i_z, i_n = gi_t.chunk(3, dim=-1)
        h_r, h_z, h_n = gh_t.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        h = n + z * (h - n)
        outs.append(h)
    return torch.stack(outs, dim=2)


def _bank_full_body_silu(
    ego_dt: torch.Tensor,
    opp_feats_dt: torch.Tensor,
    opp_mask: torch.Tensor,
    h_cur_dt: torch.Tensor,
    z_last_dt: torch.Tensor,
    z_mean_dt: torch.Tensor,
    has_acted_dt: torch.Tensor,
    pad_2d: torch.Tensor,
    unpad_t: torch.Tensor,
    k_idx: torch.Tensor,
    c2r: torch.Tensor,
    c2n: torch.Tensor,
    rank_pts: torch.Tensor,
    act_need: torch.Tensor,
    act_size: torch.Tensor,
    act_is_pass: torch.Tensor,
    act_family: torch.Tensor,
    act_is_non_bomb: torch.Tensor,
    act_is_non_big_bomb: torch.Tensor,
    act_is_single_joker: torch.Tensor,
    opp_w: torch.Tensor,
    opp_b: torch.Tensor,
    of_wih: torch.Tensor,
    of_bih: torch.Tensor,
    of_whh: torch.Tensor,
    of_bhh: torch.Tensor,
    or_wih: torch.Tensor,
    or_bih: torch.Tensor,
    or_whh: torch.Tensor,
    or_bhh: torch.Tensor,
    tin_w: torch.Tensor,
    tin_b: torch.Tensor,
    tn_w: torch.Tensor,
    tn_b: torch.Tensor,
    cr_w: torch.Tensor,
    cr_b: torch.Tensor,
    st_emb_sub: torch.Tensor,
    dyn_w: torch.Tensor,
    ao_w: torch.Tensor,
    ao_b: torch.Tensor,
    flm_w: torch.Tensor,
    flm_b: torch.Tensor,
    sc_w: torch.Tensor,
    sc_b: torch.Tensor,
    ext_w: torch.Tensor,
    ext_b: torch.Tensor,
    dw: torch.Tensor | None,
    db: torch.Tensor | None,
    *blk_tensors: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = ego_dt.dtype
    bsz = ego_dt.shape[0]
    pa, bp = pad_2d.shape
    pad_flat = pad_2d.reshape(-1)
    k_w = opp_feats_dt.shape[1]
    opp_dim = opp_w.shape[2]
    d_half = opp_dim // 2
    hid = tin_w.shape[2]
    m_act = st_emb_sub.shape[2]
    act_dim = st_emb_sub.shape[3]

    # 1. Opponent ring projection + batched bidirectional GRU
    opp_in = torch.cat([opp_feats_dt, z_last_dt, z_mean_dt, has_acted_dt], dim=-1)
    opp_g = F.silu(
        torch.baddbmm(opp_b, opp_in[pad_flat].view(pa, bp * k_w, opp_in.shape[-1]), opp_w)
    ).view(pa, bp, k_w, opp_dim)
    opp_mask_dt = opp_mask.unsqueeze(-1).to(dt)
    opp_g = opp_g * opp_mask_dt[pad_flat].view(pa, bp, k_w, 1)

    opp_lens = opp_mask.sum(dim=1).clamp(min=1)
    rev_1d = (opp_lens.unsqueeze(1) - 1 - k_idx).clamp(min=0)
    rev_g = rev_1d[pad_flat].view(pa, bp, k_w)

    h0_opp = opp_g.new_zeros((pa, bp, d_half))
    uf_g = _batched_gru_eager(opp_g, h0_opp, of_wih, of_bih, of_whh, of_bhh)
    opp_g_rev = opp_g.gather(2, rev_g.unsqueeze(-1).expand(pa, bp, k_w, opp_dim))
    urr_g = _batched_gru_eager(opp_g_rev, h0_opp, or_wih, or_bih, or_whh, or_bhh)
    ur_g = urr_g.gather(2, rev_g.unsqueeze(-1).expand(pa, bp, k_w, d_half))

    uf = uf_g.reshape(pa * bp, k_w, d_half)[unpad_t]
    ur = ur_g.reshape(pa * bp, k_w, d_half)[unpad_t]
    hf_last = uf.gather(1, (opp_lens - 1).view(bsz, 1, 1).expand(bsz, 1, d_half)).squeeze(1)
    hr_first = ur[:, 0]
    u_local = torch.cat([uf, ur], dim=-1) * opp_mask_dt
    u_mean = u_local.sum(dim=1) / opp_lens.unsqueeze(1).to(dt)
    u_pool = torch.cat([hf_last, hr_first, u_mean], dim=-1)

    # 2. Ego enrichment + residual trunk + critic
    hand54 = ego_dt[:, :54]
    unseen54 = ego_dt[:, 85:139]
    trunk_in = torch.cat(
        [
            ego_dt,
            (hand54 @ c2r) * 0.25,
            (unseen54 @ c2r) * 0.25,
            ((hand54 @ c2n) > 0.5).to(dt),
            hand54.sum(dim=1, keepdim=True) / float(H_MAX),
            (ego_dt[:, 80:81] <= 1e-6).to(dt),
            h_cur_dt,
            u_pool,
        ],
        dim=-1,
    )
    hg = F.silu(torch.baddbmm(tin_b, trunk_in[pad_flat].view(pa, bp, -1), tin_w))
    n_blks = len(blk_tensors) // 6
    for i in range(n_blks):
        o = i * 6
        xn = F.layer_norm(hg, (hid,)) * blk_tensors[o] + blk_tensors[o + 1]
        xn = F.silu(torch.baddbmm(blk_tensors[o + 3], xn, blk_tensors[o + 2]))
        hg = hg + torch.baddbmm(blk_tensors[o + 5], xn, blk_tensors[o + 4])
    th = F.layer_norm(hg, (hid,)) * tn_w + tn_b
    val = torch.baddbmm(cr_b, th, cr_w).view(pa * bp, 1)[unpad_t].float()

    # 3. Dynamic action features + ActCond + direct + extra suit head
    dyn_feat = _compute_universal_dyn_feat(
        ego_dt,
        c2r,
        rank_pts,
        act_need,
        act_size,
        act_is_pass,
        act_family,
        act_is_non_bomb,
        act_is_non_big_bomb,
        act_is_single_joker,
    )
    df_g = dyn_feat[pad_flat].view(pa, bp * m_act, 32)
    h_act = F.silu(st_emb_sub + torch.bmm(df_g, dyn_w).view(pa, bp, m_act, act_dim))
    a_emb = torch.baddbmm(ao_b, h_act.view(pa, bp * m_act, act_dim), ao_w).view(
        pa, bp, m_act, act_dim
    )
    gate, bias = torch.baddbmm(flm_b, th, flm_w).chunk(2, dim=-1)
    fused = F.silu(a_emb * (1.0 + gate.unsqueeze(2)) + bias.unsqueeze(2))
    sub_g = torch.baddbmm(sc_b, fused.view(pa, bp * m_act, act_dim), sc_w).view(pa, bp, m_act)
    if dw is not None and db is not None:
        sub_g = sub_g + torch.baddbmm(db, th, dw)
    sub_logits = sub_g.view(pa * bp, m_act)[unpad_t]
    ext_logits = torch.baddbmm(ext_b, th, ext_w).view(pa * bp, SUIT_N)[unpad_t]
    return sub_logits, ext_logits, val


def _run_bank_full_body_silu(
    k_w: int,
    m_act: int,
    n_blks: int,
    has_dir: bool,
    ego_dt: torch.Tensor,
    *args: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    global _UNIVERSAL_COMPILE_ENABLED
    if _UNIVERSAL_COMPILE_ENABLED and ego_dt.is_cuda:
        key = (k_w, m_act, n_blks, has_dir, ego_dt.dtype)
        fn = _COMPILED_BANK_BODY.get(key)
        try:
            if fn is None:
                _ensure_compile_cache_dirs()
                fn = torch.compile(_bank_full_body_silu, dynamic=True)
                _COMPILED_BANK_BODY[key] = fn
            with torch.amp.autocast("cuda", enabled=False):
                return fn(ego_dt, *args)
        except Exception:
            _UNIVERSAL_COMPILE_ENABLED = False
    return _bank_full_body_silu(ego_dt, *args)


def _agent_trunk_silu(
    ego: torch.Tensor,
    c2r: torch.Tensor,
    c2n: torch.Tensor,
    z_global: torch.Tensor,
    u_pool: torch.Tensor,
    tin_w: torch.Tensor,
    tin_b: torch.Tensor,
    tn_w: torch.Tensor,
    tn_b: torch.Tensor,
    cr_w: torch.Tensor,
    cr_b: torch.Tensor,
    *blk_tensors: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = ego.dtype
    hid = tin_w.shape[0]
    hand54 = ego[:, :54]
    unseen54 = ego[:, 85:139]
    trunk_in = torch.cat(
        [
            ego,
            (hand54 @ c2r) * 0.25,
            (unseen54 @ c2r) * 0.25,
            ((hand54 @ c2n) > 0.5).to(dt),
            hand54.sum(dim=1, keepdim=True) / float(H_MAX),
            (ego[:, 80:81] <= 1e-6).to(dt),
            z_global.to(dt),
            u_pool.to(dt),
        ],
        dim=-1,
    )
    h = F.silu(F.linear(trunk_in, tin_w, tin_b))
    n_blks = len(blk_tensors) // 6
    for i in range(n_blks):
        o = i * 6
        lnw, lnb, w1, b1, w2, b2 = (
            blk_tensors[o],
            blk_tensors[o + 1],
            blk_tensors[o + 2],
            blk_tensors[o + 3],
            blk_tensors[o + 4],
            blk_tensors[o + 5],
        )
        xn = F.layer_norm(h, (hid,), lnw, lnb)
        xn = F.silu(F.linear(xn, w1, b1))
        h = h + F.linear(xn, w2, b2)
    trunk_h = F.layer_norm(h, (hid,), tn_w, tn_b)
    value = F.linear(trunk_h, cr_w, cr_b).float()
    return trunk_h, value


def _run_agent_trunk_silu(
    ego: torch.Tensor,
    *args: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    global _UNIVERSAL_COMPILE_ENABLED
    if _UNIVERSAL_COMPILE_ENABLED and ego.is_cuda:
        key = f"ag_silu_{len(args)}_{bool(torch.is_inference_mode_enabled())}_{bool(torch.is_autocast_enabled())}"
        fn = _COMPILED_AGENT_TRUNK.get(key)
        try:
            if fn is None:
                _ensure_compile_cache_dirs()
                fn = torch.compile(_agent_trunk_silu, dynamic=True)
                _COMPILED_AGENT_TRUNK[key] = fn
            return fn(ego, *args)
        except Exception:
            _UNIVERSAL_COMPILE_ENABLED = False
    return _agent_trunk_silu(ego, *args)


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

    def reset_all(self) -> None:
        self.initialized.fill_(False)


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
        return _run_expand_events(event_records, event_lengths, self.bit_shifts, dtype)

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

        if self.activation == "silu":
            blk_flat: list[torch.Tensor] = []
            for blk in self.trunk_blocks:
                blk_flat.extend(
                    (
                        blk[0].weight,
                        blk[0].bias,
                        blk[1].weight,
                        blk[1].bias,
                        blk[3].weight,
                        blk[3].bias,
                    )
                )
            trunk_h, value = _run_agent_trunk_silu(
                ego,
                self.card_to_rank,
                self.card_to_nat,
                z_global,
                u_pool,
                self.trunk_in[0].weight,
                self.trunk_in[0].bias,
                self.trunk_norm.weight,
                self.trunk_norm.bias,
                self.critic.weight,
                self.critic.bias,
                *blk_flat,
            )
        else:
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

        if bsz >= 64 and t_mb > 32:
            b1 = 20
            b2 = 44
            if t_mb > 56:
                buckets = [
                    (torch.nonzero(event_lengths <= b1, as_tuple=False).squeeze(-1), b1),
                    (
                        torch.nonzero(
                            (event_lengths > b1) & (event_lengths <= b2), as_tuple=False
                        ).squeeze(-1),
                        b2,
                    ),
                    (torch.nonzero(event_lengths > b2, as_tuple=False).squeeze(-1), t_mb),
                ]
            else:
                buckets = [
                    (torch.nonzero(event_lengths <= b1, as_tuple=False).squeeze(-1), b1),
                    (torch.nonzero(event_lengths > b1, as_tuple=False).squeeze(-1), t_mb),
                ]
            non_empty = [(idx, cap) for idx, cap in buckets if idx.numel() > 0]
            if len(non_empty) > 1:
                first_idx, first_cap = non_empty[0]
                zg_0, zl_0, zm_0, ha_0 = self._encode_event_chunk(
                    event_records[first_idx, :first_cap], event_lengths[first_idx], k_w, dtype
                )
                z_global = zg_0.new_empty((bsz, self.event_dim))
                z_last = zl_0.new_empty((bsz, k_w, self.event_dim))
                z_mean = zm_0.new_empty((bsz, k_w, self.event_dim))
                has_acted_f = ha_0.new_empty((bsz, k_w, 1))
                z_global[first_idx] = zg_0
                z_last[first_idx] = zl_0
                z_mean[first_idx] = zm_0
                has_acted_f[first_idx] = ha_0
                for idx, cap in non_empty[1:]:
                    zg_i, zl_i, zm_i, ha_i = self._encode_event_chunk(
                        event_records[idx, :cap], event_lengths[idx], k_w, dtype
                    )
                    z_global[idx] = zg_i.to(z_global.dtype)
                    z_last[idx] = zl_i.to(z_last.dtype)
                    z_mean[idx] = zm_i.to(z_mean.dtype)
                    has_acted_f[idx] = ha_i.to(has_acted_f.dtype)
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
        self._tpl_cache: dict[tuple[int, int], tuple[Any, ...]] = {}
        self._versions: list[tuple[int, int]] = [self._model_version(m) for m in self.models]

        if self.num_models == 1:
            return

        dt = self.work_dtype
        self._c2r = m0.card_to_rank.to(dt)
        self._c2n = m0.card_to_nat.to(dt)
        self._rank_pts = m0.actor.rank_pts.to(dt)
        self._arange_max = torch.arange(544, device=device, dtype=torch.long)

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

        # Stacked single-layer GRU weights for zero-loop batched execution
        self.g_wih = sw(lambda m: m.gru_global.weight_ih_l0)
        self.g_bih = sb(lambda m: m.gru_global.bias_ih_l0)
        self.g_whh = sw(lambda m: m.gru_global.weight_hh_l0)
        self.g_bhh = sb(lambda m: m.gru_global.bias_hh_l0)

        self.of_wih = sw(lambda m: m.gru_opp_fwd.weight_ih_l0)
        self.of_bih = sb(lambda m: m.gru_opp_fwd.bias_ih_l0)
        self.of_whh = sw(lambda m: m.gru_opp_fwd.weight_hh_l0)
        self.of_bhh = sb(lambda m: m.gru_opp_fwd.bias_hh_l0)

        self.or_wih = sw(lambda m: m.gru_opp_rev.weight_ih_l0)
        self.or_bih = sb(lambda m: m.gru_opp_rev.bias_ih_l0)
        self.or_whh = sw(lambda m: m.gru_opp_rev.weight_hh_l0)
        self.or_bhh = sb(lambda m: m.gru_opp_rev.bias_hh_l0)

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

    @staticmethod
    def _model_version(model: UniversalAgent) -> tuple[int, int]:
        return (int(model.event_mlp[0].weight._version), int(model.critic.weight._version))

    @torch.no_grad()
    def sync_dirty_models(self) -> None:
        """Refresh only slots whose underlying parameter version changed."""
        for idx, m in enumerate(self.models):
            ver = self._model_version(m)
            if ver != self._versions[idx]:
                self.refresh_model(idx, m)
                self._versions[idx] = ver

    @torch.no_grad()
    def refresh_model(self, idx: int, model: UniversalAgent) -> None:
        """Update stacked weights for slot ``idx`` in-place without touching other slots."""
        self.models[idx] = model
        if self.num_models == 1:
            return
        dt = self.work_dtype
        self._tpl_cache.clear()
        self.ev0_w[idx].copy_(model.event_mlp[0].weight.detach().to(dt).t())
        self.ev0_b[idx, 0].copy_(model.event_mlp[0].bias.detach().to(dt))
        self.ev2_w[idx].copy_(model.event_mlp[2].weight.detach().to(dt).t())
        self.ev2_b[idx, 0].copy_(model.event_mlp[2].bias.detach().to(dt))
        self.z_init[idx].copy_(model.z_global_init.detach().float())
        self.z_noev[idx].copy_(model.z_no_event.detach().float())

        self.g_wih[idx].copy_(model.gru_global.weight_ih_l0.detach().to(dt).t())
        self.g_bih[idx, 0].copy_(model.gru_global.bias_ih_l0.detach().to(dt))
        self.g_whh[idx].copy_(model.gru_global.weight_hh_l0.detach().to(dt).t())
        self.g_bhh[idx, 0].copy_(model.gru_global.bias_hh_l0.detach().to(dt))

        self.of_wih[idx].copy_(model.gru_opp_fwd.weight_ih_l0.detach().to(dt).t())
        self.of_bih[idx, 0].copy_(model.gru_opp_fwd.bias_ih_l0.detach().to(dt))
        self.of_whh[idx].copy_(model.gru_opp_fwd.weight_hh_l0.detach().to(dt).t())
        self.of_bhh[idx, 0].copy_(model.gru_opp_fwd.bias_hh_l0.detach().to(dt))

        self.or_wih[idx].copy_(model.gru_opp_rev.weight_ih_l0.detach().to(dt).t())
        self.or_bih[idx, 0].copy_(model.gru_opp_rev.bias_ih_l0.detach().to(dt))
        self.or_whh[idx].copy_(model.gru_opp_rev.weight_hh_l0.detach().to(dt).t())
        self.or_bhh[idx, 0].copy_(model.gru_opp_rev.bias_hh_l0.detach().to(dt))

        self.opp_w[idx].copy_(model.opp_proj.weight.detach().to(dt).t())
        self.opp_b[idx, 0].copy_(model.opp_proj.bias.detach().to(dt))
        self.tin_w[idx].copy_(model.trunk_in[0].weight.detach().to(dt).t())
        self.tin_b[idx, 0].copy_(model.trunk_in[0].bias.detach().to(dt))
        for i, (lnw, lnb, w1, b1, w2, b2) in enumerate(self.blks):
            blk = model.trunk_blocks[i]
            lnw[idx, 0].copy_(blk[0].weight.detach().to(dt))
            lnb[idx, 0].copy_(blk[0].bias.detach().to(dt))
            w1[idx].copy_(blk[1].weight.detach().to(dt).t())
            b1[idx, 0].copy_(blk[1].bias.detach().to(dt))
            w2[idx].copy_(blk[3].weight.detach().to(dt).t())
            b2[idx, 0].copy_(blk[3].bias.detach().to(dt))
        self.tn_w[idx, 0].copy_(model.trunk_norm.weight.detach().to(dt))
        self.tn_b[idx, 0].copy_(model.trunk_norm.bias.detach().to(dt))
        self.cr_w[idx].copy_(model.critic.weight.detach().to(dt).t())
        self.cr_b[idx, 0].copy_(model.critic.bias.detach().to(dt))
        self.st_emb[idx, 0].copy_(model.actor.static_proj(model.actor.act_static).detach().to(dt))
        self.dyn_w[idx].copy_(model.actor.dyn_proj.weight.detach().to(dt).t())
        self.ao_w[idx].copy_(model.actor.act_out.weight.detach().to(dt).t())
        self.ao_b[idx, 0].copy_(model.actor.act_out.bias.detach().to(dt))
        self.flm_w[idx].copy_(model.actor.state_film.weight.detach().to(dt).t())
        self.flm_b[idx, 0].copy_(model.actor.state_film.bias.detach().to(dt))
        self.sc_w[idx].copy_(model.actor.score_out.weight.detach().to(dt).t())
        self.sc_b[idx, 0].copy_(model.actor.score_out.bias.detach().to(dt))
        self.ext_w[idx].copy_(model.actor.extra_head.weight.detach().to(dt).t())
        self.ext_b[idx, 0].copy_(model.actor.extra_head.bias.detach().to(dt))
        if self.dir_w is not None and self.dir_b is not None:
            self.dir_w[idx].copy_(model.actor.direct_head.weight.detach().to(dt).t())
            self.dir_b[idx, 0].copy_(model.actor.direct_head.bias.detach().to(dt))

    def _get_tpl_slice(self, active_tpl_idx: torch.Tensor | None) -> tuple[Any, ...]:
        key = (
            (int(active_tpl_idx.data_ptr()), int(active_tpl_idx.numel()))
            if active_tpl_idx is not None and active_tpl_idx.numel() < NUM_UNIV_TEMPLATES
            else (0, NUM_UNIV_TEMPLATES)
        )
        cached = self._tpl_cache.get(key)
        if cached is not None:
            return cached
        ac = self.models[0].actor
        dt = self.work_dtype
        if key[0] != 0:
            assert active_tpl_idx is not None
            entry = (
                True,
                int(active_tpl_idx.numel()),
                ac.act_need[active_tpl_idx].to(dt).contiguous(),
                ac.act_size[active_tpl_idx].to(dt).contiguous(),
                ac.act_is_pass[active_tpl_idx].contiguous(),
                ac.act_family[active_tpl_idx].contiguous(),
                ac.act_is_non_bomb[active_tpl_idx].contiguous(),
                ac.act_is_non_big_bomb[active_tpl_idx].contiguous(),
                ac.act_is_single_joker[active_tpl_idx].contiguous(),
                self.st_emb[:, :, active_tpl_idx].contiguous(),
                self.dir_w[:, :, active_tpl_idx].contiguous() if self.dir_w is not None else None,
                self.dir_b[:, :, active_tpl_idx].contiguous() if self.dir_b is not None else None,
            )
        else:
            entry = (
                False,
                NUM_UNIV_TEMPLATES,
                ac.act_need.to(dt).contiguous(),
                ac.act_size.to(dt).contiguous(),
                ac.act_is_pass,
                ac.act_family,
                ac.act_is_non_bomb,
                ac.act_is_non_big_bomb,
                ac.act_is_single_joker,
                self.st_emb,
                self.dir_w,
                self.dir_b,
            )
        self._tpl_cache[key] = entry
        return entry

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
        act_p = np.flatnonzero(counts)
        if len(act_p) == 1:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                return self.models[int(act_p[0])].forward_cached(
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

        # Fixed P = self.num_models avoids VRAM weight-copying and shape-guard churn.
        pa = self.num_models
        bp = int(counts.max())
        pad_idx_np = np.zeros((pa, bp), dtype=np.int64)
        unpad_pos_np = np.empty(bsz, dtype=np.int64)
        for p in act_p:
            p_i = int(p)
            g = np.flatnonzero(bank_idx_np == p_i)
            ng = len(g)
            pad_idx_np[p_i, :ng] = g
            unpad_pos_np[g] = p_i * bp + np.arange(ng, dtype=np.int64)

        # Single combined H2D index transfer (pad_t starts at offset 0 for clean Dynamo guards)
        idx_pack = np.empty(pa * bp + 2 * bsz, dtype=np.int64)
        idx_pack[: pa * bp] = pad_idx_np.reshape(-1)
        idx_pack[pa * bp : pa * bp + bsz] = bank_idx_np
        idx_pack[pa * bp + bsz :] = unpad_pos_np
        idx_t = torch.from_numpy(idx_pack).to(dev, non_blocking=True)
        pad_t = idx_t[: pa * bp]
        p_t = idx_t[pa * bp : pa * bp + bsz]
        unpad_t = idx_t[pa * bp + bsz :]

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
            ev_h = F.silu(torch.baddbmm(self.ev0_b, ev_g, self.ev0_w))
            ev_emb_g = torch.baddbmm(self.ev2_b, ev_h, self.ev2_w).view(pa, bp, td, ev_dim)
            ev_emb_g = ev_emb_g * valid_mask[pad_t].view(pa, bp, td, 1).to(dt)
            h0_g = h_cur[pad_t].view(pa, bp, ev_dim).to(dt)

            h_seq_g = _batched_gru_eager(
                ev_emb_g, h0_g, self.g_wih, self.g_bih, self.g_whh, self.g_bhh
            )
            h_seq = h_seq_g.reshape(pa * bp, td, ev_dim)[unpad_t]
            h_seq = h_seq * valid_mask.unsqueeze(-1).to(dt)

            h_cur = (
                torch.cat([h_cur.to(dt).unsqueeze(1), h_seq], dim=1)
                .gather(1, delta_lengths.view(bsz, 1, 1).expand(bsz, 1, ev_dim))
                .squeeze(1)
                .float()
            )
            t_idx = self._arange_max[1 : td + 1].view(1, 1, td)
            k_vals = self._arange_max[1 : k_w + 1].view(1, k_w, 1)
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

        (
            slice_active,
            m_act,
            act_need,
            act_size,
            act_is_pass,
            act_family,
            act_is_non_bomb,
            act_is_non_big_bomb,
            act_is_single_joker,
            st_emb_sub,
            dw,
            db,
        ) = self._get_tpl_slice(active_tpl_idx)

        ego_dt = ego.to(dt)
        k_idx = self._arange_max[:k_w].unsqueeze(0)
        if m0.activation == "silu":
            blk_flat = [t for blk in self.blks for t in blk]
            sub_logits, ext_logits, val = _run_bank_full_body_silu(
                k_w,
                m_act,
                len(self.blks),
                dw is not None,
                ego_dt,
                opp_feats.to(dt),
                opp_mask,
                h_cur.to(dt),
                z_last.to(dt),
                z_mean.to(dt),
                has_acted.unsqueeze(-1).to(dt),
                pad_t.view(pa, bp),
                unpad_t,
                k_idx,
                self._c2r,
                self._c2n,
                self._rank_pts,
                act_need,
                act_size,
                act_is_pass,
                act_family,
                act_is_non_bomb,
                act_is_non_big_bomb,
                act_is_single_joker,
                self.opp_w,
                self.opp_b,
                self.of_wih,
                self.of_bih,
                self.of_whh,
                self.of_bhh,
                self.or_wih,
                self.or_bih,
                self.or_whh,
                self.or_bhh,
                self.tin_w,
                self.tin_b,
                self.tn_w,
                self.tn_b,
                self.cr_w,
                self.cr_b,
                st_emb_sub,
                self.dyn_w,
                self.ao_w,
                self.ao_b,
                self.flm_w,
                self.flm_b,
                self.sc_w,
                self.sc_b,
                self.ext_w,
                self.ext_b,
                dw,
                db,
                *blk_flat,
            )
        else:
            opp_in = torch.cat(
                [opp_feats.to(dt), z_last.to(dt), z_mean.to(dt), has_acted.unsqueeze(-1).to(dt)],
                dim=-1,
            )
            opp_g = F.silu(
                torch.baddbmm(self.opp_b, opp_in[pad_t].view(pa, bp * k_w, opp_in.shape[-1]), self.opp_w)
            ).view(pa, bp, k_w, opp_dim)
            opp_g = opp_g * opp_mask[pad_t].view(pa, bp, k_w, 1).to(dt)
            opp_lens = opp_mask.sum(dim=1).clamp(min=1)
            rev_1d = (opp_lens.unsqueeze(1) - 1 - k_idx).clamp(min=0)
            rev_g = rev_1d[pad_t].view(pa, bp, k_w)

            h0_opp = opp_g.new_zeros((pa, bp, d_half))
            uf_g = _batched_gru_eager(opp_g, h0_opp, self.of_wih, self.of_bih, self.of_whh, self.of_bhh)
            opp_g_rev = opp_g.gather(2, rev_g.unsqueeze(-1).expand(pa, bp, k_w, opp_dim))
            urr_g = _batched_gru_eager(
                opp_g_rev, h0_opp, self.or_wih, self.or_bih, self.or_whh, self.or_bhh
            )
            ur_g = urr_g.gather(2, rev_g.unsqueeze(-1).expand(pa, bp, k_w, d_half))

            uf = uf_g.reshape(pa * bp, k_w, d_half)[unpad_t]
            ur = ur_g.reshape(pa * bp, k_w, d_half)[unpad_t]
            hf_last = uf.gather(1, (opp_lens - 1).view(bsz, 1, 1).expand(bsz, 1, d_half)).squeeze(1)
            hr_first = ur[:, 0]
            u_local = torch.cat([uf, ur], dim=-1) * opp_mask.unsqueeze(-1).to(dt)
            u_mean = u_local.sum(dim=1) / opp_lens.unsqueeze(1).to(dt)
            u_pool = torch.cat([hf_last, hr_first, u_mean], dim=-1)

            hand54 = ego_dt[:, :54]
            unseen54 = ego_dt[:, 85:139]
            trunk_in = torch.cat(
                [
                    ego_dt,
                    (hand54 @ self._c2r) * 0.25,
                    (unseen54 @ self._c2r) * 0.25,
                    ((hand54 @ self._c2n) > 0.5).to(dt),
                    hand54.sum(dim=1, keepdim=True) / float(H_MAX),
                    (ego_dt[:, 80:81] <= 1e-6).to(dt),
                    h_cur.to(dt),
                    u_pool,
                ],
                dim=-1,
            )
            hg = self.act_fn(torch.baddbmm(self.tin_b, trunk_in[pad_t].view(pa, bp, -1), self.tin_w))
            for lnw, lnb, w1, b1, w2, b2 in self.blks:
                xn = F.layer_norm(hg, (hid,)) * lnw + lnb
                xn = self.act_fn(torch.baddbmm(b1, xn, w1))
                hg = hg + torch.baddbmm(b2, xn, w2)
            th = F.layer_norm(hg, (hid,)) * self.tn_w + self.tn_b
            val = torch.baddbmm(self.cr_b, th, self.cr_w).view(pa * bp, 1)[unpad_t].float()

            dyn_feat = _run_dyn_feat(
                ego_dt,
                self._c2r,
                self._rank_pts,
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
                self.dyn_w,
                self.ao_w,
                self.ao_b,
                th,
                self.flm_w,
                self.flm_b,
                self.sc_w,
                self.sc_b,
            )
            if dw is not None and db is not None:
                sub_g = sub_g + torch.baddbmm(db, th, dw)
            sub_logits = sub_g.view(pa * bp, m_act)[unpad_t]
            ext_logits = torch.baddbmm(self.ext_b, th, self.ext_w).view(pa * bp, SUIT_N)[unpad_t]

        if slice_active:
            assert active_tpl_idx is not None
            tpl_logits = sub_logits.new_full((bsz, NUM_UNIV_TEMPLATES), -1e8)
            tpl_logits[:, active_tpl_idx] = sub_logits
        else:
            tpl_logits = sub_logits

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
