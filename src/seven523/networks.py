"""Torch actor-critic and the learned adapter of the ``Policy`` seam.

The rules core and :mod:`seven523.env` never import torch; this module is the
only place that does.  It needs the optional ``train`` dependency group:

    uv sync --group train
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

from .actions import CATALOG, catalog_for, joint_mask_bits, top_rank
from .cards import CARD_ORDER, NATURAL_INDEX, POINT_VALUE, Rank
from .combos import ComboKind
from .env import OBS_VERSION, encode_observation, encode_observation_into, observation_dim
from .game import View
from .history import (
    EVENT_DIM,
    EVENT_ORDERINGS,
    PASS_MODES,
    WENT_OUT_MODES,
    encode_events,
    encode_history,
)
from .rules import DEFAULT_RULES, Rules
from .universal import (
    NUM_UNIV_TEMPLATES,
    encode_universal_views,
    local_to_univ,
    project_mask_to_univ,
    univ_to_local,
    validate_universal_view,
)
from .universal_net import (
    UniversalActionConditionedHead,
    UniversalAgent,
    UniversalBeliefAuxHead,
    exact_universal_suit_active,
    is_universal_checkpoint,
    load_any_agent,
    load_universal_agent,
    save_universal_agent,
)

__all__ = [
    "Agent",
    "ActionConditionedHead",
    "BeliefAuxHead",
    "CategoricalMasked",
    "EventSequenceEncoder",
    "NeuralPolicy",
    "OracleCritic",
    "SequenceEncoder",
    "UniversalActionConditionedHead",
    "UniversalAgent",
    "UniversalBeliefAuxHead",
    "exact_universal_suit_active",
    "hl_gauss_loss",
    "WarmStart",
    "WarmStartLayoutError",
    "history_layout",
    "is_universal_checkpoint",
    "layer_init",
    "load_agent",
    "load_any_agent",
    "load_universal_agent",
    "save_agent",
    "save_universal_agent",
    "warm_start_from",
    "warm_start_into",
]


def layer_init(layer: nn.Linear, std: float = 2**0.5, bias_const: float = 0.0) -> nn.Linear:
    """Orthogonal init from the reference implementation (PPO detail #1)."""
    nn.init.orthogonal_(layer.weight, std)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}

#: Trunk topologies.  ``shared`` = one trunk feeding both heads (ADR-0003
#: source); ``towers`` = independent actor/critic trunks (the reference
#: ``ppo.py`` layout); ``ln`` = shared + LayerNorm before each hidden
#: activation; ``deep`` = shared with a third hidden layer; ``deep_ln`` =
#: both (the O2 depth/normalization factorial, docs/depth-normalization-plan.md);
#: ``deep_res``/``deep_lnres`` = ``deep``/``deep_ln`` plus residual skips on
#: blocks 2-3 (O2 Amendment A1, same parameter counts as their plain twins).
#: ``head<a><c>`` = the shared trunk plus a-head/critic-head depth grid
#: (docs/head-depth-plan.md): a = actor-head Linear layers, c = critic-head
#: Linear layers, both in {1,2,3}; ``shared`` is the (1,1) cell.  The ``ln``
#: suffix (``head<a><c>ln``) inserts LayerNorm inside every residual head
#: block (head design v2, plan section 10).  ``lnres<a><c>``/``gnres<a><c>``/
#: ``bnres<a><c>`` move the residual into a 3-block body normalized with
#: LayerNorm / GroupNorm / BatchNorm and give the actor/critic non-residual
#: (plain) ``<a>``/``<c>`` layer heads (docs/gnres-plan.md); ``gnres11`` is
#: the new GroupNorm body with the historical single-layer heads.
#: ``res<d><a><c>`` = no-norm residual body with ``d`` blocks plus the same
#: plain heads (docs/experiments/res4-plan.md); ``res4`` = 4 blocks.
#: ``bres<d><a><c>`` = the same body and heads but every residual block is a
#: bottleneck ``hidden -> mid -> hidden`` (``mid`` = ``--res-expansion``
#: times ``hidden``, default 3): ``bres421`` at hidden 32 is the
#: ``(32, 96, 32)`` block, ``bres221`` is the same block at depth 2.
_ARCHITECTURES = (
    "shared",
    "towers",
    "ln",
    "deep",
    "deep_ln",
    "deep_res",
    "deep_lnres",
    "head21",
    "head31",
    "head12",
    "head22",
    "head32",
    "head13",
    "head23",
    "head33",
    "head21ln",
    "head31ln",
    "head12ln",
    "head22ln",
    "head32ln",
    "head13ln",
    "head23ln",
    "head33ln",
    "lnres21",
    "lnres31",
    "lnres12",
    "lnres22",
    "lnres32",
    "lnres13",
    "lnres23",
    "lnres33",
    "gnres11",
    "gnres21",
    "gnres31",
    "gnres12",
    "gnres22",
    "gnres32",
    "gnres13",
    "gnres23",
    "gnres33",
    "bnres11",
    "bnres21",
    "bnres31",
    "bnres12",
    "bnres22",
    "bnres32",
    "bnres13",
    "bnres23",
    "bnres33",
    "res411",
    "res421",
    "res431",
    "res412",
    "res422",
    "res432",
    "res413",
    "res423",
    "res433",
    "bres411",
    "bres421",
    "bres431",
    "bres412",
    "bres422",
    "bres432",
    "bres413",
    "bres423",
    "bres433",
    "bres211",
    "bres221",
    "bres231",
    "bres212",
    "bres222",
    "bres232",
    "bres213",
    "bres223",
    "bres233",
    "actcond",
)


class CategoricalMasked(Categorical):
    """Categorical that assigns ``-1e8`` logits to illegal actions.

    Entropy ignores the illegal entries, so it is not inflated by the mask.
    Port of ``ppo_multidiscrete_mask.py::CategoricalMasked``.
    """

    def __init__(
        self,
        probs: torch.Tensor | None = None,
        logits: torch.Tensor | None = None,
        validate_args: bool | None = None,
        masks: torch.Tensor | None = None,
    ) -> None:
        vargs = False if validate_args is None else validate_args
        if masks is None:
            self.masks = None
            super().__init__(probs, logits, validate_args=vargs)
        else:
            if masks.dtype is not torch.bool:
                masks = masks.to(torch.bool)
            self.masks = masks
            logits = logits.masked_fill(~masks, -1e8)
            super().__init__(probs, logits, validate_args=vargs)

    def entropy(self) -> torch.Tensor:
        if self.masks is None:
            return super().entropy()
        p_log_p = self.logits * self.probs
        p_log_p = p_log_p.masked_fill(~self.masks, 0.0)
        return -p_log_p.sum(-1)


class SequenceEncoder(nn.Module):
    """GRU encoder of the public play-history token sequence (D1-lite).

    ``0`` is the padding token; the feature is the hidden state at the last
    real card, so reading is order-aware and stateless (the whole sequence is
    re-read on every call).  Only built when ``Agent(seq_len=...) > 0``.
    """

    def __init__(self, emb: int = 16, hidden: int = 32, vocab: int = 55) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab, int(emb), padding_idx=0)
        self.rnn = nn.GRU(int(emb), int(hidden), batch_first=True)
        for name, param in self.rnn.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0.0)
            else:
                nn.init.orthogonal_(param, 1.0)
        self.hidden = int(hidden)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.dim() != 2:
            raise ValueError(f"expected (batch, length) tokens, got {tuple(tokens.shape)}")
        lengths = (tokens > 0).sum(dim=1).clamp(min=1)
        out, _ = self.rnn(self.embedding(tokens.long()))
        index = (lengths - 1).view(-1, 1, 1).expand(-1, 1, out.shape[-1])
        return out.gather(1, index).squeeze(1)


class EventSequenceEncoder(nn.Module):
    """Encoder of the event-level history (EVH): event MLP + seat + GRU.

    Each event is a 64-d vector (:func:`seven523.history.encode_events`); a
    shared two-layer MLP lifts it to ``emb``, a relative-seat embedding is
    concatenated (48-d GRU input) or added, and a GRU reads the sequence.  The
    feature is the hidden state at the last real event (``mask``-driven), so
    reading is stateless in exactly the D1-lite sense.

    ``seat_mode="none"`` keeps the GRU input width but zeroes the seat
    segment (the ``event_seatblind`` arm); ``seat_mode="sum"`` requires
    ``seat_emb == emb`` and adds instead of concatenating.
    """

    def __init__(
        self,
        dim: int = EVENT_DIM,
        emb: int = 32,
        hidden: int = 32,
        seat_emb: int = 16,
        num_players: int = 2,
        seat_mode: str = "concat",
    ) -> None:
        super().__init__()
        if seat_mode not in ("concat", "sum", "none"):
            raise ValueError(
                f"unknown event seat mode {seat_mode!r}; "
                "choose from ('concat', 'sum', 'none')"
            )
        self.dim = int(dim)
        self.emb = int(emb)
        self.hidden = int(hidden)
        self.seat_emb = int(seat_emb)
        self.num_players = int(num_players)
        self.seat_mode = str(seat_mode)
        self.mlp = nn.Sequential(
            layer_init(nn.Linear(self.dim, self.emb)),
            nn.ReLU(),
            layer_init(nn.Linear(self.emb, self.emb)),
        )
        if self.seat_mode == "sum":
            if self.seat_emb != self.emb:
                raise ValueError("event_seat='sum' requires seat_emb == event_emb")
            rnn_input = self.emb
        else:
            rnn_input = self.emb + self.seat_emb
        self.seat = nn.Embedding(
            self.num_players + 1, self.emb if self.seat_mode == "sum" else self.seat_emb,
            padding_idx=self.num_players,
        )
        self.rnn = nn.GRU(rnn_input, self.hidden, batch_first=True)
        for name, param in self.rnn.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0.0)
            else:
                nn.init.orthogonal_(param, 1.0)

    def forward(
        self, events: torch.Tensor, seats: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        x = self.mlp(events)
        seat_vec = self.seat(seats.long())
        if self.seat_mode == "none":
            seat_vec = torch.zeros_like(seat_vec)
            x = torch.cat([x, seat_vec], dim=-1)
        elif self.seat_mode == "sum":
            x = x + seat_vec
        else:
            x = torch.cat([x, seat_vec], dim=-1)
        lengths = mask.sum(dim=1)
        # Trailing pad events are all-zero and the readout is gathered at each
        # row's last real event, so the GRU may stop at the batch-wide maximum
        # (no causal step after it can influence an earlier gather).
        keep = max(int(lengths.max().item()) if lengths.numel() else 0, 1)
        x = x[:, :keep]
        lengths = lengths.clamp(min=1)
        out, _ = self.rnn(x)
        index = (lengths - 1).view(-1, 1, 1).expand(-1, 1, out.shape[-1])
        return out.gather(1, index).squeeze(1)


#: Normalization options of :class:`ResidualTrunk` (`bnres` adds ``batch``).
_TRUNK_NORMS = ("none", "layer", "group", "batch")


class ResidualTrunk(nn.Module):
    """O2 Amendment A1: ``blocks``-block trunk with residual skips.

    Identical module sequence and parameter count to ``deep`` (``norm='none'``)
    or ``deep_ln`` (``norm='layer'``) when ``blocks=3``; the only change is
    that every block after the first adds its output to the running hidden
    state (``h = h + block(h)``) instead of replacing it, so the comparison
    isolates the skip connection.  ``res<d><a><c>`` uses ``blocks=d`` with no
    normalization (docs/experiments/res4-plan.md).  ``mid`` turns every
    residual block into a bottleneck ``hidden -> mid -> hidden`` (the block
    input and output stay ``hidden``, so the skip is still exact); ``None``
    keeps the historical single hidden projection.

    ``norm`` picks the per-block normalization (``none``/``layer``/
    ``group``/``batch``; ``group`` needs ``gn_groups``); the block topology
    (norm between Linear and activation, on every block) is unchanged, so the
    normalization type is a single-factor comparison.  ``batch`` registers a
    :class:`nn.BatchNorm1d` whose running statistics are part of the
    checkpoint and must be used in eval mode (``NeuralPolicy`` does).
    """

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        activation: str,
        *,
        norm: str = "none",
        gn_groups: int | None = None,
        blocks: int = 3,
        mid: int | None = None,
    ) -> None:
        super().__init__()
        if norm not in _TRUNK_NORMS:
            raise ValueError(
                f"unknown trunk norm {norm!r}; choose from {_TRUNK_NORMS}"
            )
        if gn_groups is not None and norm != "group":
            raise ValueError("gn_groups is only valid with norm='group'")
        if norm == "group" and gn_groups is None:
            raise ValueError("norm='group' requires gn_groups")
        if int(blocks) < 1:
            raise ValueError(f"blocks must be >= 1, got {blocks!r}")
        if mid is not None and int(mid) < 1:
            raise ValueError(f"mid must be >= 1 when set, got {mid!r}")
        make_activation = _ACTIVATIONS[activation]
        self.blocks = nn.ModuleList()
        for index in range(int(blocks)):
            # The bottleneck (``mid`` set) widens every residual block to
            # ``hidden -> mid -> hidden``; the input projection (block 0) and
            # the skip widths are unchanged.
            widths = (
                [(in_dim if index == 0 else hidden, hidden)]
                if mid is None or index == 0
                else [(hidden, int(mid)), (int(mid), hidden)]
            )
            modules: list[nn.Module] = []
            for fan_in, fan_out in widths:
                modules.append(layer_init(nn.Linear(fan_in, fan_out)))
                if norm == "layer":
                    modules.append(nn.LayerNorm(fan_out))
                elif norm == "group":
                    modules.append(nn.GroupNorm(gn_groups, fan_out))
                elif norm == "batch":
                    modules.append(nn.BatchNorm1d(fan_out))
                modules.append(make_activation())
            self.blocks.append(nn.Sequential(*modules))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks[0](x)
        for block in self.blocks[1:]:
            h = h + block(h)
        return h


def _head_layers(arch: str) -> tuple[int, int]:
    """(actor, critic) head Linear layers for the grid archs."""
    if arch.startswith("head"):
        return int(arch[4]), int(arch[5])
    if arch.startswith(("lnres", "gnres", "bnres", "bres")):
        return int(arch[5]), int(arch[6])
    if arch.startswith("res"):  # res<depth><actor><critic>, e.g. res421
        return int(arch[4]), int(arch[5])
    return 1, 1


def _head_ln(arch: str) -> bool:
    """Whether a grid arch uses LayerNorm inside its residual head blocks."""
    return arch.startswith("head") and arch.endswith("ln")


class PlainHead(nn.Module):
    """Non-residual multi-layer actor/critic head (docs/gnres-plan.md).

    The ``lnres``/``gnres`` families put the skip connections and the
    normalization in the shared body; the heads stay plain: ``layers - 1``
    blocks of ``x = act(Linear(x))`` followed by the output projection, no
    skip and no norm.  ``layers == 1`` is built as the historical plain
    ``Linear`` by :class:`Agent` (same as :class:`ResidualHead`), so the
    family's parameter counts match ``head<a><c>`` plus the body difference.
    """

    def __init__(
        self,
        hidden: int,
        out_dim: int,
        out_std: float,
        activation: str,
        layers: int,
    ) -> None:
        super().__init__()
        make_activation = _ACTIVATIONS[activation]
        blocks: list[nn.Module] = []
        for _ in range(layers - 1):
            blocks.append(layer_init(nn.Linear(hidden, hidden)))
            blocks.append(make_activation())
        self.body = nn.Sequential(*blocks)
        self.out = layer_init(nn.Linear(hidden, out_dim), std=out_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.body(x))


class ResidualHead(nn.Module):
    """Residual multi-layer actor/critic head (docs/head-depth-plan.md).

    ``layers`` Linear layers: ``layers - 1`` residual hidden blocks
    (``h = h + act(Linear(h))``, or ``h = h + act(Linear(LayerNorm(h)))``
    when ``ln`` is set) followed by the output projection.  The ``ln`` variant
    applies the norm to the **block input** (pre-norm) so the residual stream
    variance stays stable with depth.  Residual is the default head design; a
    one-layer head is the historical plain ``Linear`` (built directly by
    :class:`Agent`, no skip is possible).
    """

    def __init__(
        self,
        hidden: int,
        out_dim: int,
        out_std: float,
        activation: str,
        layers: int,
        *,
        ln: bool = False,
    ) -> None:
        super().__init__()
        make_activation = _ACTIVATIONS[activation]
        blocks: list[nn.Module] = []
        for _ in range(layers - 1):
            modules: list[nn.Module] = []
            if ln:
                modules.append(nn.LayerNorm(hidden))
            modules.append(layer_init(nn.Linear(hidden, hidden)))
            modules.append(make_activation())
            blocks.append(nn.Sequential(*modules))
        self.blocks = nn.ModuleList(blocks)
        self.out = layer_init(nn.Linear(hidden, out_dim), std=out_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = x + block(x)
        return self.out(x)


def _build_card_action_tables() -> dict[str, torch.Tensor]:
    """Static lookup tensors mapping 54-card hands and 134 templates to rank features."""
    card_to_rank = torch.zeros(54, 15, dtype=torch.float32)
    card_to_nat = torch.zeros(54, 13, dtype=torch.float32)
    for cid, card in enumerate(CARD_ORDER):
        card_to_rank[cid, int(card.rank)] = 1.0
        if card.rank in NATURAL_INDEX:
            card_to_nat[cid, NATURAL_INDEX[card.rank]] = 1.0

    rank_pts = torch.zeros(15, dtype=torch.float32)
    for rank, pts in POINT_VALUE.items():
        rank_pts[int(rank)] = pts / 100.0

    n_act = len(CATALOG)
    act_need = torch.zeros(n_act, 15, dtype=torch.float32)
    act_size = torch.zeros(n_act, dtype=torch.float32)
    act_static = torch.zeros(n_act, 24, dtype=torch.float32)
    act_top_rank = torch.zeros(n_act, dtype=torch.long)
    act_is_single = torch.zeros(n_act, dtype=torch.float32)
    act_is_non_bomb = torch.zeros(n_act, dtype=torch.bool)
    act_suit_eligible = torch.zeros(n_act, dtype=torch.bool)

    kind_map = {
        ComboKind.SINGLE: 0,
        ComboKind.PAIR: 1,
        ComboKind.STRAIGHT: 2,
        ComboKind.CONSECUTIVE_PAIRS: 3,
        ComboKind.SMALL_BOMB: 4,
        ComboKind.BIG_BOMB: 5,
        None: 6,
    }
    for i, action in enumerate(CATALOG):
        k = action.kind
        act_static[i, kind_map[k]] = 1.0
        if k is None:
            continue
        tot = 0
        pts_spent = 0.0
        for rank, count in action.need:
            act_need[i, int(rank)] = float(count)
            tot += count
            pts_spent += POINT_VALUE.get(rank, 0) * count
            if rank in NATURAL_INDEX:
                act_static[i, 11 + NATURAL_INDEX[rank]] = 1.0
        act_size[i] = float(tot)
        tr = top_rank(action)
        tr_int = int(tr) if tr is not None else max(int(r) for r in action.ranks)
        act_top_rank[i] = tr_int
        is_bomb = k in (ComboKind.SMALL_BOMB, ComboKind.BIG_BOMB)
        act_static[i, 7] = tot / 7.0
        act_static[i, 8] = tr_int / 14.0
        act_static[i, 9] = pts_spent / 40.0
        act_static[i, 10] = 1.0 if is_bomb else 0.0
        if k is ComboKind.SINGLE:
            act_is_single[i] = 1.0
        if not is_bomb:
            act_is_non_bomb[i] = True
            if tr is not None and tr not in (Rank.SMALL_JOKER, Rank.BIG_JOKER):
                act_suit_eligible[i] = True

    return {
        "card_to_rank": card_to_rank,
        "card_to_nat": card_to_nat,
        "rank_pts": rank_pts,
        "act_need": act_need,
        "act_size": act_size,
        "act_static": act_static,
        "act_top_rank": act_top_rank,
        "act_is_single": act_is_single,
        "act_is_non_bomb": act_is_non_bomb,
        "act_suit_eligible": act_suit_eligible,
    }


_SUIT_MASK_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _suit_mask_tables(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cached = _SUIT_MASK_CACHE.get(device)
    if cached is None:
        tables = _build_card_action_tables()
        cached = (
            tables["card_to_rank"].to(device),
            tables["act_top_rank"].to(device),
            tables["act_suit_eligible"].to(device),
        )
        _SUIT_MASK_CACHE[device] = cached
    return cached


class ActCondTrunk(nn.Module):
    """Pre-Norm residual trunk enriched with rank-count and natural-order card views."""

    def __init__(self, in_dim: int, hidden: int, activation: str, blocks: int = 3) -> None:
        super().__init__()
        tables = _build_card_action_tables()
        self.register_buffer("card_to_rank", tables["card_to_rank"], persistent=False)
        self.register_buffer("card_to_nat", tables["card_to_nat"], persistent=False)
        make_act = _ACTIVATIONS[activation]
        # Enriched input: original obs + hand_ranks(15) + unseen_ranks(15)
        # + hand_natural_present(13) + hand_size(1) + draw_empty(1) = in_dim + 45
        self.in_proj = nn.Sequential(
            layer_init(nn.Linear(in_dim + 45, hidden)),
            make_act(),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden),
                    layer_init(nn.Linear(hidden, hidden)),
                    make_act(),
                    layer_init(nn.Linear(hidden, hidden), std=0.5),
                )
                for _ in range(blocks)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hand54 = x[:, :54]
        # Unseen 54-d block ends at index -1 (just before last_player) in v5
        unseen54 = x[:, -55:-1]
        hand_ranks = (hand54 @ self.card_to_rank) / 4.0
        unseen_ranks = (unseen54 @ self.card_to_rank) / 4.0
        hand_nat = ((hand54 @ self.card_to_nat) > 0.5).float()
        hand_size = hand54.sum(dim=1, keepdim=True) / 7.0
        draw_empty = (x[:, 80:81] <= 1e-6).float()
        enriched = torch.cat(
            [x, hand_ranks, unseen_ranks, hand_nat, hand_size, draw_empty], dim=-1
        )
        h = self.in_proj(enriched)
        for block in self.blocks:
            h = h + block(h)
        return self.out_norm(h)


class ActionConditionedHead(nn.Module):
    """Shared-weight FiLM action scorer over all 134 templates + suit head.

    Computes the post-play residual hand, immediate 撬底 trigger, remaining
    point cards, pair/bomb breaking flags, and natural-order combo span for
    every template in one vectorized GPU pass, giving full weight sharing
    across rare and common combos while staying 100% compatible with v5 obs.
    """

    def __init__(
        self,
        hidden: int,
        nvec: Sequence[int],
        out_std: float = 0.01,
        act_dim: int = 64,
        use_direct: bool = True,
        use_residual: bool = True,
        raw_hand_move: bool = False,
        canonical_quotient: bool = False,
    ) -> None:
        super().__init__()
        if raw_hand_move and not use_residual:
            raise ValueError("raw_hand_move requires use_residual=True")
        tables = _build_card_action_tables()
        self.register_buffer("card_to_rank", tables["card_to_rank"], persistent=False)
        self.register_buffer("rank_pts", tables["rank_pts"], persistent=False)
        self.register_buffer("act_need", tables["act_need"], persistent=False)
        self.register_buffer("act_size", tables["act_size"], persistent=False)
        self.register_buffer("act_static", tables["act_static"], persistent=False)
        self.register_buffer("act_is_single", tables["act_is_single"], persistent=False)
        self.register_buffer(
            "act_is_non_bomb", tables["act_is_non_bomb"].float(), persistent=False
        )
        self.n_tpl = int(nvec[0])
        self.n_extra = sum(int(v) for v in nvec[1:])
        self.act_dim = int(act_dim)

        # Split static (134 x 24, computed once per batch) + dynamic (B x 134 x 23)
        self.static_proj = layer_init(nn.Linear(24, act_dim))
        self.use_residual = bool(use_residual)
        self.raw_hand_move = bool(raw_hand_move)
        if self.use_residual:
            self.dyn_proj: nn.Module | None = layer_init(
                nn.Linear(23, act_dim, bias=False)
            )
        else:
            self.dyn_proj = None
        self.act_out = layer_init(nn.Linear(act_dim, act_dim))
        self.state_film = layer_init(nn.Linear(hidden, act_dim * 2), std=0.5)
        self.canonical_quotient = bool(canonical_quotient)
        if self.canonical_quotient:
            self.score_out = layer_init(nn.Linear(act_dim, 4), std=out_std)
        else:
            self.score_out = layer_init(nn.Linear(act_dim, 1), std=out_std)
        self.use_direct = bool(use_direct)
        if self.use_direct:
            out_d = self.n_tpl * 4 if self.canonical_quotient else self.n_tpl
            self.direct_head: nn.Module | None = layer_init(
                nn.Linear(hidden, out_d), std=out_std
            )
        else:
            self.direct_head = None
        if self.n_extra > 0 and not self.canonical_quotient:
            self.extra_head: nn.Module | None = layer_init(
                nn.Linear(hidden, self.n_extra), std=out_std
            )
        else:
            self.extra_head = None

    def forward(self, hidden: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        static_h = self.static_proj(self.act_static).unsqueeze(0)
        if self.dyn_proj is not None:
            hand54 = obs[:, :54]
            hand_counts = hand54 @ self.card_to_rank  # (B, 15)
            hand_size = hand54.sum(dim=1, keepdim=True)  # (B, 1)
            draw_empty = (obs[:, 80:81] <= 1e-6).float()  # (B, 1)

            if self.raw_hand_move:
                pts_before = (hand_counts @ self.rank_pts).unsqueeze(-1)  # (B, 1)
                pairs_before = (hand_counts >= 1.5).float().sum(dim=-1, keepdim=True)
                bombs_before = (hand_counts >= 2.5).float().sum(dim=-1, keepdim=True)
                singletons_before = (
                    (hand_counts == 1.0).float().sum(dim=-1, keepdim=True) / 7.0
                )
                hand_feats = torch.cat(
                    [
                        hand_counts * 0.25,
                        hand_size * (1.0 / 7.0),
                        draw_empty,
                        pts_before,
                        pairs_before * (1.0 / 3.0),
                        bombs_before * (1.0 / 3.0),
                        singletons_before,
                    ],
                    dim=-1,
                ).unsqueeze(1).expand(-1, self.n_tpl, -1)  # (B, 134, 21)
                act_jokers = (
                    (self.act_need[:, 13:15] * 0.25)
                    .unsqueeze(0)
                    .expand(hand54.shape[0], -1, -1)
                )  # (B, 134, 2)
                dyn_feat = torch.cat([hand_feats, act_jokers], dim=-1)  # (B, 134, 23)
            else:
                # Post-play residual hand across all 134 templates simultaneously
                res_counts = (hand_counts.unsqueeze(1) - self.act_need.unsqueeze(0)).clamp(
                    min=0.0
                )  # (B, 134, 15)
                cards_left = (
                    hand_size.unsqueeze(1) - self.act_size.view(1, self.n_tpl, 1)
                ).clamp(min=0.0)
                empties_hand = (cards_left <= 0.5).float()
                triggers_dig = empties_hand * draw_empty.unsqueeze(1)
                pts_left = (res_counts @ self.rank_pts).unsqueeze(-1)
                pairs_before = (hand_counts >= 1.5).float().sum(dim=-1, keepdim=True)
                pairs_after = (res_counts >= 1.5).float().sum(dim=-1, keepdim=True)
                bombs_before = (hand_counts >= 2.5).float().sum(dim=-1, keepdim=True)
                bombs_after = (res_counts >= 2.5).float().sum(dim=-1, keepdim=True)
                breaks_pair = (
                    ((pairs_before.unsqueeze(1) - pairs_after) > 0.5).float()
                    * self.act_is_single.view(1, self.n_tpl, 1)
                )
                breaks_bomb = (
                    ((bombs_before.unsqueeze(1) - bombs_after) > 0.5).float()
                    * self.act_is_non_bomb.view(1, self.n_tpl, 1)
                )
                singletons_after = (
                    (res_counts == 1.0).float().sum(dim=-1, keepdim=True) / 7.0
                )

                dyn_feat = torch.cat(
                    [
                        res_counts * 0.25,
                        cards_left * (1.0 / 7.0),
                        empties_hand,
                        triggers_dig,
                        pts_left,
                        pairs_after * (1.0 / 3.0),
                        breaks_pair,
                        breaks_bomb,
                        singletons_after,
                    ],
                    dim=-1,
                )  # (B, 134, 23)
            h_act = torch.nn.functional.silu(static_h + self.dyn_proj(dyn_feat))
        else:
            h_act = torch.nn.functional.silu(static_h)
        act_emb = self.act_out(h_act)  # (B, 134, act_dim)
        gate, bias = self.state_film(hidden).chunk(2, dim=-1)
        fused = torch.nn.functional.silu(
            act_emb * (1.0 + gate.unsqueeze(1)) + bias.unsqueeze(1)
        )
        if self.canonical_quotient:
            q_logits = self.score_out(fused).reshape(hidden.shape[0], self.n_tpl * 4)
            if self.direct_head is not None:
                q_logits = q_logits + self.direct_head(hidden)
            return q_logits
        tpl_logits = self.score_out(fused).squeeze(-1)
        if self.direct_head is not None:
            tpl_logits = tpl_logits + self.direct_head(hidden)
        if self.extra_head is not None:
            return torch.cat([tpl_logits, self.extra_head(hidden)], dim=-1)
        return tpl_logits


class OracleCritic(nn.Module):
    """Training-only privileged critic taking ``concat(obs_v5, oracle_110)``."""

    def __init__(self, obs_dim: int, oracle_dim: int = 110, hidden: int = 256) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            layer_init(nn.Linear(obs_dim + oracle_dim, hidden)),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden),
                    layer_init(nn.Linear(hidden, hidden)),
                    nn.SiLU(),
                    layer_init(nn.Linear(hidden, hidden), std=0.5),
                )
                for _ in range(2)
            ]
        )
        self.out = nn.Sequential(
            nn.LayerNorm(hidden),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )

    def forward(self, obs: torch.Tensor, oracle: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(torch.cat([obs, oracle], dim=-1))
        for block in self.blocks:
            h = h + block(h)
        return self.out(h)


class BeliefAuxHead(nn.Module):
    """Training-only auxiliary head predicting opponent hand + hidden points from trunk.

    Cards are supervised via BCE masked strictly to ``unseen`` cards so the
    shared trunk must learn genuine hidden-state belief rather than copying
    already-visible card flags.
    """

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.card_logits = layer_init(nn.Linear(hidden, 54), std=0.1)
        self.points_pred = layer_init(nn.Linear(hidden, 2), std=0.1)

    def loss(
        self, hidden: torch.Tensor, obs: torch.Tensor, oracle: torch.Tensor
    ) -> torch.Tensor:
        logits = self.card_logits(hidden)  # (B, 54)
        targets = oracle[:, :54]  # (B, 54) opponent hand multi-hot
        unseen_mask = (obs[:, -55:-1] > 0.5).to(logits.dtype)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        denom = unseen_mask.sum().clamp(min=1.0)
        card_loss = (bce * unseen_mask).sum() / denom
        pts_pred = self.points_pred(hidden)
        pts_loss = ((pts_pred - oracle[:, 108:110]) ** 2).mean()
        return card_loss + pts_loss


def hl_gauss_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    edges: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """HL-Gauss histogram classification loss (Farebrother et al., ICML 2024)."""
    # targets: (B,), edges: (K+1,)
    y = targets.clamp(float(edges[0].item()), float(edges[-1].item())).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y) / (math.sqrt(2.0) * sigma)))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    return -(probs * log_probs).sum(dim=-1).mean()


class Agent(nn.Module):
    """MLP actor-critic with one masked categorical head per action dimension.

    The environment's action space is ``MultiDiscrete([134, 4])``: head 0 is
    the rank template, head 1 the top-card suit (ADR-0004).  The ``split``
    machinery keeps this generic for any future ``nvec``.

    ``seq_len > 0`` opts into the D1-lite sequence memory: the trunk receives
    ``concat(obs, SequenceEncoder(public history))`` instead of ``obs``.  The
    default ``seq_len=0`` builds exactly the historical MLP -- same modules,
    same parameter count, same forward numerics.
    """

    def __init__(
        self,
        obs_dim: int,
        nvec: Sequence[int],
        hidden: int = 128,
        activation: str = "relu",
        arch: str = "shared",
        actor_out_std: float = 0.01,
        gn_groups: int = 8,
        res_expansion: float = 3.0,
        seq_len: int = 0,
        seq_emb: int = 16,
        seq_hidden: int = 32,
        seq_blind: bool = False,
        seq_order: str = "chrono",
        event_len: int = 0,
        event_dim: int = EVENT_DIM,
        event_emb: int = 32,
        event_hidden: int = 32,
        seat_emb: int = 16,
        event_blind: bool = False,
        event_seat: str = "concat",
        event_order: str = "chrono",
        event_pass: str = "keep",
        event_boundary_blind: bool = False,
        event_noisy: bool = False,
        event_went_out: str = "keep",
        num_players: int = 2,
        vf_nll: bool = False,
        vf_sample: bool = False,
        vf_outcome: bool = False,
        vf_hl_gauss: bool = False,
        vf_bins: int = 51,
        vf_min: float = -2.2,
        vf_max: float = 2.2,
        actcond_no_direct: bool = False,
        actcond_no_residual: bool = False,
        actcond_raw_hand_move: bool = False,
        canonical_quotient: bool = False,
    ) -> None:
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"unknown activation {activation!r}; "
                f"choose from {sorted(_ACTIVATIONS)}"
            )
        if not math.isfinite(actor_out_std) or actor_out_std <= 0.0:
            raise ValueError(
                f"actor_out_std must be finite and > 0, got {actor_out_std!r}"
            )
        if arch not in _ARCHITECTURES:
            raise ValueError(
                f"unknown arch {arch!r}; choose from {sorted(_ARCHITECTURES)}"
            )
        if int(gn_groups) < 1:
            raise ValueError(f"gn_groups must be >= 1, got {gn_groups!r}")
        if not math.isfinite(float(res_expansion)) or float(res_expansion) <= 0.0:
            raise ValueError(
                f"res_expansion must be finite and > 0, got {res_expansion!r}"
            )
        if arch.startswith("bres"):
            mid_width = hidden * float(res_expansion)
            if round(mid_width) < 1 or abs(mid_width - round(mid_width)) > 1e-9:
                raise ValueError(
                    "hidden * res_expansion must be a positive integer, got "
                    f"{hidden} * {res_expansion} = {mid_width}"
                )
        if arch.startswith("gnres") and hidden % int(gn_groups) != 0:
            raise ValueError(
                f"gn_groups={gn_groups} must divide hidden={hidden} for arch "
                f"{arch!r}"
            )
        self.obs_dim = int(obs_dim)
        self.nvec = torch.as_tensor(list(nvec), dtype=torch.long)
        self._nvec_list: list[int] = [int(v) for v in nvec]
        self.hidden = int(hidden)
        self.activation = activation
        #: Trunk topology: the shared checkpoint keys (``network.*``,
        #: ``actor.*``, ``critic.*``) stay unchanged by design.
        self.arch = arch
        #: Number of groups of the ``gnres`` body's GroupNorm (unused by every
        #: other arch, but stored so a warm start cannot silently switch it).
        self.gn_groups = int(gn_groups)
        #: Bottleneck multiplier of the ``bres`` body's residual blocks (unused
        #: by every other arch, but stored so a warm start cannot silently
        #: switch it).  ``mid = hidden * res_expansion``; values < 1 are a
        #: compression bottleneck (e.g. 0.25 at hidden 64 = (64, 16, 64)).
        self.res_expansion = float(res_expansion)
        self.actcond_no_direct = bool(actcond_no_direct)
        self.actcond_no_residual = bool(actcond_no_residual)
        self.actcond_raw_hand_move = bool(actcond_raw_hand_move)
        self.canonical_quotient = bool(canonical_quotient)
        #: Amendment A2: heteroscedastic critic -> (mean, logvar) head trained
        #: with the Gaussian NLL (see docs/depth-normalization-plan.md §11).
        self.vf_nll = bool(vf_nll)
        #: Amendment A3: draw the rollout value from N(mean, var) instead of
        #: using the mean (Thompson-style value sampling).
        if vf_sample and not vf_nll:
            raise ValueError(
                "vf_sample requires vf_nll: there is no variance head to sample from"
            )
        self.vf_sample = bool(vf_sample)
        #: Outcome-decomposed value head (docs/experiments/vf-outcome.md): a
        #: second scalar head predicts the discounted win/loss term and the
        #: critic is trained on the jump-free return.  Kept separate from
        #: ``vf_nll`` until the two value layouts are composed deliberately.
        if vf_outcome and vf_nll:
            raise ValueError(
                "vf_outcome and vf_nll are mutually exclusive: the outcome "
                "head decomposition is only defined for the mean-only critic"
            )
        self.vf_outcome = bool(vf_outcome)
        if vf_hl_gauss and vf_nll:
            raise ValueError("vf_hl_gauss and vf_nll are mutually exclusive")
        self.vf_hl_gauss = bool(vf_hl_gauss)
        self.vf_bins = int(vf_bins)
        self.vf_min = float(vf_min)
        self.vf_max = float(vf_max)
        if self.vf_hl_gauss:
            edges = torch.linspace(self.vf_min, self.vf_max, self.vf_bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.register_buffer("hl_edges", edges, persistent=False)
            self.register_buffer("hl_centers", centers, persistent=False)
            self.hl_sigma = 0.75 * (self.vf_max - self.vf_min) / self.vf_bins
        self.seq_len = int(seq_len)
        self.seq_emb = int(seq_emb)
        self.seq_hidden = int(seq_hidden)
        #: Blind control: keep the encoder and the wider trunk but feed an
        #: all-pad sequence, separating encoder capacity from sequence info.
        self.seq_blind = bool(seq_blind)
        #: Token layout of the history input: ``chrono`` (play order) or
        #: ``sorted`` (same multiset, canonical order).  The eval path must
        #: rebuild the sequence exactly like the training rollout did.
        self.seq_order = str(seq_order)
        #: Event-level history (EVH) config; ``event_len=0`` keeps the
        #: historical MLP (or D1-lite seq) path exactly.
        self.event_len = int(event_len)
        self.event_dim = int(event_dim)
        self.event_emb = int(event_emb)
        self.event_hidden = int(event_hidden)
        self.seat_emb = int(seat_emb)
        self.event_blind = bool(event_blind)
        self.event_seat = str(event_seat)
        self.event_order = str(event_order)
        self.event_pass = str(event_pass)
        self.event_boundary_blind = bool(event_boundary_blind)
        self.event_noisy = bool(event_noisy)
        self.event_went_out = str(event_went_out)
        self.num_players = int(num_players)
        if self.event_order not in EVENT_ORDERINGS:
            raise ValueError(
                f"unknown event order {self.event_order!r}; "
                f"choose from {EVENT_ORDERINGS}"
            )
        if self.event_pass not in PASS_MODES:
            raise ValueError(
                f"unknown event pass mode {self.event_pass!r}; "
                f"choose from {PASS_MODES}"
            )
        if self.event_went_out not in WENT_OUT_MODES:
            raise ValueError(
                f"unknown event went-out mode {self.event_went_out!r}; "
                f"choose from {WENT_OUT_MODES}"
            )
        if self.event_blind and self.event_noisy:
            raise ValueError("event_blind and event_noisy are mutually exclusive")
        if self.seq_len > 0:
            self.seq_encoder: SequenceEncoder | None = SequenceEncoder(
                emb=self.seq_emb, hidden=self.seq_hidden
            )
        else:
            self.seq_encoder = None
        if self.event_len > 0:
            self.event_encoder: EventSequenceEncoder | None = EventSequenceEncoder(
                dim=self.event_dim,
                emb=self.event_emb,
                hidden=self.event_hidden,
                seat_emb=self.seat_emb,
                num_players=self.num_players,
                seat_mode=self.event_seat,
            )
        else:
            self.event_encoder = None
        trunk_input = self.obs_dim
        if self.seq_encoder is not None:
            trunk_input += self.seq_hidden
        if self.event_encoder is not None:
            trunk_input += self.event_hidden
        make_activation = _ACTIVATIONS[activation]
        if arch == "towers":
            # No cross-connections: the policy and value losses never share a
            # hidden parameter, so their gradients cannot interfere.
            self.actor_network = nn.Sequential(
                layer_init(nn.Linear(trunk_input, hidden)),
                make_activation(),
                layer_init(nn.Linear(hidden, hidden)),
                make_activation(),
            )
            self.critic_network = nn.Sequential(
                layer_init(nn.Linear(trunk_input, hidden)),
                make_activation(),
                layer_init(nn.Linear(hidden, hidden)),
                make_activation(),
            )
        elif arch == "actcond":
            self.network = ActCondTrunk(trunk_input, hidden, activation)
        elif arch in {"deep_res", "deep_lnres"}:
            # O2 Amendment A1: deep/deep_ln plus residual skips on blocks 2-3.
            self.network = ResidualTrunk(
                trunk_input,
                hidden,
                activation,
                norm="layer" if arch == "deep_lnres" else "none",
            )
        elif arch.startswith(("lnres", "gnres", "bnres")):
            # docs/gnres-plan.md: the deep_res/deep_lnres body topology with
            # the normalization switched to LayerNorm/GroupNorm/BatchNorm and
            # the heads moved to plain multi-layer MLPs (PlainHead below).
            family = arch[:5]
            norm = {"lnres": "layer", "gnres": "group", "bnres": "batch"}[
                family
            ]
            self.network = ResidualTrunk(
                trunk_input,
                hidden,
                activation,
                norm=norm,
                gn_groups=self.gn_groups if norm == "group" else None,
            )
        elif arch.startswith("bres"):
            # docs/experiments/bres-2m.md: the res4 body with every residual
            # block turned into a ``hidden -> mid -> hidden`` bottleneck; the
            # block count is arch[4] (bres<depth><actor><critic>).
            self.network = ResidualTrunk(
                trunk_input,
                hidden,
                activation,
                norm="none",
                blocks=int(arch[4]),
                mid=round(hidden * self.res_expansion),
            )
        elif arch.startswith("res"):
            # docs/experiments/res4-plan.md: no-norm residual body with the
            # block count encoded in the arch (res<depth><actor><critic>),
            # plus plain (non-residual) heads.  ``res4...`` = depth 4.
            self.network = ResidualTrunk(
                trunk_input,
                hidden,
                activation,
                norm="none",
                blocks=int(arch[3]),
            )
        else:
            # O2 factorial (docs/depth-normalization-plan.md): ``deep`` adds a
            # third hidden Linear; ``ln``/``deep_ln`` insert LayerNorm between
            # each hidden Linear and its activation, including the last one
            # (i.e. on the heads' input side).  ``shared`` builds exactly the
            # historical module sequence and consumes the same ``layer_init``
            # draws, so the default path stays bit-identical.
            layers: list[nn.Module] = []
            width = trunk_input
            for _ in range(3 if arch in {"deep", "deep_ln"} else 2):
                layers.append(layer_init(nn.Linear(width, hidden)))
                if arch in {"ln", "deep_ln"}:
                    layers.append(nn.LayerNorm(hidden))
                layers.append(make_activation())
                width = hidden
            self.network = nn.Sequential(*layers)
        # Head-depth grid (docs/head-depth-plan.md): ``head<a><c>`` gives the
        # actor/critic heads ``a``/``c`` Linear layers, and the ``ln`` suffix
        # adds pre-norm LayerNorm inside every residual head block.  Every
        # multi-layer ``head`` head is residual: ``layers - 1`` blocks of
        # ``h = h + act(Linear(h))`` followed by the output projection.  The
        # ``lnres``/``gnres`` families (docs/gnres-plan.md) move the residual
        # into a normalized body and build ``a``/``c``-layer *plain* heads
        # instead.  A one-layer head stays the historical plain Linear in
        # every family, so ``shared`` and every pre-grid arch keep the same
        # module types and init draws.  ``actor_out_std`` scales the actor
        # output init (default 0.01 keeps history; deep actor heads need a
        # larger gain to avoid starving their hidden layers).
        actor_layers, critic_layers = _head_layers(arch)
        head_ln = _head_ln(arch)
        plain_heads = arch.startswith(
            ("lnres", "gnres", "bnres", "res", "bres")
        )

        def make_head(out_dim: int, out_std: float, layers: int) -> nn.Module:
            if layers == 1:
                return layer_init(nn.Linear(hidden, out_dim), std=out_std)
            if plain_heads:
                return PlainHead(hidden, out_dim, out_std, activation, layers)
            return ResidualHead(
                hidden, out_dim, out_std, activation, layers, ln=head_ln
            )

        if arch == "actcond":
            self.actor = ActionConditionedHead(
                hidden,
                self._nvec_list,
                out_std=actor_out_std,
                use_direct=not self.actcond_no_direct,
                use_residual=not self.actcond_no_residual,
                raw_hand_move=self.actcond_raw_hand_move,
                canonical_quotient=self.canonical_quotient,
            )
        else:
            self.actor = make_head(
                int(self.nvec.sum()), actor_out_std, actor_layers
            )
        if self.vf_hl_gauss:
            self.critic = make_head(self.vf_bins, 0.01, critic_layers)
        elif self.vf_nll:
            # (mean, logvar); logvar starts at 0 so the initial variance is 1.
            self.critic = make_head(2, 1.0, critic_layers)
            final = (
                self.critic.out
                if isinstance(self.critic, (ResidualHead, PlainHead))
                else self.critic
            )
            nn.init.zeros_(final.weight[1])
            nn.init.zeros_(final.bias[1])
        else:
            self.critic = make_head(1, 1.0, critic_layers)
        if self.vf_outcome:
            # Scalar regression of the discounted win/loss outcome
            # (E[gamma**(T-t) * seat_outcome]); small init keeps the initial
            # prediction near 0 so the tanh does not saturate.
            self.outcome_head = layer_init(nn.Linear(hidden, 1), std=0.01)

    def _trunk_input(
        self,
        x: torch.Tensor,
        seqs: torch.Tensor | None,
        events: torch.Tensor | None = None,
        event_seats: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x`` plus the optional second inputs (seq tokens and/or events)."""
        parts = [x]
        if self.seq_encoder is None:
            if seqs is not None:
                raise ValueError("agent has no sequence encoder but seqs were passed")
        else:
            if seqs is None:
                raise ValueError("agent has a sequence encoder but no seqs were passed")
            parts.append(self.seq_encoder(seqs))
        if self.event_encoder is None:
            if events is not None:
                raise ValueError("agent has no event encoder but events were passed")
        else:
            if events is None:
                raise ValueError("agent has an event encoder but no events were passed")
            if event_seats is None or event_mask is None:
                raise ValueError("events require event_seats and event_mask")
            parts.append(self.event_encoder(events, event_seats, event_mask))
        if len(parts) == 1:
            return x
        return torch.cat(parts, dim=-1)

    def _actor_hidden(
        self,
        x: torch.Tensor,
        seqs: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
        event_seats: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The trunk that feeds the policy head (shared trunk or actor tower)."""
        trunk = self._trunk_input(x, seqs, events, event_seats, event_mask)
        if self.arch == "towers":
            return self.actor_network(trunk)
        return self.network(trunk)

    def _critic_hidden(
        self,
        x: torch.Tensor,
        seqs: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
        event_seats: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The trunk that feeds the value head (shared trunk or critic tower)."""
        trunk = self._trunk_input(x, seqs, events, event_seats, event_mask)
        if self.arch == "towers":
            return self.critic_network(trunk)
        return self.network(trunk)

    def policy_logits(
        self,
        x: torch.Tensor,
        seqs: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
        event_seats: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Raw (unmasked) action logits from the policy trunk and head."""
        hidden = self._actor_hidden(x, seqs, events, event_seats, event_mask)
        if self.arch == "actcond":
            return self.actor(hidden, x)
        return self.actor(hidden)

    def policy_logits_and_value(
        self,
        x: torch.Tensor,
        seqs: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
        event_seats: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single trunk pass returning ``(raw_logits, value_1d)`` for search."""
        hidden = self._actor_hidden(x, seqs, events, event_seats, event_mask)
        logits = self.actor(hidden, x) if self.arch == "actcond" else self.actor(hidden)
        critic_hidden = (
            hidden
            if self.arch != "towers"
            else self._critic_hidden(x, seqs, events, event_seats, event_mask)
        )
        val = self.critic(critic_hidden)
        if self.vf_hl_gauss:
            val = self._hl_expected_value(val)
        elif self.vf_nll:
            val = val[:, :1]
        return logits, val.squeeze(-1)

    def _hl_expected_value(self, logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        return (probs * self.hl_centers).sum(dim=-1, keepdim=True)

    def get_value_logits(
        self,
        x: torch.Tensor,
        seqs: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
        event_seats: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Raw distributional critic logits ``(B, vf_bins)`` for HL-Gauss."""
        return self.critic(
            self._critic_hidden(x, seqs, events, event_seats, event_mask)
        )

    def get_value(
        self,
        x: torch.Tensor,
        seqs: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
        event_seats: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.critic(
            self._critic_hidden(x, seqs, events, event_seats, event_mask)
        )
        if self.vf_hl_gauss:
            return self._hl_expected_value(out)
        return out[:, :1] if self.vf_nll else out

    def get_value_dist(
        self,
        x: torch.Tensor,
        seqs: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
        event_seats: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(mean, logvar)`` from the heteroscedastic critic."""
        if not self.vf_nll:
            raise ValueError(
                "agent was built without vf_nll; the critic has no variance head"
            )
        out = self.critic(
            self._critic_hidden(x, seqs, events, event_seats, event_mask)
        )
        return out[:, 0], out[:, 1]

    def get_outcome(
        self,
        x: torch.Tensor,
        seqs: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
        event_seats: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``tanh`` outcome prediction ``E[gamma**(T-t) * seat_outcome]``.

        The discount is part of the target (the jump is received at the
        terminal step), so the head estimates the jump's contribution to the
        value at the current state; its sign is the predicted win/loss.
        """
        if not self.vf_outcome:
            raise ValueError(
                "agent was built without vf_outcome; the critic has no outcome head"
            )
        hidden = self._critic_hidden(x, seqs, events, event_seats, event_mask)
        return torch.tanh(self.outcome_head(hidden))

    def get_value_and_outcome(
        self,
        x: torch.Tensor,
        seqs: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
        event_seats: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One trunk pass returning ``(value, outcome)`` for the trainer."""
        if not self.vf_outcome:
            raise ValueError(
                "agent was built without vf_outcome; the critic has no outcome head"
            )
        hidden = self._critic_hidden(x, seqs, events, event_seats, event_mask)
        return self.critic(hidden), torch.tanh(self.outcome_head(hidden))

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor | None = None,
        seqs: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
        event_seats: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
        *,
        mask_inert_suit: bool = False,
        mask_inert_entropy: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(action, logprob, entropy, value)``.

        ``action`` is ``(num_heads, batch)`` when given (the training path);
        the sampled action is returned as ``(batch, num_heads)``, matching the
        reference script.  When ``mask_inert_suit=True``, head 1's log-prob and
        entropy are zeroed whenever the chosen template has <2 held suits (or
        is a bomb/PASS/joker), preventing inert suit-head noise from polluting
        PPO ratios and entropy bonuses.
        """
        hidden = self._actor_hidden(x, seqs, events, event_seats, event_mask)
        logits = self.actor(hidden, x) if self.arch == "actcond" else self.actor(hidden)
        nvec_list = self._nvec_list
        if getattr(self, "canonical_quotient", False) and len(nvec_list) >= 2 and x.shape[1] >= 54:
            n_tpl = nvec_list[0]
            c2r, act_tr, act_elig = _suit_mask_tables(x.device)
            hand_counts = x[:, :54] @ c2r
            suit_active_all = act_elig.unsqueeze(0) & (hand_counts[:, act_tr] >= 1.5)
            tpl_mask = action_mask[:, :n_tpl].bool()
            q_mask = torch.zeros(
                (x.shape[0], n_tpl, 4), dtype=torch.bool, device=x.device
            )
            q_mask[:, :, 0] = tpl_mask
            q_mask[:, :, 1:4] = tpl_mask.unsqueeze(-1) & suit_active_all.unsqueeze(-1)
            cat_q = CategoricalMasked(logits=logits, masks=q_mask.reshape(x.shape[0], n_tpl * 4))
            if action is None:
                idx = cat_q.sample()
                tpl = idx // 4
                suit = idx % 4
                action = torch.stack([tpl, suit])
            else:
                action = action.long()
                tpl = action[0]
                suit_active_chosen = act_elig[tpl] & (
                    hand_counts.gather(1, act_tr[tpl].unsqueeze(1)).squeeze(1) >= 1.5
                )
                canon_suit = torch.where(suit_active_chosen, action[1], torch.zeros_like(action[1]))
                idx = tpl * 4 + canon_suit
            logprob = cat_q.log_prob(idx)
            entropy = cat_q.entropy()
            suit_active_f = (
                act_elig[tpl]
                & (hand_counts.gather(1, act_tr[tpl].unsqueeze(1)).squeeze(1) >= 1.5)
            ).to(logits.dtype)
            self._last_diag = {
                "ent_tpl": entropy.detach().mean(),
                "ent_suit": torch.zeros((), device=x.device, dtype=logits.dtype),
                "suit_active": suit_active_f.detach(),
                "lp0": logprob.detach(),
            }
            value = (
                self.critic(hidden)
                if self.arch != "towers"
                else self.critic(
                    self._critic_hidden(x, seqs, events, event_seats, event_mask)
                )
            )
            if self.vf_hl_gauss:
                value = self._hl_expected_value(value)
            return action.T, logprob, entropy, value
        split_logits = torch.split(logits, nvec_list, dim=1)
        split_masks = torch.split(action_mask, nvec_list, dim=1)
        multi_categoricals = [
            CategoricalMasked(logits=head_logits, masks=head_mask)
            for head_logits, head_mask in zip(split_logits, split_masks)
        ]
        if action is None:
            action = torch.stack(
                [categorical.sample() for categorical in multi_categoricals]
            )
        else:
            action = action.long()
        self._last_diag: dict[str, torch.Tensor] | None = None
        if len(multi_categoricals) >= 2 and x.shape[1] >= 54 and nvec_list[0] == len(CATALOG):
            c2r, act_tr, act_elig = _suit_mask_tables(x.device)
            tpl = action[0]
            hand_counts = x[:, :54] @ c2r
            top_r = act_tr[tpl]
            suit_active = (
                act_elig[tpl]
                & (hand_counts.gather(1, top_r.unsqueeze(1)).squeeze(1) >= 1.5)
            ).to(logits.dtype)
            lp0 = multi_categoricals[0].log_prob(tpl)
            lp1_raw = multi_categoricals[1].log_prob(action[1])
            ent0_raw = multi_categoricals[0].entropy()
            ent1_raw = multi_categoricals[1].entropy()
            self._last_diag = {
                "ent_tpl": ent0_raw.detach().mean(),
                "ent_suit": ent1_raw.detach().mean(),
                "suit_active": suit_active.detach(),
                "lp0": lp0.detach(),
            }
            mask_ent = (
                bool(mask_inert_suit)
                if mask_inert_entropy is None
                else bool(mask_inert_entropy)
            )
            logprob = lp0 + (lp1_raw * suit_active if mask_inert_suit else lp1_raw)
            entropy = ent0_raw + (ent1_raw * suit_active if mask_ent else ent1_raw)
            if not mask_inert_suit and not mask_ent and len(multi_categoricals) > 2:
                extra_lp = torch.stack(
                    [
                        cat.log_prob(ha)
                        for ha, cat in zip(action[2:], multi_categoricals[2:])
                    ]
                ).sum(0)
                extra_ent = torch.stack(
                    [cat.entropy() for cat in multi_categoricals[2:]]
                ).sum(0)
                logprob = logprob + extra_lp
                entropy = entropy + extra_ent
        elif (
            mask_inert_suit or bool(mask_inert_entropy)
        ) and len(multi_categoricals) >= 2:
            mask_ent = (
                bool(mask_inert_suit)
                if mask_inert_entropy is None
                else bool(mask_inert_entropy)
            )
            c2r, act_tr, act_elig = _suit_mask_tables(x.device)
            tpl = action[0]
            hand_counts = x[:, :54] @ c2r
            top_r = act_tr[tpl]
            suit_active = (
                act_elig[tpl]
                & (hand_counts.gather(1, top_r.unsqueeze(1)).squeeze(1) >= 1.5)
            ).to(logits.dtype)
            lp0 = multi_categoricals[0].log_prob(tpl)
            lp1_raw = multi_categoricals[1].log_prob(action[1])
            logprob = lp0 + (lp1_raw * suit_active if mask_inert_suit else lp1_raw)
            ent0 = multi_categoricals[0].entropy()
            ent1_raw = multi_categoricals[1].entropy()
            entropy = ent0 + (ent1_raw * suit_active if mask_ent else ent1_raw)
        else:
            logprob = torch.stack(
                [
                    categorical.log_prob(head_action)
                    for head_action, categorical in zip(action, multi_categoricals)
                ]
            ).sum(0)
            entropy = torch.stack(
                [categorical.entropy() for categorical in multi_categoricals]
            ).sum(0)
        # The shared trunk (also the new O2 layouts) reuses the hidden state
        # it already computed for the policy; towers computes its independent
        # critic trunk here.
        value = (
            self.critic(hidden)
            if self.arch != "towers"
            else self.critic(
                self._critic_hidden(x, seqs, events, event_seats, event_mask)
            )
        )
        if self.vf_hl_gauss:
            value = self._hl_expected_value(value)
        elif self.vf_nll:
            mean = value[:, 0]
            if self.vf_sample:
                logvar = value[:, 1].clamp(-10.0, 10.0)
                value = (
                    mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)
                ).unsqueeze(-1)
            else:
                value = value[:, :1]
        return action.T, logprob, entropy, value


def history_layout(agent: Agent) -> str:
    """Identity of the agent's second-input layout (checkpoint guard).

    ``obs_dim`` alone cannot tell an event arm (trunk input 193) from an MLP
    arm (161), so warm starts and refreshes compare this string instead.
    """
    parts: list[str] = []
    seq_len = int(getattr(agent, "seq_len", 0))
    if seq_len > 0:
        parts.append(
            f"seq:{seq_len}:{agent.seq_emb}:{agent.seq_hidden}:"
            f"{int(bool(agent.seq_blind))}:{agent.seq_order}"
        )
    event_len = int(getattr(agent, "event_len", 0))
    if event_len > 0:
        parts.append(
            f"event:{event_len}:{agent.event_dim}:{agent.event_emb}:"
            f"{agent.event_hidden}:{agent.seat_emb}:{agent.event_seat}:"
            f"{int(bool(agent.event_blind))}:{agent.event_order}:"
            f"{agent.event_pass}:{int(bool(agent.event_boundary_blind))}:"
            f"{int(bool(agent.event_noisy))}:{agent.event_went_out}:"
            f"{agent.num_players}"
        )
    return "+".join(parts) if parts else "mlp"


def save_agent(path: str | Path, agent: Agent, extra: dict[str, Any] | None = None) -> None:
    """Checkpoint the network so :class:`NeuralPolicy` / eval can rebuild it."""
    payload: dict[str, Any] = {
        "model": agent.state_dict(),
        "obs_dim": agent.obs_dim,
        "nvec": agent.nvec.tolist(),
        "hidden": agent.hidden,
        "activation": agent.activation,
        "obs_version": OBS_VERSION,
        "arch": getattr(agent, "arch", "shared"),
        "seq_len": getattr(agent, "seq_len", 0),
        "seq_emb": getattr(agent, "seq_emb", 16),
        "seq_hidden": getattr(agent, "seq_hidden", 32),
        "seq_blind": getattr(agent, "seq_blind", False),
        "seq_order": getattr(agent, "seq_order", "chrono"),
        "event_len": getattr(agent, "event_len", 0),
        "event_dim": getattr(agent, "event_dim", EVENT_DIM),
        "event_emb": getattr(agent, "event_emb", 32),
        "event_hidden": getattr(agent, "event_hidden", 32),
        "seat_emb": getattr(agent, "seat_emb", 16),
        "event_blind": getattr(agent, "event_blind", False),
        "event_seat": getattr(agent, "event_seat", "concat"),
        "event_order": getattr(agent, "event_order", "chrono"),
        "event_pass": getattr(agent, "event_pass", "keep"),
        "event_boundary_blind": getattr(agent, "event_boundary_blind", False),
        "event_noisy": getattr(agent, "event_noisy", False),
        "event_went_out": getattr(agent, "event_went_out", "keep"),
        "num_players": getattr(agent, "num_players", 2),
        "vf_nll": getattr(agent, "vf_nll", False),
        "vf_sample": getattr(agent, "vf_sample", False),
        "vf_outcome": getattr(agent, "vf_outcome", False),
        "vf_hl_gauss": getattr(agent, "vf_hl_gauss", False),
        "vf_bins": getattr(agent, "vf_bins", 51),
        "vf_min": getattr(agent, "vf_min", -2.2),
        "vf_max": getattr(agent, "vf_max", 2.2),
        "gn_groups": getattr(agent, "gn_groups", 8),
        "res_expansion": getattr(agent, "res_expansion", 3),
        "actcond_no_direct": getattr(agent, "actcond_no_direct", False),
        "actcond_no_residual": getattr(agent, "actcond_no_residual", False),
        "actcond_raw_hand_move": getattr(agent, "actcond_raw_hand_move", False),
        "canonical_quotient": getattr(agent, "canonical_quotient", False),
        "history_layout": history_layout(agent),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


def load_agent(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[Agent, dict[str, Any]]:
    """Rebuild an :class:`Agent` from :func:`save_agent`; returns ``(agent, extra)``.

    Only v5 checkpoints load.  A missing or different ``obs_version`` is a hard
    error: the dimension alone can never identify a foreign layout, so old
    payloads must be re-trained or explicitly migrated (see the ADR retiring
    v1-v4).
    """
    payload = torch.load(path, map_location=device, weights_only=True)
    version = payload.get("obs_version")
    if version != OBS_VERSION:
        raise ValueError(
            f"unsupported checkpoint obs_version {version!r}; expected "
            f"{OBS_VERSION} (v5)"
        )
    agent = Agent(
        payload["obs_dim"],
        payload["nvec"],
        payload["hidden"],
        activation=payload.get("activation", "relu"),
        # Checkpoints saved before the arch field are shared by construction.
        arch=payload.get("arch", "shared"),
        # Checkpoints saved before the sequence fields have no encoder.
        seq_len=payload.get("seq_len", 0),
        seq_emb=payload.get("seq_emb", 16),
        seq_hidden=payload.get("seq_hidden", 32),
        seq_blind=payload.get("seq_blind", False),
        seq_order=payload.get("seq_order", "chrono"),
        # Checkpoints saved before the event fields have no event encoder.
        event_len=payload.get("event_len", 0),
        event_dim=payload.get("event_dim", EVENT_DIM),
        event_emb=payload.get("event_emb", 32),
        event_hidden=payload.get("event_hidden", 32),
        seat_emb=payload.get("seat_emb", 16),
        event_blind=payload.get("event_blind", False),
        event_seat=payload.get("event_seat", "concat"),
        event_order=payload.get("event_order", "chrono"),
        event_pass=payload.get("event_pass", "keep"),
        event_boundary_blind=payload.get("event_boundary_blind", False),
        event_noisy=payload.get("event_noisy", False),
        event_went_out=payload.get("event_went_out", "keep"),
        num_players=payload.get("num_players", 2),
        vf_nll=payload.get("vf_nll", False),
        vf_sample=payload.get("vf_sample", False),
        vf_outcome=payload.get("vf_outcome", False),
        vf_hl_gauss=payload.get("vf_hl_gauss", False),
        vf_bins=payload.get("vf_bins", 51),
        vf_min=payload.get("vf_min", -2.2),
        vf_max=payload.get("vf_max", 2.2),
        gn_groups=payload.get("gn_groups", 8),
        res_expansion=payload.get("res_expansion", 3),
        actcond_no_direct=payload.get("actcond_no_direct", False),
        actcond_no_residual=payload.get("actcond_no_residual", False),
        actcond_raw_hand_move=payload.get("actcond_raw_hand_move", False),
        canonical_quotient=payload.get("canonical_quotient", False),
    )
    agent.load_state_dict(payload["model"])
    extra = payload.get("extra", {})
    train_args = extra.get("args", {}) if isinstance(extra, dict) else {}
    if isinstance(train_args, dict):
        agent.reward_shaping = str(train_args.get("reward_shaping") or "terminal")
        wj = train_args.get("win_jump")
        agent.win_jump = float(wj) if isinstance(wj, (int, float)) else 0.0
        am = train_args.get("arcsin_mix")
        agent.arcsin_mix = float(am) if isinstance(am, (int, float)) else 0.0
    return agent.to(device), extra


@dataclass(frozen=True, slots=True)
class WarmStart:
    """Outcome of :func:`warm_start_from`: what was copied and from where.

    ``exact`` is true when the checkpoint layout matched and the whole state
    dict was loaded directly (``copied`` is then empty); otherwise ``copied``
    holds the tensor labels copied by :func:`warm_start_into`, and ``arch`` /
    ``nvec`` describe the loaded checkpoint for the caller's log message.
    """

    copied: list[str]
    exact: bool
    arch: str
    nvec: list[int]


class WarmStartLayoutError(ValueError):
    """A checkpoint whose arch, observation, or second-input layout mismatches."""

    def __init__(
        self,
        loaded_obs_dim: int,
        agent_obs_dim: int,
        *,
        loaded_layout: str | None = None,
        agent_layout: str | None = None,
        loaded_arch: str | None = None,
        agent_arch: str | None = None,
        reason: str | None = None,
    ) -> None:
        self.loaded_obs_dim = loaded_obs_dim
        self.agent_obs_dim = agent_obs_dim
        self.loaded_layout = loaded_layout
        self.agent_layout = agent_layout
        self.loaded_arch = loaded_arch
        self.agent_arch = agent_arch
        self.reason = reason
        if reason is not None:
            super().__init__(reason)
        elif loaded_arch is not None and loaded_arch != agent_arch:
            super().__init__(
                f"cannot warm-start a checkpoint with arch {loaded_arch!r} into "
                f"an agent with arch {agent_arch!r}: cross-architecture warm-start "
                f"is only bridged between 'shared' and 'towers'; the new trunk "
                f"layouts need their own from-scratch run (the layouts are not "
                f"partially compatible)"
            )
        elif loaded_layout is not None and loaded_layout != agent_layout:
            super().__init__(
                f"cannot warm-start a checkpoint with history layout "
                f"{loaded_layout!r} into an agent with layout {agent_layout!r}: "
                f"second-input layouts must match (the event arm needs its own "
                f"from-scratch run)"
            )
        else:
            super().__init__(
                f"cannot warm-start a {loaded_obs_dim}-wide checkpoint into a "
                f"{agent_obs_dim}-wide agent: observation layouts must match "
                f"(v5 is the only supported layout)"
            )


def _gn_groups_mismatch(agent: Agent, loaded: Agent) -> bool:
    """Whether two ``gnres`` agents disagree on the GroupNorm group count."""
    agent_arch = getattr(agent, "arch", "shared")
    loaded_arch = getattr(loaded, "arch", "shared")
    if not (agent_arch.startswith("gnres") and loaded_arch.startswith("gnres")):
        return False
    return int(getattr(agent, "gn_groups", 8)) != int(
        getattr(loaded, "gn_groups", 8)
    )


def _res_expansion_mismatch(agent: Agent, loaded: Agent) -> bool:
    """Whether two ``bres`` agents disagree on the bottleneck multiplier."""
    agent_arch = getattr(agent, "arch", "shared")
    loaded_arch = getattr(loaded, "arch", "shared")
    if not (agent_arch.startswith("bres") and loaded_arch.startswith("bres")):
        return False
    return float(getattr(agent, "res_expansion", 3)) != float(
        getattr(loaded, "res_expansion", 3)
    )


def _mapped_source_key(agent: Agent, loaded: Agent, key: str) -> str:
    """Target state_dict key -> the key holding its weights in ``loaded``.

    Same architectures map to themselves.  Across architectures the shared
    trunk is the bridge: ``shared→towers`` copies it into both towers, while
    ``towers→shared`` keeps only the actor tower (see :func:`warm_start_into`).
    """
    agent_arch = getattr(agent, "arch", "shared")
    loaded_arch = getattr(loaded, "arch", "shared")
    if agent_arch == loaded_arch:
        return key
    if agent_arch == "towers" and key.startswith(("actor_network.", "critic_network.")):
        return "network." + key.split(".", 1)[1]
    if agent_arch == "shared" and key.startswith("network."):
        return "actor_network." + key.split(".", 1)[1]
    return key


def warm_start_into(agent: Agent, loaded: Agent) -> list[str]:
    """Copy compatible weights from ``loaded`` into ``agent`` in place.

    Used when the action heads changed (e.g. a 134-template checkpoint into the
    new 134+4 agent) or when the architecture changed: the trunk and critic are
    copied whole, and the actor's flattened head rows are copied by prefix (head
    order is stable).

    Across architectures the shared trunk bridges the layouts:
    ``shared→towers`` copies it into both towers (same observation means both
    heads keep the source function bit-for-bit), while ``towers→shared`` keeps
    the actor tower and drops the critic tower -- the policy stays bit-identical
    and the value head is re-adapted to the actor trunk, so value is *not*
    preserved in that direction.

    A ``vf_outcome`` mismatch bridges as a partial copy: the shared
    trunk/actor/critic keys transfer and the added (or dropped) outcome head
    starts from its fresh init.  The two variants' critic targets differ (base
    vs total return), so the copied critic is a warm start, not an exact one.

    Both checkpoints must use the one live v5 layout; a different ``obs_dim``
    raises :class:`ValueError` rather than guessing a column mapping.  Across
    architectures only the ``shared``/``towers`` pair may bridge; any other
    arch mismatch raises :class:`WarmStartLayoutError` because the new trunk
    layouts have no partial-copy semantics (silently half-copying them would
    look like a successful warm start while leaving random weights behind).
    """
    if loaded.obs_dim != agent.obs_dim:
        raise WarmStartLayoutError(loaded.obs_dim, agent.obs_dim)
    if history_layout(loaded) != history_layout(agent):
        raise WarmStartLayoutError(
            loaded.obs_dim,
            agent.obs_dim,
            loaded_layout=history_layout(loaded),
            agent_layout=history_layout(agent),
        )
    loaded_arch = getattr(loaded, "arch", "shared")
    agent_arch = getattr(agent, "arch", "shared")
    if agent_arch != loaded_arch and not (
        {agent_arch, loaded_arch} <= {"shared", "towers"}
    ):
        raise WarmStartLayoutError(
            loaded.obs_dim,
            agent.obs_dim,
            loaded_arch=loaded_arch,
            agent_arch=agent_arch,
        )
    if (
        bool(getattr(agent, "vf_nll", False)),
        bool(getattr(agent, "vf_sample", False)),
    ) != (
        bool(getattr(loaded, "vf_nll", False)),
        bool(getattr(loaded, "vf_sample", False)),
    ):
        raise WarmStartLayoutError(
            loaded.obs_dim,
            agent.obs_dim,
            reason=(
                "cannot warm-start between different value-head layouts "
                "(mean-only, variance-head, or sampled variance-head): "
                "the critic layouts differ"
            ),
        )
    if _gn_groups_mismatch(agent, loaded):
        raise WarmStartLayoutError(
            loaded.obs_dim,
            agent.obs_dim,
            reason=(
                "cannot warm-start between different GroupNorm group counts "
                f"({getattr(loaded, 'gn_groups', 8)} -> "
                f"{getattr(agent, 'gn_groups', 8)}): the normalization "
                "layouts differ"
            ),
        )
    if _res_expansion_mismatch(agent, loaded):
        raise WarmStartLayoutError(
            loaded.obs_dim,
            agent.obs_dim,
            reason=(
                "cannot warm-start between different bottleneck expansions "
                f"({getattr(loaded, 'res_expansion', 3)} -> "
                f"{getattr(agent, 'res_expansion', 3)}): the residual-block "
                "widths differ"
            ),
        )
    copied: list[str] = []
    source = loaded.state_dict()
    for key, value in agent.state_dict().items():
        origin_key = _mapped_source_key(agent, loaded, key)
        origin = source.get(origin_key)
        if origin is None:
            continue
        label = key if origin_key == key else f"{key}<-{origin_key}"
        if origin.shape == value.shape:
            value.copy_(origin)
            copied.append(label)
        elif key in {"actor.weight", "actor.bias"} and origin.shape[0] < value.shape[0]:
            value[: origin.shape[0]].copy_(origin)
            copied.append(f"{key}[:{origin.shape[0]}]")
    return copied


def warm_start_from(
    path: str | Path, agent: Agent, *, device: str = "cpu"
) -> WarmStart:
    """Load a same-layout checkpoint and warm-start ``agent`` in place.

    The checkpoint is rebuilt with :func:`load_agent`.  An ``obs_dim``
    mismatch raises :class:`WarmStartLayoutError` (a :class:`ValueError`) so
    callers can raise their own CLI error; callers that only need to log can
    instead print the returned :class:`WarmStart`.  An identical ``nvec`` /
    ``arch`` layout loads the whole state dict directly; otherwise
    :func:`warm_start_into` copies the shared trunk and heads and the copied
    labels are returned.
    """
    loaded, _ = load_agent(path, device=device)
    if loaded.obs_dim != agent.obs_dim:
        raise WarmStartLayoutError(loaded.obs_dim, agent.obs_dim)
    if history_layout(loaded) != history_layout(agent):
        raise WarmStartLayoutError(
            loaded.obs_dim,
            agent.obs_dim,
            loaded_layout=history_layout(loaded),
            agent_layout=history_layout(agent),
        )
    if (
        loaded.nvec.tolist() == agent.nvec.tolist()
        and loaded.arch == agent.arch
        and bool(getattr(loaded, "vf_outcome", False))
        == bool(getattr(agent, "vf_outcome", False))
        and not _gn_groups_mismatch(agent, loaded)
        and not _res_expansion_mismatch(agent, loaded)
        and bool(getattr(loaded, "actcond_no_direct", False))
        == bool(getattr(agent, "actcond_no_direct", False))
        and bool(getattr(loaded, "actcond_no_residual", False))
        == bool(getattr(agent, "actcond_no_residual", False))
        and bool(getattr(loaded, "actcond_raw_hand_move", False))
        == bool(getattr(agent, "actcond_raw_hand_move", False))
        and bool(getattr(loaded, "canonical_quotient", False))
        == bool(getattr(agent, "canonical_quotient", False))
    ):
        agent.load_state_dict(loaded.state_dict())
        copied: list[str] = []
        exact = True
    else:
        copied = warm_start_into(agent, loaded)
        exact = False
    return WarmStart(
        copied=copied,
        exact=exact,
        arch=loaded.arch,
        nvec=loaded.nvec.tolist(),
    )


class NeuralPolicy:
    """Inference adapter implementing the ``Policy`` protocol (argmax by default).

    Self-play opponents share one instance: refreshing its ``agent`` weights
    in place publishes the new frozen snapshot without rebuilding the envs.
    """

    def __init__(
        self,
        agent: Agent,
        rules: Rules = DEFAULT_RULES,
        device: str | torch.device = "cpu",
        sample: bool = False,
        seed: int | None = None,
    ) -> None:
        self.agent = agent.to(device).eval()
        self.rules = rules
        self.device = torch.device(device)
        self.sample = sample
        self.rng = random.Random(seed)
        self._is_universal = bool(getattr(self.agent, "is_universal", False))
        self._nvec = [int(v) for v in self.agent.nvec.tolist()]
        self._n0 = self._nvec[0]
        self._n0_mask = (1 << self._n0) - 1
        self._obs_buf = (
            np.empty(0, dtype=np.float32)
            if self._is_universal
            else np.empty(self.agent.obs_dim, dtype=np.float32)
        )
        self._univ_rules_cache: dict[Rules, tuple[tuple[int, ...], tuple[int, ...], int, torch.Tensor]] = {}

    def _univ_tables_for(self, r: Rules) -> tuple[tuple[int, ...], tuple[int, ...], int, torch.Tensor]:
        cached = self._univ_rules_cache.get(r)
        if cached is None:
            l2u = local_to_univ(r)
            u2l = univ_to_local(r)
            loc_mask = (1 << len(l2u)) - 1
            active_t = torch.tensor(sorted(set(l2u)), dtype=torch.long, device=self.device)
            cached = (l2u, u2l, loc_mask, active_t)
            self._univ_rules_cache[r] = cached
        return cached

    def _validate_legacy_rules(self, view: View) -> Rules:
        r = view.rules if view.rules is not None else self.rules
        exp_obs = observation_dim(r.num_players)
        exp_n0 = len(catalog_for(r))
        if exp_obs != self.agent.obs_dim or exp_n0 != self._n0:
            raise ValueError(
                f"legacy obs_v5 checkpoint (obs_dim={self.agent.obs_dim}, n0={self._n0}) "
                f"cannot act under rules {r!r} (expected obs_dim={exp_obs}, n0={exp_n0})"
            )
        return r

    def _act_universal_batch(self, views: Sequence[View]) -> list[tuple[int, int | None]]:
        eff_rules: list[Rules] = []
        masks_np = np.zeros((len(views), NUM_UNIV_TEMPLATES), dtype=np.bool_)
        first_r: Rules | None = None
        same_rules = True
        for i, v in enumerate(views):
            r = validate_universal_view(v, self.rules)
            l2u, _, loc_mask, _ = self._univ_tables_for(r)
            m = int(v.mask) & loc_mask
            if m == 0:
                raise ValueError("NeuralPolicy was asked to act with no legal action")
            eff_rules.append(r)
            if first_r is None:
                first_r = r
            elif r != first_r:
                same_rules = False
            row = masks_np[i]
            while m:
                lsb = m & -m
                row[l2u[lsb.bit_length() - 1]] = True
                m ^= lsb

        enc = encode_universal_views(views, fallback_rules=self.rules)
        k_w = (first_r.num_players - 1) if (same_rules and first_r is not None) else enc["opp_feats"].shape[1]
        active_tpl_t = self._univ_tables_for(first_r)[3] if (same_rules and first_r is not None) else None
        ego = torch.from_numpy(enc["ego"]).to(self.device)
        opp_feats = torch.from_numpy(enc["opp_feats"][:, :k_w]).to(self.device)
        opp_mask = torch.from_numpy(enc["opp_mask"][:, :k_w]).to(self.device)
        ev_rec = torch.from_numpy(enc["event_records"]).to(self.device)
        ev_len = torch.from_numpy(enc["event_lengths"]).to(self.device)
        head0_mask = torch.from_numpy(masks_np).to(self.device)

        logits = self.agent.policy_logits(
            ego, opp_feats, opp_mask, ev_rec, ev_len, active_tpl_idx=active_tpl_t
        )
        n0 = NUM_UNIV_TEMPLATES
        head0_logits = logits[:, :n0].masked_fill(~head0_mask, -1e8)
        if self.sample:
            u_list = (
                torch.multinomial(torch.softmax(head0_logits, dim=1), 1)
                .squeeze(1)
                .tolist()
            )
            c1_list = (
                torch.multinomial(torch.softmax(logits[:, n0 : n0 + 4], dim=1), 1)
                .squeeze(1)
                .tolist()
            )
        else:
            u_list = head0_logits.argmax(dim=1).tolist()
            c1_list = logits[:, n0 : n0 + 4].argmax(dim=1).tolist()

        out: list[tuple[int, int | None]] = []
        if same_rules and first_r is not None:
            u2l = self._univ_tables_for(first_r)[1]
            for u_id, s_id in zip(u_list, c1_list):
                loc_id = u2l[u_id]
                if loc_id < 0:
                    raise RuntimeError(f"universal template {u_id} is not representable in {first_r!r}")
                out.append((loc_id, s_id))
        else:
            for r, u_id, s_id in zip(eff_rules, u_list, c1_list):
                loc_id = self._univ_tables_for(r)[1][u_id]
                if loc_id < 0:
                    raise RuntimeError(f"universal template {u_id} is not representable in {r!r}")
                out.append((loc_id, s_id))
        return out

    @torch.inference_mode()
    def act(self, view: View) -> tuple[int, int | None]:
        """Pick ``(template_id, suit | None)``; ``suit`` is ``None`` on the old
        single-head checkpoints so they keep working."""
        if self._is_universal:
            return self._act_universal_batch((view,))[0]
        self._validate_legacy_rules(view)
        nvec = self._nvec
        n0 = self._n0
        if (view.mask & self._n0_mask) == 0:
            raise ValueError("NeuralPolicy was asked to act with no legal action")
        obs, seqs, events, event_seats, event_mask = self._observation_inputs(view)
        logits = self.agent.policy_logits(
            obs, seqs, events, event_seats, event_mask
        )
        head0_mask = torch.tensor(
            joint_mask_bits(view.mask, (n0,)),
            dtype=torch.bool,
            device=self.device,
        ).unsqueeze(0)
        if getattr(self.agent, "canonical_quotient", False):
            c2r, act_tr, act_elig = _suit_mask_tables(self.device)
            hand_counts = obs[:, :54] @ c2r
            sa_all = act_elig.unsqueeze(0) & (hand_counts[:, act_tr] >= 1.5)
            q_mask = torch.zeros((1, n0, 4), dtype=torch.bool, device=self.device)
            q_mask[:, :, 0] = head0_mask
            q_mask[:, :, 1:4] = head0_mask.unsqueeze(-1) & sa_all.unsqueeze(-1)
            q_logits = logits.masked_fill(~q_mask.reshape(1, n0 * 4), -1e8)
            idx = (
                int(torch.multinomial(torch.softmax(q_logits, dim=1), 1).item())
                if self.sample
                else int(q_logits.argmax(dim=1).item())
            )
            return idx // 4, idx % 4
        head0_logits = logits[:, :n0].masked_fill(~head0_mask, -1e8)
        if self.sample:
            c0 = int(torch.multinomial(torch.softmax(head0_logits, dim=1), 1).item())
            if len(nvec) > 1:
                head1_logits = logits[:, n0 : n0 + nvec[1]]
                c1: int | None = int(
                    torch.multinomial(torch.softmax(head1_logits, dim=1), 1).item()
                )
            else:
                c1 = None
        else:
            c0 = int(head0_logits.argmax(dim=1).item())
            if len(nvec) > 1:
                c1 = int(logits[:, n0 : n0 + nvec[1]].argmax(dim=1).item())
            else:
                c1 = None
        return c0, c1

    @torch.inference_mode()
    def act_batch(self, views: Sequence[View]) -> list[tuple[int, int | None]]:
        """Batched version of :meth:`act` for vectorized self-play / league rollout."""
        b = len(views)
        if b == 0:
            return []
        if self._is_universal:
            return self._act_universal_batch(views)
        if (
            b == 1
            or getattr(self.agent, "seq_len", 0) > 0
            or getattr(self.agent, "event_len", 0) > 0
        ):
            return [self.act(v) for v in views]
        nvec = self._nvec
        n0 = self._n0
        n0_mask = self._n0_mask
        obs_np = np.empty((b, self.agent.obs_dim), dtype=np.float32)
        mask_np = np.empty((b, n0), dtype=np.bool_)
        for i, view in enumerate(views):
            rules = self._validate_legacy_rules(view)
            if (view.mask & n0_mask) == 0:
                raise ValueError("NeuralPolicy was asked to act with no legal action")
            encode_observation_into(view, rules, obs_np[i])
            mask_np[i] = joint_mask_bits(view.mask, (n0,))
        obs = torch.from_numpy(obs_np).to(self.device)
        head0_mask = torch.from_numpy(mask_np).to(self.device)
        logits = self.agent.policy_logits(obs)
        if getattr(self.agent, "canonical_quotient", False):
            c2r, act_tr, act_elig = _suit_mask_tables(self.device)
            hand_counts = obs[:, :54] @ c2r
            sa_all = act_elig.unsqueeze(0) & (hand_counts[:, act_tr] >= 1.5)
            q_mask = torch.zeros((b, n0, 4), dtype=torch.bool, device=self.device)
            q_mask[:, :, 0] = head0_mask
            q_mask[:, :, 1:4] = head0_mask.unsqueeze(-1) & sa_all.unsqueeze(-1)
            q_logits = logits.masked_fill(~q_mask.reshape(b, n0 * 4), -1e8)
            idx_list = (
                torch.multinomial(torch.softmax(q_logits, dim=1), 1).squeeze(1).tolist()
                if self.sample
                else q_logits.argmax(dim=1).tolist()
            )
            return [(i // 4, i % 4) for i in idx_list]
        head0_logits = logits[:, :n0].masked_fill(~head0_mask, -1e8)
        if self.sample:
            c0_list = (
                torch.multinomial(torch.softmax(head0_logits, dim=1), 1)
                .squeeze(1)
                .tolist()
            )
            if len(nvec) > 1:
                head1_logits = logits[:, n0 : n0 + nvec[1]]
                c1_list = (
                    torch.multinomial(torch.softmax(head1_logits, dim=1), 1)
                    .squeeze(1)
                    .tolist()
                )
                return list(zip(c0_list, c1_list))
            return [(c0, None) for c0 in c0_list]
        c0_list = head0_logits.argmax(dim=1).tolist()
        if len(nvec) > 1:
            c1_list = logits[:, n0 : n0 + nvec[1]].argmax(dim=1).tolist()
            return list(zip(c0_list, c1_list))
        return [(c0, None) for c0 in c0_list]

    @torch.inference_mode()
    def act_batch_tensors(
        self, obs_np: np.ndarray, mask_bool_np: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast batched inference directly from pre-encoded numpy arrays.

        Returns ``(tpl_int32, suit_int32)`` on CPU (``suit == -1`` for
        single-head checkpoints).
        """
        nvec = self._nvec
        n0 = self._n0
        obs = torch.from_numpy(obs_np).to(self.device)
        head0_mask = torch.from_numpy(mask_bool_np).to(self.device)
        logits = self.agent.policy_logits(obs)
        if getattr(self.agent, "canonical_quotient", False):
            c2r, act_tr, act_elig = _suit_mask_tables(self.device)
            hand_counts = obs[:, :54] @ c2r
            sa_all = act_elig.unsqueeze(0) & (hand_counts[:, act_tr] >= 1.5)
            q_mask = torch.zeros((b, n0, 4), dtype=torch.bool, device=self.device)
            q_mask[:, :, 0] = head0_mask
            q_mask[:, :, 1:4] = head0_mask.unsqueeze(-1) & sa_all.unsqueeze(-1)
            q_logits = logits.masked_fill(~q_mask.reshape(b, n0 * 4), -1e8)
            idx_list = (
                torch.multinomial(torch.softmax(q_logits, dim=1), 1).squeeze(1).tolist()
                if self.sample
                else q_logits.argmax(dim=1).tolist()
            )
            return [(i // 4, i % 4) for i in idx_list]
        head0_logits = logits[:, :n0].masked_fill(~head0_mask, -1e8)
        if self.sample:
            c0 = torch.multinomial(torch.softmax(head0_logits, dim=1), 1).squeeze(1)
            if len(nvec) > 1:
                c1 = torch.multinomial(
                    torch.softmax(logits[:, n0 : n0 + nvec[1]], dim=1), 1
                ).squeeze(1)
            else:
                c1 = torch.full_like(c0, -1)
        else:
            c0 = head0_logits.argmax(dim=1)
            if len(nvec) > 1:
                c1 = logits[:, n0 : n0 + nvec[1]].argmax(dim=1)
            else:
                c1 = torch.full_like(c0, -1)
        return (
            c0.to(dtype=torch.int32, device="cpu").numpy(),
            c1.to(dtype=torch.int32, device="cpu").numpy(),
        )

    def _observation_inputs(
        self, view: View
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """The single-row model inputs for ``view`` (obs + optional history).

        Shared by :meth:`act` and :meth:`value_and_outcome` so the readout is
        always evaluated on exactly the tensor layout the policy acts on.
        """
        encode_observation_into(view, self.rules, self._obs_buf)
        obs = torch.from_numpy(self._obs_buf).unsqueeze(0).to(self.device)
        seqs = None
        if getattr(self.agent, "seq_len", 0) > 0:
            length = int(self.agent.seq_len)
            if getattr(self.agent, "seq_blind", False):
                tokens = np.zeros(length, dtype=np.int64)
            else:
                tokens = encode_history(
                    view, length, getattr(self.agent, "seq_order", "chrono")
                )
            seqs = torch.as_tensor(
                tokens, dtype=torch.int64, device=self.device
            ).unsqueeze(0)
        events = event_seats = event_mask = None
        if getattr(self.agent, "event_len", 0) > 0:
            event_values, seat_values, mask_values = encode_events(
                view,
                self.rules,
                int(self.agent.event_len),
                order=getattr(self.agent, "event_order", "chrono"),
                pass_mode=getattr(self.agent, "event_pass", "keep"),
                boundary_blind=getattr(self.agent, "event_boundary_blind", False),
                went_out=getattr(self.agent, "event_went_out", "keep"),
                blind=getattr(self.agent, "event_blind", False),
                noisy=getattr(self.agent, "event_noisy", False),
            )
            events = torch.as_tensor(
                event_values, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            event_seats = torch.as_tensor(
                seat_values, dtype=torch.int64, device=self.device
            ).unsqueeze(0)
            event_mask = torch.as_tensor(
                mask_values, dtype=torch.bool, device=self.device
            ).unsqueeze(0)
        return obs, seqs, events, event_seats, event_mask

    @torch.no_grad()
    def value_and_outcome(self, view: View) -> tuple[float, float | None]:
        """Raw head readout for ``view``'s seat: ``(critic, outcome | None)``.

        ``critic`` is the value head's :meth:`Game.returns`-units margin
        (``own/total - mean(others)/total``); ``outcome`` is the
        ``vf_outcome`` head's discounted win/tie/loss estimate when the
        checkpoint carries one, else ``None``.  This is the one-forward-pass
        readout (no search, no rollouts) the web table shows live.
        """
        if self._is_universal:
            validate_universal_view(view, self.rules)
            enc = encode_universal_views((view,), fallback_rules=self.rules)
            val = self.agent.get_value(
                torch.from_numpy(enc["ego"]).to(self.device),
                torch.from_numpy(enc["opp_feats"]).to(self.device),
                torch.from_numpy(enc["opp_mask"]).to(self.device),
                torch.from_numpy(enc["event_records"]).to(self.device),
                torch.from_numpy(enc["event_lengths"]).to(self.device),
            )
            return float(val.reshape(-1)[0]), None
        self._validate_legacy_rules(view)
        obs, seqs, events, event_seats, event_mask = self._observation_inputs(view)
        if getattr(self.agent, "vf_outcome", False):
            value, outcome = self.agent.get_value_and_outcome(
                obs, seqs, events, event_seats, event_mask
            )
            return float(value.reshape(-1)[0]), float(outcome.reshape(-1)[0])
        value = self.agent.get_value(obs, seqs, events, event_seats, event_mask)
        return float(value.reshape(-1)[0]), None
