"""Pure-NumPy neural inference runtime (torch-free).

This module mirrors :mod:`seven523.networks` for inference so standalone
installers and torch-free environments can run exported ``.npz`` checkpoints
with only ``numpy`` installed (no PyTorch runtime needed).

Checkpoint format (``.npz`` produced by :func:`export_checkpoint` or
``tools/export_npz.py``):

* ``__meta__``: UTF-8 JSON bytes storing architecture hyperparameters
  (``format_version``, ``obs_version``, ``obs_dim``, ``nvec``, ``hidden``,
  ``activation``, ``arch``, ``gn_groups``, ``res_expansion``, ``vf_*``,
  ``seq_*``, ``event_*``, ``num_players``).
* ``w:<state_dict_key>``: each parameter / buffer tensor from the PyTorch
  ``Agent.state_dict()`` (stored as ``float32`` or ``float16`` and upcast to
  ``float32`` on load).
"""
from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .actions import CATALOG, joint_mask_bits, top_rank
from .cards import CARD_ORDER, NATURAL_INDEX, NUM_CARDS, POINT_VALUE, Rank
from .combos import FAMILY, ComboKind
from .env import OBS_VERSION, encode_observation_into
from .game import View
from .history import EVENT_DIM, encode_events, encode_history
from .rules import DEFAULT_RULES, Rules
from .universal import (
    H_MAX,
    NUM_UNIV_TEMPLATES,
    SUIT_N,
    UNIVERSAL_CATALOG,
    UNIVERSAL_SCHEMA,
    UNIV_NVEC,
    encode_universal_views,
    local_to_univ,
    univ_to_local,
    validate_universal_view,
)

__all__ = [
    "NPZ_FORMAT_VERSION",
    "NumpyAgent",
    "NumpyNeuralPolicy",
    "NumpyUniversalAgent",
    "export_checkpoint",
    "is_universal_npz",
    "load_np_agent",
    "quantize_npz",
]

NPZ_FORMAT_VERSION = 1
_META_KEY = "__meta__"
_WEIGHT_PREFIX = "w:"
_QSCALE_SUFFIX = ".__qscale"
_INT8_MIN_ELEMENTS = 1024
_EPS = np.float32(1e-5)


# -- math primitives ---------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, np.float32(-88.0), np.float32(88.0))
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-x))).astype(
        np.float32, copy=False
    )


def _silu(x: np.ndarray) -> np.ndarray:
    return (x * _sigmoid(x)).astype(np.float32, copy=False)


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact erf-based GELU matching PyTorch ``nn.GELU(approximate='none')``."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    z = (x * np.float32(inv_sqrt2)).ravel()
    erf_vals = np.fromiter(
        (math.erf(float(v)) for v in z), dtype=np.float32, count=z.size
    ).reshape(x.shape)
    return (np.float32(0.5) * x * (np.float32(1.0) + erf_vals)).astype(
        np.float32, copy=False
    )


def _activate(x: np.ndarray, name: str) -> np.ndarray:
    if name == "relu":
        return np.maximum(x, np.float32(0.0))
    if name == "tanh":
        return np.tanh(x).astype(np.float32, copy=False)
    if name == "silu":
        return _silu(x)
    if name == "gelu":
        return _gelu(x)
    raise ValueError(f"unsupported activation: {name!r}")


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return (ex / np.sum(ex, axis=axis, keepdims=True)).astype(np.float32, copy=False)


def _linear(
    x: np.ndarray,
    weights: Mapping[str, np.ndarray],
    prefix: str,
) -> np.ndarray:
    w = weights[f"{prefix}.weight"]
    y = x @ w.T
    b = weights.get(f"{prefix}.bias")
    if b is not None:
        y = y + b
    return y.astype(np.float32, copy=False)


def _layer_norm(
    x: np.ndarray,
    weights: Mapping[str, np.ndarray],
    prefix: str,
) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    y = (x - mean) / np.sqrt(var + _EPS)
    w = weights.get(f"{prefix}.weight")
    b = weights.get(f"{prefix}.bias")
    if w is not None:
        y = y * w
    if b is not None:
        y = y + b
    return y.astype(np.float32, copy=False)


def _group_norm(
    x: np.ndarray,
    weights: Mapping[str, np.ndarray],
    prefix: str,
    groups: int,
) -> np.ndarray:
    b, c = x.shape
    g = int(groups)
    xg = x.reshape(b, g, c // g)
    mean = xg.mean(axis=-1, keepdims=True)
    var = np.mean((xg - mean) ** 2, axis=-1, keepdims=True)
    y = ((xg - mean) / np.sqrt(var + _EPS)).reshape(b, c)
    w = weights.get(f"{prefix}.weight")
    bias = weights.get(f"{prefix}.bias")
    if w is not None:
        y = y * w
    if bias is not None:
        y = y + bias
    return y.astype(np.float32, copy=False)


def _batch_norm_1d(
    x: np.ndarray,
    weights: Mapping[str, np.ndarray],
    prefix: str,
) -> np.ndarray:
    mean = weights[f"{prefix}.running_mean"]
    var = weights[f"{prefix}.running_var"]
    y = (x - mean) / np.sqrt(var + _EPS)
    w = weights.get(f"{prefix}.weight")
    b = weights.get(f"{prefix}.bias")
    if w is not None:
        y = y * w
    if b is not None:
        y = y + b
    return y.astype(np.float32, copy=False)


def _gru_forward(
    x: np.ndarray,
    weights: Mapping[str, np.ndarray],
    prefix: str,
    h0: np.ndarray | None = None,
) -> np.ndarray:
    """Single-layer unidirectional GRU matching ``nn.GRU(..., batch_first=True)``."""
    w_ih = weights[f"{prefix}.weight_ih_l0"]
    w_hh = weights[f"{prefix}.weight_hh_l0"]
    b_ih = weights[f"{prefix}.bias_ih_l0"]
    b_hh = weights[f"{prefix}.bias_hh_l0"]
    batch, seq_len, _ = x.shape
    hidden = w_hh.shape[1]
    if h0 is None:
        h = np.zeros((batch, hidden), dtype=np.float32)
    else:
        h = np.ascontiguousarray(h0, dtype=np.float32).copy()
    out = np.empty((batch, seq_len, hidden), dtype=np.float32)
    for t in range(seq_len):
        gi = x[:, t, :] @ w_ih.T + b_ih
        gh = h @ w_hh.T + b_hh
        i_r, i_z, i_n = np.split(gi, 3, axis=-1)
        h_r, h_z, h_n = np.split(gh, 3, axis=-1)
        r = _sigmoid(i_r + h_r)
        z = _sigmoid(i_z + h_z)
        n = np.tanh(i_n + r * h_n).astype(np.float32, copy=False)
        h = ((np.float32(1.0) - z) * n + z * h).astype(np.float32, copy=False)
        out[:, t, :] = h
    return out


# -- static lookup tables for actcond ----------------------------------------

_ACTCOND_TABLES: dict[str, np.ndarray] | None = None


def _actcond_tables() -> dict[str, np.ndarray]:
    """Static card/template tables matching ``networks._build_card_action_tables``."""
    global _ACTCOND_TABLES
    if _ACTCOND_TABLES is not None:
        return _ACTCOND_TABLES

    card_to_rank = np.zeros((54, 15), dtype=np.float32)
    card_to_nat = np.zeros((54, 13), dtype=np.float32)
    for cid, card in enumerate(CARD_ORDER):
        card_to_rank[cid, int(card.rank)] = 1.0
        if card.rank in NATURAL_INDEX:
            card_to_nat[cid, NATURAL_INDEX[card.rank]] = 1.0

    rank_pts = np.zeros(15, dtype=np.float32)
    for rank, pts in POINT_VALUE.items():
        rank_pts[int(rank)] = pts / 100.0

    n_act = len(CATALOG)
    act_need = np.zeros((n_act, 15), dtype=np.float32)
    act_size = np.zeros(n_act, dtype=np.float32)
    act_static = np.zeros((n_act, 24), dtype=np.float32)
    act_is_single = np.zeros(n_act, dtype=np.float32)
    act_is_non_bomb = np.zeros(n_act, dtype=np.float32)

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
        is_bomb = k in (ComboKind.SMALL_BOMB, ComboKind.BIG_BOMB)
        act_static[i, 7] = tot / 7.0
        act_static[i, 8] = tr_int / 14.0
        act_static[i, 9] = pts_spent / 40.0
        act_static[i, 10] = 1.0 if is_bomb else 0.0
        if k is ComboKind.SINGLE:
            act_is_single[i] = 1.0
        if not is_bomb:
            act_is_non_bomb[i] = 1.0

    _ACTCOND_TABLES = {
        "card_to_rank": card_to_rank,
        "card_to_nat": card_to_nat,
        "rank_pts": rank_pts,
        "act_need": act_need,
        "act_size": act_size,
        "act_static": act_static,
        "act_is_single": act_is_single,
        "act_is_non_bomb": act_is_non_bomb,
    }
    return _ACTCOND_TABLES


def _head_layers(arch: str) -> tuple[int, int]:
    if arch.startswith("head"):
        return int(arch[4]), int(arch[5])
    if arch.startswith(("lnres", "gnres", "bnres", "bres")):
        return int(arch[5]), int(arch[6])
    if arch.startswith("res"):
        return int(arch[4]), int(arch[5])
    return 1, 1


def _head_ln(arch: str) -> bool:
    return arch.startswith("head") and arch.endswith("ln")


# -- pure-NumPy Agent --------------------------------------------------------


class NumpyAgent:
    """Torch-free forward evaluator for exported ``seven523`` checkpoints."""

    def __init__(
        self, meta: Mapping[str, Any], weights: Mapping[str, np.ndarray]
    ) -> None:
        version = meta.get("obs_version")
        if version != OBS_VERSION:
            raise ValueError(
                f"unsupported npz obs_version {version!r}; expected {OBS_VERSION} (v5)"
            )
        self.meta = dict(meta)
        self.weights: dict[str, np.ndarray] = {
            k: np.ascontiguousarray(v, dtype=np.float32)
            for k, v in weights.items()
        }
        self.obs_dim = int(meta["obs_dim"])
        self.nvec = [int(v) for v in meta["nvec"]]
        self.hidden = int(meta["hidden"])
        self.activation = str(meta.get("activation", "relu"))
        self.arch = str(meta.get("arch", "shared"))
        self.gn_groups = int(meta.get("gn_groups", 8))
        self.res_expansion = float(meta.get("res_expansion", 3.0))
        self.vf_nll = bool(meta.get("vf_nll", False))
        self.vf_sample = bool(meta.get("vf_sample", False))
        self.vf_outcome = bool(meta.get("vf_outcome", False))
        self.vf_hl_gauss = bool(meta.get("vf_hl_gauss", False))
        self.vf_bins = int(meta.get("vf_bins", 51))
        self.vf_min = float(meta.get("vf_min", -2.2))
        self.vf_max = float(meta.get("vf_max", 2.2))
        if self.vf_hl_gauss:
            edges = np.linspace(
                self.vf_min, self.vf_max, self.vf_bins + 1, dtype=np.float32
            )
            self.hl_centers: np.ndarray | None = (
                np.float32(0.5) * (edges[:-1] + edges[1:])
            ).astype(np.float32)
        else:
            self.hl_centers = None

        self.seq_len = int(meta.get("seq_len", 0))
        self.seq_emb = int(meta.get("seq_emb", 16))
        self.seq_hidden = int(meta.get("seq_hidden", 32))
        self.seq_blind = bool(meta.get("seq_blind", False))
        self.seq_order = str(meta.get("seq_order", "chrono"))

        self.event_len = int(meta.get("event_len", 0))
        self.event_dim = int(meta.get("event_dim", EVENT_DIM))
        self.event_emb = int(meta.get("event_emb", 32))
        self.event_hidden = int(meta.get("event_hidden", 32))
        self.seat_emb = int(meta.get("seat_emb", 16))
        self.event_blind = bool(meta.get("event_blind", False))
        self.event_seat = str(meta.get("event_seat", "concat"))
        self.event_order = str(meta.get("event_order", "chrono"))
        self.event_pass = str(meta.get("event_pass", "keep"))
        self.event_boundary_blind = bool(meta.get("event_boundary_blind", False))
        self.event_noisy = bool(meta.get("event_noisy", False))
        self.event_went_out = str(meta.get("event_went_out", "keep"))
        self.num_players = int(meta.get("num_players", 2))
        self.actcond_raw_hand_move = bool(meta.get("actcond_raw_hand_move", False))

        extra = meta.get("extra")
        train_args = extra.get("args", {}) if isinstance(extra, Mapping) else {}
        if not isinstance(train_args, Mapping):
            train_args = {}
        self.reward_shaping = str(
            meta.get("reward_shaping")
            or train_args.get("reward_shaping")
            or "terminal"
        )
        raw_wj = meta.get("win_jump", train_args.get("win_jump", 0.0))
        self.win_jump = float(raw_wj) if isinstance(raw_wj, (int, float)) else 0.0
        raw_am = meta.get("arcsin_mix", train_args.get("arcsin_mix", 0.0))
        self.arcsin_mix = float(raw_am) if isinstance(raw_am, (int, float)) else 0.0

        self._static_proj_cache: np.ndarray | None = None

    # -- optional history encoders -------------------------------------------

    def _encode_seq(self, tokens: np.ndarray) -> np.ndarray:
        emb_w = self.weights["seq_encoder.embedding.weight"]
        x = emb_w[tokens.astype(np.int64)]
        out = _gru_forward(x, self.weights, "seq_encoder.rnn")
        lengths = np.maximum((tokens > 0).sum(axis=1), 1)
        rows = np.arange(tokens.shape[0])
        return out[rows, lengths - 1, :]

    def _encode_events(
        self, events: np.ndarray, seats: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        x = _linear(events, self.weights, "event_encoder.mlp.0")
        x = _activate(x, "relu")
        x = _linear(x, self.weights, "event_encoder.mlp.2")
        seat_w = self.weights["event_encoder.seat.weight"]
        seat_vec = seat_w[seats.astype(np.int64)]
        if self.event_seat == "none":
            seat_vec = np.zeros_like(seat_vec)
            x = np.concatenate([x, seat_vec], axis=-1)
        elif self.event_seat == "sum":
            x = x + seat_vec
        else:
            x = np.concatenate([x, seat_vec], axis=-1)
        lengths = mask.sum(axis=1)
        keep = max(int(lengths.max()) if lengths.size else 0, 1)
        x = x[:, :keep, :]
        out = _gru_forward(x, self.weights, "event_encoder.rnn")
        lengths = np.maximum(lengths, 1)
        rows = np.arange(events.shape[0])
        return out[rows, lengths - 1, :]

    def _trunk_input(
        self,
        x: np.ndarray,
        seqs: np.ndarray | None = None,
        events: np.ndarray | None = None,
        event_seats: np.ndarray | None = None,
        event_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        parts = [x]
        if self.seq_len > 0:
            if seqs is None:
                raise ValueError("agent has a sequence encoder but no seqs were passed")
            parts.append(self._encode_seq(seqs))
        if self.event_len > 0:
            if events is None or event_seats is None or event_mask is None:
                raise ValueError("agent has an event encoder but events were missing")
            parts.append(self._encode_events(events, event_seats, event_mask))
        if len(parts) == 1:
            return x
        return np.concatenate(parts, axis=-1).astype(np.float32, copy=False)

    # -- trunks --------------------------------------------------------------

    def _run_sequential_trunk(
        self, x: np.ndarray, prefix: str, *, num_layers: int, use_ln: bool
    ) -> np.ndarray:
        h = x
        idx = 0
        for _ in range(num_layers):
            h = _linear(h, self.weights, f"{prefix}.{idx}")
            idx += 1
            if use_ln:
                h = _layer_norm(h, self.weights, f"{prefix}.{idx}")
                idx += 1
            h = _activate(h, self.activation)
            idx += 1
        return h

    def _run_residual_trunk(
        self,
        x: np.ndarray,
        *,
        norm: str,
        blocks: int,
        bottleneck: bool,
    ) -> np.ndarray:
        def run_block(h_in: np.ndarray, block_idx: int) -> np.ndarray:
            sub_layers = 2 if (bottleneck and block_idx > 0) else 1
            h = h_in
            idx = 0
            for _ in range(sub_layers):
                h = _linear(h, self.weights, f"network.blocks.{block_idx}.{idx}")
                idx += 1
                if norm == "layer":
                    h = _layer_norm(
                        h, self.weights, f"network.blocks.{block_idx}.{idx}"
                    )
                    idx += 1
                elif norm == "group":
                    h = _group_norm(
                        h,
                        self.weights,
                        f"network.blocks.{block_idx}.{idx}",
                        self.gn_groups,
                    )
                    idx += 1
                elif norm == "batch":
                    h = _batch_norm_1d(
                        h, self.weights, f"network.blocks.{block_idx}.{idx}"
                    )
                    idx += 1
                h = _activate(h, self.activation)
                idx += 1
            return h

        h = run_block(x, 0)
        for b in range(1, blocks):
            h = h + run_block(h, b)
        return h

    def _run_actcond_trunk(self, x: np.ndarray) -> np.ndarray:
        tables = _actcond_tables()
        hand54 = x[:, :54]
        unseen54 = x[:, -55:-1]
        hand_ranks = (hand54 @ tables["card_to_rank"]) * np.float32(0.25)
        unseen_ranks = (unseen54 @ tables["card_to_rank"]) * np.float32(0.25)
        hand_nat = ((hand54 @ tables["card_to_nat"]) > np.float32(0.5)).astype(
            np.float32
        )
        hand_size = hand54.sum(axis=1, keepdims=True) * np.float32(1.0 / 7.0)
        draw_empty = (x[:, 80:81] <= np.float32(1e-6)).astype(np.float32)
        enriched = np.concatenate(
            [x, hand_ranks, unseen_ranks, hand_nat, hand_size, draw_empty], axis=-1
        ).astype(np.float32, copy=False)
        h = _linear(enriched, self.weights, "network.in_proj.0")
        h = _activate(h, self.activation)
        b = 0
        while f"network.blocks.{b}.0.weight" in self.weights:
            r = _layer_norm(h, self.weights, f"network.blocks.{b}.0")
            r = _linear(r, self.weights, f"network.blocks.{b}.1")
            r = _activate(r, self.activation)
            r = _linear(r, self.weights, f"network.blocks.{b}.3")
            h = h + r
            b += 1
        return _layer_norm(h, self.weights, "network.out_norm")

    def _forward_trunk(self, trunk: np.ndarray, *, role: str) -> np.ndarray:
        arch = self.arch
        if arch == "towers":
            prefix = "actor_network" if role == "actor" else "critic_network"
            return self._run_sequential_trunk(trunk, prefix, num_layers=2, use_ln=False)
        if arch == "actcond":
            return self._run_actcond_trunk(trunk)
        if arch in {"deep_res", "deep_lnres"}:
            return self._run_residual_trunk(
                trunk,
                norm="layer" if arch == "deep_lnres" else "none",
                blocks=3,
                bottleneck=False,
            )
        if arch.startswith(("lnres", "gnres", "bnres")):
            norm = {"lnres": "layer", "gnres": "group", "bnres": "batch"}[arch[:5]]
            return self._run_residual_trunk(
                trunk, norm=norm, blocks=3, bottleneck=False
            )
        if arch.startswith("bres"):
            return self._run_residual_trunk(
                trunk, norm="none", blocks=int(arch[4]), bottleneck=True
            )
        if arch.startswith("res"):
            return self._run_residual_trunk(
                trunk, norm="none", blocks=int(arch[3]), bottleneck=False
            )
        num_layers = 3 if arch in {"deep", "deep_ln"} else 2
        use_ln = arch in {"ln", "deep_ln"}
        return self._run_sequential_trunk(
            trunk, "network", num_layers=num_layers, use_ln=use_ln
        )

    # -- heads ---------------------------------------------------------------

    def _run_head(self, hidden: np.ndarray, prefix: str, layers: int) -> np.ndarray:
        if layers == 1:
            return _linear(hidden, self.weights, prefix)
        plain = self.arch.startswith(("lnres", "gnres", "bnres", "res", "bres"))
        if plain:
            h = hidden
            idx = 0
            for _ in range(layers - 1):
                h = _linear(h, self.weights, f"{prefix}.body.{idx}")
                h = _activate(h, self.activation)
                idx += 2
            return _linear(h, self.weights, f"{prefix}.out")
        use_ln = _head_ln(self.arch)
        h = hidden
        for b in range(layers - 1):
            r = h
            idx = 0
            if use_ln:
                r = _layer_norm(r, self.weights, f"{prefix}.blocks.{b}.{idx}")
                idx += 1
            r = _linear(r, self.weights, f"{prefix}.blocks.{b}.{idx}")
            r = _activate(r, self.activation)
            h = h + r
        return _linear(h, self.weights, f"{prefix}.out")

    def _run_actcond_actor(self, hidden: np.ndarray, obs: np.ndarray) -> np.ndarray:
        tables = _actcond_tables()
        n_tpl = self.nvec[0]
        hand54 = obs[:, :54]
        hand_counts = hand54 @ tables["card_to_rank"]  # (B, 15)
        hand_size = hand54.sum(axis=1, keepdims=True)  # (B, 1)
        draw_empty = (obs[:, 80:81] <= np.float32(1e-6)).astype(np.float32)  # (B, 1)

        if self.actcond_raw_hand_move:
            pts_before = (hand_counts @ tables["rank_pts"])[:, None]  # (B, 1)
            pairs_before = (hand_counts >= np.float32(1.5)).astype(np.float32).sum(
                axis=-1, keepdims=True
            )
            bombs_before = (hand_counts >= np.float32(2.5)).astype(np.float32).sum(
                axis=-1, keepdims=True
            )
            singletons_before = (
                (hand_counts == np.float32(1.0)).astype(np.float32).sum(
                    axis=-1, keepdims=True
                )
                * np.float32(1.0 / 7.0)
            )
            hand_feats = np.broadcast_to(
                np.concatenate(
                    [
                        hand_counts * np.float32(0.25),
                        hand_size * np.float32(1.0 / 7.0),
                        draw_empty,
                        pts_before,
                        pairs_before * np.float32(1.0 / 3.0),
                        bombs_before * np.float32(1.0 / 3.0),
                        singletons_before,
                    ],
                    axis=-1,
                )[:, None, :],
                (hand54.shape[0], n_tpl, 21),
            )
            act_jokers = np.broadcast_to(
                (tables["act_need"][:, 13:15] * np.float32(0.25))[None, :, :],
                (hand54.shape[0], n_tpl, 2),
            )
            dyn_feat = np.concatenate([hand_feats, act_jokers], axis=-1).astype(
                np.float32, copy=False
            )
        else:
            res_counts = np.maximum(
                hand_counts[:, None, :] - tables["act_need"][None, :, :],
                np.float32(0.0),
            )  # (B, 134, 15)
            cards_left = np.maximum(
                hand_size[:, None, :] - tables["act_size"].reshape(1, n_tpl, 1),
                np.float32(0.0),
            )
            empties_hand = (cards_left <= np.float32(0.5)).astype(np.float32)
            triggers_dig = empties_hand * draw_empty[:, None, :]
            pts_left = (res_counts @ tables["rank_pts"])[..., None]
            pairs_before = (hand_counts >= np.float32(1.5)).astype(np.float32).sum(
                axis=-1, keepdims=True
            )
            pairs_after = (res_counts >= np.float32(1.5)).astype(np.float32).sum(
                axis=-1, keepdims=True
            )
            bombs_before = (hand_counts >= np.float32(2.5)).astype(np.float32).sum(
                axis=-1, keepdims=True
            )
            bombs_after = (res_counts >= np.float32(2.5)).astype(np.float32).sum(
                axis=-1, keepdims=True
            )
            breaks_pair = (
                ((pairs_before[:, None, :] - pairs_after) > np.float32(0.5)).astype(
                    np.float32
                )
                * tables["act_is_single"].reshape(1, n_tpl, 1)
            )
            breaks_bomb = (
                ((bombs_before[:, None, :] - bombs_after) > np.float32(0.5)).astype(
                    np.float32
                )
                * tables["act_is_non_bomb"].reshape(1, n_tpl, 1)
            )
            singletons_after = (
                (res_counts == np.float32(1.0)).astype(np.float32).sum(
                    axis=-1, keepdims=True
                )
                * np.float32(1.0 / 7.0)
            )

            dyn_feat = np.concatenate(
                [
                    res_counts * np.float32(0.25),
                    cards_left * np.float32(1.0 / 7.0),
                    empties_hand,
                    triggers_dig,
                    pts_left,
                    pairs_after * np.float32(1.0 / 3.0),
                    breaks_pair,
                    breaks_bomb,
                    singletons_after,
                ],
                axis=-1,
            ).astype(np.float32, copy=False)  # (B, 134, 23)

        if self._static_proj_cache is None:
            self._static_proj_cache = _linear(
                tables["act_static"], self.weights, "actor.static_proj"
            )
        if "actor.dyn_proj.weight" in self.weights:
            h_act = _silu(
                self._static_proj_cache[None, :, :]
                + _linear(dyn_feat, self.weights, "actor.dyn_proj")
            )
        else:
            h_act = _silu(self._static_proj_cache[None, :, :])
        act_emb = _linear(h_act, self.weights, "actor.act_out")
        film = _linear(hidden, self.weights, "actor.state_film")
        gate, bias = np.split(film, 2, axis=-1)
        fused = _silu(
            act_emb * (np.float32(1.0) + gate[:, None, :]) + bias[:, None, :]
        )
        tpl_logits = _linear(fused, self.weights, "actor.score_out").squeeze(-1)
        if "actor.direct_head.weight" in self.weights:
            tpl_logits = tpl_logits + _linear(
                hidden, self.weights, "actor.direct_head"
            )
        if "actor.extra_head.weight" in self.weights:
            extra = _linear(hidden, self.weights, "actor.extra_head")
            return np.concatenate([tpl_logits, extra], axis=-1).astype(
                np.float32, copy=False
            )
        return tpl_logits.astype(np.float32, copy=False)

    # -- public forward methods ----------------------------------------------

    def policy_logits(
        self,
        x: np.ndarray,
        seqs: np.ndarray | None = None,
        events: np.ndarray | None = None,
        event_seats: np.ndarray | None = None,
        event_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        x32 = np.asarray(x, dtype=np.float32)
        trunk = self._trunk_input(x32, seqs, events, event_seats, event_mask)
        hidden = self._forward_trunk(trunk, role="actor")
        if self.arch == "actcond":
            return self._run_actcond_actor(hidden, x32)
        actor_layers, _ = _head_layers(self.arch)
        return self._run_head(hidden, "actor", actor_layers)

    def _critic_from_hidden(self, hidden: np.ndarray) -> np.ndarray:
        """Compute batched scalar values ``(B, 1)`` from critic trunk features."""
        _, critic_layers = _head_layers(self.arch)
        out = self._run_head(hidden, "critic", critic_layers)
        if self.vf_hl_gauss:
            assert self.hl_centers is not None
            probs = _softmax(out, axis=-1)
            return np.sum(probs * self.hl_centers, axis=-1, keepdims=True).astype(
                np.float32, copy=False
            )
        if self.vf_nll:
            return out[:, :1].astype(np.float32, copy=False)
        return out.astype(np.float32, copy=False)

    def get_value(
        self,
        x: np.ndarray,
        seqs: np.ndarray | None = None,
        events: np.ndarray | None = None,
        event_seats: np.ndarray | None = None,
        event_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Batched value head evaluation ``(B, 1)`` matching ``Agent.get_value``."""
        x32 = np.asarray(x, dtype=np.float32)
        trunk = self._trunk_input(x32, seqs, events, event_seats, event_mask)
        hidden = self._forward_trunk(trunk, role="critic")
        return self._critic_from_hidden(hidden)

    def policy_logits_and_value(
        self,
        x: np.ndarray,
        seqs: np.ndarray | None = None,
        events: np.ndarray | None = None,
        event_seats: np.ndarray | None = None,
        event_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Single-trunk pass returning ``(logits (B, sum(nvec)), value (B,))``."""
        x32 = np.asarray(x, dtype=np.float32)
        trunk = self._trunk_input(x32, seqs, events, event_seats, event_mask)
        actor_hidden = self._forward_trunk(trunk, role="actor")
        if self.arch == "actcond":
            logits = self._run_actcond_actor(actor_hidden, x32)
        else:
            actor_layers, _ = _head_layers(self.arch)
            logits = self._run_head(actor_hidden, "actor", actor_layers)
        critic_hidden = (
            actor_hidden
            if self.arch != "towers"
            else self._forward_trunk(trunk, role="critic")
        )
        val = self._critic_from_hidden(critic_hidden).reshape(-1)
        return logits, val

    def get_value_and_outcome(
        self,
        x: np.ndarray,
        seqs: np.ndarray | None = None,
        events: np.ndarray | None = None,
        event_seats: np.ndarray | None = None,
        event_mask: np.ndarray | None = None,
    ) -> tuple[float, float | None]:
        x32 = np.asarray(x, dtype=np.float32)
        trunk = self._trunk_input(x32, seqs, events, event_seats, event_mask)
        hidden = self._forward_trunk(trunk, role="critic")
        val = float(self._critic_from_hidden(hidden).reshape(-1)[0])
        if self.vf_outcome:
            outcome_raw = _linear(hidden, self.weights, "outcome_head")
            outcome: float | None = float(np.tanh(outcome_raw).reshape(-1)[0])
        else:
            outcome = None
        return val, outcome


# -- universal (N, H)-invariant runtime (torch-free) -------------------------

_UNIV_ACTCOND_TABLES: dict[str, np.ndarray] | None = None
_UNIV_BIT_SHIFTS = np.arange(NUM_CARDS, dtype=np.uint64)


def _univ_actcond_tables() -> dict[str, np.ndarray]:
    """Static card/template tables matching ``universal_net._build_universal_action_tables``."""
    global _UNIV_ACTCOND_TABLES
    if _UNIV_ACTCOND_TABLES is not None:
        return _UNIV_ACTCOND_TABLES

    card_to_rank = np.zeros((NUM_CARDS, 15), dtype=np.float32)
    card_to_nat = np.zeros((NUM_CARDS, 13), dtype=np.float32)
    for cid, card in enumerate(CARD_ORDER):
        card_to_rank[cid, int(card.rank)] = 1.0
        if card.rank in NATURAL_INDEX:
            card_to_nat[cid, NATURAL_INDEX[card.rank]] = 1.0

    rank_pts = np.zeros(15, dtype=np.float32)
    for rank, pts in POINT_VALUE.items():
        rank_pts[int(rank)] = float(pts) / 100.0

    m = NUM_UNIV_TEMPLATES
    act_need = np.zeros((m, 15), dtype=np.float32)
    act_size = np.zeros(m, dtype=np.float32)
    act_static = np.zeros((m, 25), dtype=np.float32)
    act_family = np.full(m, -1, dtype=np.int64)
    act_is_pass = np.zeros(m, dtype=np.bool_)
    act_is_non_bomb = np.zeros(m, dtype=np.bool_)
    act_is_non_big_bomb = np.zeros(m, dtype=np.bool_)
    act_is_single_joker = np.zeros(m, dtype=np.bool_)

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
        tr_int = max(int(r) for r in action.ranks)
        if not is_bomb:
            act_family[i] = int(FAMILY[k])
            act_is_non_bomb[i] = True
            if k is ComboKind.SINGLE and tr_int in (int(Rank.SMALL_JOKER), int(Rank.BIG_JOKER)):
                act_is_single_joker[i] = True
        if k is not ComboKind.BIG_BOMB:
            act_is_non_big_bomb[i] = True

        act_static[i, 7] = float(tot) / float(H_MAX)
        act_static[i, 8] = float(tr_int) / 14.0
        act_static[i, 9] = pts_spent / 50.0
        act_static[i, 10] = 1.0 if is_bomb else 0.0
        act_static[i, 11] = 1.0 if is_joker_bomb else 0.0

    _UNIV_ACTCOND_TABLES = {
        "card_to_rank": card_to_rank,
        "card_to_nat": card_to_nat,
        "rank_pts": rank_pts,
        "act_need": act_need,
        "act_size": act_size,
        "act_static": act_static,
        "act_family": act_family,
        "act_is_pass": act_is_pass,
        "act_is_non_bomb": act_is_non_bomb,
        "act_is_non_big_bomb": act_is_non_big_bomb,
        "act_is_single_joker": act_is_single_joker,
    }
    return _UNIV_ACTCOND_TABLES


def _expand_events_np(
    event_records: np.ndarray, event_lengths: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand int64[B, T, 2] into NaN-safe float32[B, T, 72] zeroed on pads."""
    t_mb = event_records.shape[1]
    t_idx = np.arange(t_mb, dtype=np.int64)[None, :]
    valid_mask = t_idx < event_lengths[:, None]

    word0 = event_records[:, :, 0].astype(np.uint64, copy=False)
    word1 = event_records[:, :, 1].astype(np.int64, copy=False)

    cards = ((word0[:, :, None] >> _UNIV_BIT_SHIFTS[None, None, :]) & np.uint64(1)).astype(
        np.float32
    )
    rel_seat = word1 & 0xF
    n_raw = (word1 >> 4) & 0xF
    n_safe = np.maximum(n_raw, 2).astype(np.float32)
    kind_id = np.clip((word1 >> 8) & 0x7, 0, 6)
    size_f = ((word1 >> 11) & 0x3F).astype(np.float32) / np.float32(H_MAX)
    is_pass = ((word1 >> 17) & 1).astype(np.float32)
    opens_trick = ((word1 >> 18) & 1).astype(np.float32)
    went_out = ((word1 >> 19) & 1).astype(np.float32)

    kind_oh = np.eye(7, dtype=np.float32)[kind_id][:, :, :6]

    r_f = rel_seat.astype(np.float32)
    ang = np.float32(2.0 * math.pi) * r_f / n_safe
    geom = np.stack(
        [
            (rel_seat == 0).astype(np.float32),
            (rel_seat == 1).astype(np.float32),
            (rel_seat == (n_raw - 1)).astype(np.float32),
            r_f / n_safe,
            (n_safe - r_f) / n_safe,
            np.sin(ang).astype(np.float32),
            np.cos(ang).astype(np.float32),
            np.float32(1.0) / n_safe,
        ],
        axis=-1,
    )

    ev = np.concatenate(
        [
            cards,
            kind_oh,
            size_f[:, :, None],
            is_pass[:, :, None],
            opens_trick[:, :, None],
            went_out[:, :, None],
            geom,
        ],
        axis=-1,
    ).astype(np.float32, copy=False)
    ev *= valid_mask[:, :, None].astype(np.float32)
    return ev, valid_mask, rel_seat


def _compute_universal_dyn_feat_np(
    ego: np.ndarray,
    tables: Mapping[str, np.ndarray],
    active_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Compute 32-dim per-template dynamic afterstate features matching PyTorch."""
    bsz = ego.shape[0]
    if active_idx is not None:
        act_need = tables["act_need"][active_idx]
        act_size = tables["act_size"][active_idx]
        act_is_pass = tables["act_is_pass"][active_idx]
        act_family = tables["act_family"][active_idx]
        act_is_non_bomb = tables["act_is_non_bomb"][active_idx]
        act_is_non_big_bomb = tables["act_is_non_big_bomb"][active_idx]
        act_is_single_joker = tables["act_is_single_joker"][active_idx]
    else:
        act_need = tables["act_need"]
        act_size = tables["act_size"]
        act_is_pass = tables["act_is_pass"]
        act_family = tables["act_family"]
        act_is_non_bomb = tables["act_is_non_bomb"]
        act_is_non_big_bomb = tables["act_is_non_big_bomb"]
        act_is_single_joker = tables["act_is_single_joker"]

    m_act = act_need.shape[0]
    hand54 = ego[:, :54]
    hand_counts = hand54 @ tables["card_to_rank"]
    hand_size = hand54.sum(axis=1, keepdims=True)
    h_table = np.maximum(ego[:, 141:142] * np.float32(H_MAX), np.float32(1.0))
    draw_empty = (ego[:, 80:81] <= np.float32(1e-6)).astype(np.float32)

    res_counts = np.maximum(hand_counts[:, None, :] - act_need[None, :, :], np.float32(0.0))
    act_sz = act_size[None, :, None]
    cards_left = np.maximum(hand_size[:, None, :] - act_sz, np.float32(0.0))

    non_pass_mask = (~act_is_pass).astype(np.float32)[None, :, None]
    empties_hand = (
        (hand_size[:, None, :] > np.float32(0.5)).astype(np.float32)
        * (cards_left <= np.float32(0.5)).astype(np.float32)
        * non_pass_mask
    )
    triggers_dig = empties_hand * draw_empty[:, None, :]
    pts_left = (res_counts @ tables["rank_pts"])[:, :, None]

    pairs_before = (hand_counts >= 1.5).astype(np.float32).sum(axis=-1, keepdims=True)[:, None, :]
    pairs_after = (res_counts >= 1.5).astype(np.float32).sum(axis=-1, keepdims=True)
    bombs3_before = (hand_counts >= 2.5).astype(np.float32).sum(axis=-1, keepdims=True)[:, None, :]
    bombs3_after = (res_counts >= 2.5).astype(np.float32).sum(axis=-1, keepdims=True)
    bombs4_before = (hand_counts >= 3.5).astype(np.float32).sum(axis=-1, keepdims=True)[:, None, :]
    bombs4_after = (res_counts >= 3.5).astype(np.float32).sum(axis=-1, keepdims=True)

    joker_before = ((hand_counts[:, 12:13] >= 0.5) & (hand_counts[:, 13:14] >= 0.5)).astype(
        np.float32
    )[:, None, :]
    joker_after = ((res_counts[:, :, 12:13] >= 0.5) & (res_counts[:, :, 13:14] >= 0.5)).astype(
        np.float32
    )

    breaks_pair = ((pairs_before - pairs_after) > 0.5).astype(np.float32) * (
        act_family == 0
    ).astype(np.float32)[None, :, None]
    breaks_bomb3 = ((bombs3_before - bombs3_after) > 0.5).astype(np.float32) * (
        act_is_non_bomb
    ).astype(np.float32)[None, :, None]
    breaks_bomb4 = ((bombs4_before - bombs4_after) > 0.5).astype(np.float32) * (
        act_is_non_big_bomb
    ).astype(np.float32)[None, :, None]
    breaks_joker = ((joker_before - joker_after) > 0.5).astype(np.float32) * (
        act_is_single_joker
    ).astype(np.float32)[None, :, None]
    singletons_after = ((res_counts > 0.5) & (res_counts < 1.5)).astype(np.float32).sum(
        axis=-1, keepdims=True
    )

    h_b = h_table[:, None, :]
    half_h = np.maximum(np.float32(0.5) * h_b, np.float32(1.0))
    act_sz_exp = np.broadcast_to(act_sz, (bsz, m_act, 1))
    return np.concatenate(
        [
            res_counts * np.float32(0.25),
            act_sz_exp / h_b,
            cards_left / h_b,
            cards_left / np.float32(H_MAX),
            empties_hand,
            triggers_dig,
            pts_left,
            pairs_after / half_h,
            pairs_after / np.float32(13.0),
            bombs3_after / np.float32(6.0),
            bombs4_after / np.float32(6.0),
            joker_after,
            breaks_pair,
            breaks_bomb3,
            breaks_bomb4,
            breaks_joker,
            singletons_after / h_b,
            singletons_after / np.float32(15.0),
        ],
        axis=-1,
    ).astype(np.float32, copy=False)


class NumpyUniversalAgent:
    """Torch-free forward evaluator for exported ``UniversalAgent`` ``.npz`` bundles."""

    is_universal: bool = True

    def __init__(
        self, meta: Mapping[str, Any], weights: Mapping[str, np.ndarray]
    ) -> None:
        if meta.get("schema") != UNIVERSAL_SCHEMA:
            raise ValueError(
                f"unsupported universal npz schema {meta.get('schema')!r}; expected {UNIVERSAL_SCHEMA!r}"
            )
        self.meta = dict(meta)
        self.weights: dict[str, np.ndarray] = {
            k: np.ascontiguousarray(v, dtype=np.float32)
            for k, v in weights.items()
        }
        self.hidden = int(meta["hidden"])
        self.activation = str(meta.get("activation", "silu"))
        self.blocks_n = int(meta.get("blocks", 3))
        self.event_dim = int(meta.get("event_dim", 64))
        self.opp_dim = int(meta.get("opp_dim", 128))
        self.act_dim = int(meta.get("act_dim", 64))
        self.use_direct = bool(meta.get("use_direct", True))
        self.nvec = [int(v) for v in meta.get("nvec", list(UNIV_NVEC))]
        self.vf_outcome = False
        self.obs_dim = 0
        self.seq_len = 0
        self.event_len = 0

        extra = meta.get("extra")
        train_args = extra.get("args", {}) if isinstance(extra, Mapping) else {}
        if not isinstance(train_args, Mapping):
            train_args = {}
        self.reward_shaping = str(
            meta.get("reward_shaping")
            or train_args.get("reward_shaping")
            or "arcsin_nzs"
        )
        raw_wj = meta.get("win_jump", train_args.get("win_jump", 1.0))
        self.win_jump = float(raw_wj) if isinstance(raw_wj, (int, float)) else 1.0
        raw_am = meta.get("arcsin_mix", train_args.get("arcsin_mix", 0.5))
        self.arcsin_mix = float(raw_am) if isinstance(raw_am, (int, float)) else 0.5

    def forward_logits_and_value(
        self,
        ego: np.ndarray,
        opp_feats: np.ndarray,
        opp_mask: np.ndarray,
        event_records: np.ndarray,
        event_lengths: np.ndarray,
        *,
        active_tpl_idx: np.ndarray | None = None,
        compute_actor: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run exact NumPy forward pass matching ``UniversalAgent.forward_with_context``."""
        w = self.weights
        tables = _univ_actcond_tables()
        ego = np.ascontiguousarray(ego, dtype=np.float32)
        opp_feats = np.ascontiguousarray(opp_feats, dtype=np.float32)
        opp_mask = np.asarray(opp_mask, dtype=np.bool_)
        event_records = np.asarray(event_records, dtype=np.int64)
        event_lengths = np.asarray(event_lengths, dtype=np.int64)

        bsz = ego.shape[0]
        k_w = opp_feats.shape[1]

        z_init = w["z_global_init"]
        z_no_ev = w["z_no_event"]
        t_mb = event_records.shape[1]
        if t_mb > 0 and int(event_lengths.max()) > 0:
            ev_raw, valid_mask, rel_seat = _expand_events_np(event_records, event_lengths)
            ev_emb = _linear(ev_raw, w, "event_mlp.0")
            ev_emb = _silu(ev_emb)
            ev_emb = _linear(ev_emb, w, "event_mlp.2")
            ev_emb *= valid_mask[:, :, None].astype(np.float32)
            h0 = np.broadcast_to(z_init[None, :], (bsz, self.event_dim))
            h_raw = _gru_forward(ev_emb, w, "gru_global", h0=h0)
            h_seq = h_raw * valid_mask[:, :, None].astype(np.float32)
            h_cat = np.concatenate([h0[:, None, :], h_seq], axis=1)
            rows = np.arange(bsz)
            z_global = h_cat[rows, np.clip(event_lengths, 0, t_mb), :]

            t_idx = np.arange(1, t_mb + 1, dtype=np.int64)[None, None, :]
            k_vals = np.arange(1, k_w + 1, dtype=np.int64)[None, :, None]
            m_bk = valid_mask[:, None, :] & (rel_seat[:, None, :] == k_vals)
            counts_bk = m_bk.sum(axis=-1, keepdims=True)
            has_acted = counts_bk > 0
            m_f = m_bk.astype(np.float32)
            z_sum = np.matmul(m_f, h_seq)
            z_mean = z_sum / np.maximum(counts_bk, 1).astype(np.float32)
            last_pos = np.argmax(m_bk.astype(np.int64) * t_idx, axis=-1)
            z_last = np.take_along_axis(
                h_seq, last_pos[:, :, None], axis=1
            )
            no_ev = np.broadcast_to(z_no_ev[None, None, :], (bsz, k_w, self.event_dim))
            z_mean = np.where(has_acted, z_mean, no_ev).astype(np.float32, copy=False)
            z_last = np.where(has_acted, z_last, no_ev).astype(np.float32, copy=False)
            has_acted_f = has_acted.astype(np.float32)
        else:
            z_global = np.broadcast_to(z_init[None, :], (bsz, self.event_dim)).copy()
            z_last = np.broadcast_to(z_no_ev[None, None, :], (bsz, k_w, self.event_dim)).copy()
            z_mean = z_last.copy()
            has_acted_f = np.zeros((bsz, k_w, 1), dtype=np.float32)

        # 2. Seat-relative opponent ring bidirectional GRUs
        opp_in = np.concatenate([opp_feats, z_last, z_mean, has_acted_f], axis=-1)
        opp_mask_f = opp_mask[:, :k_w, None].astype(np.float32)
        opp_emb = _silu(_linear(opp_in, w, "opp_proj")) * opp_mask_f
        opp_lens = np.maximum(opp_mask[:, :k_w].sum(axis=1), 1)
        rows = np.arange(bsz)

        uf = _gru_forward(opp_emb, w, "gru_opp_fwd")
        hf_last = uf[rows, opp_lens - 1, :]

        k_idx = np.arange(k_w, dtype=np.int64)[None, :]
        rev_idx = np.maximum(opp_lens[:, None] - 1 - k_idx, 0)
        opp_emb_rev = np.take_along_axis(
            opp_emb, rev_idx[:, :, None], axis=1
        )
        ur_rev = _gru_forward(opp_emb_rev, w, "gru_opp_rev")
        ur = np.take_along_axis(ur_rev, rev_idx[:, :, None], axis=1)
        hr_first = ur[:, 0, :]

        u_local = np.concatenate([uf, ur], axis=-1) * opp_mask_f
        u_mean = u_local.sum(axis=1) / opp_lens[:, None].astype(np.float32)
        u_pool = np.concatenate([hf_last, hr_first, u_mean], axis=-1)

        # 3. Ego enrichment + residual trunk + critic
        hand54 = ego[:, :54]
        unseen54 = ego[:, 85:139]
        trunk_in = np.concatenate(
            [
                ego,
                (hand54 @ tables["card_to_rank"]) * np.float32(0.25),
                (unseen54 @ tables["card_to_rank"]) * np.float32(0.25),
                ((hand54 @ tables["card_to_nat"]) > np.float32(0.5)).astype(np.float32),
                hand54.sum(axis=1, keepdims=True) / np.float32(H_MAX),
                (ego[:, 80:81] <= np.float32(1e-6)).astype(np.float32),
                z_global,
                u_pool,
            ],
            axis=-1,
        )
        h = _activate(_linear(trunk_in, w, "trunk_in.0"), self.activation)
        for i in range(self.blocks_n):
            xn = _layer_norm(h, w, f"trunk_blocks.{i}.0")
            xn = _activate(_linear(xn, w, f"trunk_blocks.{i}.1"), self.activation)
            h = h + _linear(xn, w, f"trunk_blocks.{i}.3")
        trunk_h = _layer_norm(h, w, "trunk_norm")
        value = _linear(trunk_h, w, "critic")

        if not compute_actor:
            return np.empty((bsz, 0), dtype=np.float32), value

        # 4. Universal ActCond + direct + extra suit head
        slice_active = active_tpl_idx is not None and active_tpl_idx.size < NUM_UNIV_TEMPLATES
        act_idx = active_tpl_idx if slice_active else None
        act_static = tables["act_static"][act_idx] if slice_active else tables["act_static"]
        dyn_feat = _compute_universal_dyn_feat_np(ego, tables, active_idx=act_idx)

        st = _linear(act_static, w, "actor.static_proj")[None, :, :]
        dy = dyn_feat @ w["actor.dyn_proj.weight"].T
        h_act = _silu(st + dy)
        act_emb = _linear(h_act, w, "actor.act_out")
        gate, bias = np.split(_linear(trunk_h, w, "actor.state_film"), 2, axis=-1)
        fused = _silu(act_emb * (np.float32(1.0) + gate[:, None, :]) + bias[:, None, :])
        sub_logits = _linear(fused, w, "actor.score_out")[:, :, 0]

        if self.use_direct and "actor.direct_head.weight" in w:
            dw = w["actor.direct_head.weight"]
            db = w["actor.direct_head.bias"]
            if slice_active:
                assert act_idx is not None
                sub_logits = sub_logits + (trunk_h @ dw[act_idx].T + db[act_idx])
            else:
                sub_logits = sub_logits + (trunk_h @ dw.T + db)

        if slice_active:
            assert act_idx is not None
            tpl_logits = np.full((bsz, NUM_UNIV_TEMPLATES), np.float32(-1e8), dtype=np.float32)
            tpl_logits[:, act_idx] = sub_logits
        else:
            tpl_logits = sub_logits
        ext_logits = _linear(trunk_h, w, "actor.extra_head")
        logits = np.concatenate([tpl_logits, ext_logits], axis=-1).astype(np.float32, copy=False)
        return logits, value


# -- Policy adapter ----------------------------------------------------------


class NumpyNeuralPolicy:
    """Torch-free ``Policy`` implementation backed by :class:`NumpyAgent` or :class:`NumpyUniversalAgent`."""

    def __init__(
        self,
        agent: NumpyAgent | NumpyUniversalAgent,
        rules: Rules = DEFAULT_RULES,
        sample: bool = False,
        seed: int | None = None,
    ) -> None:
        self.agent = agent
        self.rules = rules
        self.sample = sample
        self.rng = random.Random(seed)
        self._is_universal = bool(getattr(agent, "is_universal", False))
        self._nvec = list(agent.nvec)
        self._n0 = self._nvec[0]
        self._n0_mask = (1 << self._n0) - 1
        self._obs_buf = (
            np.empty(0, dtype=np.float32)
            if self._is_universal
            else np.empty(agent.obs_dim, dtype=np.float32)
        )
        self._univ_rules_cache: dict[
            Rules, tuple[tuple[int, ...], tuple[int, ...], int, np.ndarray]
        ] = {}

    def _univ_tables_for(
        self, r: Rules
    ) -> tuple[tuple[int, ...], tuple[int, ...], int, np.ndarray]:
        cached = self._univ_rules_cache.get(r)
        if cached is None:
            l2u = local_to_univ(r)
            u2l = univ_to_local(r)
            loc_mask = (1 << len(l2u)) - 1
            active_idx = np.asarray(sorted(set(l2u)), dtype=np.int64)
            cached = (l2u, u2l, loc_mask, active_idx)
            self._univ_rules_cache[r] = cached
        return cached

    def _observation_inputs(
        self, view: View
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        encode_observation_into(view, self.rules, self._obs_buf)
        obs = self._obs_buf[None, :]
        seqs = None
        if self.agent.seq_len > 0:
            length = self.agent.seq_len
            if self.agent.seq_blind:
                tokens = np.zeros(length, dtype=np.int64)
            else:
                tokens = encode_history(view, length, self.agent.seq_order)
            seqs = np.asarray(tokens, dtype=np.int64)[None, :]
        events = event_seats = event_mask = None
        if self.agent.event_len > 0:
            ev, sv, mv = encode_events(
                view,
                self.rules,
                self.agent.event_len,
                order=self.agent.event_order,
                pass_mode=self.agent.event_pass,
                boundary_blind=self.agent.event_boundary_blind,
                went_out=self.agent.event_went_out,
                blind=self.agent.event_blind,
                noisy=self.agent.event_noisy,
            )
            events = np.asarray(ev, dtype=np.float32)[None, :]
            event_seats = np.asarray(sv, dtype=np.int64)[None, :]
            event_mask = np.asarray(mv, dtype=np.bool_)[None, :]
        return obs, seqs, events, event_seats, event_mask

    def _sample_categorical(self, logits: np.ndarray) -> int:
        probs = _softmax(logits, axis=-1)
        roll = self.rng.random()
        acc = 0.0
        for idx, p in enumerate(probs.tolist()):
            acc += p
            if roll <= acc:
                return idx
        return int(len(probs) - 1)

    def act(self, view: View) -> tuple[int, int | None]:
        if self._is_universal:
            assert isinstance(self.agent, NumpyUniversalAgent)
            r = validate_universal_view(view, self.rules)
            l2u, u2l, loc_mask, active_idx = self._univ_tables_for(r)
            m = int(view.mask) & loc_mask
            if m == 0:
                raise ValueError("NumpyNeuralPolicy was asked to act with no legal action")
            head0_mask = np.zeros(NUM_UNIV_TEMPLATES, dtype=np.bool_)
            while m:
                lsb = m & -m
                head0_mask[l2u[lsb.bit_length() - 1]] = True
                m ^= lsb
            enc = encode_universal_views((view,), fallback_rules=self.rules)
            k_w = r.num_players - 1
            logits, _ = self.agent.forward_logits_and_value(
                enc["ego"],
                enc["opp_feats"][:, :k_w],
                enc["opp_mask"][:, :k_w],
                enc["event_records"],
                enc["event_lengths"],
                active_tpl_idx=active_idx,
            )
            row = logits[0]
            head0_logits = np.where(head0_mask, row[:NUM_UNIV_TEMPLATES], np.float32(-1e8))
            if self.sample:
                u_id = self._sample_categorical(head0_logits)
                c1: int | None = self._sample_categorical(
                    row[NUM_UNIV_TEMPLATES : NUM_UNIV_TEMPLATES + SUIT_N]
                )
            else:
                u_id = int(np.argmax(head0_logits))
                c1 = int(np.argmax(row[NUM_UNIV_TEMPLATES : NUM_UNIV_TEMPLATES + SUIT_N]))
            loc_id = u2l[u_id]
            if loc_id < 0:
                raise RuntimeError(f"universal template {u_id} is not representable in {r!r}")
            return loc_id, c1

        if (view.mask & self._n0_mask) == 0:
            raise ValueError("NumpyNeuralPolicy was asked to act with no legal action")
        obs, seqs, events, event_seats, event_mask = self._observation_inputs(view)
        logits = self.agent.policy_logits(obs, seqs, events, event_seats, event_mask)[0]
        head0_mask = np.asarray(joint_mask_bits(view.mask, (self._n0,)), dtype=np.bool_)
        head0_logits = np.where(head0_mask, logits[: self._n0], np.float32(-1e8))
        if self.sample:
            c0 = self._sample_categorical(head0_logits)
            if len(self._nvec) > 1:
                c1 = self._sample_categorical(
                    logits[self._n0 : self._n0 + self._nvec[1]]
                )
            else:
                c1 = None
        else:
            c0 = int(np.argmax(head0_logits))
            if len(self._nvec) > 1:
                c1 = int(np.argmax(logits[self._n0 : self._n0 + self._nvec[1]]))
            else:
                c1 = None
        return c0, c1

    def value_and_outcome(self, view: View) -> tuple[float, float | None]:
        if self._is_universal:
            assert isinstance(self.agent, NumpyUniversalAgent)
            r = validate_universal_view(view, self.rules)
            enc = encode_universal_views((view,), fallback_rules=self.rules)
            k_w = r.num_players - 1
            _, value = self.agent.forward_logits_and_value(
                enc["ego"],
                enc["opp_feats"][:, :k_w],
                enc["opp_mask"][:, :k_w],
                enc["event_records"],
                enc["event_lengths"],
                compute_actor=False,
            )
            return float(value[0, 0]), None
        obs, seqs, events, event_seats, event_mask = self._observation_inputs(view)
        return self.agent.get_value_and_outcome(
            obs, seqs, events, event_seats, event_mask
        )

    def score_actions(
        self, view: View
    ) -> tuple[dict[int, tuple[float, float]], float, int | None]:
        """Score every legal action in ``view`` in one forward pass.

        Returns ``(action_scores, value, preferred_suit)`` where
        ``action_scores[action_id] = (logit, prob)`` over legal actions.
        """
        if self._is_universal:
            assert isinstance(self.agent, NumpyUniversalAgent)
            r = validate_universal_view(view, self.rules)
            l2u, _u2l, loc_mask, active_idx = self._univ_tables_for(r)
            m = int(view.mask) & loc_mask
            if m == 0:
                return {}, 0.0, None
            legal_local: list[int] = []
            legal_univ: list[int] = []
            while m:
                lsb = m & -m
                loc_id = lsb.bit_length() - 1
                u_id = l2u[loc_id]
                if u_id >= 0:
                    legal_local.append(loc_id)
                    legal_univ.append(u_id)
                m ^= lsb
            if not legal_local:
                return {}, 0.0, None
            enc = encode_universal_views((view,), fallback_rules=self.rules)
            k_w = r.num_players - 1
            logits, value = self.agent.forward_logits_and_value(
                enc["ego"],
                enc["opp_feats"][:, :k_w],
                enc["opp_mask"][:, :k_w],
                enc["event_records"],
                enc["event_lengths"],
                active_tpl_idx=active_idx,
            )
            row = logits[0]
            sel_logits = np.asarray([float(row[u]) for u in legal_univ], dtype=np.float64)
            shifted = sel_logits - float(np.max(sel_logits))
            ex = np.exp(shifted)
            probs = ex / float(np.sum(ex))
            scores = {
                loc_id: (float(sel_logits[i]), float(probs[i]))
                for i, loc_id in enumerate(legal_local)
            }
            pref_suit = int(np.argmax(row[NUM_UNIV_TEMPLATES : NUM_UNIV_TEMPLATES + SUIT_N]))
            return scores, float(value[0, 0]), pref_suit

        m = int(view.mask) & self._n0_mask
        if m == 0:
            return {}, 0.0, None
        legal_local = []
        while m:
            lsb = m & -m
            legal_local.append(lsb.bit_length() - 1)
            m ^= lsb
        obs, seqs, events, event_seats, event_mask = self._observation_inputs(view)
        logits_arr, val_arr = self.agent.policy_logits_and_value(
            obs, seqs, events, event_seats, event_mask
        )
        row = logits_arr[0]
        sel_logits = np.asarray([float(row[i]) for i in legal_local], dtype=np.float64)
        shifted = sel_logits - float(np.max(sel_logits))
        ex = np.exp(shifted)
        probs = ex / float(np.sum(ex))
        scores = {
            loc_id: (float(sel_logits[i]), float(probs[i]))
            for i, loc_id in enumerate(legal_local)
        }
        pref_suit = (
            int(np.argmax(row[self._n0 : self._n0 + self._nvec[1]]))
            if len(self._nvec) > 1
            else None
        )
        return scores, float(val_arr[0]), pref_suit


# -- I/O & Torch -> NPZ export ----------------------------------------------


def is_universal_npz(path: str | Path) -> bool:
    """True iff ``path`` is a torch-free ``.npz`` bundle carrying ``universal_nh_v1``."""
    p = Path(path)
    if not p.is_file() or p.suffix.lower() != ".npz":
        return False
    try:
        with np.load(p, allow_pickle=False) as archive:
            if _META_KEY not in archive.files:
                return False
            raw_meta = bytes(archive[_META_KEY].tobytes())
            meta = json.loads(raw_meta.decode("utf-8"))
        return meta.get("schema") == UNIVERSAL_SCHEMA
    except Exception:
        return False


def _quantize_int8_per_row(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row (axis 0) Int8 quantization with float16 scales."""
    f = np.asarray(arr, dtype=np.float32)
    flat = f.reshape(f.shape[0], -1)
    max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
    scale = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float16)
    scale_f32 = scale.astype(np.float32)
    q = np.clip(np.round(flat / scale_f32), -127.0, 127.0).astype(np.int8)
    return q.reshape(f.shape), scale.ravel()


def _dequantize_int8_per_row(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Restore a per-row Int8 weight tensor to contiguous float32."""
    sc = np.asarray(scale, dtype=np.float32).reshape(-1, 1)
    qf = np.asarray(q, dtype=np.float32).reshape(q.shape[0], -1)
    return np.ascontiguousarray((qf * sc).reshape(q.shape), dtype=np.float32)


def _save_npz_atomic(
    dst: Path, arrays: Mapping[str, np.ndarray], *, compressed: bool
) -> Path:
    """Write ``.npz`` atomically so in-place repacking never corrupts files."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.npz")
    try:
        if compressed:
            np.savez_compressed(tmp, **arrays)
        else:
            np.savez(tmp, **arrays)
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


def load_np_agent(
    path: str | Path,
) -> tuple[NumpyAgent | NumpyUniversalAgent, dict[str, Any]]:
    """Load a pure-NumPy ``.npz`` checkpoint saved by :func:`export_checkpoint`."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as archive:
        if _META_KEY not in archive.files:
            raise ValueError(f"invalid npz checkpoint (missing {_META_KEY!r}): {p}")
        raw_meta = bytes(archive[_META_KEY].tobytes())
        meta = json.loads(raw_meta.decode("utf-8"))
        raw_weights: dict[str, np.ndarray] = {}
        qscales: dict[str, np.ndarray] = {}
        for key in archive.files:
            if not key.startswith(_WEIGHT_PREFIX):
                continue
            name = key[len(_WEIGHT_PREFIX) :]
            if name.endswith(_QSCALE_SUFFIX):
                qscales[name[: -len(_QSCALE_SUFFIX)]] = np.asarray(
                    archive[key], dtype=np.float32
                )
            else:
                raw_weights[name] = archive[key]
        weights: dict[str, np.ndarray] = {}
        for name, arr in raw_weights.items():
            if name in qscales:
                weights[name] = _dequantize_int8_per_row(arr, qscales[name])
            else:
                weights[name] = np.asarray(arr, dtype=np.float32)
    if meta.get("schema") == UNIVERSAL_SCHEMA:
        return NumpyUniversalAgent(meta, weights), dict(meta.get("extra") or {})
    return NumpyAgent(meta, weights), dict(meta.get("extra") or {})


def quantize_npz(
    src_npz: str | Path,
    dst_npz: str | Path,
    *,
    int8: bool = True,
    compressed: bool = False,
) -> Path:
    """Repack an existing torch-free ``.npz`` checkpoint (e.g. fp16 -> Int8 per-row).

    Pure-NumPy (no PyTorch required). Safe when ``src_npz == dst_npz``.
    Setting ``compressed=False`` writes uncompressed ``ZIP_STORED`` entries so
    outer archives (Inno Setup solid LZMA2, portable ``.zip``, Linux ``.tar.gz``)
    avoid double-compression and achieve smaller installers + faster loads.
    """
    src = Path(src_npz)
    dst = Path(dst_npz)
    agent, _ = load_np_agent(src)
    meta = dict(agent.meta)
    meta["fp16"] = False
    if int8:
        meta["quant"] = "int8_row"
    else:
        meta.pop("quant", None)

    arrays: dict[str, np.ndarray] = {
        _META_KEY: np.frombuffer(
            json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8"),
            dtype=np.uint8,
        )
    }
    for key, arr in agent.weights.items():
        if int8 and arr.ndim >= 2 and arr.size >= _INT8_MIN_ELEMENTS:
            q, scale = _quantize_int8_per_row(arr)
            arrays[f"{_WEIGHT_PREFIX}{key}"] = q
            arrays[f"{_WEIGHT_PREFIX}{key}{_QSCALE_SUFFIX}"] = scale
        else:
            arrays[f"{_WEIGHT_PREFIX}{key}"] = np.asarray(arr, dtype=np.float32)

    return _save_npz_atomic(dst, arrays, compressed=compressed)


def export_checkpoint(
    src_pt: str | Path,
    dst_npz: str | Path,
    *,
    fp16: bool = False,
    int8: bool = False,
    compressed: bool = True,
) -> Path:
    """Convert a PyTorch ``.pt`` checkpoint into a torch-free ``.npz`` bundle.

    Supports both legacy ``obs_v5`` ``Agent`` checkpoints and universal
    ``(N, H)``-invariant ``UniversalAgent`` checkpoints.
    """
    if fp16 and int8:
        raise ValueError("cannot enable both fp16 and int8")
    import torch  # lazy: only needed at export time

    from .networks import load_agent
    from .universal_net import is_universal_checkpoint, load_universal_agent

    if is_universal_checkpoint(src_pt):
        u_agent, extra = load_universal_agent(src_pt, device="cpu")
        u_agent.eval()
        train_args = extra.get("args", {}) if isinstance(extra, Mapping) else {}
        if not isinstance(train_args, Mapping):
            train_args = {}
        meta: dict[str, Any] = {
            "schema": UNIVERSAL_SCHEMA,
            "format_version": NPZ_FORMAT_VERSION,
            "hidden": int(u_agent.hidden),
            "activation": str(u_agent.activation),
            "blocks": int(u_agent.blocks_n),
            "event_dim": int(u_agent.event_dim),
            "opp_dim": int(u_agent.opp_dim),
            "act_dim": int(u_agent.act_dim),
            "use_direct": bool(u_agent.use_direct),
            "allow_low_rank_direct": bool(u_agent.allow_low_rank_direct),
            "nvec": list(UNIV_NVEC),
            "reward_shaping": str(
                getattr(u_agent, "reward_shaping", None)
                or train_args.get("reward_shaping")
                or "arcsin_nzs"
            ),
            "win_jump": float(
                getattr(u_agent, "win_jump", train_args.get("win_jump", 1.0)) or 1.0
            ),
            "arcsin_mix": float(
                getattr(u_agent, "arcsin_mix", train_args.get("arcsin_mix", 0.5)) or 0.5
            ),
            "fp16": bool(fp16),
            **({"quant": "int8_row"} if int8 else {}),
        }
        if extra:
            try:
                json.dumps(extra)
                meta["extra"] = extra
            except TypeError:
                if isinstance(train_args, Mapping) and train_args:
                    meta["extra"] = {"args": dict(train_args)}
        agent_obj: Any = u_agent
    else:
        agent, extra = load_agent(src_pt, device="cpu")
        agent.eval()
        meta = {
            "format_version": NPZ_FORMAT_VERSION,
            "obs_version": OBS_VERSION,
            "obs_dim": int(agent.obs_dim),
            "nvec": [int(v) for v in agent.nvec.tolist()],
            "hidden": int(agent.hidden),
            "activation": str(agent.activation),
            "arch": str(getattr(agent, "arch", "shared")),
            "gn_groups": int(getattr(agent, "gn_groups", 8)),
            "res_expansion": float(getattr(agent, "res_expansion", 3.0)),
            "vf_nll": bool(getattr(agent, "vf_nll", False)),
            "vf_sample": bool(getattr(agent, "vf_sample", False)),
            "vf_outcome": bool(getattr(agent, "vf_outcome", False)),
            "vf_hl_gauss": bool(getattr(agent, "vf_hl_gauss", False)),
            "vf_bins": int(getattr(agent, "vf_bins", 51)),
            "vf_min": float(getattr(agent, "vf_min", -2.2)),
            "vf_max": float(getattr(agent, "vf_max", 2.2)),
            "seq_len": int(getattr(agent, "seq_len", 0)),
            "seq_emb": int(getattr(agent, "seq_emb", 16)),
            "seq_hidden": int(getattr(agent, "seq_hidden", 32)),
            "seq_blind": bool(getattr(agent, "seq_blind", False)),
            "seq_order": str(getattr(agent, "seq_order", "chrono")),
            "event_len": int(getattr(agent, "event_len", 0)),
            "event_dim": int(getattr(agent, "event_dim", EVENT_DIM)),
            "event_emb": int(getattr(agent, "event_emb", 32)),
            "event_hidden": int(getattr(agent, "event_hidden", 32)),
            "seat_emb": int(getattr(agent, "seat_emb", 16)),
            "event_blind": bool(getattr(agent, "event_blind", False)),
            "event_seat": str(getattr(agent, "event_seat", "concat")),
            "event_order": str(getattr(agent, "event_order", "chrono")),
            "event_pass": str(getattr(agent, "event_pass", "keep")),
            "event_boundary_blind": bool(getattr(agent, "event_boundary_blind", False)),
            "event_noisy": bool(getattr(agent, "event_noisy", False)),
            "event_went_out": str(getattr(agent, "event_went_out", "keep")),
            "num_players": int(getattr(agent, "num_players", 2)),
            "actcond_raw_hand_move": bool(getattr(agent, "actcond_raw_hand_move", False)),
            "reward_shaping": str(getattr(agent, "reward_shaping", "terminal") or "terminal"),
            "win_jump": float(getattr(agent, "win_jump", 0.0) or 0.0),
            "arcsin_mix": float(getattr(agent, "arcsin_mix", 0.0) or 0.0),
            "fp16": bool(fp16),
            **({"quant": "int8_row"} if int8 else {}),
        }
        if extra:
            # Keep JSON-serialisable metadata if present.
            try:
                json.dumps(extra)
                meta["extra"] = extra
            except TypeError:
                pass
        agent_obj = agent

    arrays: dict[str, np.ndarray] = {
        _META_KEY: np.frombuffer(
            json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8"),
            dtype=np.uint8,
        )
    }
    with torch.no_grad():
        for key, tensor in agent_obj.state_dict().items():
            if not isinstance(tensor, torch.Tensor):
                continue
            arr = tensor.detach().cpu().numpy()
            if arr.dtype == np.int64 and key.endswith("num_batches_tracked"):
                continue
            arr = arr.astype(np.float32, copy=False)
            if int8 and arr.ndim >= 2 and arr.size >= _INT8_MIN_ELEMENTS:
                q, scale = _quantize_int8_per_row(arr)
                arrays[f"{_WEIGHT_PREFIX}{key}"] = q
                arrays[f"{_WEIGHT_PREFIX}{key}{_QSCALE_SUFFIX}"] = scale
            elif fp16 and arr.ndim >= 2:
                arrays[f"{_WEIGHT_PREFIX}{key}"] = arr.astype(np.float16)
            else:
                arrays[f"{_WEIGHT_PREFIX}{key}"] = arr

    return _save_npz_atomic(Path(dst_npz), arrays, compressed=compressed)
