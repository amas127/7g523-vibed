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
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .actions import CATALOG, joint_mask_bits, top_rank
from .cards import CARD_ORDER, NATURAL_INDEX, POINT_VALUE, Rank
from .combos import ComboKind
from .env import OBS_VERSION, encode_observation_into
from .game import View
from .history import EVENT_DIM, encode_events, encode_history
from .rules import DEFAULT_RULES, Rules

__all__ = [
    "NPZ_FORMAT_VERSION",
    "NumpyAgent",
    "NumpyNeuralPolicy",
    "export_checkpoint",
    "load_np_agent",
]

NPZ_FORMAT_VERSION = 1
_META_KEY = "__meta__"
_WEIGHT_PREFIX = "w:"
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
) -> np.ndarray:
    """Single-layer unidirectional GRU matching ``nn.GRU(..., batch_first=True)``."""
    w_ih = weights[f"{prefix}.weight_ih_l0"]
    w_hh = weights[f"{prefix}.weight_hh_l0"]
    b_ih = weights[f"{prefix}.bias_ih_l0"]
    b_hh = weights[f"{prefix}.bias_hh_l0"]
    batch, seq_len, _ = x.shape
    hidden = w_hh.shape[1]
    h = np.zeros((batch, hidden), dtype=np.float32)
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


# -- Policy adapter ----------------------------------------------------------


class NumpyNeuralPolicy:
    """Torch-free ``Policy`` implementation backed by :class:`NumpyAgent`."""

    def __init__(
        self,
        agent: NumpyAgent,
        rules: Rules = DEFAULT_RULES,
        sample: bool = False,
        seed: int | None = None,
    ) -> None:
        self.agent = agent
        self.rules = rules
        self.sample = sample
        self.rng = random.Random(seed)
        self._nvec = list(agent.nvec)
        self._n0 = self._nvec[0]
        self._n0_mask = (1 << self._n0) - 1
        self._obs_buf = np.empty(agent.obs_dim, dtype=np.float32)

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
        if (view.mask & self._n0_mask) == 0:
            raise ValueError("NumpyNeuralPolicy was asked to act with no legal action")
        obs, seqs, events, event_seats, event_mask = self._observation_inputs(view)
        logits = self.agent.policy_logits(obs, seqs, events, event_seats, event_mask)[0]
        head0_mask = np.asarray(joint_mask_bits(view.mask, (self._n0,)), dtype=np.bool_)
        head0_logits = np.where(head0_mask, logits[: self._n0], np.float32(-1e8))
        if self.sample:
            c0 = self._sample_categorical(head0_logits)
            if len(self._nvec) > 1:
                c1: int | None = self._sample_categorical(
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
        obs, seqs, events, event_seats, event_mask = self._observation_inputs(view)
        return self.agent.get_value_and_outcome(
            obs, seqs, events, event_seats, event_mask
        )


# -- I/O & Torch -> NPZ export ----------------------------------------------


def load_np_agent(path: str | Path) -> tuple[NumpyAgent, dict[str, Any]]:
    """Load a pure-NumPy ``.npz`` checkpoint saved by :func:`export_checkpoint`."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as archive:
        if _META_KEY not in archive.files:
            raise ValueError(f"invalid npz checkpoint (missing {_META_KEY!r}): {p}")
        raw_meta = bytes(archive[_META_KEY].tobytes())
        meta = json.loads(raw_meta.decode("utf-8"))
        weights: dict[str, np.ndarray] = {}
        for key in archive.files:
            if key.startswith(_WEIGHT_PREFIX):
                weights[key[len(_WEIGHT_PREFIX) :]] = np.asarray(
                    archive[key], dtype=np.float32
                )
    return NumpyAgent(meta, weights), dict(meta.get("extra") or {})


def export_checkpoint(
    src_pt: str | Path,
    dst_npz: str | Path,
    *,
    fp16: bool = False,
) -> Path:
    """Convert a PyTorch ``.pt`` checkpoint into a torch-free ``.npz`` bundle.

    Requires ``torch`` only at export time; the produced ``.npz`` loads via
    :func:`load_np_agent` with only ``numpy``.  When ``fp16=True``, 2-D weight
    matrices are stored in float16 (halving file size) while 1-D biases and
    normalization buffers stay float32 for numerical stability.
    """
    import torch  # lazy: only needed at export time

    from .networks import load_agent

    agent, extra = load_agent(src_pt, device="cpu")
    agent.eval()
    meta: dict[str, Any] = {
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
    }
    if extra:
        # Keep JSON-serialisable metadata if present.
        try:
            json.dumps(extra)
            meta["extra"] = extra
        except TypeError:
            pass

    arrays: dict[str, np.ndarray] = {
        _META_KEY: np.frombuffer(
            json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8"),
            dtype=np.uint8,
        )
    }
    with torch.no_grad():
        for key, tensor in agent.state_dict().items():
            if not isinstance(tensor, torch.Tensor):
                continue
            arr = tensor.detach().cpu().numpy()
            if arr.dtype == np.int64 and key.endswith("num_batches_tracked"):
                continue
            arr = arr.astype(np.float32, copy=False)
            if fp16 and arr.ndim >= 2:
                arr = arr.astype(np.float16)
            arrays[f"{_WEIGHT_PREFIX}{key}"] = arr

    out = Path(dst_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return out
