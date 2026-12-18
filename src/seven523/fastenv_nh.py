"""C99-accelerated (and Python-fallback) multi-(N, H) vectorized environments.

Loads ``_fastcore_nh.so`` (auto-compiling from ``_fastcore_nh.c`` when needed)
and exposes :class:`FastUniversalCVecEnv`, plus :class:`_UniversalPyVecEnv` as
the reference Python fallback.
"""
from __future__ import annotations

import ctypes
import random
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .actions import top_rank
from .cards import NUM_CARDS
from .combos import FAMILY, TIER, ComboKind
from .networks import NeuralPolicy
from .policies import (
    EpisodeMixturePolicy,
    MixturePolicy,
    Policy,
    RandomBot,
)
from .rules import Rules
from .universal import (
    EGO_DIM,
    K_MAX,
    N_MAX,
    NUM_UNIV_TEMPLATES,
    OPP_FEAT_DIM,
    T_MAX,
    UNIVERSAL_CATALOG,
    UniversalPfspTracker,
    all_valid_nh_tables,
    rules_for_table,
    stratified_nh_weights,
)

__all__ = [
    "FastUniversalCVecEnv",
    "nh_c_available",
]

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "_fastcore_nh.c"
_LIB_PATH = _DIR / "_fastcore_nh.so"

_KIND_CODE: dict[ComboKind | None, int] = {
    ComboKind.SINGLE: 0,
    ComboKind.PAIR: 1,
    ComboKind.STRAIGHT: 2,
    ComboKind.CONSECUTIVE_PAIRS: 3,
    ComboKind.SMALL_BOMB: 4,
    ComboKind.BIG_BOMB: 5,
    None: 6,
}

_NH_LIB: ctypes.CDLL | None = None
_NH_LIB_TRIED = False


def _load_nh_lib() -> ctypes.CDLL | None:
    global _NH_LIB, _NH_LIB_TRIED
    if _NH_LIB_TRIED:
        return _NH_LIB
    _NH_LIB_TRIED = True
    if not _SRC.is_file():
        return None
    need_build = not _LIB_PATH.is_file() or (_SRC.stat().st_mtime > _LIB_PATH.stat().st_mtime)
    if need_build:
        compiler = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if compiler is None:
            return None
        try:
            subprocess.run(
                [compiler, "-O3", "-shared", "-fPIC", str(_SRC), "-o", str(_LIB_PATH), "-lm"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            return None
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
    except OSError:
        return None

    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_vp = ctypes.c_void_p

    lib.nh_init_tables.argtypes = [c_u8_p, c_i8_p, c_u8_p, c_u8_p, c_i8_p, c_u8_p, c_u8_p, c_u8_p]
    lib.nh_init_tables.restype = None

    lib.nh_vec_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_double]
    lib.nh_vec_create.restype = c_vp
    lib.nh_vec_set_arcsin_mix.argtypes = [c_vp, ctypes.c_double]
    lib.nh_vec_set_arcsin_mix.restype = None
    lib.nh_vec_free.argtypes = [c_vp]
    lib.nh_vec_free.restype = None

    lib.nh_vec_configure_env.argtypes = [
        c_vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.nh_vec_configure_env.restype = None
    lib.nh_vec_deal_env.argtypes = [c_vp, ctypes.c_int]
    lib.nh_vec_deal_env.restype = None
    lib.nh_vec_load_deck.argtypes = [
        c_vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u8_p
    ]
    lib.nh_vec_load_deck.restype = None

    lib.nh_vec_step_learner.argtypes = [c_vp, c_i32_p, c_i32_p]
    lib.nh_vec_step_learner.restype = None

    lib.nh_vec_advance_and_gather_opponents.argtypes = [
        c_vp, c_i32_p, c_i32_p, c_i32_p, c_f32_p, c_f32_p, c_u8_p, c_i64_p, c_i64_p, ctypes.c_int, c_f32_p
    ]
    lib.nh_vec_advance_and_gather_opponents.restype = ctypes.c_int

    lib.nh_vec_apply_opponent_actions.argtypes = [c_vp, ctypes.c_int, c_i32_p, c_i32_p, c_i32_p]
    lib.nh_vec_apply_opponent_actions.restype = None

    lib.nh_vec_check_done_and_scores.argtypes = [
        c_vp, c_u8_p, c_i32_p, c_i32_p, c_f32_p, c_f64_p, c_i64_p, c_f64_p
    ]
    lib.nh_vec_check_done_and_scores.restype = None

    lib.nh_vec_publish_learner.argtypes = [
        c_vp, c_f32_p, c_f32_p, c_u8_p, c_i64_p, c_i64_p, ctypes.c_int, c_f32_p, c_i8_p, c_f32_p, c_f32_p
    ]
    lib.nh_vec_publish_learner.restype = None

    lib.nh_vec_reset_cursors_for_pid.argtypes = [c_vp, c_i32_p, ctypes.c_int]
    lib.nh_vec_reset_cursors_for_pid.restype = None

    lib.nh_vec_async_step_and_gather.argtypes = [
        c_vp, c_i32_p, c_u8_p, c_u8_p, c_i32_p, ctypes.POINTER(ctypes.c_int),
        c_i32_p, c_i32_p, c_i32_p, c_u8_p,
        c_f32_p, c_f32_p, c_u8_p, c_i64_p, c_i64_p, ctypes.c_int, c_f32_p,
        c_i8_p, c_f32_p, c_f32_p,
    ]
    lib.nh_vec_async_step_and_gather.restype = ctypes.c_int

    lib.nh_vec_apply_seat_actions.argtypes = [
        c_vp, ctypes.c_int, c_i32_p, c_u8_p, c_i32_p, c_i32_p
    ]
    lib.nh_vec_apply_seat_actions.restype = None

    lib.nh_vec_get_env_full_events.argtypes = [
        c_vp, ctypes.c_int, c_i64_p, c_i64_p, ctypes.c_int
    ]
    lib.nh_vec_get_env_full_events.restype = None

    # Initialize static 318-template tables
    m = NUM_UNIV_TEMPLATES
    kind = np.zeros(m, dtype=np.uint8)
    family = np.full(m, -1, dtype=np.int8)
    tier = np.zeros(m, dtype=np.uint8)
    size = np.zeros(m, dtype=np.uint8)
    top_r = np.full(m, -1, dtype=np.int8)
    n_req = np.zeros(m, dtype=np.uint8)
    req_ranks = np.zeros((m, 13), dtype=np.uint8)
    req_counts = np.zeros((m, 13), dtype=np.uint8)
    for i, action in enumerate(UNIVERSAL_CATALOG):
        k = action.kind
        kind[i] = _KIND_CODE[k]
        if k is None:
            continue
        family[i] = FAMILY.get(k, -1)
        tier[i] = TIER[k]
        needs = action.need
        n_req[i] = len(needs)
        tot = 0
        for j, (r, c) in enumerate(needs):
            req_ranks[i, j] = int(r)
            req_counts[i, j] = int(c)
            tot += int(c)
        size[i] = tot
        tr = top_rank(action)
        top_r[i] = int(tr) if tr is not None else max(int(r) for r in action.ranks)

    lib.nh_init_tables(
        kind.ctypes.data_as(c_u8_p),
        family.ctypes.data_as(c_i8_p),
        tier.ctypes.data_as(c_u8_p),
        size.ctypes.data_as(c_u8_p),
        top_r.ctypes.data_as(c_i8_p),
        n_req.ctypes.data_as(c_u8_p),
        req_ranks.ctypes.data_as(c_u8_p),
        req_counts.ctypes.data_as(c_u8_p),
    )
    _NH_LIB = lib
    return _NH_LIB


def nh_c_available() -> bool:
    """True if ``_fastcore_nh.so`` loads cleanly."""
    return _load_nh_lib() is not None


class FastUniversalCVecEnv:
    """C99-accelerated multi-(N, H) vectorized environment with zero-turn deal guard."""

    def __init__(
        self,
        num_envs: int,
        *,
        tables: Sequence[tuple[int, int]] | None = None,
        learner: int = 0,
        seed: int = 1,
        win_jump: float = 1.0,
        arcsin_mix: float = 0.0,
        opponent_slots: Sequence[Sequence[Policy]] | None = None,
        pfsp: UniversalPfspTracker | None = None,
        ev_stride: int | None = None,
    ) -> None:
        lib = _load_nh_lib()
        if lib is None:
            raise RuntimeError("failed to compile/load _fastcore_nh.so")
        self._lib = lib
        self.num_envs = int(num_envs)
        self.learner = int(learner)
        self.win_jump = float(win_jump)
        self.arcsin_mix = float(arcsin_mix)
        self.tables = tuple(tables) if tables is not None else all_valid_nh_tables()
        self.table_rules: dict[tuple[int, int], Rules] = {
            (n, h): rules_for_table(n, h) for n, h in self.tables
        }
        max_n = max(n for n, _ in self.tables)
        self.ev_stride = (
            int(ev_stride) if ev_stride is not None else min(T_MAX, NUM_CARDS * max_n)
        )
        self.max_opps = max_n - 1
        self._ro_bufs: dict[int, dict[str, np.ndarray]] = {}
        self._prev_max_t: int = self.ev_stride
        from .universal import local_to_univ

        reachable: set[int] = set()
        for r in self.table_rules.values():
            reachable.update(local_to_univ(r))
        self.active_tpl_idx_np = np.array(sorted(reachable), dtype=np.int64)
        self._table_weights = stratified_nh_weights(self.tables)
        self._rng = np.random.default_rng(seed)
        self.pfsp = pfsp
        self._latest_policy: NeuralPolicy | None = None

        # 9 opponent policy slots per env (seats 1..9 relative; seat 0 is learner)
        if opponent_slots is None:
            self._opp_slots: list[list[Policy]] = [
                [RandomBot(random.Random(seed + i * 31 + k)) for k in range(K_MAX)]
                for i in range(self.num_envs)
            ]
        else:
            if len(opponent_slots) != self.num_envs:
                raise ValueError("opponent_slots length must match num_envs")
            self._opp_slots = [list(row) for row in opponent_slots]

        self._handle = lib.nh_vec_create(self.num_envs, self.learner, int(seed), self.win_jump)
        lib.nh_vec_set_arcsin_mix(self._handle, self.arcsin_mix)
        self._env_nh: list[tuple[int, int]] = [(2, 7)] * self.num_envs
        self._active_member_ids: list[list[str | None]] = [
            [None] * K_MAX for _ in range(self.num_envs)
        ]

        # Opponent policy ID mapping: 0 = RandomBot, 1..P = NeuralPolicy
        self._opp_pid_grid = np.zeros((self.num_envs, N_MAX), dtype=np.int32)
        self._pid_to_policy: dict[int, NeuralPolicy] = {}

        # Pre-allocated C communication buffers
        n_e = self.num_envs
        self._ego = np.empty((n_e, EGO_DIM), dtype=np.float32)
        self._opp_feats = np.empty((n_e, K_MAX, OPP_FEAT_DIM), dtype=np.float32)
        self._opp_mask = np.empty((n_e, K_MAX), dtype=np.uint8)
        self._ev_records = np.zeros((n_e, self.ev_stride, 2), dtype=np.int64)
        self._ev_lens = np.empty((n_e,), dtype=np.int64)
        self._univ_mask = np.empty((n_e, NUM_UNIV_TEMPLATES + 4), dtype=np.float32)
        self._card_loc = np.empty((n_e, NUM_CARDS), dtype=np.int8)
        self._opp_hidden_pts = np.empty((n_e, K_MAX), dtype=np.float32)
        self._stock_pts = np.empty((n_e,), dtype=np.float32)

        # Opponent scratch buffers
        self._g_env_ids = np.empty((n_e,), dtype=np.int32)
        self._g_pol_ids = np.empty((n_e,), dtype=np.int32)
        self._g_ego = np.empty((n_e, EGO_DIM), dtype=np.float32)
        self._g_opp_f = np.empty((n_e, K_MAX, OPP_FEAT_DIM), dtype=np.float32)
        self._g_opp_m = np.empty((n_e, K_MAX), dtype=np.uint8)
        self._g_ev_r = np.zeros((n_e, self.ev_stride, 2), dtype=np.int64)
        self._g_ev_l = np.empty((n_e,), dtype=np.int64)
        self._g_mask = np.empty((n_e, NUM_UNIV_TEMPLATES + 4), dtype=np.float32)

        # Done / score scratch
        self._dones = np.empty((n_e,), dtype=np.uint8)
        self._ns = np.empty((n_e,), dtype=np.int32)
        self._scores10 = np.empty((n_e, N_MAX), dtype=np.int32)
        self._rewards = np.empty((n_e,), dtype=np.float32)
        self._ep_returns = np.empty((n_e,), dtype=np.float64)
        self._ep_lengths = np.empty((n_e,), dtype=np.int64)
        self._rank_outcomes = np.empty((n_e,), dtype=np.float64)

        self._rebuild_policy_ids()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.nh_vec_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def set_latest_policy(self, latest_pol: NeuralPolicy | None) -> None:
        self._latest_policy = latest_pol
        self._rebuild_policy_ids()

    def _rebuild_policy_ids(self) -> None:
        """Map active opponent policies to integer IDs (0=Random, 1=learner, 2..P=opponents)."""
        self._pid_to_policy.clear()
        by_obj: dict[int, int] = {}
        next_pid = 2
        if self._latest_policy is not None:
            by_obj[id(self._latest_policy)] = next_pid
            self._pid_to_policy[next_pid] = self._latest_policy
            next_pid += 1
        self._opp_pid_grid.fill(0)
        for i in range(self.num_envs):
            n_cur = self._env_nh[i][0]
            self._opp_pid_grid[i, self.learner] = 1
            for k in range(K_MAX):
                seat = (self.learner + 1 + k) % max(n_cur, 2)
                if k >= n_cur - 1:
                    self._active_member_ids[i][k] = None
                    continue
                pol = self._opp_slots[i][k]
                resolved: Policy = pol
                if isinstance(pol, EpisodeMixturePolicy):
                    resolved = pol._current if pol._current is not None else pol.members[0][1]
                    self._active_member_ids[i][k] = pol.current_id
                elif isinstance(pol, MixturePolicy):
                    resolved = pol.members[0][1]
                    self._active_member_ids[i][k] = None
                else:
                    self._active_member_ids[i][k] = None
                if isinstance(resolved, NeuralPolicy):
                    oid = id(resolved)
                    pid = by_obj.get(oid)
                    if pid is None:
                        pid = next_pid
                        next_pid += 1
                        by_obj[oid] = pid
                        self._pid_to_policy[pid] = resolved
                    self._opp_pid_grid[i, seat] = pid
                else:
                    self._opp_pid_grid[i, seat] = 0

    def _configure_and_deal(self, env_idx: int) -> None:
        t_idx = int(self._rng.choice(len(self.tables), p=self._table_weights))
        n, h = self.tables[t_idx]
        r = self.table_rules[(n, h)]
        self._env_nh[env_idx] = (n, h)
        self._lib.nh_vec_configure_env(
            self._handle, env_idx, n, h, r.straight_max, r.consecutive_pairs_max
        )
        for k, pol in enumerate(self._opp_slots[env_idx]):
            if k < n - 1:
                if isinstance(pol, EpisodeMixturePolicy):
                    pol.start_episode()
            else:
                if isinstance(pol, EpisodeMixturePolicy):
                    pol.current_id = None
                    pol.finished_id = None
                    pol._current = None
        self._lib.nh_vec_deal_env(self._handle, env_idx)

    def _advance_opponents(self) -> None:
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        pid_ptr = self._opp_pid_grid.ctypes.data_as(c_i32_p)

        while True:
            cnt = self._lib.nh_vec_advance_and_gather_opponents(
                self._handle,
                pid_ptr,
                self._g_env_ids.ctypes.data_as(c_i32_p),
                self._g_pol_ids.ctypes.data_as(c_i32_p),
                self._g_ego.ctypes.data_as(c_f32_p),
                self._g_opp_f.ctypes.data_as(c_f32_p),
                self._g_opp_m.ctypes.data_as(c_u8_p),
                self._g_ev_r.ctypes.data_as(c_i64_p),
                self._g_ev_l.ctypes.data_as(c_i64_p),
                self.ev_stride,
                self._g_mask.ctypes.data_as(c_f32_p),
            )
            if cnt == 0:
                break

            # Group by policy_id for batched GPU inference
            tpl_out = np.empty((cnt,), dtype=np.int32)
            suit_out = np.empty((cnt,), dtype=np.int32)
            pol_ids = self._g_pol_ids[:cnt]
            for pid in np.unique(pol_ids):
                idx = np.flatnonzero(pol_ids == pid)
                npol = self._pid_to_policy[int(pid)]
                dev = npol.device
                max_t = max(1, int(self._g_ev_l[idx].max()))
                with torch.inference_mode():
                    ego_t = torch.from_numpy(self._g_ego[idx]).to(dev)
                    oppf_t = torch.from_numpy(self._g_opp_f[idx]).to(dev)
                    oppm_t = torch.from_numpy(self._g_opp_m[idx].astype(bool)).to(dev)
                    evr_t = torch.from_numpy(self._g_ev_r[idx, :max_t]).to(dev)
                    evl_t = torch.from_numpy(self._g_ev_l[idx]).to(dev)
                    logits = npol.agent.policy_logits(ego_t, oppf_t, oppm_t, evr_t, evl_t)
                    mask_t = torch.from_numpy(self._g_mask[idx, :NUM_UNIV_TEMPLATES] > 0.5).to(dev)
                    h0 = logits[:, :NUM_UNIV_TEMPLATES].masked_fill(~mask_t, -1e8)
                    h1 = logits[:, NUM_UNIV_TEMPLATES:]
                    if npol.sample:
                        u = torch.multinomial(torch.softmax(h0, dim=1), 1).squeeze(1)
                        s = torch.multinomial(torch.softmax(h1, dim=1), 1).squeeze(1)
                    else:
                        u = h0.argmax(dim=1)
                        s = h1.argmax(dim=1)
                tpl_out[idx] = u.cpu().numpy().astype(np.int32)
                suit_out[idx] = s.cpu().numpy().astype(np.int32)

            self._lib.nh_vec_apply_opponent_actions(
                self._handle,
                cnt,
                self._g_env_ids.ctypes.data_as(c_i32_p),
                tpl_out.ctypes.data_as(c_i32_p),
                suit_out.ctypes.data_as(c_i32_p),
            )

    def _resolve_zero_turn_dones(self) -> None:
        """Loop until every env is at a live learner decision (eliminates N*H=54 Turn-1 digs)."""
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        while True:
            self._advance_opponents()
            self._lib.nh_vec_check_done_and_scores(
                self._handle,
                self._dones.ctypes.data_as(c_u8_p),
                self._ns.ctypes.data_as(c_i32_p),
                self._scores10.ctypes.data_as(c_i32_p),
                self._rewards.ctypes.data_as(c_f32_p),
                self._ep_returns.ctypes.data_as(c_f64_p),
                self._ep_lengths.ctypes.data_as(c_i64_p),
                self._rank_outcomes.ctypes.data_as(c_f64_p),
            )
            done_ids = np.flatnonzero(self._dones)
            if len(done_ids) == 0:
                break
            for idx in done_ids:
                self._configure_and_deal(int(idx))
            self._rebuild_policy_ids()

    def _publish(self) -> dict[str, np.ndarray]:
        self._lib.nh_vec_publish_learner(
            self._handle,
            self._ego.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._opp_feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._opp_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._ev_records.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self._ev_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self.ev_stride,
            self._univ_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._card_loc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self._opp_hidden_pts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._stock_pts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        max_t = max(1, int(self._ev_lens.max()))
        return {
            "ego": self._ego.copy(),
            "opp_feats": self._opp_feats.copy(),
            "opp_mask": self._opp_mask.astype(bool, copy=True),
            "event_records": self._ev_records[:, :max_t].copy(),
            "event_lengths": self._ev_lens.copy(),
            "action_mask": self._univ_mask.copy(),
            "card_loc": self._card_loc.copy(),
            "opp_hidden_pts": self._opp_hidden_pts.copy(),
            "stock_pts": self._stock_pts.copy(),
        }

    def reset(self) -> dict[str, np.ndarray]:
        for i in range(self.num_envs):
            self._configure_and_deal(i)
        self._rebuild_policy_ids()
        self._resolve_zero_turn_dones()
        return self._publish()

    def refresh_opponents(self, opponent_slots: Sequence[Sequence[Policy]]) -> None:
        self._opp_slots = [list(row) for row in opponent_slots]
        self._rebuild_policy_ids()

    def step(
        self, actions: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, list[dict[str, Any]]]:
        tpl = np.ascontiguousarray(actions[:, 0], dtype=np.int32)
        suit = np.ascontiguousarray(actions[:, 1], dtype=np.int32)
        self._lib.nh_vec_step_learner(
            self._handle,
            tpl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            suit.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        self._advance_opponents()
        self._lib.nh_vec_check_done_and_scores(
            self._handle,
            self._dones.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._ns.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._scores10.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._ep_returns.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._ep_lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            self._rank_outcomes.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )

        rewards = self._rewards.copy()
        dones = self._dones.astype(bool, copy=True)
        finished_infos: list[dict[str, Any]] = []
        done_ids = np.flatnonzero(dones)
        if len(done_ids) > 0:
            for idx in done_ids:
                i = int(idx)
                n_done = int(self._ns[i])
                scores_done = self._scores10[i, :n_done].tolist()
                if self.pfsp is not None:
                    w = 1.0 / float(max(1, n_done - 1))
                    s0 = int(scores_done[self.learner])
                    for k in range(n_done - 1):
                        mid = self._active_member_ids[i][k]
                        if mid is not None:
                            opp_seat = (self.learner + 1 + k) % n_done
                            self.pfsp.record_pairwise(
                                mid, s0, int(scores_done[opp_seat]), weight=w
                            )
                finished_infos.append(
                    {
                        "env_idx": i,
                        "n": n_done,
                        "h": self._env_nh[i][1],
                        "ep_return": float(self._ep_returns[i]),
                        "ep_length": int(self._ep_lengths[i]),
                        "outcome": float(self._rank_outcomes[i]),
                    }
                )
                self._configure_and_deal(i)
            self._rebuild_policy_ids()
            self._resolve_zero_turn_dones()

        obs_dict = self._publish()
        return obs_dict, rewards, dones, finished_infos


    def reset_pid_cursors(self, target_pid: int, cache: Any | None = None) -> None:
        """Reset C event cursors and GPU ``UniversalEventCache`` for slots using ``target_pid``."""
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        self._lib.nh_vec_reset_cursors_for_pid(
            self._handle,
            self._opp_pid_grid.ctypes.data_as(c_i32_p),
            int(target_pid),
        )
        if cache is not None:
            mask = (self._opp_pid_grid == int(target_pid)).reshape(-1)
            slot_ids = np.flatnonzero(mask)
            if len(slot_ids) > 0:
                cache.reset_slots(torch.from_numpy(slot_ids).to(cache.device))

    def reset_policy_cursors(self, policy: NeuralPolicy, cache: Any | None = None) -> None:
        """Reset C event cursors and GPU cache for all slots currently using ``policy``."""
        for pid_k, npol in list(self._pid_to_policy.items()):
            if npol is policy:
                self.reset_pid_cursors(pid_k, cache=cache)

    def _get_rollout_buffers(self, num_steps: int) -> dict[str, np.ndarray]:
        n_s = int(num_steps)
        buf = self._ro_bufs.get(n_s)
        if buf is None:
            n_e = self.num_envs
            k_w = self.max_opps
            buf = {
                "st_ego": np.empty((n_s, n_e, EGO_DIM), dtype=np.float32),
                "st_oppf": np.empty((n_s, n_e, k_w, OPP_FEAT_DIM), dtype=np.float32),
                "st_oppm": np.empty((n_s, n_e, k_w), dtype=bool),
                "st_ev_r": np.zeros((n_s, n_e, self.ev_stride, 2), dtype=np.int64),
                "st_ev_l": np.zeros((n_s, n_e), dtype=np.int64),
                "st_actions": np.empty((n_s, n_e, 2), dtype=np.int64),
                "st_logprobs": np.empty((n_s, n_e), dtype=np.float32),
                "st_rewards": np.zeros((n_s, n_e), dtype=np.float32),
                "st_dones": np.zeros((n_s, n_e), dtype=np.float32),
                "st_values": np.empty((n_s, n_e), dtype=np.float32),
                "st_masks": np.empty((n_s, n_e, NUM_UNIV_TEMPLATES + 4), dtype=bool),
                "st_cloc": np.empty((n_s, n_e, NUM_CARDS), dtype=np.int8),
                "st_opts": np.empty((n_s, n_e, K_MAX), dtype=np.float32),
                "st_spts": np.empty((n_s, n_e), dtype=np.float32),
                "tmp_full_ev": np.zeros((self.ev_stride, 2), dtype=np.int64),
            }
            self._ro_bufs[n_s] = buf
            self._prev_max_t = self.ev_stride
        else:
            buf["st_rewards"].fill(0.0)
            buf["st_dones"].fill(0.0)
            buf["st_ev_l"].fill(0)
            if self._prev_max_t > 0:
                buf["st_ev_r"][:, :, : self._prev_max_t].fill(0)
        return buf

    def collect_rollout(
        self,
        agent: Any,
        num_steps: int,
        device: torch.device,
        *,
        cache: Any,
        next_done: torch.Tensor,
        amp: bool = True,
        mask_inert_suit: bool = True,
    ) -> dict[str, Any]:
        """Async multi-seat rollout with incremental event cache & ``UniversalPolicyBank``."""
        from .universal_net import UniversalPolicyBank, exact_universal_suit_active

        n_e = self.num_envs
        n_s = int(num_steps)
        k_w = self.max_opps
        use_amp = bool(amp and device.type == "cuda")
        active_tpl_t = torch.from_numpy(self.active_tpl_idx_np).to(device)

        # Reset learner + latest_pol cursors/cache so updated weights see exact prefixes
        self.reset_pid_cursors(1, cache=cache)

        # Build stacked homogeneous policy bank (index 0 = learner/latest)
        def _build_bank() -> tuple[Any, np.ndarray, np.ndarray, set[int]]:
            max_pid = max([1] + list(self._pid_to_policy.keys()))
            p2b = np.full((max_pid + 1,), -1, dtype=np.int64)
            p_greedy = np.zeros((max_pid + 1,), dtype=bool)
            p2b[1] = 0
            models = [agent]
            for pid_k, npol in self._pid_to_policy.items():
                if pid_k == 1:
                    continue
                p_greedy[pid_k] = not bool(npol.sample)
                if npol.device == device and UniversalPolicyBank.is_compatible(agent, npol.agent):
                    p2b[pid_k] = len(models)
                    models.append(npol.agent)
            return (
                UniversalPolicyBank(models, device=device, amp=use_amp),
                p2b,
                p_greedy,
                set(self._pid_to_policy.keys()),
            )

        bank, pid_to_bank, pid_is_greedy, known_pids = _build_bank()

        rb = self._get_rollout_buffers(n_s)
        st_ego = rb["st_ego"]
        st_oppf = rb["st_oppf"]
        st_oppm = rb["st_oppm"]
        st_ev_r = rb["st_ev_r"]
        st_ev_l = rb["st_ev_l"]
        st_actions = rb["st_actions"]
        st_logprobs = rb["st_logprobs"]
        st_rewards = rb["st_rewards"]
        st_dones = rb["st_dones"]
        st_values = rb["st_values"]
        st_masks = rb["st_masks"]
        st_cloc = rb["st_cloc"]
        st_opts = rb["st_opts"]
        st_spts = rb["st_spts"]
        tmp_full_ev = rb["tmp_full_ev"]

        # Async per-env state machine
        env_active = np.ones((n_e,), dtype=np.uint8)
        need_learner_act = np.ones((n_e,), dtype=np.uint8)
        step_ptr = np.zeros((n_e,), dtype=np.int32)
        pending_step = np.full((n_e,), -1, dtype=np.int32)
        prev_done = next_done.detach().cpu().numpy().astype(np.float32, copy=True)

        # Scratch C gather buffers
        g_done_envs = np.empty((n_e,), dtype=np.int32)
        g_n_done = ctypes.c_int(0)
        g_seats = np.empty((n_e,), dtype=np.int32)
        g_is_learner = np.empty((n_e,), dtype=np.uint8)
        tmp_full_len = ctypes.c_int64(0)
        max_t_rollout = 1

        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_f64_p = ctypes.POINTER(ctypes.c_double)

        finished_infos: list[dict[str, Any]] = []

        while env_active.any():
            if set(self._pid_to_policy.keys()) != known_pids:
                bank, pid_to_bank, pid_is_greedy, known_pids = _build_bank()
            cnt = self._lib.nh_vec_async_step_and_gather(
                self._handle,
                self._opp_pid_grid.ctypes.data_as(c_i32_p),
                env_active.ctypes.data_as(c_u8_p),
                need_learner_act.ctypes.data_as(c_u8_p),
                g_done_envs.ctypes.data_as(c_i32_p),
                ctypes.byref(g_n_done),
                self._g_env_ids.ctypes.data_as(c_i32_p),
                g_seats.ctypes.data_as(c_i32_p),
                self._g_pol_ids.ctypes.data_as(c_i32_p),
                g_is_learner.ctypes.data_as(c_u8_p),
                self._g_ego.ctypes.data_as(c_f32_p),
                self._g_opp_f.ctypes.data_as(c_f32_p),
                self._g_opp_m.ctypes.data_as(c_u8_p),
                self._g_ev_r.ctypes.data_as(c_i64_p),
                self._g_ev_l.ctypes.data_as(c_i64_p),
                self.ev_stride,
                self._g_mask.ctypes.data_as(c_f32_p),
                self._card_loc.ctypes.data_as(c_i8_p),
                self._opp_hidden_pts.ctypes.data_as(c_f32_p),
                self._stock_pts.ctypes.data_as(c_f32_p),
            )

            nd = g_n_done.value
            if nd > 0:
                self._lib.nh_vec_check_done_and_scores(
                    self._handle,
                    self._dones.ctypes.data_as(c_u8_p),
                    self._ns.ctypes.data_as(c_i32_p),
                    self._scores10.ctypes.data_as(c_i32_p),
                    self._rewards.ctypes.data_as(c_f32_p),
                    self._ep_returns.ctypes.data_as(c_f64_p),
                    self._ep_lengths.ctypes.data_as(c_i64_p),
                    self._rank_outcomes.ctypes.data_as(c_f64_p),
                )
                for idx in range(nd):
                    i = int(g_done_envs[idx])
                    ps = int(pending_step[i])
                    if ps >= 0:
                        st_rewards[ps, i] = float(self._rewards[i])
                        prev_done[i] = 1.0
                        pending_step[i] = -1
                        n_done = int(self._ns[i])
                        scores_done = self._scores10[i, :n_done].tolist()
                        if self.pfsp is not None:
                            w = 1.0 / float(max(1, n_done - 1))
                            s0 = int(scores_done[self.learner])
                            for k in range(n_done - 1):
                                mid = self._active_member_ids[i][k]
                                if mid is not None:
                                    opp_seat = (self.learner + 1 + k) % n_done
                                    self.pfsp.record_pairwise(
                                        mid, s0, int(scores_done[opp_seat]), weight=w
                                    )
                        finished_infos.append(
                            {
                                "env_idx": i,
                                "n": n_done,
                                "h": self._env_nh[i][1],
                                "ep_return": float(self._ep_returns[i]),
                                "ep_length": int(self._ep_lengths[i]),
                                "outcome": float(self._rank_outcomes[i]),
                            }
                        )
                    cache.reset_env(i)
                    self._configure_and_deal(i)
                self._rebuild_policy_ids()

            if cnt == 0:
                continue

            pol_ids = self._g_pol_ids[:cnt]
            env_ids = self._g_env_ids[:cnt]
            seats = g_seats[:cnt]
            is_l = g_is_learner[:cnt]

            max_d = int(self._g_ev_l[:cnt].max())
            slot_ids_t = torch.from_numpy(
                env_ids.astype(np.int64) * N_MAX + seats.astype(np.int64)
            ).to(device)
            ego_t = torch.from_numpy(self._g_ego[:cnt]).to(device)
            oppf_t = torch.from_numpy(self._g_opp_f[:cnt, :k_w]).to(device)
            oppm_t = torch.from_numpy(self._g_opp_m[:cnt, :k_w].astype(bool)).to(device)
            evr_t = torch.from_numpy(self._g_ev_r[:cnt, : max(1, max_d)]).to(device)
            evl_t = torch.from_numpy(self._g_ev_l[:cnt]).to(device)
            mask_t = torch.from_numpy(self._g_mask[:cnt, :NUM_UNIV_TEMPLATES] > 0.5).to(device)

            b_idx = pid_to_bank[pol_ids]
            with torch.inference_mode():
                if np.all(b_idx >= 0):
                    logits, val = bank.forward_cached(
                        b_idx,
                        slot_ids_t,
                        ego_t,
                        oppf_t,
                        oppm_t,
                        evr_t,
                        evl_t,
                        cache,
                        max_delta_len=max_d,
                        active_tpl_idx=active_tpl_t,
                    )
                else:
                    logits = torch.empty(
                        (cnt, NUM_UNIV_TEMPLATES + 4), dtype=torch.float32, device=device
                    )
                    val = torch.empty((cnt, 1), dtype=torch.float32, device=device)
                    hom_idx = np.flatnonzero(b_idx >= 0)
                    if len(hom_idx) > 0:
                        hom_t = torch.from_numpy(hom_idx).to(device)
                        lg_h, v_h = bank.forward_cached(
                            b_idx[hom_idx],
                            slot_ids_t[hom_t],
                            ego_t[hom_t],
                            oppf_t[hom_t],
                            oppm_t[hom_t],
                            evr_t[hom_t],
                            evl_t[hom_t],
                            cache,
                            max_delta_len=max_d,
                            active_tpl_idx=active_tpl_t,
                        )
                        logits[hom_t] = lg_h
                        val[hom_t] = v_h
                    for pid in np.unique(pol_ids[b_idx < 0]):
                        pid_i = int(pid)
                        idx = np.flatnonzero(pol_ids == pid_i)
                        npol = self._pid_to_policy[pid_i]
                        dev = npol.device
                        act_tpl_dev = active_tpl_t if dev == device else active_tpl_t.to(dev)
                        with torch.amp.autocast(
                            "cuda", dtype=torch.bfloat16, enabled=bool(amp and dev.type == "cuda")
                        ):
                            lg_p, v_p = npol.agent.forward_cached(
                                torch.from_numpy(env_ids[idx] * N_MAX + seats[idx]).to(dev),
                                torch.from_numpy(self._g_ego[idx]).to(dev),
                                torch.from_numpy(self._g_opp_f[idx, :k_w]).to(dev),
                                torch.from_numpy(self._g_opp_m[idx, :k_w].astype(bool)).to(dev),
                                torch.from_numpy(self._g_ev_r[idx, : max(1, max_d)]).to(dev),
                                torch.from_numpy(self._g_ev_l[idx]).to(dev),
                                cache,
                                max_delta_len=max_d,
                                active_tpl_idx=act_tpl_dev,
                            )
                        idx_t = torch.from_numpy(idx).to(device)
                        logits[idx_t] = lg_p.to(device)
                        val[idx_t] = v_p.to(device)

                h0_logits = logits[:, :NUM_UNIV_TEMPLATES].masked_fill(~mask_t, -1e8)
                h1_logits = logits[:, NUM_UNIV_TEMPLATES:]
                u = torch.multinomial(torch.softmax(h0_logits, dim=1), 1).squeeze(1)
                s = torch.multinomial(torch.softmax(h1_logits, dim=1), 1).squeeze(1)
                greedy_mask = pid_is_greedy[pol_ids]
                if np.any(greedy_mask):
                    greedy_t = torch.from_numpy(greedy_mask).to(device)
                    u = torch.where(greedy_t, h0_logits.argmax(dim=1), u)
                    s = torch.where(greedy_t, h1_logits.argmax(dim=1), s)

                l_all = np.flatnonzero(is_l == 1)
                if len(l_all) > 0:
                    l_t = torch.from_numpy(l_all).to(device)
                    lp0 = (
                        torch.log_softmax(h0_logits[l_t], dim=1)
                        .gather(1, u[l_t].unsqueeze(1))
                        .squeeze(1)
                    )
                    lp1 = (
                        torch.log_softmax(h1_logits[l_t], dim=1)
                        .gather(1, s[l_t].unsqueeze(1))
                        .squeeze(1)
                    )
                    if mask_inert_suit:
                        sa = exact_universal_suit_active(ego_t[l_t], u[l_t])
                        lp = lp0 + lp1 * sa
                    else:
                        lp = lp0 + lp1
                    lv_t = torch.stack([lp.float(), val[l_t].view(-1).float()], dim=1)
                    lv_np = lv_t.cpu().numpy()
                else:
                    lv_np = np.empty((0, 2), dtype=np.float32)

                us_np = torch.stack([u, s], dim=1).to(torch.int32).cpu().numpy()

            tpl_out = np.ascontiguousarray(us_np[:, 0])
            suit_out = np.ascontiguousarray(us_np[:, 1])

            if len(l_all) > 0:
                for pos_j, g_k_raw in enumerate(l_all):
                    g_k = int(g_k_raw)
                    i_env = int(env_ids[g_k])
                    ps = int(pending_step[i_env])
                    if ps >= 0:
                        st_rewards[ps, i_env] = 0.0

                    sp = int(step_ptr[i_env])
                    st_ego[sp, i_env] = self._g_ego[g_k]
                    st_oppf[sp, i_env] = self._g_opp_f[g_k, :k_w]
                    st_oppm[sp, i_env] = self._g_opp_m[g_k, :k_w].astype(bool)
                    st_actions[sp, i_env, 0] = int(tpl_out[g_k])
                    st_actions[sp, i_env, 1] = int(suit_out[g_k])
                    st_logprobs[sp, i_env] = float(lv_np[pos_j, 0])
                    st_values[sp, i_env] = float(lv_np[pos_j, 1])
                    st_dones[sp, i_env] = float(prev_done[i_env])
                    prev_done[i_env] = 0.0
                    st_masks[sp, i_env] = self._g_mask[g_k] > 0.5
                    st_cloc[sp, i_env] = self._card_loc[g_k]
                    st_opts[sp, i_env] = self._opp_hidden_pts[g_k]
                    st_spts[sp, i_env] = float(self._stock_pts[g_k])

                    self._lib.nh_vec_get_env_full_events(
                        self._handle,
                        i_env,
                        tmp_full_ev.ctypes.data_as(c_i64_p),
                        ctypes.byref(tmp_full_len),
                        self.ev_stride,
                    )
                    flen = int(tmp_full_len.value)
                    st_ev_l[sp, i_env] = flen
                    if flen > 0:
                        st_ev_r[sp, i_env, :flen] = tmp_full_ev[:flen]
                        if flen > max_t_rollout:
                            max_t_rollout = flen

                    pending_step[i_env] = sp
                    step_ptr[i_env] += 1
                    if step_ptr[i_env] == n_s:
                        need_learner_act[i_env] = 0

            self._lib.nh_vec_apply_seat_actions(
                self._handle,
                cnt,
                env_ids.ctypes.data_as(c_i32_p),
                is_l.ctypes.data_as(c_u8_p),
                tpl_out.ctypes.data_as(c_i32_p),
                suit_out.ctypes.data_as(c_i32_p),
            )

        self._prev_max_t = max_t_rollout

        # All envs are now paused at live bootstrap learner states; get next_value
        boot = self._publish()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            next_val = agent.get_value(
                torch.from_numpy(boot["ego"]).to(device),
                torch.from_numpy(boot["opp_feats"][:, :k_w]).to(device),
                torch.from_numpy(boot["opp_mask"][:, :k_w]).to(device),
                torch.from_numpy(boot["event_records"]).to(device),
                torch.from_numpy(boot["event_lengths"]).to(device),
            ).reshape(1, n_e)

        return {
            "ego": torch.from_numpy(st_ego).to(device),
            "opp_feats": torch.from_numpy(st_oppf).to(device),
            "opp_mask": torch.from_numpy(st_oppm).to(device),
            "event_records": torch.from_numpy(st_ev_r[:, :, :max_t_rollout]).to(device),
            "event_lengths": torch.from_numpy(st_ev_l).to(device),
            "actions": torch.from_numpy(st_actions).to(device),
            "logprobs": torch.from_numpy(st_logprobs).to(device),
            "rewards": torch.from_numpy(st_rewards).to(device),
            "dones": torch.from_numpy(st_dones).to(device),
            "values": torch.from_numpy(st_values).to(device),
            "action_masks": torch.from_numpy(st_masks).to(device),
            "card_loc": torch.from_numpy(st_cloc).to(device),
            "opp_hidden_pts": torch.from_numpy(st_opts).to(device),
            "stock_pts": torch.from_numpy(st_spts).to(device),
            "next_value": next_val,
            "next_done": torch.from_numpy(prev_done).to(device),
            "finished_infos": finished_infos,
            "max_t": max_t_rollout,
        }
