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
    "run_fast_eval_games",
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
                [compiler, "-O3", "-march=native", "-shared", "-fPIC", str(_SRC), "-o", str(_LIB_PATH), "-lm"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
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

    lib.nh_vec_get_batch_full_events.argtypes = [
        c_vp, ctypes.c_int, c_i32_p, c_i32_p, ctypes.c_int, ctypes.c_int, c_i64_p, c_i64_p
    ]
    lib.nh_vec_get_batch_full_events.restype = ctypes.c_int

    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_int_p = ctypes.POINTER(ctypes.c_int)
    lib.nh_vec_eval_load_chunk.argtypes = [
        c_vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u8_p, c_u64_p
    ]
    lib.nh_vec_eval_load_chunk.restype = None

    lib.nh_vec_eval_step_and_gather.argtypes = [
        c_vp, ctypes.c_int, c_i32_p, c_u8_p, ctypes.c_int, ctypes.c_int,
        c_int_p, c_i32_p, c_i32_p, c_i32_p, c_f32_p, c_f32_p, c_u8_p, c_i64_p, c_i64_p, c_u8_p,
        c_int_p, c_i32_p, c_i32_p, c_f32_p, c_u8_p, c_i64_p,
    ]
    lib.nh_vec_eval_step_and_gather.restype = None

    lib.nh_vec_eval_apply_actions.argtypes = [
        c_vp, ctypes.c_int, c_i32_p, c_i32_p, c_i32_p
    ]
    lib.nh_vec_eval_apply_actions.restype = ctypes.c_int

    lib.nh_vec_eval_get_scores.argtypes = [
        c_vp, ctypes.c_int, c_i32_p, c_u8_p
    ]
    lib.nh_vec_eval_get_scores.restype = None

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
        table_weight_mode: str = "sqrt_n",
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
        self._ro_bufs: dict[tuple[int, bool], dict[str, Any]] = {}
        self._prev_max_t: int = self.ev_stride
        self._bank_cache: tuple[Any, ...] | None = None
        self._active_tpl_cache: dict[str, torch.Tensor] = {}
        from .universal import local_to_univ

        reachable: set[int] = set()
        for r in self.table_rules.values():
            reachable.update(local_to_univ(r))
        self.active_tpl_idx_np = np.array(sorted(reachable), dtype=np.int64)
        self._table_weights = stratified_nh_weights(self.tables, mode=table_weight_mode)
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

        # Opponent scratch buffers (pinned on CUDA hosts for async H2D DMA)
        pin_g = torch.cuda.is_available()
        self._g_env_ids = np.empty((n_e,), dtype=np.int32)
        self._g_pol_ids = np.empty((n_e,), dtype=np.int32)
        self._t_g_ego = torch.empty((n_e, EGO_DIM), dtype=torch.float32, pin_memory=pin_g)
        self._t_g_opp_f = torch.empty((n_e, K_MAX, OPP_FEAT_DIM), dtype=torch.float32, pin_memory=pin_g)
        self._t_g_opp_m = torch.empty((n_e, K_MAX), dtype=torch.uint8, pin_memory=pin_g)
        self._t_g_ev_r = torch.zeros((n_e, self.ev_stride, 2), dtype=torch.int64, pin_memory=pin_g)
        self._t_g_ev_l = torch.empty((n_e,), dtype=torch.int64, pin_memory=pin_g)
        self._t_g_mask = torch.empty((n_e, NUM_UNIV_TEMPLATES + 4), dtype=torch.float32, pin_memory=pin_g)
        self._g_ego = self._t_g_ego.numpy()
        self._g_opp_f = self._t_g_opp_f.numpy()
        self._g_opp_m = self._t_g_opp_m.numpy()
        self._g_ev_r = self._t_g_ev_r.numpy()
        self._g_ev_l = self._t_g_ev_l.numpy()
        self._g_mask = self._t_g_mask.numpy()
        self._obj_to_pid: dict[int, int] = {}
        self._next_pid: int = 2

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
        self._obj_to_pid.clear()
        self._next_pid = 2
        if self._latest_policy is not None:
            self._obj_to_pid[id(self._latest_policy)] = self._next_pid
            self._pid_to_policy[self._next_pid] = self._latest_policy
            self._next_pid += 1
        self._opp_pid_grid.fill(0)
        self._update_policy_ids_for_envs(range(self.num_envs))

    def _update_policy_ids_for_envs(self, env_indices: Any) -> None:
        """Incrementally update ``_opp_pid_grid`` for only the specified reset environments."""
        by_obj = self._obj_to_pid
        for i in env_indices:
            n_cur = self._env_nh[i][0]
            row_grid = self._opp_pid_grid[i]
            row_grid[:] = 0
            row_grid[self.learner] = 1
            slots_i = self._opp_slots[i]
            mids_i = self._active_member_ids[i]
            for k in range(K_MAX):
                if k >= n_cur - 1:
                    mids_i[k] = None
                    continue
                seat = (self.learner + 1 + k) % max(n_cur, 2)
                pol = slots_i[k]
                resolved: Policy = pol
                if isinstance(pol, EpisodeMixturePolicy):
                    resolved = pol._current if pol._current is not None else pol.members[0][1]
                    mids_i[k] = pol.current_id
                elif isinstance(pol, MixturePolicy):
                    resolved = pol.members[0][1]
                    mids_i[k] = None
                else:
                    mids_i[k] = None
                if isinstance(resolved, NeuralPolicy):
                    oid = id(resolved)
                    pid = by_obj.get(oid)
                    if pid is None:
                        pid = self._next_pid
                        self._next_pid += 1
                        by_obj[oid] = pid
                        self._pid_to_policy[pid] = resolved
                    row_grid[seat] = pid
                else:
                    row_grid[seat] = 0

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

    def _get_rollout_buffers(self, num_steps: int, *, pin_memory: bool = False) -> dict[str, Any]:
        n_s = int(num_steps)
        key = (n_s, bool(pin_memory))
        buf = self._ro_bufs.get(key)
        if buf is None:
            n_e = self.num_envs
            k_w = self.max_opps

            def _alloc(shape: tuple[int, ...], dtype: torch.dtype, zero: bool = False) -> tuple[torch.Tensor, np.ndarray]:
                t = (
                    torch.zeros(shape, dtype=dtype, pin_memory=pin_memory)
                    if zero
                    else torch.empty(shape, dtype=dtype, pin_memory=pin_memory)
                )
                return t, t.numpy()

            t_ego, st_ego = _alloc((n_s, n_e, EGO_DIM), torch.float32)
            t_oppf, st_oppf = _alloc((n_s, n_e, k_w, OPP_FEAT_DIM), torch.float32)
            t_oppm, st_oppm = _alloc((n_s, n_e, k_w), torch.bool)
            t_ev_r, st_ev_r = _alloc((n_s, n_e, self.ev_stride, 2), torch.int64, zero=True)
            t_ev_l, st_ev_l = _alloc((n_s, n_e), torch.int64, zero=True)
            t_actions, st_actions = _alloc((n_s, n_e, 2), torch.int64)
            t_rewards, st_rewards = _alloc((n_s, n_e), torch.float32, zero=True)
            t_dones, st_dones = _alloc((n_s, n_e), torch.float32, zero=True)
            t_masks, st_masks = _alloc((n_s, n_e, NUM_UNIV_TEMPLATES + 4), torch.bool)
            t_cloc, st_cloc = _alloc((n_s, n_e, NUM_CARDS), torch.int8)
            t_opts, st_opts = _alloc((n_s, n_e, K_MAX), torch.float32)
            t_spts, st_spts = _alloc((n_s, n_e), torch.float32)
            buf = {
                "t_ego": t_ego, "st_ego": st_ego,
                "t_oppf": t_oppf, "st_oppf": st_oppf,
                "t_oppm": t_oppm, "st_oppm": st_oppm,
                "t_ev_r": t_ev_r, "st_ev_r": st_ev_r,
                "t_ev_l": t_ev_l, "st_ev_l": st_ev_l,
                "t_actions": t_actions, "st_actions": st_actions,
                "t_rewards": t_rewards, "st_rewards": st_rewards,
                "t_dones": t_dones, "st_dones": st_dones,
                "t_masks": t_masks, "st_masks": st_masks,
                "t_cloc": t_cloc, "st_cloc": st_cloc,
                "t_opts": t_opts, "st_opts": st_opts,
                "t_spts": t_spts, "st_spts": st_spts,
            }
            self._ro_bufs[key] = buf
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
        is_cuda = device.type == "cuda"
        use_amp = bool(amp and is_cuda)
        dev_key = str(device)
        active_tpl_t = self._active_tpl_cache.get(dev_key)
        if active_tpl_t is None:
            active_tpl_t = torch.from_numpy(self.active_tpl_idx_np).to(device)
            self._active_tpl_cache[dev_key] = active_tpl_t

        # Reset learner cursors/cache so updated weights see exact prefixes
        self.reset_pid_cursors(1, cache=cache)

        # Build or incrementally sync stacked homogeneous policy bank (index 0 = learner)
        def _get_or_sync_bank() -> tuple[Any, np.ndarray, np.ndarray, tuple[Any, ...]]:
            sig = (
                id(agent),
                dev_key,
                use_amp,
                tuple((pid_k, id(npol.agent), bool(npol.sample)) for pid_k, npol in sorted(self._pid_to_policy.items())),
            )
            if self._bank_cache is not None and self._bank_cache[3] == sig:
                bank_c, p2b_c, p_gr_c, _ = self._bank_cache
                bank_c.sync_dirty_models()
                return bank_c, p2b_c, p_gr_c, sig
            max_pid = max([1] + list(self._pid_to_policy.keys()))
            p2b = np.full((max_pid + 1,), -1, dtype=np.int64)
            p_greedy = np.zeros((max_pid + 1,), dtype=bool)
            p2b[1] = 0
            models = [agent]
            for pid_k, npol in sorted(self._pid_to_policy.items()):
                if pid_k == 1:
                    continue
                p_greedy[pid_k] = not bool(npol.sample)
                if npol.device == device and UniversalPolicyBank.is_compatible(agent, npol.agent):
                    p2b[pid_k] = len(models)
                    models.append(npol.agent)
            bank_new = UniversalPolicyBank(models, device=device, amp=use_amp)
            self._bank_cache = (bank_new, p2b, p_greedy, sig)
            return bank_new, p2b, p_greedy, sig

        bank, pid_to_bank, pid_is_greedy, known_sig = _get_or_sync_bank()

        rb = self._get_rollout_buffers(n_s, pin_memory=is_cuda)
        st_ego = rb["st_ego"]
        st_oppf = rb["st_oppf"]
        st_oppm = rb["st_oppm"]
        st_ev_r = rb["st_ev_r"]
        st_ev_l = rb["st_ev_l"]
        st_actions = rb["st_actions"]
        st_rewards = rb["st_rewards"]
        st_dones = rb["st_dones"]
        st_masks = rb["st_masks"]
        st_cloc = rb["st_cloc"]
        st_opts = rb["st_opts"]
        st_spts = rb["st_spts"]

        # Store learner logprobs & values directly on target device (hoist suit_active to end of rollout!)
        st_lp0_t = torch.empty((n_s, n_e), dtype=torch.float32, device=device)
        st_lp1_t = torch.empty((n_s, n_e), dtype=torch.float32, device=device)
        st_values_t = torch.empty((n_s, n_e), dtype=torch.float32, device=device)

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
        max_t_rollout = 1

        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_f64_p = ctypes.POINTER(ctypes.c_double)

        finished_infos: list[dict[str, Any]] = []

        while env_active.any():
            cur_pid_keys = len(self._pid_to_policy)
            if cur_pid_keys != len(known_sig[3]):
                bank, pid_to_bank, pid_is_greedy, known_sig = _get_or_sync_bank()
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
                self._update_policy_ids_for_envs(g_done_envs[:nd].tolist())

            if cnt == 0:
                continue

            pol_ids = self._g_pol_ids[:cnt]
            env_ids = self._g_env_ids[:cnt]
            seats = g_seats[:cnt]
            is_l = g_is_learner[:cnt]

            max_d = int(self._g_ev_l[:cnt].max())
            b_idx = pid_to_bank[pol_ids]
            with torch.inference_mode():
                slot_ids_t = torch.from_numpy(
                    env_ids.astype(np.int64) * N_MAX + seats.astype(np.int64)
                ).to(device, non_blocking=is_cuda)
                ego_t = self._t_g_ego[:cnt].to(device, non_blocking=is_cuda)
                oppf_t = self._t_g_opp_f[:cnt, :k_w].to(device, non_blocking=is_cuda)
                oppm_t = self._t_g_opp_m[:cnt, :k_w].to(device, non_blocking=is_cuda).bool()
                evr_t = self._t_g_ev_r[:cnt, : max(1, max_d)].to(device, non_blocking=is_cuda)
                evl_t = self._t_g_ev_l[:cnt].to(device, non_blocking=is_cuda)
                mask_t = self._t_g_mask[:cnt, :NUM_UNIV_TEMPLATES].to(device, non_blocking=is_cuda) > 0.5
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
                        hom_t = torch.from_numpy(hom_idx).to(device, non_blocking=is_cuda)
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
                        idx_t = torch.from_numpy(idx).to(device, non_blocking=is_cuda)
                        logits[idx_t] = lg_p.to(device)
                        val[idx_t] = v_p.to(device)

                h0_logits = logits[:, :NUM_UNIV_TEMPLATES].masked_fill(~mask_t, -1e8)
                h1_logits = logits[:, NUM_UNIV_TEMPLATES:]
                u = torch.multinomial(torch.softmax(h0_logits, dim=1), 1).squeeze(1)
                s = torch.multinomial(torch.softmax(h1_logits, dim=1), 1).squeeze(1)
                greedy_mask = pid_is_greedy[pol_ids]
                if np.any(greedy_mask):
                    greedy_t = torch.from_numpy(greedy_mask).to(device, non_blocking=is_cuda)
                    u = torch.where(greedy_t, h0_logits.argmax(dim=1), u)
                    s = torch.where(greedy_t, h1_logits.argmax(dim=1), s)

                l_all = np.flatnonzero(is_l == 1)
                n_l = len(l_all)
                if n_l > 0:
                    l_envs = np.ascontiguousarray(env_ids[l_all], dtype=np.int32)
                    sp = np.ascontiguousarray(step_ptr[l_envs], dtype=np.int32)
                    l_t = torch.from_numpy(l_all).to(device, non_blocking=is_cuda)
                    sp_t = torch.from_numpy(sp.astype(np.int64)).to(device, non_blocking=is_cuda)
                    le_t = torch.from_numpy(l_envs.astype(np.int64)).to(device, non_blocking=is_cuda)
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
                    st_lp0_t[sp_t, le_t] = lp0.float()
                    st_lp1_t[sp_t, le_t] = lp1.float()
                    st_values_t[sp_t, le_t] = val[l_t].view(-1).float()

                us_np = torch.stack([u, s], dim=1).to(torch.int32).cpu().numpy()

            tpl_out = np.ascontiguousarray(us_np[:, 0])
            suit_out = np.ascontiguousarray(us_np[:, 1])

            if n_l > 0:
                ps = pending_step[l_envs]
                has_ps = ps >= 0
                if has_ps.any():
                    st_rewards[ps[has_ps], l_envs[has_ps]] = 0.0

                st_ego[sp, l_envs] = self._g_ego[l_all]
                st_oppf[sp, l_envs] = self._g_opp_f[l_all, :k_w]
                st_oppm[sp, l_envs] = self._g_opp_m[l_all, :k_w].astype(bool)
                st_actions[sp, l_envs, 0] = tpl_out[l_all]
                st_actions[sp, l_envs, 1] = suit_out[l_all]
                st_dones[sp, l_envs] = prev_done[l_envs]
                prev_done[l_envs] = 0.0
                st_masks[sp, l_envs] = self._g_mask[l_all] > 0.5
                st_cloc[sp, l_envs] = self._card_loc[l_all]
                st_opts[sp, l_envs] = self._opp_hidden_pts[l_all]
                st_spts[sp, l_envs] = self._stock_pts[l_all]

                batch_max_f = self._lib.nh_vec_get_batch_full_events(
                    self._handle,
                    n_l,
                    l_envs.ctypes.data_as(c_i32_p),
                    sp.ctypes.data_as(c_i32_p),
                    n_e,
                    self.ev_stride,
                    st_ev_r.ctypes.data_as(c_i64_p),
                    st_ev_l.ctypes.data_as(c_i64_p),
                )
                if batch_max_f > max_t_rollout:
                    max_t_rollout = int(batch_max_f)

                pending_step[l_envs] = sp
                sp_next = sp + 1
                step_ptr[l_envs] = sp_next
                done_need = sp_next == n_s
                if done_need.any():
                    need_learner_act[l_envs[done_need]] = 0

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
                torch.from_numpy(boot["ego"]).to(device, non_blocking=is_cuda),
                torch.from_numpy(boot["opp_feats"][:, :k_w]).to(device, non_blocking=is_cuda),
                torch.from_numpy(boot["opp_mask"][:, :k_w]).to(device, non_blocking=is_cuda),
                torch.from_numpy(boot["event_records"]).to(device, non_blocking=is_cuda),
                torch.from_numpy(boot["event_lengths"]).to(device, non_blocking=is_cuda),
            ).reshape(1, n_e)

        ego_gpu = rb["t_ego"].to(device, non_blocking=is_cuda)
        actions_gpu = rb["t_actions"].to(device, non_blocking=is_cuda)
        if mask_inert_suit:
            with torch.inference_mode():
                sa_all = exact_universal_suit_active(
                    ego_gpu.reshape(-1, EGO_DIM), actions_gpu[:, :, 0].reshape(-1)
                ).view(n_s, n_e)
                st_logprobs_t = st_lp0_t + st_lp1_t * sa_all
        else:
            st_logprobs_t = st_lp0_t + st_lp1_t

        return {
            "ego": ego_gpu,
            "opp_feats": rb["t_oppf"].to(device, non_blocking=is_cuda),
            "opp_mask": rb["t_oppm"].to(device, non_blocking=is_cuda),
            "event_records": rb["t_ev_r"][:, :, :max_t_rollout].to(device, non_blocking=is_cuda),
            "event_lengths": rb["t_ev_l"].to(device, non_blocking=is_cuda),
            "actions": actions_gpu,
            "logprobs": st_logprobs_t,
            "rewards": rb["t_rewards"].to(device, non_blocking=is_cuda),
            "dones": rb["t_dones"].to(device, non_blocking=is_cuda),
            "values": st_values_t,
            "action_masks": rb["t_masks"].to(device, non_blocking=is_cuda),
            "card_loc": rb["t_cloc"].to(device, non_blocking=is_cuda),
            "opp_hidden_pts": rb["t_opts"].to(device, non_blocking=is_cuda),
            "stock_pts": rb["t_spts"].to(device, non_blocking=is_cuda),
            "next_value": next_val,
            "next_done": torch.from_numpy(prev_done).to(device, non_blocking=is_cuda),
            "finished_infos": finished_infos,
            "max_t": max_t_rollout,
        }


def run_fast_eval_games(
    rules: Rules,
    schedule: Sequence[tuple[int, tuple[str, ...]]],
    policies: Any,
    *,
    chunk_size: int = 1024,
    amp: bool = True,
) -> tuple[list[tuple[int, tuple[str, ...], tuple[int, ...]]], int] | None:
    """C99-accelerated multi-policy batch evaluator with exact Python deal seeds.

    Supports any mix of ``None`` (RandomBot), ``UniversalAgent`` policies (using
    incremental ``UniversalEventCache`` + ``UniversalPolicyBank``), and stateless
    legacy ``obs_v5`` policies (``seq_len == 0`` and ``event_len == 0``).
    Returns ``None`` if the C library is unavailable or any policy requires the
    Python ``Game`` fallback.
    """
    lib = _load_nh_lib()
    if lib is None or not schedule:
        return ([], 0) if not schedule else None

    from .actions import catalog_for
    from .env import observation_dim
    from .universal import local_to_univ
    from .universal_net import UniversalAgent, UniversalEventCache, UniversalPolicyBank

    n = rules.num_players
    h = rules.hand_size
    if n < 2 or n > N_MAX or h < 1 or h > 27 or n * h > NUM_CARDS:
        return None

    obs_v5_dim = observation_dim(n)
    l2u_tuple = local_to_univ(rules)
    local_n0 = len(l2u_tuple)
    l2u_np = np.asarray(l2u_tuple, dtype=np.int64)
    active_tpl_np = np.array(sorted(set(l2u_tuple)), dtype=np.int64)

    # Identify every unique policy ID referenced in schedule and validate C compatibility
    used_names: list[str] = []
    seen_names: set[str] = set()
    for _, seats in schedule:
        if len(seats) != n:
            return None
        for name in seats:
            if name not in seen_names:
                seen_names.add(name)
                used_names.append(name)

    name_to_pid: dict[str, int] = {}
    pid_to_pol: dict[int, NeuralPolicy] = {}
    pid_kind_list: list[int] = [0]  # pid 0 = RandomBot
    next_pid = 1
    obj_key_to_pid: dict[tuple[int, bool], int] = {}

    for name in used_names:
        pol = policies[name]
        if pol is None:
            name_to_pid[name] = 0
            continue
        if not isinstance(pol, NeuralPolicy):
            return None
        is_univ = isinstance(pol.agent, UniversalAgent)
        if not is_univ:
            if (
                getattr(pol.agent, "seq_len", 0) > 0
                or getattr(pol.agent, "event_len", 0) > 0
                or getattr(pol.agent, "obs_dim", -1) != obs_v5_dim
                or int(pol._n0) != local_n0
            ):
                return None
        okey = (id(pol.agent), bool(pol.sample))
        pid = obj_key_to_pid.get(okey)
        if pid is None:
            pid = next_pid
            next_pid += 1
            obj_key_to_pid[okey] = pid
            pid_to_pol[pid] = pol
            pid_kind_list.append(1 if is_univ else 2)
        name_to_pid[name] = pid

    pid_kind_np = np.asarray(pid_kind_list, dtype=np.uint8)
    max_chunk = min(len(schedule), max(1, int(chunk_size)))
    k_w = n - 1
    ev_stride = min(T_MAX, NUM_CARDS * n)

    # Group universal policies into homogeneous device banks
    univ_pids = [pid for pid, k in enumerate(pid_kind_list) if k == 1]
    v5_pids = [pid for pid, k in enumerate(pid_kind_list) if k == 2]

    univ_device: torch.device | None = None
    univ_bank: UniversalPolicyBank | None = None
    univ_pid_to_bank: dict[int, int] = {}
    univ_cache: UniversalEventCache | None = None
    univ_active_tpl_t: torch.Tensor | None = None
    univ_use_amp = False

    if univ_pids:
        first_pol = pid_to_pol[univ_pids[0]]
        univ_device = first_pol.device
        univ_use_amp = bool(amp and univ_device.type == "cuda")
        univ_active_tpl_t = torch.from_numpy(active_tpl_np).to(univ_device)
        hom_models: list[UniversalAgent] = []
        for pid in univ_pids:
            pol = pid_to_pol[pid]
            if pol.device == univ_device and (
                not hom_models or UniversalPolicyBank.is_compatible(hom_models[0], pol.agent)
            ):
                univ_pid_to_bank[pid] = len(hom_models)
                hom_models.append(pol.agent)
        if hom_models:
            univ_bank = UniversalPolicyBank(hom_models, device=univ_device, amp=univ_use_amp)
            univ_cache = UniversalEventCache(
                max_chunk, event_dim=hom_models[0].event_dim, device=univ_device
            )
    # Extra per-pid caches for any non-homogeneous universal policies
    extra_caches: dict[int, UniversalEventCache] = {}
    for pid in univ_pids:
        if pid not in univ_pid_to_bank:
            pol = pid_to_pol[pid]
            extra_caches[pid] = UniversalEventCache(
                max_chunk, event_dim=pol.agent.event_dim, device=pol.device
            )

    # Pre-allocate C communication buffers
    handle = lib.nh_vec_create(max_chunk, 0, 1, 0.0)
    pin_u = bool(univ_device is not None and univ_device.type == "cuda")
    decks_buf = np.empty((max_chunk, NUM_CARDS), dtype=np.uint8)
    bot_seeds_buf = np.empty((max_chunk,), dtype=np.uint64)
    seat_pids_buf = np.zeros((max_chunk, N_MAX), dtype=np.int32)

    u_env_ids = np.empty((max_chunk,), dtype=np.int32)
    u_seats = np.empty((max_chunk,), dtype=np.int32)
    u_pids = np.empty((max_chunk,), dtype=np.int32)
    t_u_ego = torch.empty((max_chunk, EGO_DIM), dtype=torch.float32, pin_memory=pin_u)
    t_u_oppf = torch.empty((max_chunk, K_MAX, OPP_FEAT_DIM), dtype=torch.float32, pin_memory=pin_u)
    t_u_oppm = torch.empty((max_chunk, K_MAX), dtype=torch.uint8, pin_memory=pin_u)
    t_u_evr = torch.zeros((max_chunk, ev_stride, 2), dtype=torch.int64, pin_memory=pin_u)
    t_u_evl = torch.empty((max_chunk,), dtype=torch.int64, pin_memory=pin_u)
    t_u_mask = torch.empty((max_chunk, NUM_UNIV_TEMPLATES), dtype=torch.uint8, pin_memory=pin_u)
    u_ego_np = t_u_ego.numpy()
    u_oppf_np = t_u_oppf.numpy()
    u_oppm_np = t_u_oppm.numpy()
    u_evr_np = t_u_evr.numpy()
    u_evl_np = t_u_evl.numpy()
    u_mask_np = t_u_mask.numpy()

    v5_env_ids = np.empty((max_chunk,), dtype=np.int32)
    v5_pids_buf = np.empty((max_chunk,), dtype=np.int32)
    v5_obs_np = np.empty((max_chunk, obs_v5_dim), dtype=np.float32) if v5_pids else np.empty((1, 1), dtype=np.float32)
    v5_mask_np = np.empty((max_chunk, NUM_UNIV_TEMPLATES), dtype=np.uint8) if v5_pids else np.empty((1, 1), dtype=np.uint8)

    out_scores = np.empty((max_chunk, N_MAX), dtype=np.int32)
    out_dones = np.empty((max_chunk,), dtype=np.uint8)

    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)

    n_u_c = ctypes.c_int(0)
    n_v5_c = ctypes.c_int(0)
    rmoves_c = ctypes.c_int64(0)

    p2b_arr = np.full((next_pid,), -1, dtype=np.int64)
    p_sample_arr = np.zeros((next_pid,), dtype=bool)
    for pid, bidx in univ_pid_to_bank.items():
        p2b_arr[pid] = bidx
    for pid, pol in pid_to_pol.items():
        p_sample_arr[pid] = bool(pol.sample)

    base_deck = list(range(NUM_CARDS))
    results: list[tuple[int, tuple[str, ...], tuple[int, ...]]] = []
    total_moves = 0

    try:
        for start in range(0, len(schedule), max_chunk):
            chunk = schedule[start : start + max_chunk]
            c_len = len(chunk)

            # Build exact Python-shuffled decks (bit-exact match to Game.new(random.Random(d_seed)))
            deck_cache: dict[int, list[int]] = {}
            for i, (d_seed, seats) in enumerate(chunk):
                ds = int(d_seed)
                d_list = deck_cache.get(ds)
                if d_list is None:
                    d_list = base_deck.copy()
                    random.Random(ds).shuffle(d_list)
                    deck_cache[ds] = d_list
                decks_buf[i] = d_list
                bot_seeds_buf[i] = (ds * 1009 + 17) & 0xFFFFFFFFFFFFFFFF
                for s_i, s_name in enumerate(seats):
                    seat_pids_buf[i, s_i] = name_to_pid[s_name]

            lib.nh_vec_eval_load_chunk(
                handle,
                c_len,
                n,
                h,
                rules.straight_max,
                rules.consecutive_pairs_max,
                decks_buf.ctypes.data_as(c_u8_p),
                bot_seeds_buf.ctypes.data_as(c_u64_p),
            )
            if univ_cache is not None:
                univ_cache.reset_all()
            for ec in extra_caches.values():
                ec.reset_all()

            while True:
                lib.nh_vec_eval_step_and_gather(
                    handle,
                    c_len,
                    seat_pids_buf.ctypes.data_as(c_i32_p),
                    pid_kind_np.ctypes.data_as(c_u8_p),
                    obs_v5_dim,
                    ev_stride,
                    ctypes.byref(n_u_c),
                    u_env_ids.ctypes.data_as(c_i32_p),
                    u_seats.ctypes.data_as(c_i32_p),
                    u_pids.ctypes.data_as(c_i32_p),
                    u_ego_np.ctypes.data_as(c_f32_p),
                    u_oppf_np.ctypes.data_as(c_f32_p),
                    u_oppm_np.ctypes.data_as(c_u8_p),
                    u_evr_np.ctypes.data_as(c_i64_p),
                    u_evl_np.ctypes.data_as(c_i64_p),
                    u_mask_np.ctypes.data_as(c_u8_p),
                    ctypes.byref(n_v5_c),
                    v5_env_ids.ctypes.data_as(c_i32_p),
                    v5_pids_buf.ctypes.data_as(c_i32_p),
                    v5_obs_np.ctypes.data_as(c_f32_p),
                    v5_mask_np.ctypes.data_as(c_u8_p),
                    ctypes.byref(rmoves_c),
                )
                total_moves += int(rmoves_c.value)
                nu = int(n_u_c.value)
                nv5 = int(n_v5_c.value)
                if nu == 0 and nv5 == 0:
                    break

                # 1. Universal policies batch
                if nu > 0:
                    assert univ_device is not None
                    pids_u = u_pids[:nu]
                    envs_u = u_env_ids[:nu]
                    seats_u = u_seats[:nu]
                    max_d = int(u_evl_np[:nu].max())
                    b_idx = p2b_arr[pids_u]

                    with torch.inference_mode():
                        slot_t = torch.from_numpy(
                            envs_u.astype(np.int64) * N_MAX + seats_u.astype(np.int64)
                        ).to(univ_device, non_blocking=pin_u)
                        ego_t = t_u_ego[:nu].to(univ_device, non_blocking=pin_u)
                        oppf_t = t_u_oppf[:nu, :k_w].to(univ_device, non_blocking=pin_u)
                        oppm_t = t_u_oppm[:nu, :k_w].to(univ_device, non_blocking=pin_u).bool()
                        evr_t = t_u_evr[:nu, : max(1, max_d)].to(univ_device, non_blocking=pin_u)
                        evl_t = t_u_evl[:nu].to(univ_device, non_blocking=pin_u)
                        mask_t = t_u_mask[:nu].to(univ_device, non_blocking=pin_u).bool()

                        if univ_bank is not None and univ_cache is not None and np.all(b_idx >= 0):
                            logits, _ = univ_bank.forward_cached(
                                b_idx,
                                slot_t,
                                ego_t,
                                oppf_t,
                                oppm_t,
                                evr_t,
                                evl_t,
                                univ_cache,
                                max_delta_len=max_d,
                                active_tpl_idx=univ_active_tpl_t,
                            )
                        else:
                            logits = torch.empty(
                                (nu, NUM_UNIV_TEMPLATES + 4), dtype=torch.float32, device=univ_device
                            )
                            hom_idx = np.flatnonzero(b_idx >= 0)
                            if len(hom_idx) > 0 and univ_bank is not None and univ_cache is not None:
                                hom_t = torch.from_numpy(hom_idx).to(univ_device, non_blocking=pin_u)
                                lg_h, _ = univ_bank.forward_cached(
                                    b_idx[hom_idx],
                                    slot_t[hom_t],
                                    ego_t[hom_t],
                                    oppf_t[hom_t],
                                    oppm_t[hom_t],
                                    evr_t[hom_t],
                                    evl_t[hom_t],
                                    univ_cache,
                                    max_delta_len=max_d,
                                    active_tpl_idx=univ_active_tpl_t,
                                )
                                logits[hom_t] = lg_h
                            for pid_raw in np.unique(pids_u[b_idx < 0]):
                                pid_i = int(pid_raw)
                                idx = np.flatnonzero(pids_u == pid_i)
                                npol = pid_to_pol[pid_i]
                                dev = npol.device
                                at_dev = (
                                    univ_active_tpl_t
                                    if (univ_active_tpl_t is not None and dev == univ_device)
                                    else torch.from_numpy(active_tpl_np).to(dev)
                                )
                                with torch.amp.autocast(
                                    "cuda", dtype=torch.bfloat16, enabled=bool(amp and dev.type == "cuda")
                                ):
                                    lg_p, _ = npol.agent.forward_cached(
                                        torch.from_numpy(envs_u[idx].astype(np.int64) * N_MAX + seats_u[idx].astype(np.int64)).to(dev),
                                        torch.from_numpy(u_ego_np[idx]).to(dev),
                                        torch.from_numpy(u_oppf_np[idx, :k_w]).to(dev),
                                        torch.from_numpy(u_oppm_np[idx, :k_w].astype(bool)).to(dev),
                                        torch.from_numpy(u_evr_np[idx, : max(1, max_d)]).to(dev),
                                        torch.from_numpy(u_evl_np[idx]).to(dev),
                                        extra_caches[pid_i],
                                        max_delta_len=max_d,
                                        active_tpl_idx=at_dev,
                                    )
                                logits[torch.from_numpy(idx).to(univ_device)] = lg_p.to(univ_device)

                        h0 = logits[:, :NUM_UNIV_TEMPLATES].masked_fill(~mask_t, -1e8)
                        h1 = logits[:, NUM_UNIV_TEMPLATES:]
                        samp_mask = p_sample_arr[pids_u]
                        if not np.any(samp_mask):
                            u_act = h0.argmax(dim=1)
                            s_act = h1.argmax(dim=1)
                        elif np.all(samp_mask):
                            u_act = torch.multinomial(torch.softmax(h0, dim=1), 1).squeeze(1)
                            s_act = torch.multinomial(torch.softmax(h1, dim=1), 1).squeeze(1)
                        else:
                            u_act = h0.argmax(dim=1)
                            s_act = h1.argmax(dim=1)
                            sm_t = torch.from_numpy(samp_mask).to(univ_device, non_blocking=pin_u)
                            u_s = torch.multinomial(torch.softmax(h0, dim=1), 1).squeeze(1)
                            s_s = torch.multinomial(torch.softmax(h1, dim=1), 1).squeeze(1)
                            u_act = torch.where(sm_t, u_s, u_act)
                            s_act = torch.where(sm_t, s_s, s_act)
                        us_np = torch.stack([u_act, s_act], dim=1).to(torch.int32).cpu().numpy()

                    u_tpl = np.ascontiguousarray(us_np[:, 0])
                    u_suit = np.ascontiguousarray(us_np[:, 1])
                    illegal = lib.nh_vec_eval_apply_actions(
                        handle,
                        nu,
                        envs_u.ctypes.data_as(c_i32_p),
                        u_tpl.ctypes.data_as(c_i32_p),
                        u_suit.ctypes.data_as(c_i32_p),
                    )
                    if illegal > 0:
                        raise AssertionError(f"Illegal universal move detected ({illegal}) on {rules!r}")
                    total_moves += nu

                # 2. Legacy obs_v5 policies batch
                if nv5 > 0:
                    pids_5 = v5_pids_buf[:nv5]
                    envs_5 = v5_env_ids[:nv5]
                    tpl_5 = np.empty((nv5,), dtype=np.int32)
                    suit_5 = np.empty((nv5,), dtype=np.int32)
                    for pid_raw in np.unique(pids_5):
                        pid_i = int(pid_raw)
                        idx = np.flatnonzero(pids_5 == pid_i)
                        npol = pid_to_pol[pid_i]
                        obs_sub = np.ascontiguousarray(v5_obs_np[idx])
                        loc_mask_sub = np.ascontiguousarray(v5_mask_np[idx][:, l2u_np].astype(bool))
                        with torch.amp.autocast(
                            "cuda",
                            dtype=torch.bfloat16,
                            enabled=bool(amp and npol.device.type == "cuda"),
                        ):
                            c0, c1 = npol.act_batch_tensors(obs_sub, loc_mask_sub)
                        tpl_5[idx] = l2u_np[c0].astype(np.int32)
                        suit_5[idx] = c1.astype(np.int32)
                    illegal5 = lib.nh_vec_eval_apply_actions(
                        handle,
                        nv5,
                        envs_5.ctypes.data_as(c_i32_p),
                        tpl_5.ctypes.data_as(c_i32_p),
                        suit_5.ctypes.data_as(c_i32_p),
                    )
                    if illegal5 > 0:
                        raise AssertionError(f"Illegal legacy obs_v5 move detected ({illegal5}) on {rules!r}")
                    total_moves += nv5

            lib.nh_vec_eval_get_scores(
                handle,
                c_len,
                out_scores.ctypes.data_as(c_i32_p),
                out_dones.ctypes.data_as(c_u8_p),
            )
            for i, (d_seed, seats) in enumerate(chunk):
                if not out_dones[i]:
                    raise AssertionError("C99 eval game did not finish cleanly")
                sc = tuple(int(x) for x in out_scores[i, :n])
                if sum(sc) != rules.total_points:
                    raise AssertionError(f"Score sum {sum(sc)} != {rules.total_points} on {rules!r}")
                results.append((int(d_seed), tuple(seats), sc))
    finally:
        lib.nh_vec_free(handle)

    return results, total_moves
