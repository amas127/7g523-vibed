"""C99-accelerated vectorized environment for 2-player DEFAULT_RULES training.

Loads ``_fastcore.so`` (auto-compiling from ``_fastcore.c`` when needed) and
exposes :class:`FastCVecEnv` with the exact same interface as ``_FastVecEnv`` /
``SyncVectorEnv(SAME_STEP)``, while running all game mechanics, legality
masking, v5 observation encoding, and RandomBot opponents in C bitboards.
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from .actions import CATALOG, nvec_for, top_rank
from .combos import FAMILY, TIER, ComboKind
from .env import Seven523Env, observation_dim
from .networks import NeuralPolicy
from .policies import (
    EpisodeMixturePolicy,
    EpisodePolicy,
    MixturePolicy,
    Policy,
    RandomBot,
)
from .rules import DEFAULT_RULES, Rules

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "_fastcore.c"
_LIB_PATH = _DIR / "_fastcore.so"

_KIND_CODE: dict[ComboKind | None, int] = {
    ComboKind.SINGLE: 0,
    ComboKind.PAIR: 1,
    ComboKind.STRAIGHT: 2,
    ComboKind.CONSECUTIVE_PAIRS: 3,
    ComboKind.SMALL_BOMB: 4,
    ComboKind.BIG_BOMB: 5,
    None: 6,
}

_REW_CODE: dict[str, int] = {
    "terminal": 0,
    "trick_diff": 1,
    "win": 2,
    "trick_diff_win": 3,
    "terminal_win": 4,
    "saturate": 5,
    "arcsin": 6,
}

_C_LIB: ctypes.CDLL | None = None
_C_LIB_TRIED = False


def _load_c_lib() -> ctypes.CDLL | None:
    """Load (and compile if stale/missing) ``_fastcore.so``; ``None`` if unavailable."""
    global _C_LIB, _C_LIB_TRIED
    if _C_LIB_TRIED:
        return _C_LIB
    _C_LIB_TRIED = True

    if not _SRC.is_file():
        return None
    need_build = not _LIB_PATH.is_file() or (
        _SRC.stat().st_mtime > _LIB_PATH.stat().st_mtime
    )
    if need_build:
        compiler = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if compiler is None:
            return None
        try:
            subprocess.run(
                [
                    compiler,
                    "-O3",
                    "-shared",
                    "-fPIC",
                    str(_SRC),
                    "-o",
                    str(_LIB_PATH),
                    "-lm",
                ],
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

    lib.init_tables.argtypes = [
        c_u8_p, c_i8_p, c_u8_p, c_u8_p, c_i8_p, c_u8_p, c_u8_p, c_u8_p
    ]
    lib.init_tables.restype = None

    lib.vec_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.vec_create.restype = c_vp

    lib.vec_free.argtypes = [c_vp]
    lib.vec_free.restype = None

    lib.vec_reset_all.argtypes = [c_vp, ctypes.c_uint64]
    lib.vec_reset_all.restype = None

    lib.vec_load_deck.argtypes = [c_vp, ctypes.c_int, c_u8_p]
    lib.vec_load_deck.restype = None

    lib.vec_step_learner.argtypes = [c_vp, c_i32_p, c_i32_p]
    lib.vec_step_learner.restype = None

    lib.vec_advance_and_gather_opponents.argtypes = [
        c_vp, c_u8_p, c_i32_p, c_f32_p, c_u8_p
    ]
    lib.vec_advance_and_gather_opponents.restype = ctypes.c_int

    lib.vec_apply_opponent_actions.argtypes = [
        c_vp, ctypes.c_int, c_i32_p, c_i32_p, c_i32_p
    ]
    lib.vec_apply_opponent_actions.restype = None

    lib.vec_finalize_step.argtypes = [
        c_vp, c_f32_p, c_u8_p, c_f64_p, c_i64_p, c_i64_p, c_f64_p, c_i32_p
    ]
    lib.vec_finalize_step.restype = ctypes.c_int

    lib.vec_publish_learner.argtypes = [c_vp, c_f32_p, c_f32_p]
    lib.vec_publish_learner.restype = None

    lib.vec_publish_oracle.argtypes = [c_vp, c_f32_p]
    lib.vec_publish_oracle.restype = None

    lib.vec_get_state_summary.argtypes = [
        c_vp, ctypes.c_int, c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p
    ]
    lib.vec_get_state_summary.restype = None

    # Initialize card & catalog tables directly from Python CATALOG
    n_act = len(CATALOG)
    kind = np.zeros(n_act, dtype=np.uint8)
    family = np.full(n_act, -1, dtype=np.int8)
    tier = np.zeros(n_act, dtype=np.uint8)
    size = np.zeros(n_act, dtype=np.uint8)
    top_r = np.full(n_act, -1, dtype=np.int8)
    n_req = np.zeros(n_act, dtype=np.uint8)
    req_ranks = np.zeros((n_act, 7), dtype=np.uint8)
    req_counts = np.zeros((n_act, 7), dtype=np.uint8)

    for i, action in enumerate(CATALOG):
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
        if tr is not None:
            top_r[i] = int(tr)
        else:
            # Bombs: top_rank is max rank in action.ranks (BIG_JOKER=13 for 王炸)
            top_r[i] = max(int(r) for r in action.ranks)

    lib.init_tables(
        kind.ctypes.data_as(c_u8_p),
        family.ctypes.data_as(c_i8_p),
        tier.ctypes.data_as(c_u8_p),
        size.ctypes.data_as(c_u8_p),
        top_r.ctypes.data_as(c_i8_p),
        n_req.ctypes.data_as(c_u8_p),
        req_ranks.ctypes.data_as(c_u8_p),
        req_counts.ctypes.data_as(c_u8_p),
    )
    _C_LIB = lib
    return _C_LIB


def _can_use_fast_c(rules: Rules, opponents: list[list[Policy]]) -> bool:
    """True when the C99 bitboard backend supports this rules & opponent roster."""
    if rules != DEFAULT_RULES:
        return False
    if _load_c_lib() is None:
        return False
    for seat_policies in opponents:
        for pol in seat_policies:
            if isinstance(pol, RandomBot):
                continue
            if isinstance(pol, NeuralPolicy):
                if (
                    getattr(pol.agent, "seq_len", 0) > 0
                    or getattr(pol.agent, "event_len", 0) > 0
                    or getattr(pol.agent, "is_universal", False)
                ):
                    return False
                continue
            if isinstance(pol, EpisodeMixturePolicy):
                for _, member, _ in pol.members:
                    if not isinstance(member, (RandomBot, NeuralPolicy)):
                        return False
                    if isinstance(member, NeuralPolicy) and (
                        getattr(member.agent, "seq_len", 0) > 0
                        or getattr(member.agent, "event_len", 0) > 0
                        or getattr(member.agent, "is_universal", False)
                    ):
                        return False
                continue
            if isinstance(pol, MixturePolicy):
                for _, member in pol.members:
                    if not isinstance(member, (RandomBot, NeuralPolicy)):
                        return False
                    if isinstance(member, NeuralPolicy) and (
                        getattr(member.agent, "seq_len", 0) > 0
                        or getattr(member.agent, "event_len", 0) > 0
                        or getattr(member.agent, "is_universal", False)
                    ):
                        return False
                continue
            return False
    return True


class _RewardMetaStub:
    """Minimal stub exposing ``get_wrapper_attr('reward_jump_scale')``."""

    def __init__(self, jump_scale: float) -> None:
        self.reward_jump_scale = jump_scale

    def get_wrapper_attr(self, name: str) -> Any:
        return getattr(self, name)


class FastCVecEnv:
    """C99-accelerated 2-player vectorized environment with batched GPU opponents."""

    def __init__(
        self,
        rules: Rules,
        learner: int,
        opponents: list[list[Policy]],
        seed: int,
        *,
        reward_shaping: str = "arcsin",
        win_jump: float = 1.0,
        arcsin_mix: float = 0.5,
        reward_cap: float | None = None,
    ) -> None:
        lib = _load_c_lib()
        if lib is None:
            raise RuntimeError("C fastcore library is unavailable")
        self._lib = lib
        self.rules = rules
        self.learner = learner
        self.opp_seat = 1 - learner
        self.num_envs = len(opponents)
        self.obs_dim = observation_dim(rules.num_players)
        self.nvec = nvec_for(rules)
        self._n0 = int(self.nvec[0])
        self._mask_width = int(sum(self.nvec))
        self.single_observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32
        )
        self.single_action_space = gym.spaces.MultiDiscrete(list(self.nvec))

        # Reuse Seven523Env's exact reward_jump_scale property
        proto = Seven523Env(
            rules=rules,
            learner=learner,
            reward_shaping=reward_shaping,
            win_jump=win_jump,
            arcsin_mix=arcsin_mix,
            reward_cap=reward_cap,
        )
        self._jump_scale = float(proto.reward_jump_scale)
        self.envs = [_RewardMetaStub(self._jump_scale)]

        self._opponents = [seat_policies[self.opp_seat] for seat_policies in opponents]
        self._has_decision_mixture = any(
            isinstance(p, MixturePolicy) for p in self._opponents
        )
        self._active_opp: list[Policy] = list(self._opponents)
        self._opp_is_random = np.zeros(self.num_envs, dtype=np.uint8)

        self._ptr = lib.vec_create(
            self.num_envs,
            learner,
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            _REW_CODE[reward_shaping],
            float(win_jump),
            float(arcsin_mix),
            0.0 if reward_cap is None else float(reward_cap),
            self._jump_scale,
        )

        # Preallocated contiguous buffers shared with C
        n = self.num_envs
        self.obs_buf = np.empty((n, self.obs_dim), dtype=np.float32)
        self.mask_buf = np.ones((n, self._mask_width), dtype=np.float32)
        self.oracle_dim = 110
        self.oracle_buf = np.empty((n, self.oracle_dim), dtype=np.float32)
        self._rewards = np.empty(n, dtype=np.float32)
        self._dones_u8 = np.zeros(n, dtype=np.uint8)
        self._truncs = np.zeros(n, dtype=np.bool_)
        self._ep_r = np.zeros(n, dtype=np.float64)
        self._ep_l = np.zeros(n, dtype=np.int64)
        self._outcomes = np.zeros(n, dtype=np.int64)
        self._jumps = np.zeros(n, dtype=np.float64)
        self._finished_ids = np.empty(n, dtype=np.int32)

        # Opponent scratch buffers
        self._pend_ids = np.empty(n, dtype=np.int32)
        self._pend_obs = np.empty((n, self.obs_dim), dtype=np.float32)
        self._pend_mask = np.empty((n, self._n0), dtype=np.uint8)
        self._opp_tpl = np.empty(n, dtype=np.int32)
        self._opp_suit = np.empty(n, dtype=np.int32)

        # Cached ctypes pointers
        self._p_obs = self.obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._p_mask = self.mask_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._p_oracle = self.oracle_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._p_rew = self._rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._p_dones = self._dones_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._p_ep_r = self._ep_r.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self._p_ep_l = self._ep_l.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        self._p_outcomes = self._outcomes.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        self._p_jumps = self._jumps.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self._p_fin = self._finished_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        self._p_is_rand = self._opp_is_random.ctypes.data_as(
            ctypes.POINTER(ctypes.c_uint8)
        )
        self._p_pids = self._pend_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        self._p_pobs = self._pend_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._p_pmask = self._pend_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._p_otpl = self._opp_tpl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        self._p_osuit = self._opp_suit.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

    def _refresh_episode_opponent(self, idx: int) -> None:
        pol = self._opponents[idx]
        if isinstance(pol, EpisodePolicy):
            pol.start_episode()
            if isinstance(pol, EpisodeMixturePolicy):
                assert pol._current is not None
                pol = pol._current
        self._active_opp[idx] = pol
        self._opp_is_random[idx] = 1 if isinstance(pol, RandomBot) else 0

    def _draw_decision_mixtures(self) -> None:
        for i, pol in enumerate(self._opponents):
            if isinstance(pol, MixturePolicy):
                total = sum(w for w, _ in pol.members)
                roll = pol.rng.random() * total
                acc = 0.0
                chosen = pol.members[-1][1]
                for w, member in pol.members:
                    acc += w
                    if roll <= acc:
                        chosen = member
                        break
                self._active_opp[i] = chosen
                self._opp_is_random[i] = 1 if isinstance(chosen, RandomBot) else 0

    def _advance_opponents(self) -> None:
        lib = self._lib
        ptr = self._ptr
        while True:
            if self._has_decision_mixture:
                self._draw_decision_mixtures()
            n_pend = lib.vec_advance_and_gather_opponents(
                ptr, self._p_is_rand, self._p_pids, self._p_pobs, self._p_pmask
            )
            if n_pend == 0:
                break
            # Group pending indices by NeuralPolicy
            buckets: dict[NeuralPolicy, list[int]] = {}
            pids = self._pend_ids
            active = self._active_opp
            for k in range(n_pend):
                pol = active[int(pids[k])]
                assert isinstance(pol, NeuralPolicy)
                buckets.setdefault(pol, []).append(k)

            if len(buckets) == 1:
                pol = next(iter(buckets))
                tpl, suit = pol.act_batch_tensors(
                    self._pend_obs[:n_pend],
                    self._pend_mask[:n_pend].view(np.bool_),
                )
                self._opp_tpl[:n_pend] = tpl
                self._opp_suit[:n_pend] = suit
            else:
                for pol, rows in buckets.items():
                    idx_arr = np.asarray(rows, dtype=np.intp)
                    tpl, suit = pol.act_batch_tensors(
                        self._pend_obs[idx_arr],
                        self._pend_mask[idx_arr].view(np.bool_),
                    )
                    self._opp_tpl[idx_arr] = tpl
                    self._opp_suit[idx_arr] = suit

            lib.vec_apply_opponent_actions(
                ptr, n_pend, self._p_pids, self._p_otpl, self._p_osuit
            )

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict]:
        for i in range(self.num_envs):
            self._refresh_episode_opponent(i)
        self._lib.vec_reset_all(
            self._ptr, 0 if seed is None else (int(seed) & 0xFFFFFFFFFFFFFFFF)
        )
        self._advance_opponents()
        self._lib.vec_publish_learner(self._ptr, self._p_obs, self._p_mask)
        return self.obs_buf, {}

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        if actions.ndim > 1:
            tpl = np.ascontiguousarray(actions[:, 0], dtype=np.int32)
            if actions.shape[1] >= 2:
                suit = np.ascontiguousarray(actions[:, 1], dtype=np.int32)
            else:
                suit = np.full(self.num_envs, -1, dtype=np.int32)
        else:
            tpl = np.ascontiguousarray(actions, dtype=np.int32)
            suit = np.full(self.num_envs, -1, dtype=np.int32)

        self._lib.vec_step_learner(
            self._ptr,
            tpl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            suit.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        self._advance_opponents()

        n_done = self._lib.vec_finalize_step(
            self._ptr,
            self._p_rew,
            self._p_dones,
            self._p_ep_r,
            self._p_ep_l,
            self._p_outcomes,
            self._p_jumps,
            self._p_fin,
        )
        infos: dict = {}
        if n_done > 0:
            for k in range(n_done):
                self._refresh_episode_opponent(int(self._finished_ids[k]))
            infos["final_info"] = {
                "episode": {"r": self._ep_r.copy(), "l": self._ep_l.copy()},
                "outcome": self._outcomes.copy(),
                "reward_jump": self._jumps.copy(),
            }
            self._advance_opponents()

        self._lib.vec_publish_learner(self._ptr, self._p_obs, self._p_mask)
        return (
            self.obs_buf,
            self._rewards,
            self._dones_u8.view(np.bool_),
            self._truncs,
            infos,
        )

    def publish_oracle(self) -> np.ndarray:
        """Fill and return the ``(num_envs, 110)`` privileged critic state."""
        self._lib.vec_publish_oracle(self._ptr, self._p_oracle)
        return self.oracle_buf

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.vec_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()
