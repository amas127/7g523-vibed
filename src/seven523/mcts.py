"""C99-accelerated multi-ply IS-MCTS & exact empty-draw endgame solver.

Uses ``_fastmcts.so`` (auto-compiled from ``_fastmcts.c`` + ``_fastcore.c``)
to run bit-exact determinized PUCT trees in lockstep with batched PyTorch
``Agent.policy_logits_and_value`` inference, plus an exact C99 alpha-beta
minimax solver with a 192-bit-verified transposition table when ``draw_count == 0``.
"""
from __future__ import annotations

import ctypes
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .actions import CATALOG, top_rank
from .cards import CARD_INDEX, CARD_POINT_TABLE, make_deck
from .combos import FAMILY, TIER, ComboKind
from .env import encode_observation_into
from .game import View
from .npnet import NumpyAgent, NumpyNeuralPolicy, load_np_agent
from .rules import DEFAULT_RULES, Rules

if TYPE_CHECKING:
    from .networks import Agent

_DIR = Path(__file__).resolve().parent
_CORE_SRC = _DIR / "_fastcore.c"
_SRC = _DIR / "_fastmcts.c"
_LIB_EXT = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
_LIB_PATH = _DIR / f"_fastmcts{_LIB_EXT}"

NUM_ACTIONS = 134
OBS_DIM = 161
DECK_SIZE = len(make_deck())

_KIND_CODE: dict[ComboKind | None, int] = {
    ComboKind.SINGLE: 0,
    ComboKind.PAIR: 1,
    ComboKind.STRAIGHT: 2,
    ComboKind.CONSECUTIVE_PAIRS: 3,
    ComboKind.SMALL_BOMB: 4,
    ComboKind.BIG_BOMB: 5,
    None: 6,
}

_MCTS_LIB: ctypes.CDLL | None = None
_MCTS_LIB_TRIED = False


def _resolve_mcts_lib_path() -> Path | None:
    """Locate a pre-built ``_fastmcts`` shared library (source or frozen)."""
    candidates: list[Path] = [_LIB_PATH]
    if sys.platform == "darwin":
        candidates.append(_DIR / "_fastmcts.so")
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        meipass = Path(getattr(sys, "_MEIPASS", exe_dir))
        for base in (meipass / "seven523", meipass, exe_dir / "seven523", exe_dir):
            candidates.append(base / f"_fastmcts{_LIB_EXT}")
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_mcts_lib() -> ctypes.CDLL | None:
    """Load (and compile if missing/stale in a source checkout) ``_fastmcts``."""
    global _MCTS_LIB, _MCTS_LIB_TRIED
    if _MCTS_LIB_TRIED:
        return _MCTS_LIB
    _MCTS_LIB_TRIED = True

    frozen = bool(getattr(sys, "frozen", False))
    lib_path = _resolve_mcts_lib_path()

    if not frozen and _SRC.is_file() and _CORE_SRC.is_file():
        src_mtime = max(_SRC.stat().st_mtime, _CORE_SRC.stat().st_mtime)
        need_build = lib_path is None or src_mtime > lib_path.stat().st_mtime
        if need_build:
            compiler = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
            if compiler is not None:
                cmd = [compiler, "-O3", "-shared"]
                if sys.platform != "win32":
                    cmd.append("-fPIC")
                cmd.extend([str(_SRC), "-o", str(_LIB_PATH)])
                if sys.platform != "win32":
                    cmd.append("-lm")
                try:
                    subprocess.run(
                        cmd,
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    lib_path = _LIB_PATH
                except Exception:
                    pass

    if lib_path is None or not lib_path.is_file():
        return None

    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError:
        return None

    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_vp = ctypes.c_void_p

    lib.init_tables.argtypes = [
        c_u8_p, c_i8_p, c_u8_p, c_u8_p, c_i8_p, c_u8_p, c_u8_p, c_u8_p
    ]
    lib.init_tables.restype = None

    lib.mcts_create.argtypes = [ctypes.c_uint64]
    lib.mcts_create.restype = c_vp

    lib.mcts_free.argtypes = [c_vp]
    lib.mcts_free.restype = None

    lib.mcts_reseed.argtypes = [c_vp, ctypes.c_uint64]
    lib.mcts_reseed.restype = None

    lib.mcts_clear_endgame_tt.argtypes = [c_vp]
    lib.mcts_clear_endgame_tt.restype = None

    lib.mcts_start_search.argtypes = [
        c_vp,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_f32_p, c_u8_p,
    ]
    lib.mcts_start_search.restype = ctypes.c_int

    lib.mcts_init_roots.argtypes = [c_vp, c_f32_p, c_f32_p, ctypes.c_float]
    lib.mcts_init_roots.restype = ctypes.c_int

    lib.mcts_select_batch.argtypes = [c_vp, c_f32_p, c_u8_p]
    lib.mcts_select_batch.restype = ctypes.c_int

    lib.mcts_expand_and_backup_batch.argtypes = [
        c_vp, ctypes.c_int, c_f32_p, c_f32_p, c_f32_p
    ]
    lib.mcts_expand_and_backup_batch.restype = ctypes.c_int

    lib.mcts_get_root_stats.argtypes = [
        c_vp, c_i32_p, c_i32_p, c_f32_p, c_i32_p, c_f64_p, c_f64_p
    ]
    lib.mcts_get_root_stats.restype = ctypes.c_int

    lib.mcts_solve_endgame.argtypes = [
        c_vp,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        c_i32_p, c_i32_p, c_i32_p, c_u64_p,
    ]
    lib.mcts_solve_endgame.restype = ctypes.c_int

    lib.rollout_create.argtypes = []
    lib.rollout_create.restype = c_vp

    lib.rollout_free.argtypes = [c_vp]
    lib.rollout_free.restype = None

    lib.rollout_set_shared_root.argtypes = [c_vp, ctypes.c_int]
    lib.rollout_set_shared_root.restype = None

    lib.rollout_start.argtypes = [
        c_vp, c_vp,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, c_i32_p, c_i32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_double,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double,
    ]
    lib.rollout_start.restype = ctypes.c_int

    lib.rollout_gather_active.argtypes = [c_vp, ctypes.c_int, c_f32_p, c_u8_p]
    lib.rollout_gather_active.restype = ctypes.c_int

    lib.rollout_step_active.argtypes = [c_vp, ctypes.c_int, c_f32_p, c_f32_p, c_u8_p]
    lib.rollout_step_active.restype = ctypes.c_int

    lib.rollout_gather_leaves.argtypes = [c_vp, ctypes.c_int, c_f32_p]
    lib.rollout_gather_leaves.restype = ctypes.c_int

    lib.rollout_finish.argtypes = [c_vp, ctypes.c_int, c_f32_p, c_f64_p, c_f64_p]
    lib.rollout_finish.restype = ctypes.c_int

    lib.mcts_debug_reconstruct_obs.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64,
        c_f32_p, c_u8_p, c_u64_p,
    ]
    lib.mcts_debug_reconstruct_obs.restype = ctypes.c_int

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

    _MCTS_LIB = lib
    return lib


def _recover_empty_order(view: View, rules: Rules = DEFAULT_RULES) -> tuple[int, ...]:
    """Recover ``empty_order`` for a 2-player View without full state replay in the common case."""
    c0, c1 = int(view.counts[0]), int(view.counts[1])
    if c0 > 0 and c1 > 0:
        return ()
    if c0 == 0 and c1 > 0:
        return (0,)
    if c1 == 0 and c0 > 0:
        return (1,)

    # Rare case: both players currently have 0 cards — replay public play log
    n = rules.num_players
    counts = [rules.hand_size] * n
    pile = DECK_SIZE - n * rules.hand_size
    empty: list[int] = []
    plays = view.plays
    idx = 0
    while idx < len(plays):
        end = idx + 1
        while end < len(plays) and not plays[end].opens_trick:
            end += 1
        winner: int | None = None
        for play in plays[idx:end]:
            counts[play.seat] -= len(play.cards)
            if play.cards:
                winner = play.seat
            if play.went_out and play.seat not in empty:
                empty.append(play.seat)
        closed = end < len(plays) or view.incumbent is None
        if closed and winner is not None:
            refilled: set[int] = set()
            for off in range(1, n + 1):
                seat = (winner + off) % n
                need = rules.hand_size - counts[seat]
                take = min(need, pile)
                counts[seat] += take
                pile -= take
                if take:
                    refilled.add(seat)
            empty = [s for s in empty if s not in refilled]
        idx = end
    return tuple(empty)


def extract_public_root(view: View, rules: Rules = DEFAULT_RULES) -> dict[str, int]:
    """Pack a 2-player ``View`` into integer/bitmask fields for ``_fastmcts.c``."""
    own_hand = 0
    for c in view.hand:
        own_hand |= 1 << CARD_INDEX[c]
    played_bits = 0
    for c in view.played:
        played_bits |= 1 << CARD_INDEX[c]
    trick_bits = 0
    trick_points = 0
    for c in view.trick_cards:
        trick_bits |= 1 << CARD_INDEX[c]
        trick_points += CARD_POINT_TABLE[c]

    inc = view.incumbent
    if inc is None:
        inc_kind = -1
        inc_family = -1
        inc_tier = 0
        inc_size = 0
        inc_top_rank = -1
        inc_top_suit = -1
    else:
        inc_kind = _KIND_CODE[inc.kind]
        fam = inc.family
        inc_family = -1 if fam is None else int(fam)
        inc_tier = int(inc.tier)
        inc_size = int(inc.size)
        inc_top_rank, inc_top_suit = inc.top_key

    empty = _recover_empty_order(view, rules)
    root_seat = int(view.seat)
    return {
        "own_hand": own_hand,
        "played_bits": played_bits,
        "trick_bits": trick_bits,
        "rev0": CARD_INDEX[view.revealed[0]],
        "rev1": CARD_INDEX[view.revealed[1]],
        "score0": int(view.scores[0]),
        "score1": int(view.scores[1]),
        "opp_count": int(view.counts[1 - root_seat]),
        "draw_count": int(view.draw_count),
        "trick_points": int(trick_points),
        "root_seat": root_seat,
        "last_player": -1 if view.last_player is None else int(view.last_player),
        "inc_kind": inc_kind,
        "inc_family": inc_family,
        "inc_tier": inc_tier,
        "inc_size": inc_size,
        "inc_top_rank": int(inc_top_rank),
        "inc_top_suit": int(inc_top_suit),
        "empty_len": len(empty),
        "empty0": int(empty[0]) if len(empty) > 0 else 0,
        "empty1": int(empty[1]) if len(empty) > 1 else 0,
    }


@dataclass(frozen=True)
class ISMCTSConfig:
    """Configuration for C-accelerated multi-ply search (IS-MCTS or wide paired rollout)."""

    search_mode: str = "mcts"  # "mcts" or "rollout"
    num_worlds: int = 32
    sims_per_world: int = 25
    shared_root: bool = True
    c_puct: float = 1.5
    fpu_reduction: float = 0.25
    leaf_bias: float = 0.09
    value_scale: float = 2.0
    terminal_mode: str = "arcsin"  # "arcsin" or "margin"
    root_prior_temp: float = 1.5
    node_prior_temp: float = 1.0
    root_uniform_eps: float = 0.0
    max_root_actions: int = 0
    selection: str = "q_prior"  # "visits", "q", "q_prior", "votes"
    prior_weight: float = 0.03
    q_shrink_n: float = 16.0
    # Wide paired-world rollout / 2-ply opponent-branching knobs (search_mode="rollout")
    max_candidates: int = 6
    trunc_ply: int = 3
    max_rollout_ply: int = 24
    root_turn: bool = True
    opp_branch_mode: int = 0  # 0=off, 1=minimax top-2, 2=expectimax top-2
    opp_branch_thresh: float = 0.15
    # Exact C empty-draw alpha-beta minimax
    use_endgame: bool = True
    endgame_mode: str = "win_first"  # "win_first" or "margin"
    endgame_node_budget: int = 2_000_000


class ISMCTSPolicy:
    """C-accelerated multi-ply Information-Set MCTS implementing ``Policy``.

    Supports both CPU and CUDA inference with batched single-trunk
    ``Agent.policy_logits_and_value`` calls and exact C empty-draw minimax.
    """

    def __init__(
        self,
        agent: Agent | NumpyAgent,
        rules: Rules = DEFAULT_RULES,
        *,
        config: ISMCTSConfig | None = None,
        device: Any = "cpu",
        seed: int | None = None,
    ) -> None:
        self.rules = rules
        self.config = config or ISMCTSConfig()
        self._use_numpy = isinstance(agent, NumpyAgent)
        if self._use_numpy:
            self.device: Any = None
            self.agent: Any = agent
            self.base_policy: Any = NumpyNeuralPolicy(
                agent, rules=rules, sample=False, seed=seed
            )
            self._nvec = [int(v) for v in agent.nvec]
        else:
            import torch

            from .networks import NeuralPolicy

            self.device = torch.device(device)
            self.agent = agent.to(self.device).eval()
            self.base_policy = NeuralPolicy(
                self.agent, rules=rules, device=self.device, sample=False, seed=seed
            )
            self._nvec = [int(v) for v in self.agent.nvec.tolist()]
        self._has_suit = len(self._nvec) > 1 and self._nvec[1] == 4
        self._seed = int(seed) if seed is not None else 1

        self._can_use_c = (
            rules == DEFAULT_RULES
            and getattr(self.agent, "seq_len", 0) == 0
            and getattr(self.agent, "event_len", 0) == 0
            and self.agent.obs_dim == OBS_DIM
            and self._nvec[0] == NUM_ACTIONS
        )
        self._lib = load_mcts_lib() if self._can_use_c else None
        self._sess: int | None = None
        self._rb: int | None = None
        if self._lib is not None:
            self._sess = self._lib.mcts_create(ctypes.c_uint64(self._seed & ((1 << 64) - 1)))
            if self.config.search_mode == "rollout":
                self._rb = self._lib.rollout_create()

        k = max(1, int(self.config.num_worlds))
        self._root_obs = np.empty(OBS_DIM, dtype=np.float32)
        self._root_mask = np.empty(NUM_ACTIONS, dtype=np.uint8)
        self._batch_obs = np.empty((k, OBS_DIM), dtype=np.float32)
        self._batch_mask = np.empty((k, NUM_ACTIONS), dtype=np.uint8)
        roll_cap = max(1, k * max(1, int(self.config.max_candidates)) * (2 if self.config.opp_branch_mode > 0 else 1))
        self._roll_obs = np.empty((roll_cap, OBS_DIM), dtype=np.float32) if self.config.search_mode == "rollout" else None
        self._roll_mask = np.empty((roll_cap, NUM_ACTIONS), dtype=np.uint8) if self.config.search_mode == "rollout" else None
        self._roll_q = np.empty(NUM_ACTIONS, dtype=np.float64)
        self._roll_se = np.empty(NUM_ACTIONS, dtype=np.float64)

        self._out_ids = np.empty(NUM_ACTIONS, dtype=np.int32)
        self._out_suits = np.empty(NUM_ACTIONS, dtype=np.int32)
        self._out_priors = np.empty(NUM_ACTIONS, dtype=np.float32)
        self._out_visits = np.empty(NUM_ACTIONS, dtype=np.int32)
        self._out_q = np.empty(NUM_ACTIONS, dtype=np.float64)
        self._out_votes = np.empty(NUM_ACTIONS, dtype=np.float64)

        self._c_f32_p = ctypes.POINTER(ctypes.c_float)
        self._c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        self._c_i32_p = ctypes.POINTER(ctypes.c_int32)
        self._c_f64_p = ctypes.POINTER(ctypes.c_double)

        self.stats: dict[str, Any] = {
            "decisions": 0,
            "forced": 0,
            "searched": 0,
            "changed_from_raw": 0,
            "endgame_calls": 0,
            "endgame_solved": 0,
            "endgame_nodes": 0,
            "total_sims": 0,
            "total_nn_batches": 0,
            "total_nn_evals": 0,
            "total_ms": 0.0,
        }

    def close(self) -> None:
        if self._rb is not None and self._lib is not None:
            self._lib.rollout_free(self._rb)
            self._rb = None
        if self._sess is not None and self._lib is not None:
            self._lib.mcts_free(self._sess)
            self._sess = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reseed(self, seed: int) -> None:
        self._seed = int(seed)
        if self._sess is not None and self._lib is not None:
            self._lib.mcts_reseed(self._sess, ctypes.c_uint64(self._seed & ((1 << 64) - 1)))

    def value_and_outcome(self, view: View) -> tuple[float, float | None]:
        return self.base_policy.value_and_outcome(view)

    def _eval_batch(self, obs_np: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        if self._use_numpy:
            logits, values = self.agent.policy_logits_and_value(obs_np)
            tpl = np.ascontiguousarray(logits[:, :NUM_ACTIONS], dtype=np.float32)
            suit = (
                np.ascontiguousarray(
                    logits[:, NUM_ACTIONS : NUM_ACTIONS + 4], dtype=np.float32
                )
                if self._has_suit
                else None
            )
            val = np.ascontiguousarray(values, dtype=np.float32)
            return tpl, suit, val
        import torch

        with torch.inference_mode():
            x = torch.from_numpy(obs_np).to(self.device, non_blocking=False)
            logits, values = self.agent.policy_logits_and_value(x)
            tpl = np.ascontiguousarray(
                logits[:, :NUM_ACTIONS].to(dtype=torch.float32, device="cpu").numpy()
            )
            suit = (
                np.ascontiguousarray(
                    logits[:, NUM_ACTIONS : NUM_ACTIONS + 4]
                    .to(dtype=torch.float32, device="cpu")
                    .numpy()
                )
                if self._has_suit
                else None
            )
            val = np.ascontiguousarray(
                values.to(dtype=torch.float32, device="cpu").numpy()
            )
            return tpl, suit, val

    def _try_endgame(self, pr: dict[str, int]) -> tuple[int, int | None] | None:
        cfg = self.config
        if not cfg.use_endgame or pr["draw_count"] != 0 or self._lib is None or self._sess is None:
            return None
        self.stats["endgame_calls"] += 1
        best_tpl = ctypes.c_int32(-1)
        best_suit = ctypes.c_int32(-1)
        best_val = ctypes.c_int32(0)
        nodes = ctypes.c_uint64(0)
        eg_mode = 1 if cfg.endgame_mode == "win_first" else 0
        rc = self._lib.mcts_solve_endgame(
            self._sess,
            pr["own_hand"], pr["played_bits"], pr["trick_bits"],
            pr["rev0"], pr["rev1"],
            pr["score0"], pr["score1"],
            pr["opp_count"], pr["trick_points"],
            pr["root_seat"], pr["last_player"],
            pr["inc_kind"], pr["inc_family"], pr["inc_tier"],
            pr["inc_size"], pr["inc_top_rank"], pr["inc_top_suit"],
            pr["empty_len"], pr["empty0"], pr["empty1"],
            eg_mode,
            int(cfg.endgame_node_budget),
            0,  # preserve TT across consecutive endgame turns in the same game
            ctypes.byref(best_tpl),
            ctypes.byref(best_suit),
            ctypes.byref(best_val),
            ctypes.byref(nodes),
        )
        self.stats["endgame_nodes"] += int(nodes.value)
        if rc == 1 and best_tpl.value >= 0:
            self.stats["endgame_solved"] += 1
            s = None if best_suit.value < 0 else int(best_suit.value)
            return int(best_tpl.value), s
        return None

    def _select_root_action(
        self,
        n_edges: int,
        *,
        raw_log_pi: np.ndarray | None = None,
        v_root_norm: float = 0.0,
    ) -> tuple[int, int | None]:
        cfg = self.config
        ids = self._out_ids[:n_edges]
        suits = self._out_suits[:n_edges]
        priors = self._out_priors[:n_edges]
        visits = self._out_visits[:n_edges]
        qs = self._out_q[:n_edges]
        votes = self._out_votes[:n_edges]

        n0 = max(0.0, float(cfg.q_shrink_n))
        v_f = visits.astype(np.float64)
        q_clean = np.where(visits > 0, qs, v_root_norm)
        q_shrunk = (v_f * q_clean + n0 * v_root_norm) / np.maximum(v_f + n0, 1.0)

        if cfg.selection == "q":
            visited = visits > 0
            if np.any(visited):
                scores = np.where(visited, q_shrunk, -1e9)
                best_i = int(np.argmax(scores))
            else:
                best_i = 0
        elif cfg.selection == "q_prior":
            visited = visits > 0
            if np.any(visited):
                if raw_log_pi is not None:
                    log_p = raw_log_pi[ids]
                else:
                    log_p = np.log(np.maximum(priors.astype(np.float64), 1e-12))
                scores = np.where(visited, q_shrunk + float(cfg.prior_weight) * log_p, -1e9)
                best_i = int(np.argmax(scores))
            else:
                best_i = 0
        elif cfg.selection == "votes" and not cfg.shared_root:
            best_v = float(np.max(votes))
            tied = np.flatnonzero(votes == best_v)
            if len(tied) == 1:
                best_i = int(tied[0])
            else:
                best_i = int(tied[np.argmax(visits[tied])])
        else:
            # "visits": argmax total visit count (tie-break by Q, then prior order)
            max_n = int(np.max(visits))
            if max_n <= 0:
                best_i = 0
            else:
                tied = np.flatnonzero(visits == max_n)
                if len(tied) == 1:
                    best_i = int(tied[0])
                else:
                    best_i = int(tied[np.argmax(q_shrunk[tied])])

        tpl = int(ids[best_i])
        suit = None if int(suits[best_i]) < 0 else int(suits[best_i])
        return tpl, suit

    def _eval_logits_only(
        self, obs_np: np.ndarray, *, chunk: int = 512
    ) -> tuple[np.ndarray, np.ndarray | None]:
        n = int(obs_np.shape[0])
        if self._use_numpy:
            if n <= chunk:
                logits = self.agent.policy_logits(obs_np)
                tpl = np.ascontiguousarray(logits[:, :NUM_ACTIONS], dtype=np.float32)
                suit = (
                    np.ascontiguousarray(
                        logits[:, NUM_ACTIONS : NUM_ACTIONS + 4], dtype=np.float32
                    )
                    if self._has_suit
                    else None
                )
                return tpl, suit
            tpl_out = np.empty((n, NUM_ACTIONS), dtype=np.float32)
            suit_out = np.empty((n, 4), dtype=np.float32) if self._has_suit else None
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                logits = self.agent.policy_logits(obs_np[start:end])
                tpl_out[start:end] = logits[:, :NUM_ACTIONS]
                if suit_out is not None:
                    suit_out[start:end] = logits[:, NUM_ACTIONS : NUM_ACTIONS + 4]
            return tpl_out, suit_out

        import torch

        with torch.inference_mode():
            if n <= chunk:
                x = torch.from_numpy(obs_np).to(self.device, non_blocking=False)
                logits = self.agent.policy_logits(x)
                tpl = np.ascontiguousarray(
                    logits[:, :NUM_ACTIONS].to(dtype=torch.float32, device="cpu").numpy()
                )
                suit = (
                    np.ascontiguousarray(
                        logits[:, NUM_ACTIONS : NUM_ACTIONS + 4]
                        .to(dtype=torch.float32, device="cpu")
                        .numpy()
                    )
                    if self._has_suit
                    else None
                )
                return tpl, suit

            tpl_out = np.empty((n, NUM_ACTIONS), dtype=np.float32)
            suit_out = np.empty((n, 4), dtype=np.float32) if self._has_suit else None
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                x = torch.from_numpy(obs_np[start:end]).to(self.device, non_blocking=False)
                logits = self.agent.policy_logits(x)
                tpl_out[start:end] = (
                    logits[:, :NUM_ACTIONS].to(dtype=torch.float32, device="cpu").numpy()
                )
                if suit_out is not None:
                    suit_out[start:end] = (
                        logits[:, NUM_ACTIONS : NUM_ACTIONS + 4]
                        .to(dtype=torch.float32, device="cpu")
                        .numpy()
                    )
            return tpl_out, suit_out

    def _eval_values_only(self, obs_np: np.ndarray, *, chunk: int = 512) -> np.ndarray:
        n = int(obs_np.shape[0])
        if self._use_numpy:
            if n <= chunk:
                return np.ascontiguousarray(
                    self.agent.get_value(obs_np).reshape(-1), dtype=np.float32
                )
            out = np.empty(n, dtype=np.float32)
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                out[start:end] = self.agent.get_value(obs_np[start:end]).reshape(-1)
            return out

        import torch

        with torch.inference_mode():
            if n <= chunk:
                x = torch.from_numpy(obs_np).to(self.device, non_blocking=False)
                vals = self.agent.get_value(x).squeeze(-1)
                return np.ascontiguousarray(vals.to(dtype=torch.float32, device="cpu").numpy())
            out = np.empty(n, dtype=np.float32)
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                x = torch.from_numpy(obs_np[start:end]).to(self.device, non_blocking=False)
                out[start:end] = (
                    self.agent.get_value(x).squeeze(-1).to(dtype=torch.float32, device="cpu").numpy()
                )
            return out

    def _act_rollout(self, view: View, pr: dict[str, int], t0: float) -> tuple[int, int | None]:
        cfg = self.config
        if self._rb is None:
            self._rb = self._lib.rollout_create()
        self._lib.rollout_set_shared_root(self._rb, 1 if cfg.shared_root else 0)

        # Encode root obs & legal mask directly (torch-free)
        encode_observation_into(view, self.rules, self._root_obs)
        mask_int = int(view.mask) & ((1 << NUM_ACTIONS) - 1)
        legal_ids_list = []
        m = mask_int
        while m:
            low = m & -m
            legal_ids_list.append(low.bit_length() - 1)
            m ^= low

        root_tpl, root_suit = self._eval_logits_only(self._root_obs[None, :])
        self.stats["total_nn_batches"] += 1
        self.stats["total_nn_evals"] += 1

        logits_1d = root_tpl[0].astype(np.float64)
        legal_arr = np.asarray(legal_ids_list, dtype=np.int32)
        legal_logits = logits_1d[legal_arr]
        order = np.argsort(-legal_logits, kind="stable")
        c_max = max(1, int(cfg.max_candidates))
        cand_ids = np.ascontiguousarray(legal_arr[order[:c_max]], dtype=np.int32)
        n_cands = int(len(cand_ids))
        best_suit = int(np.argmax(root_suit[0])) if root_suit is not None else -1
        cand_suits = np.full(n_cands, best_suit, dtype=np.int32)

        if n_cands <= 1:
            self.stats["total_ms"] += (time.perf_counter() - t0) * 1000.0
            return int(cand_ids[0]), (None if best_suit < 0 else best_suit)

        # True untempered log-prior over ALL legal actions
        l_max = float(np.max(legal_logits))
        lse = l_max + math.log(float(np.sum(np.exp(np.maximum(legal_logits - l_max, -60.0)))))
        cand_log_pi = logits_1d[cand_ids] - lse

        k = int(cfg.num_worlds)
        term_mode = 1 if cfg.terminal_mode == "arcsin" else 0
        n_slots = self._lib.rollout_start(
            self._sess,
            self._rb,
            pr["own_hand"], pr["played_bits"], pr["trick_bits"],
            pr["rev0"], pr["rev1"],
            pr["score0"], pr["score1"],
            pr["opp_count"], pr["draw_count"], pr["trick_points"],
            pr["root_seat"], pr["last_player"],
            pr["inc_kind"], pr["inc_family"], pr["inc_tier"],
            pr["inc_size"], pr["inc_top_rank"], pr["inc_top_suit"],
            pr["empty_len"], pr["empty0"], pr["empty1"],
            k,
            n_cands,
            cand_ids.ctypes.data_as(self._c_i32_p),
            cand_suits.ctypes.data_as(self._c_i32_p),
            int(cfg.trunc_ply),
            int(cfg.max_rollout_ply),
            1 if cfg.root_turn else 0,
            int(cfg.opp_branch_mode),
            float(cfg.opp_branch_thresh),
            term_mode,
            1 if self._has_suit else 0,
            float(cfg.leaf_bias),
            float(cfg.value_scale),
        )
        if n_slots <= 0:
            return self.base_policy.act(view)

        max_cap = n_slots * (2 if cfg.opp_branch_mode > 0 else 1)
        if self._roll_obs is None or self._roll_obs.shape[0] < max_cap:
            self._roll_obs = np.empty((max_cap, OBS_DIM), dtype=np.float32)
            self._roll_mask = np.empty((max_cap, NUM_ACTIONS), dtype=np.uint8)

        # Step rollouts in lockstep C batches
        while True:
            n_act = self._lib.rollout_gather_active(
                self._rb,
                self._roll_obs.shape[0],
                self._roll_obs.ctypes.data_as(self._c_f32_p),
                self._roll_mask.ctypes.data_as(self._c_u8_p),
            )
            if n_act < 0:
                return self.base_policy.act(view)
            if n_act == 0:
                break
            tpl_b, suit_b = self._eval_logits_only(self._roll_obs[:n_act])
            self.stats["total_nn_batches"] += 1
            self.stats["total_nn_evals"] += n_act
            new_slots = self._lib.rollout_step_active(
                self._rb,
                n_act,
                tpl_b.ctypes.data_as(self._c_f32_p),
                suit_b.ctypes.data_as(self._c_f32_p) if suit_b is not None else None,
                self._roll_mask[:n_act].ctypes.data_as(self._c_u8_p),
            )
            if new_slots < 0:
                return self.base_policy.act(view)
            if new_slots > self._roll_obs.shape[0]:
                self._roll_obs = np.empty((new_slots, OBS_DIM), dtype=np.float32)
                self._roll_mask = np.empty((new_slots, NUM_ACTIONS), dtype=np.uint8)

        # Evaluate all non-terminal leaves in ONE batched critic call
        n_leaf = self._lib.rollout_gather_leaves(
            self._rb,
            self._roll_obs.shape[0],
            self._roll_obs.ctypes.data_as(self._c_f32_p),
        )
        if n_leaf < 0:
            return self.base_policy.act(view)
        if n_leaf > 0:
            leaf_vals = self._eval_values_only(self._roll_obs[:n_leaf])
            self.stats["total_nn_batches"] += 1
            self.stats["total_nn_evals"] += n_leaf
        else:
            leaf_vals = np.empty(0, dtype=np.float32)

        got = self._lib.rollout_finish(
            self._rb,
            n_leaf,
            leaf_vals.ctypes.data_as(self._c_f32_p) if n_leaf > 0 else None,
            self._roll_q.ctypes.data_as(self._c_f64_p),
            self._roll_se.ctypes.data_as(self._c_f64_p),
        )
        if got != n_cands:
            return self.base_policy.act(view)

        qs = self._roll_q[:n_cands]
        scores = qs + float(cfg.prior_weight) * cand_log_pi
        best_i = int(np.argmax(scores))
        chosen_tpl = int(cand_ids[best_i])
        chosen_suit = None if best_suit < 0 else best_suit

        self.stats["searched"] += 1
        self.stats["total_sims"] += n_slots
        if best_i != 0:
            self.stats["changed_from_raw"] += 1
        self.stats["total_ms"] += (time.perf_counter() - t0) * 1000.0
        return chosen_tpl, chosen_suit

    def act(self, view: View) -> tuple[int, int | None]:
        t0 = time.perf_counter()
        self.stats["decisions"] += 1

        # Fast-path forced single legal move (no NN or tree needed)
        mask = int(view.mask) & ((1 << NUM_ACTIONS) - 1)
        if mask == 0:
            raise ValueError("ISMCTSPolicy was asked to act with no legal action")
        if (mask & (mask - 1)) == 0:
            self.stats["forced"] += 1
            self.stats["total_ms"] += (time.perf_counter() - t0) * 1000.0
            return mask.bit_length() - 1, None

        if self._lib is None or self._sess is None:
            return self.base_policy.act(view)

        pr = extract_public_root(view, self.rules)

        # Exact C empty-draw alpha-beta minimax when deck is empty
        eg_move = self._try_endgame(pr)
        if eg_move is not None:
            self.stats["total_ms"] += (time.perf_counter() - t0) * 1000.0
            return eg_move

        cfg = self.config
        if cfg.search_mode == "rollout":
            return self._act_rollout(view, pr, t0)

        k = int(cfg.num_worlds)
        if self._batch_obs.shape[0] < k:
            self._batch_obs = np.empty((k, OBS_DIM), dtype=np.float32)
            self._batch_mask = np.empty((k, NUM_ACTIONS), dtype=np.uint8)

        term_mode = 1 if cfg.terminal_mode == "arcsin" else 0
        n_legal = self._lib.mcts_start_search(
            self._sess,
            pr["own_hand"], pr["played_bits"], pr["trick_bits"],
            pr["rev0"], pr["rev1"],
            pr["score0"], pr["score1"],
            pr["opp_count"], pr["draw_count"], pr["trick_points"],
            pr["root_seat"], pr["last_player"],
            pr["inc_kind"], pr["inc_family"], pr["inc_tier"],
            pr["inc_size"], pr["inc_top_rank"], pr["inc_top_suit"],
            pr["empty_len"], pr["empty0"], pr["empty1"],
            k,
            1 if cfg.shared_root else 0,
            term_mode,
            int(cfg.max_root_actions),
            1 if self._has_suit else 0,
            float(cfg.c_puct),
            float(cfg.fpu_reduction),
            float(cfg.leaf_bias),
            float(cfg.value_scale),
            float(cfg.root_prior_temp),
            float(cfg.node_prior_temp),
            float(cfg.root_uniform_eps),
            self._root_obs.ctypes.data_as(self._c_f32_p),
            self._root_mask.ctypes.data_as(self._c_u8_p),
        )
        if n_legal <= 0:
            return self.base_policy.act(view)

        # Single root NN evaluation
        root_tpl, root_suit, root_val = self._eval_batch(self._root_obs[None, :])
        self.stats["total_nn_batches"] += 1
        self.stats["total_nn_evals"] += 1

        # Compute exact untempered log-prior over legal root actions for KL-regularized selection
        legal_bool = self._root_mask.astype(bool)
        masked_logits = np.where(legal_bool, root_tpl[0].astype(np.float64), -1e9)
        l_max = float(np.max(masked_logits))
        l_shift = masked_logits - l_max
        lse = l_max + math.log(float(np.sum(np.where(legal_bool, np.exp(np.maximum(l_shift, -60.0)), 0.0))))
        raw_log_pi = masked_logits - lse
        v_root_norm = max(
            -1.0,
            min(1.0, (float(root_val[0]) - float(cfg.leaf_bias)) / max(float(cfg.value_scale), 1e-6)),
        )

        n_edges = self._lib.mcts_init_roots(
            self._sess,
            root_tpl[0].ctypes.data_as(self._c_f32_p),
            root_suit[0].ctypes.data_as(self._c_f32_p) if root_suit is not None else None,
            ctypes.c_float(float(root_val[0])),
        )
        if n_edges <= 1:
            self.stats["total_ms"] += (time.perf_counter() - t0) * 1000.0
            return self.base_policy.act(view)

        # Run M lockstep batched iterations across K worlds
        sims = int(cfg.sims_per_world)
        for _ in range(sims):
            n_pending = self._lib.mcts_select_batch(
                self._sess,
                self._batch_obs.ctypes.data_as(self._c_f32_p),
                self._batch_mask.ctypes.data_as(self._c_u8_p),
            )
            if n_pending < 0:
                return self.base_policy.act(view)
            if n_pending == 0:
                continue
            tpl_b, suit_b, val_b = self._eval_batch(self._batch_obs[:n_pending])
            self.stats["total_nn_batches"] += 1
            self.stats["total_nn_evals"] += n_pending
            rc = self._lib.mcts_expand_and_backup_batch(
                self._sess,
                n_pending,
                tpl_b.ctypes.data_as(self._c_f32_p),
                suit_b.ctypes.data_as(self._c_f32_p) if suit_b is not None else None,
                val_b.ctypes.data_as(self._c_f32_p),
            )
            if rc != 0:
                return self.base_policy.act(view)

        got = self._lib.mcts_get_root_stats(
            self._sess,
            self._out_ids.ctypes.data_as(self._c_i32_p),
            self._out_suits.ctypes.data_as(self._c_i32_p),
            self._out_priors.ctypes.data_as(self._c_f32_p),
            self._out_visits.ctypes.data_as(self._c_i32_p),
            self._out_q.ctypes.data_as(self._c_f64_p),
            self._out_votes.ctypes.data_as(self._c_f64_p),
        )
        if got <= 0:
            return self.base_policy.act(view)

        chosen_tpl, chosen_suit = self._select_root_action(
            got, raw_log_pi=raw_log_pi, v_root_norm=v_root_norm
        )
        raw_top_tpl = int(self._out_ids[0])
        self.stats["searched"] += 1
        self.stats["total_sims"] += k * sims
        if chosen_tpl != raw_top_tpl:
            self.stats["changed_from_raw"] += 1
        self.stats["total_ms"] += (time.perf_counter() - t0) * 1000.0
        return chosen_tpl, chosen_suit


_ISMCTS_AGENT_CACHE: dict[tuple[str, str], Any] = {}


def ismcts_policy_from_ckpt(
    ckpt_path: str | Path,
    *,
    rules: Rules = DEFAULT_RULES,
    config: ISMCTSConfig | None = None,
    device: str = "cpu",
    seed: int | None = None,
) -> ISMCTSPolicy:
    """Build an :class:`ISMCTSPolicy` from a ``.pt`` or ``.npz`` checkpoint."""
    path_str = str(ckpt_path)
    if path_str.lower().endswith(".npz"):
        key = ("npz", path_str)
        agent = _ISMCTS_AGENT_CACHE.get(key)
        if agent is None:
            agent, _ = load_np_agent(ckpt_path)
            _ISMCTS_AGENT_CACHE[key] = agent
        return ISMCTSPolicy(agent, rules=rules, config=config, seed=seed)
    from .networks import load_agent

    key = (path_str, str(device))
    agent = _ISMCTS_AGENT_CACHE.get(key)
    if agent is None:
        agent, _ = load_agent(ckpt_path, device=device)
        agent.eval()
        _ISMCTS_AGENT_CACHE[key] = agent
    return ISMCTSPolicy(agent, rules=rules, config=config, device=device, seed=seed)
