"""Bit-exact parity and smoke tests for the C99 fastcore vectorized engine."""
from __future__ import annotations

import ctypes
import random

import numpy as np
import pytest

from seven523.actions import joint_mask_bits, legal_ids
from seven523.cards import CARD_INDEX, CARD_ORDER, card_key
from seven523.env import Seven523Env, encode_observation
from seven523.fastenv import _REW_CODE, FastCVecEnv, _load_c_lib
from seven523.game import Deal, Game
from seven523.policies import RandomBot
from seven523.rules import DEFAULT_RULES

lib = _load_c_lib()
pytestmark = pytest.mark.skipif(lib is None, reason="C99 fastcore library unavailable")


def test_c99_bit_exact_parity_with_python_game():
    """Every obs float, mask bit, score, and terminal state matches Python Game."""
    assert lib is not None
    game = Game(DEFAULT_RULES)
    rng = random.Random(2026)

    for g_idx in range(60):
        deck = list(CARD_ORDER)
        rng.shuffle(deck)
        deck_ids = np.array([CARD_INDEX[c] for c in deck], dtype=np.uint8)

        hands = (frozenset(deck[:7]), frozenset(deck[7:14]))
        draw_pile = tuple(deck[14:])
        revealed = (min(hands[0], key=card_key), min(hands[1], key=card_key))
        starter = 0 if card_key(revealed[0]) <= card_key(revealed[1]) else 1
        py_state = game.restore(
            Deal(hands=hands, draw_pile=draw_pile, revealed=revealed, starter=starter)
        )

        ptr = lib.vec_create(1, 0, 0, _REW_CODE["arcsin"], 1.0, 0.5, 0.0, 1.0)
        try:
            lib.vec_load_deck(
                ptr, 0, deck_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            )
            obs_c = np.empty((1, 161), dtype=np.float32)
            mask_c = np.empty((1, 138), dtype=np.float32)
            s0 = ctypes.c_int32()
            s1 = ctypes.c_int32()
            cur = ctypes.c_int32()
            done_c = ctypes.c_int32()
            dc = ctypes.c_int32()

            while not py_state.done:
                seat = py_state.current
                lib.vec_get_state_summary(
                    ptr,
                    0,
                    ctypes.byref(s0),
                    ctypes.byref(s1),
                    ctypes.byref(cur),
                    ctypes.byref(done_c),
                    ctypes.byref(dc),
                )
                assert (s0.value, s1.value) == py_state.scores
                assert cur.value == seat
                assert done_c.value == 0
                assert dc.value == len(py_state.draw_pile)

                py_v0 = game.view(py_state, 0)
                lib.vec_publish_learner(
                    ptr,
                    obs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    mask_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                py_obs0 = np.asarray(
                    encode_observation(py_v0, DEFAULT_RULES), dtype=np.float32
                )
                py_mask0 = np.asarray(
                    joint_mask_bits(py_v0.mask, (134, 4)), dtype=np.float32
                )
                assert np.array_equal(obs_c[0], py_obs0), f"game {g_idx} obs0"
                assert np.array_equal(mask_c[0], py_mask0), f"game {g_idx} mask0"

                py_v = game.view(py_state, seat)
                aid = rng.choice(legal_ids(py_v.mask))
                suit_py = rng.choice([None, 0, 1, 2, 3])
                suit_c = -1 if suit_py is None else suit_py

                py_state, _ = game.step(py_state, aid, suit_py)
                aid_arr = np.array([aid], dtype=np.int32)
                suit_arr = np.array([suit_c], dtype=np.int32)
                if seat == 0:
                    lib.vec_step_learner(
                        ptr,
                        aid_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        suit_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    )
                else:
                    id_arr = np.array([0], dtype=np.int32)
                    lib.vec_apply_opponent_actions(
                        ptr,
                        1,
                        id_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        aid_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        suit_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    )

            lib.vec_get_state_summary(
                ptr,
                0,
                ctypes.byref(s0),
                ctypes.byref(s1),
                ctypes.byref(cur),
                ctypes.byref(done_c),
                ctypes.byref(dc),
            )
            assert (s0.value, s1.value) == py_state.scores
            assert done_c.value == 1
            assert dc.value == 0
        finally:
            lib.vec_free(ptr)


@pytest.mark.parametrize(
    ("mode", "cap"),
    [
        ("terminal", None),
        ("trick_diff", None),
        ("win", None),
        ("trick_diff_win", None),
        ("terminal_win", None),
        ("saturate", 0.3),
        ("arcsin", None),
    ],
)
def test_fast_c_vec_env_reward_modes_smoke(mode: str, cap: float | None):
    """FastCVecEnv runs cleanly across all 7 reward modes and resets on SAME_STEP."""
    opponents = [[RandomBot(random.Random(i)), RandomBot(random.Random(i + 10))] for i in range(4)]
    env = FastCVecEnv(
        DEFAULT_RULES,
        learner=0,
        opponents=opponents,
        seed=7,
        reward_shaping=mode,
        reward_cap=cap,
    )
    try:
        obs, _ = env.reset(seed=7)
        assert obs.shape == (4, 161)
        finished = 0
        for _ in range(120):
            acts = np.zeros((4, 2), dtype=np.int64)
            for i in range(4):
                legal = np.flatnonzero(env.mask_buf[i, :134] > 0.5)
                assert len(legal) > 0
                acts[i, 0] = int(legal[0])
                acts[i, 1] = 0
            obs, rew, term, trunc, info = env.step(acts)
            assert obs.shape == (4, 161)
            assert np.all(np.isfinite(rew))
            assert not np.any(trunc)
            if np.any(term):
                finished += int(term.sum())
                assert "final_info" in info
                assert "episode" in info["final_info"]
                assert "outcome" in info["final_info"]
                assert "reward_jump" in info["final_info"]
        assert finished >= 4
    finally:
        env.close()
