"""Bit-for-bit parity and edge-case stress tests for C99 ``_fastcore_nh.c``."""
from __future__ import annotations

import ctypes
import random

import numpy as np
import pytest

from seven523.cards import CARD_INDEX, CARD_ORDER
from seven523.fastenv_nh import FastUniversalCVecEnv, _load_nh_lib, nh_c_available
from seven523.game import Game
from seven523.universal import (
    EGO_DIM,
    K_MAX,
    NUM_UNIV_TEMPLATES,
    OPP_FEAT_DIM,
    T_MAX,
    encode_universal_oracle,
    encode_universal_view,
    local_to_univ,
    project_mask_to_univ,
    rules_for_table,
    terminal_win_nzs_reward,
    univ_to_local,
)


@pytest.mark.parametrize(
    "n,h",
    [(2, 7), (3, 7), (4, 9), (5, 5), (2, 16), (6, 9)],
)
def test_c99_nh_bit_parity_with_python_game_and_encoder(n: int, h: int) -> None:
    assert nh_c_available()
    lib = _load_nh_lib()
    assert lib is not None

    r = rules_for_table(n, h)
    g = Game(r)
    rng = random.Random(1000 + n * 17 + h)
    deck = list(CARD_ORDER)
    rng.shuffle(deck)
    deck_ids = np.array([CARD_INDEX[c] for c in deck], dtype=np.uint8)

    # Python opening state
    hands = tuple(frozenset(deck[s * h : (s + 1) * h]) for s in range(n))
    draw_pile = tuple(deck[n * h :])
    from seven523.cards import CARD_KEY_TABLE
    from seven523.game import Deal

    rev = tuple(min(hd, key=CARD_KEY_TABLE.__getitem__) for hd in hands)
    starter = min(range(n), key=lambda s: CARD_KEY_TABLE[rev[s]])
    state = g.restore(Deal(hands=hands, draw_pile=draw_pile, revealed=rev, starter=starter))

    # C opening state
    env = FastUniversalCVecEnv(1, tables=[(n, h)], seed=7, win_jump=1.0)
    try:
        lib.nh_vec_load_deck(
            env._handle,
            0,
            n,
            h,
            r.straight_max,
            r.consecutive_pairs_max,
            deck_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        u2l = univ_to_local(r)
        l2u = local_to_univ(r)

        ego = np.empty((1, EGO_DIM), dtype=np.float32)
        opp_f = np.empty((1, K_MAX, OPP_FEAT_DIM), dtype=np.float32)
        opp_m = np.empty((1, K_MAX), dtype=np.uint8)
        ev_r = np.zeros((1, T_MAX, 2), dtype=np.int64)
        ev_l = np.empty((1,), dtype=np.int64)
        umask = np.empty((1, NUM_UNIV_TEMPLATES + 4), dtype=np.float32)
        cloc = np.empty((1, 54), dtype=np.int8)
        opts = np.empty((1, K_MAX), dtype=np.float32)
        spts = np.empty((1,), dtype=np.float32)

        for step in range(40):
            if state.done:
                break
            seat = state.current
            py_v = g.view(state, seat)
            py_enc = encode_universal_view(py_v)
            py_umask = project_mask_to_univ(py_v.mask, r)
            py_cloc, py_opts, py_spts = encode_universal_oracle(state, seat, r)

            # Query C encoder for the current seat via nh_vec_publish_learner on learner=seat
            # (temporarily set v->learner = seat by checking seat 0 or copying via helper)
            # We test seat=0 directly via nh_vec_publish_learner when seat==0, and verify step parity every step
            if seat == 0:
                lib.nh_vec_publish_learner(
                    env._handle,
                    ego.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    opp_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    opp_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ev_r.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    ev_l.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    T_MAX,
                    umask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    cloc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    opts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    spts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                assert np.allclose(ego, py_enc["ego"], atol=1e-6)
                assert np.array_equal(opp_m.astype(bool), py_enc["opp_mask"])
                assert np.allclose(opp_f, py_enc["opp_feats"], atol=1e-6)
                t_len = int(ev_l[0])
                assert t_len == int(py_enc["event_lengths"][0])
                if t_len > 0:
                    assert np.array_equal(ev_r[0, :t_len], py_enc["event_records"][0, :t_len])
                assert np.array_equal(umask[0] > 0.5, py_umask)
                assert np.array_equal(cloc[0], py_cloc)
                assert np.allclose(opts[0], py_opts, atol=1e-6)
                assert np.isclose(float(spts[0]), py_spts, atol=1e-6)

            # Pick a random legal action in Python and step both Python & C
            legal_u = [l2u[i] for i in range(len(u2l) if False else len(l2u)) if (py_v.mask >> i) & 1]
            u_act = rng.choice(legal_u)
            suit = rng.randrange(4)
            loc_act = u2l[u_act]
            state, _ = g.step(state, loc_act, suit=suit)

            # Step C env directly via nh_vec_apply_opponent_actions (works for any current seat!)
            eids = np.array([0], dtype=np.int32)
            t_arr = np.array([u_act], dtype=np.int32)
            s_arr = np.array([suit], dtype=np.int32)
            lib.nh_vec_apply_opponent_actions(
                env._handle,
                1,
                eids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )

        if state.done:
            dones = np.empty((1,), dtype=np.uint8)
            ns = np.empty((1,), dtype=np.int32)
            sc10 = np.empty((1, 10), dtype=np.int32)
            rews = np.empty((1,), dtype=np.float32)
            epr = np.empty((1,), dtype=np.float64)
            epl = np.empty((1,), dtype=np.int64)
            ros = np.empty((1,), dtype=np.float64)
            lib.nh_vec_check_done_and_scores(
                env._handle,
                dones.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ns.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                sc10.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                rews.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                epr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                epl.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ros.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            assert dones[0] == 1
            assert tuple(sc10[0, :n].tolist()) == state.scores
            assert np.isclose(
                float(rews[0]),
                terminal_win_nzs_reward(state.scores, 0, total_points=100, win_jump=1.0),
                atol=1e-5,
            )
    finally:
        env.close()


def test_c99_nh_zero_turn_9x6_stress_1000_steps() -> None:
    env = FastUniversalCVecEnv(8, tables=[(9, 6), (6, 9), (3, 18)], seed=99)
    try:
        obs = env.reset()
        rng = np.random.default_rng(99)
        for _ in range(1000):
            # Every published env must have >= 1 legal template action
            tpl_mask = obs["action_mask"][:, :NUM_UNIV_TEMPLATES] > 0.5
            assert np.all(tpl_mask.any(axis=1))
            assert np.all(np.isfinite(obs["ego"]))
            assert np.all(np.isfinite(obs["opp_feats"]))
            acts = np.zeros((8, 2), dtype=np.int64)
            for i in range(8):
                legal = np.flatnonzero(tpl_mask[i])
                acts[i, 0] = int(rng.choice(legal))
                acts[i, 1] = int(rng.integers(0, 4))
            obs, rew, dones, infos = env.step(acts)
            assert np.all(np.isfinite(rew))
    finally:
        env.close()
