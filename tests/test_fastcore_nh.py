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
    arcsin_nzs_reward,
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


@pytest.mark.parametrize("n,h", [(2, 7), (3, 7), (4, 9)])
def test_c99_nh_arcsin_nzs_reward_parity(n: int, h: int) -> None:
    r = rules_for_table(n, h)
    g = Game(r)
    rng = random.Random(500 + n * 13 + h)
    deck = list(CARD_ORDER)
    rng.shuffle(deck)
    deck_ids = np.array([CARD_INDEX[c] for c in deck], dtype=np.uint8)
    from seven523.cards import CARD_KEY_TABLE
    from seven523.game import Deal

    hands = tuple(frozenset(deck[s * h : (s + 1) * h]) for s in range(n))
    draw_pile = tuple(deck[n * h :])
    rev = tuple(min(hd, key=CARD_KEY_TABLE.__getitem__) for hd in hands)
    starter = min(range(n), key=lambda s: CARD_KEY_TABLE[rev[s]])
    state = g.restore(Deal(hands=hands, draw_pile=draw_pile, revealed=rev, starter=starter))

    env = FastUniversalCVecEnv(1, tables=[(n, h)], seed=7, win_jump=1.0, arcsin_mix=0.5)
    lib = _load_nh_lib()
    assert lib is not None
    try:
        lib.nh_vec_load_deck(
            env._handle, 0, n, h, r.straight_max, r.consecutive_pairs_max,
            deck_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        l2u = local_to_univ(r)
        while not state.done:
            py_v = g.view(state, state.current)
            legal = [i for i in range(len(l2u)) if (py_v.mask >> i) & 1]
            loc_act = rng.choice(legal)
            u_act = l2u[loc_act]
            state, _ = g.step(state, loc_act)
            eids = np.array([0], dtype=np.int32)
            t_arr = np.array([u_act], dtype=np.int32)
            s_arr = np.array([0], dtype=np.int32)
            lib.nh_vec_apply_opponent_actions(
                env._handle, 1,
                eids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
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
        assert np.isclose(
            float(rews[0]),
            arcsin_nzs_reward(state.scores, 0, total_points=100, win_jump=1.0, arcsin_mix=0.5),
            atol=1e-5,
        )
    finally:
        env.close()


def test_collect_rollout_multi_trick_fp32_logprob_and_value_parity() -> None:
    import torch
    from seven523.universal_net import UniversalAgent, UniversalEventCache, set_universal_compile

    set_universal_compile(False)
    torch.manual_seed(11)
    agent = UniversalAgent(hidden=64, blocks=2, use_direct=True, allow_low_rank_direct=True).eval()
    with torch.no_grad():
        agent.z_global_init.normal_(0.0, 0.4)
        agent.z_no_event.normal_(0.0, 0.4)

    env = FastUniversalCVecEnv(16, tables=[(2, 7), (3, 7), (4, 9)], seed=42)
    cache = UniversalEventCache(16, event_dim=agent.event_dim, device=torch.device("cpu"))
    try:
        env.reset()
        next_done = torch.zeros(16, dtype=torch.float32)
        for _ in range(3):
            ro = env.collect_rollout(
                agent, 32, torch.device("cpu"), cache=cache, next_done=next_done, amp=False, mask_inert_suit=True
            )
            next_done = ro["next_done"]
            ego = ro["ego"].reshape(-1, EGO_DIM)
            oppf = ro["opp_feats"].reshape(-1, env.max_opps, OPP_FEAT_DIM)
            oppm = ro["opp_mask"].reshape(-1, env.max_opps)
            evr = ro["event_records"].reshape(-1, ro["max_t"], 2)
            evl = ro["event_lengths"].reshape(-1)
            acts = ro["actions"].reshape(-1, 2)
            masks = ro["action_masks"].reshape(-1, NUM_UNIV_TEMPLATES + 4)
            old_lp = ro["logprobs"].reshape(-1)
            old_v = ro["values"].reshape(-1)
            with torch.no_grad():
                _, new_lp, _, new_v, _, _ = agent.get_action_and_value_universal(
                    ego, oppf, oppm, evr, evl, masks, acts.T, mask_inert_suit=True
                )
            new_v = new_v.view(-1)
            assert float((new_lp - old_lp).abs().max()) < 1e-5
            assert float((new_v - old_v).abs().max()) < 1e-5
            ratio = (new_lp - old_lp).exp()
            assert int(((ratio - 1.0).abs() > 0.1).sum()) == 0
    finally:
        env.close()


def test_collect_rollout_step_boundary_prev_done_cleared() -> None:
    import torch
    from seven523.universal_net import UniversalAgent, UniversalEventCache, set_universal_compile

    set_universal_compile(False)
    torch.manual_seed(7)
    agent = UniversalAgent(hidden=64, blocks=2, use_direct=True, allow_low_rank_direct=True).eval()
    env = FastUniversalCVecEnv(32, tables=[(2, 5), (3, 5)], seed=7, win_jump=1.0)
    cache = UniversalEventCache(32, event_dim=agent.event_dim, device=torch.device("cpu"))
    try:
        env.reset()
        next_done = torch.zeros(32, dtype=torch.float32)
        prev_ro = None
        for _ in range(10):
            ro = env.collect_rollout(
                agent, 16, torch.device("cpu"), cache=cache, next_done=next_done, amp=False, mask_inert_suit=True
            )
            if prev_ro is not None:
                # Whenever prev_ro had dones[-1, i] == 1.0 and rewards[-1, i] == 0.0 (live Turn-1 of new episode)
                # next_done[i] must have been cleared to 0.0 and current dones[0, i] must be 0.0!
                boundary_reset = (prev_ro["dones"][-1] > 0.5) & (prev_ro["rewards"][-1] == 0.0)
                if boundary_reset.any():
                    assert torch.all(prev_ro["next_done"][boundary_reset] == 0.0)
                    assert torch.all(ro["dones"][0, boundary_reset] == 0.0)
            next_done = ro["next_done"]
            prev_ro = ro
    finally:
        env.close()


def test_policy_bank_syncs_after_fused_adam_step() -> None:
    import copy
    import torch
    from seven523.networks import NeuralPolicy
    from seven523.policies import EpisodeMixturePolicy
    from seven523.universal import rules_for_table
    from seven523.universal_net import UniversalAgent, UniversalEventCache, set_universal_compile

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_universal_compile(False)
    torch.manual_seed(11)
    agent = UniversalAgent(hidden=64, blocks=2, use_direct=True, allow_low_rank_direct=True).to(dev)
    opp_pol = NeuralPolicy(copy.deepcopy(agent).eval(), rules_for_table(2, 7), device=dev, sample=True)
    slots = [
        [EpisodeMixturePolicy([(1.0, opp_pol, "opp")], rng=random.Random(i * 13 + k)) for k in range(9)]
        for i in range(8)
    ]
    for row in slots:
        for p in row:
            p.start_episode()
    env = FastUniversalCVecEnv(8, tables=[(2, 7), (3, 7)], opponent_slots=slots, seed=11)
    cache = UniversalEventCache(8, event_dim=agent.event_dim, device=dev)
    opt = torch.optim.Adam(agent.parameters(), lr=5e-2, fused=(dev.type == "cuda"))
    try:
        env.reset()
        nd = torch.zeros(8, dtype=torch.float32, device=dev)
        ro0 = env.collect_rollout(agent, 8, dev, cache=cache, next_done=nd, amp=False)
        nd = ro0["next_done"]
        # Large fused Adam step (note: fused Adam leaves param._version == 0!)
        loss = sum(p.pow(2).sum() for p in agent.parameters())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ro1 = env.collect_rollout(agent, 8, dev, cache=cache, next_done=nd, amp=False)
        with torch.no_grad():
            n_tot = 64
            _, new_lp, _, new_v, _, _ = agent.get_action_and_value_universal(
                ro1["ego"].reshape(n_tot, -1),
                ro1["opp_feats"].reshape(n_tot, env.max_opps, -1),
                ro1["opp_mask"].reshape(n_tot, env.max_opps),
                ro1["event_records"].reshape(n_tot, -1, 2),
                ro1["event_lengths"].reshape(n_tot),
                ro1["action_masks"].reshape(n_tot, -1),
                ro1["actions"].reshape(n_tot, 2).T,
            )
            assert float((new_lp - ro1["logprobs"].reshape(n_tot)).abs().max()) < 1e-3
            assert float((new_v.view(-1) - ro1["values"].reshape(n_tot)).abs().max()) < 1e-3
    finally:
        env.close()
