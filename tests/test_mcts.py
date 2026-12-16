"""Unit and parity tests for C99-accelerated multi-ply IS-MCTS & exact minimax."""
from __future__ import annotations

import ctypes
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from seven523.actions import joint_mask_bits, legal_ids
from seven523.cards import CARD_INDEX, make_deck
from seven523.game import Game
from seven523.mcts import (
    NUM_ACTIONS,
    OBS_DIM,
    ISMCTSConfig,
    ISMCTSPolicy,
    extract_public_root,
    load_mcts_lib,
)
from seven523.networks import Agent, encode_observation
from seven523.policies import RandomBot
from seven523.rules import DEFAULT_RULES

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_c_mcts_library_loads() -> None:
    lib = load_mcts_lib()
    assert lib is not None


def test_c_view_reconstruction_obs_and_mask_parity() -> None:
    """C PublicRoot + sample_determinization matches Python obs_v5 & legal mask bit-for-bit."""
    lib = load_mcts_lib()
    assert lib is not None

    game = Game(DEFAULT_RULES)
    obs_c = np.empty(OBS_DIM, dtype=np.float32)
    mask_c = np.empty(NUM_ACTIONS, dtype=np.uint8)
    opp_hand = ctypes.c_uint64(0)
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p = ctypes.POINTER(ctypes.c_uint8)

    checked = 0
    for seed in range(25):
        rng = random.Random(1000 + seed)
        state = game.new(rng)
        while not state.done:
            view = game.view(state, state.current)
            pr = extract_public_root(view, DEFAULT_RULES)
            rc = lib.mcts_debug_reconstruct_obs(
                pr["own_hand"], pr["played_bits"], pr["trick_bits"],
                pr["rev0"], pr["rev1"],
                pr["score0"], pr["score1"],
                pr["opp_count"], pr["draw_count"], pr["trick_points"],
                pr["root_seat"], pr["last_player"],
                pr["inc_kind"], pr["inc_family"], pr["inc_tier"],
                pr["inc_size"], pr["inc_top_rank"], pr["inc_top_suit"],
                pr["empty_len"], pr["empty0"], pr["empty1"],
                ctypes.c_uint64(seed * 997 + checked + 1),
                obs_c.ctypes.data_as(f32_p),
                mask_c.ctypes.data_as(u8_p),
                ctypes.byref(opp_hand),
            )
            assert rc == 0

            obs_py = encode_observation(view, DEFAULT_RULES)
            mask_py = np.asarray(joint_mask_bits(view.mask, (NUM_ACTIONS,)), dtype=np.uint8)
            np.testing.assert_allclose(obs_c, obs_py, atol=1e-6, rtol=0.0)
            np.testing.assert_array_equal(mask_c, mask_py)

            # Verify hidden hand invariants: size, disjointness, revealed card
            opp_bits = int(opp_hand.value)
            assert opp_bits.bit_count() == pr["opp_count"]
            pub = pr["own_hand"] | pr["played_bits"] | pr["trick_bits"]
            assert (opp_bits & pub) == 0
            opp_rev = pr["rev1"] if pr["root_seat"] == 0 else pr["rev0"]
            if ((pub >> opp_rev) & 1) == 0:
                assert ((opp_bits >> opp_rev) & 1) == 1

            checked += 1
            action = rng.choice(legal_ids(view.mask))
            state, _ = game.step(state, action, None)

    assert checked > 400


@pytest.mark.parametrize(
    "kwargs",
    [
        {"arch": "shared"},
        {"arch": "towers"},
        {"arch": "actcond"},
        {"arch": "deep_res", "vf_nll": True},
        {"arch": "deep_res", "vf_hl_gauss": True},
    ],
)
def test_agent_policy_logits_and_value_parity(kwargs: dict) -> None:
    torch.manual_seed(42)
    agent = Agent(OBS_DIM, [NUM_ACTIONS, 4], hidden=64, **kwargs).eval()
    x = torch.randn(8, OBS_DIM)
    with torch.inference_mode():
        l1 = agent.policy_logits(x)
        v1 = agent.get_value(x).squeeze(-1)
        l2, v2 = agent.policy_logits_and_value(x)
    torch.testing.assert_close(l1, l2, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(v1, v2, atol=1e-6, rtol=0.0)


def test_c_exact_endgame_matches_python_solver() -> None:
    """C exact alpha-beta minimax matches Python ExactEndgameSolver margin bit-for-bit."""
    o4_dir = REPO_ROOT / "runs" / "o4lite-search"
    if not (o4_dir / "endgame_solver.py").is_file():
        pytest.skip("runs/o4lite-search/endgame_solver.py not present")
    if str(o4_dir) not in sys.path:
        sys.path.insert(0, str(o4_dir))
    from endgame_solver import ExactEndgameSolver

    lib = load_mcts_lib()
    assert lib is not None
    sess = lib.mcts_create(ctypes.c_uint64(7))
    try:
        game = Game(DEFAULT_RULES)
        py_solver = ExactEndgameSolver(DEFAULT_RULES, node_budget=250_000, time_budget=2.0)

        compared = 0
        for seed in range(60):
            rng = random.Random(2000 + seed)
            state = game.new(rng)
            while not state.done:
                if len(state.draw_pile) == 0 and (len(state.hands[0]) + len(state.hands[1])) <= 10:
                    view = game.view(state, state.current)
                    try:
                        py_val = py_solver.value(state)
                    except Exception:
                        break

                    pr = extract_public_root(view, DEFAULT_RULES)
                    best_tpl = ctypes.c_int32(-1)
                    best_suit = ctypes.c_int32(-1)
                    best_val = ctypes.c_int32(0)
                    nodes = ctypes.c_uint64(0)
                    rc = lib.mcts_solve_endgame(
                        sess,
                        pr["own_hand"], pr["played_bits"], pr["trick_bits"],
                        pr["rev0"], pr["rev1"],
                        pr["score0"], pr["score1"],
                        pr["opp_count"], pr["trick_points"],
                        pr["root_seat"], pr["last_player"],
                        pr["inc_kind"], pr["inc_family"], pr["inc_tier"],
                        pr["inc_size"], pr["inc_top_rank"], pr["inc_top_suit"],
                        pr["empty_len"], pr["empty0"], pr["empty1"],
                        0,  # margin mode for exact comparison with Python solver
                        2_000_000,
                        1,
                        ctypes.byref(best_tpl),
                        ctypes.byref(best_suit),
                        ctypes.byref(best_val),
                        ctypes.byref(nodes),
                    )
                    assert rc == 1
                    # Verify C move is legal and achieves the exact optimal Python value
                    suit = None if best_suit.value < 0 else int(best_suit.value)
                    nxt, _ = game.step(state, int(best_tpl.value), suit)
                    if nxt.done:
                        achieved = nxt.scores[state.current] - nxt.scores[1 - state.current]
                    else:
                        v_next = py_solver.value(nxt)
                        achieved = v_next if nxt.current == state.current else -v_next
                    assert achieved == py_val, f"seed={seed}: C move achieved {achieved} != py optimal {py_val}"
                    # When >1 legal move, C also computes exact best_val
                    if len(legal_ids(view.mask)) > 1:
                        assert int(best_val.value) == py_val
                    compared += 1
                    break
                view = game.view(state, state.current)
                state, _ = game.step(state, rng.choice(legal_ids(view.mask)), None)
        assert compared >= 15
    finally:
        lib.mcts_free(sess)


@pytest.mark.parametrize(
    "shared_root,selection",
    [
        (True, "visits"),
        (True, "q_prior"),
        (False, "visits"),
        (False, "votes"),
    ],
)
def test_ismcts_policy_full_game_legality_and_determinism(
    shared_root: bool, selection: str
) -> None:
    torch.manual_seed(0)
    agent = Agent(OBS_DIM, [NUM_ACTIONS, 4], hidden=64, arch="actcond").eval()
    cfg = ISMCTSConfig(
        num_worlds=8,
        sims_per_world=6,
        shared_root=shared_root,
        selection=selection,
        prior_weight=0.05,
        use_endgame=True,
    )
    game = Game(DEFAULT_RULES)

    trajectories = []
    for _ in range(2):
        pol = ISMCTSPolicy(agent, DEFAULT_RULES, config=cfg, device="cpu", seed=12345)
        opp = RandomBot(random.Random(99))
        state = game.new(random.Random(777))
        actions = []
        while not state.done:
            view = game.view(state, state.current)
            if state.current == 0:
                tpl, suit = pol.act(view)
                actions.append((tpl, suit))
            else:
                tpl, suit = opp.act(view)
            state, _ = game.step(state, tpl, suit)
        assert pol.stats["searched"] > 0
        pol.close()
        trajectories.append((actions, state.scores))

    # Exact bit-for-bit determinism across identical seeds
    assert trajectories[0] == trajectories[1]


@pytest.mark.parametrize("opp_branch_mode", [0, 1, 2])
def test_c_wide_rollout_full_game_legality_and_determinism(opp_branch_mode: int) -> None:
    torch.manual_seed(0)
    agent = Agent(OBS_DIM, [NUM_ACTIONS, 4], hidden=64, arch="actcond").eval()
    cfg = ISMCTSConfig(
        search_mode="rollout",
        num_worlds=16,
        max_candidates=4,
        trunc_ply=3,
        root_turn=True,
        opp_branch_mode=opp_branch_mode,
        opp_branch_thresh=0.10,
        prior_weight=0.05,
        use_endgame=True,
    )
    game = Game(DEFAULT_RULES)

    trajectories = []
    for _ in range(2):
        pol = ISMCTSPolicy(agent, DEFAULT_RULES, config=cfg, device="cpu", seed=54321)
        opp = RandomBot(random.Random(88))
        state = game.new(random.Random(888))
        actions = []
        while not state.done:
            view = game.view(state, state.current)
            if state.current == 0:
                tpl, suit = pol.act(view)
                actions.append((tpl, suit))
            else:
                tpl, suit = opp.act(view)
            state, _ = game.step(state, tpl, suit)
        assert pol.stats["searched"] > 0
        pol.close()
        trajectories.append((actions, state.scores))

    assert trajectories[0] == trajectories[1]

