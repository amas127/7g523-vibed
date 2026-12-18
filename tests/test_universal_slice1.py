"""Slice 1 tests for ``seven523.universal`` and ``actions.py`` / ``View.rules``."""
from __future__ import annotations

import random

import numpy as np
import pytest

from seven523.actions import action_mask, catalog_for
from seven523.cards import Card, Rank, Suit
from seven523.combos import ComboKind, classify
from seven523.game import Game, Play, View
from seven523.rules import DEFAULT_RULES, Rules
from seven523.universal import (
    EGO_DIM,
    NUM_UNIV_TEMPLATES,
    OPP_FEAT_DIM,
    STOCK_LOC,
    UNIVERSAL_CATALOG,
    UNIV_PASS_ID,
    UniversalPfspTracker,
    all_valid_nh_tables,
    arcsin_nzs_reward,
    core_nh_tables,
    encode_universal_oracle,
    encode_universal_view,
    encode_universal_views,
    local_to_univ,
    parse_nh_tables,
    project_mask_to_univ,
    rank_centered_outcome,
    rules_for_table,
    stratified_nh_weights,
    terminal_win_nzs_reward,
    univ_to_local,
)


def test_65_valid_tables_and_type_validation() -> None:
    tables = all_valid_nh_tables()
    assert len(tables) == 65
    assert (2, 7) in tables
    assert (10, 5) in tables
    assert (2, 27) in tables
    assert (9, 6) in tables

    for n, h in tables:
        r = rules_for_table(n, h)
        assert r.num_players == n
        assert r.hand_size == h
        assert r.consecutive_pairs_max >= 3

    for bad_n, bad_h in [(1, 7), (11, 4), (2, 4), (2, 28), (8, 7), (True, 7), (2, 7.5)]:
        with pytest.raises(ValueError):
            rules_for_table(bad_n, bad_h)  # type: ignore[arg-type]

    assert rules_for_table(np.int64(3), np.int32(7)) == Rules(
        num_players=3, hand_size=7, straight_max=7, consecutive_pairs_max=3
    )


def test_universal_catalog_318_and_7_to_13_consecutive_pairs() -> None:
    assert len(UNIVERSAL_CATALOG) == 318
    assert NUM_UNIV_TEMPLATES == 318
    assert UNIVERSAL_CATALOG[UNIV_PASS_ID].is_pass

    # H=16 unlocks 7 and 8 consecutive pairs per RULES.md §2
    r_16 = rules_for_table(2, 16)
    cat_16 = catalog_for(r_16)
    cp_sizes = {len(a.need) for a in cat_16 if a.kind is ComboKind.CONSECUTIVE_PAIRS}
    assert cp_sizes == {3, 4, 5, 6, 7, 8}

    # Check bijectivity / roundtrip across all 65 tables
    for n, h in all_valid_nh_tables():
        r = rules_for_table(n, h)
        l2u = local_to_univ(r)
        u2l = univ_to_local(r)
        assert len(l2u) == len(catalog_for(r))
        assert len(u2l) == 318
        for loc_id, u_id in enumerate(l2u):
            assert 0 <= u_id < 318
            assert u2l[u_id] >= 0
            # Round-trip preserves rank multiset & kind
            loc_a = catalog_for(r)[loc_id]
            u_a = UNIVERSAL_CATALOG[u_id]
            assert loc_a.kind == u_a.kind
            assert sorted(loc_a.need) == sorted(u_a.need)


def test_stratified_weights_and_parse_nh_tables() -> None:
    all_t = parse_nh_tables("all")
    assert len(all_t) == 65
    w = stratified_nh_weights(all_t)
    assert np.isclose(w.sum(), 1.0)
    # Marginal weight for N=10 vs N=2 should equal sqrt(10) / sqrt(2)
    w_n2 = sum(w[i] for i, (n, _h) in enumerate(all_t) if n == 2)
    w_n10 = sum(w[i] for i, (n, _h) in enumerate(all_t) if n == 10)
    assert np.isclose(w_n10 / w_n2, np.sqrt(10.0) / np.sqrt(2.0))
    assert parse_nh_tables("2x7,3x7,2x7") == ((2, 7), (3, 7))
    core_t = parse_nh_tables("core")
    assert len(core_t) == 15
    assert core_t == core_nh_tables()
    assert parse_nh_tables("2..4x5..9") == core_t
    assert parse_nh_tables("2-4x5-9") == core_t


def test_view_rules_and_encoder_across_edge_states() -> None:
    # 1. Turn-0 T=0 across diverse tables
    for n, h in [(2, 7), (3, 7), (5, 5), (9, 6), (2, 16)]:
        r = rules_for_table(n, h)
        g = Game(r)
        s = g.new(random.Random(100 + n * 10 + h))
        v = g.view(s, s.current)
        assert v.rules == r
        enc = encode_universal_view(v)
        assert enc["ego"].shape == (1, EGO_DIM)
        assert enc["opp_feats"].shape == (1, 9, OPP_FEAT_DIM)
        assert enc["opp_mask"].sum() == n - 1
        assert enc["event_lengths"].tolist() == [0]
        assert np.all(np.isfinite(enc["ego"]))
        assert np.all(np.isfinite(enc["opp_feats"]))

        um = project_mask_to_univ(v.mask, r)
        assert um.shape == (322,)
        assert um[:318].any()
        assert um[318:].all()

        # Oracle check
        cloc, opts, spts = encode_universal_oracle(s, s.current, r)
        assert cloc.shape == (54,)
        assert opts.shape == (9,)
        assert 0.0 <= spts <= 1.0
        # Every unseen card must map to 0..n-2 or STOCK_LOC (9)
        unseen = enc["ego"][0, 85:139] > 0.5
        assert np.all((cloc[unseen] >= 0) & ((cloc[unseen] < n - 1) | (cloc[unseen] == STOCK_LOC)))
        assert np.all(cloc[~unseen] == -1)

    # 2. All-pass + empty-hand + v.incumbent is None trick-pass reset check
    r3 = rules_for_table(3, 7)
    g3 = Game(r3)
    s3 = g3.new(random.Random(7))
    # Play 1 trick to completion (all passes after lead)
    v0 = g3.view(s3, s3.current)
    # Pick lowest single lead
    loc_ids = [i for i in range(len(catalog_for(r3))) if (v0.mask >> i) & 1]
    s3, _ = g3.step(s3, loc_ids[0])
    # Both opponents pass
    pass_id = len(catalog_for(r3)) - 1
    s3, _ = g3.step(s3, pass_id)
    s3, res = g3.step(s3, pass_id)
    assert res.trick_over and s3.incumbent is None
    v_next = g3.view(s3, s3.current)
    enc_next = encode_universal_view(v_next)
    # When v.incumbent is None, current-trick pass flags [52, 53] MUST be 0.0
    assert np.all(enc_next["opp_feats"][0, :, 52:54] == 0.0)
    assert np.all(np.isfinite(enc_next["ego"]))
    assert np.all(np.isfinite(enc_next["opp_feats"]))

    # 3. Heterogeneous batch encoding
    v_2p = Game(rules_for_table(2, 7)).view(Game(rules_for_table(2, 7)).new(random.Random(1)), 0)
    batch = encode_universal_views([v_2p, v_next])
    assert batch["ego"].shape == (2, EGO_DIM)
    assert batch["opp_mask"][0].sum() == 1
    assert batch["opp_mask"][1].sum() == 2
    assert batch["event_lengths"].tolist() == [0, 3]


def test_terminal_win_nzs_zero_sum_and_pfsp() -> None:
    for scores in [(100, 0), (50, 50), (60, 40, 0), (35, 35, 30, 0), (20, 20, 20, 20, 20)]:
        rewards = [terminal_win_nzs_reward(scores, i, total_points=100, win_jump=1.0) for i in range(len(scores))]
        assert np.isclose(sum(rewards), 0.0, atol=1e-6)
    # N=2 exact parity with terminal_win
    assert np.isclose(terminal_win_nzs_reward((75, 25), 0, win_jump=1.0), (75 - 25) / 100.0 + 1.0)
    assert np.isclose(rank_centered_outcome((75, 25), 1), -1.0)

    pfsp = UniversalPfspTracker()
    pfsp.record_pairwise("m1", 60, 40, weight=0.5)
    pfsp.record_pairwise("m2", 20, 80, weight=0.5)
    w = pfsp.weights(["m1", "m2"])
    assert w[1] > w[0]

    # arcsin_nzs zero-sum + 2p parity + smoothed/decayed PFSP
    for scores in [(100, 0), (50, 50), (60, 40, 0), (35, 35, 30, 0), (20, 20, 20, 20, 20)]:
        r_arc = [arcsin_nzs_reward(scores, i, total_points=100, win_jump=1.0, arcsin_mix=0.5) for i in range(len(scores))]
        assert np.isclose(sum(r_arc), 0.0, atol=1e-6)
    d2 = (75 - 25) / 100.0
    exp_n2 = 0.5 * d2 + 0.5 * (2.0 / np.pi) * np.arcsin(d2) + 1.0
    assert np.isclose(arcsin_nzs_reward((75, 25), 0, win_jump=1.0, arcsin_mix=0.5), exp_n2)
    assert np.isclose(arcsin_nzs_reward((75, 25), 0, arcsin_mix=0.0), terminal_win_nzs_reward((75, 25), 0))

    assert np.isclose(pfsp.total_games("m1"), 0.5)
    assert pfsp.smoothed_win_rate("m1") > 0.5 > pfsp.smoothed_win_rate("m2")
    ws = pfsp.weights_smoothed(["m1", "m2"])
    assert ws[1] > ws[0] >= 0.05
    pfsp.decay(0.5)
    assert np.isclose(pfsp.total_games("m1"), 0.25)
    pfsp.reset_member("m1")
    assert pfsp.total_games("m1") == 0.0
