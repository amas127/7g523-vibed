"""Tests for fast adaptive ranking and persistent player career profile/achievements."""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from seven523.placement import (
    FastRankConfig,
    FastRankSession,
    Opponent,
    fit_fast_rank,
    soft_outcome,
    tier_for_mu,
)
from seven523.web.profile import ACHIEVEMENTS, ProfileStore

POOL = (
    Opponent("lv0", 0.0, sigma=0.0, spec="random", anchor=True),
    Opponent("lv1", 81.6, sigma=4.7, spec="random"),
    Opponent("lv2", 108.0, sigma=5.3, spec="random"),
    Opponent("lv3", 122.0, sigma=4.4, spec="random"),
    Opponent("lv4", 169.1, sigma=4.3, spec="random"),
    Opponent("lv5", 197.9, sigma=5.1, spec="random"),
    Opponent("lv6", 265.4, sigma=4.5, spec="random"),
    Opponent("lv8", 273.2, sigma=1.9, spec="random"),
)
ANCHORS = {"lv0": 0.0}


def test_soft_outcome_margin_monotonicity() -> None:
    blowout_win = soft_outcome(90, 10)
    close_win = soft_outcome(55, 45)
    draw = soft_outcome(50, 50)
    close_loss = soft_outcome(45, 55)
    blowout_loss = soft_outcome(10, 90)
    assert blowout_win > close_win > draw > close_loss > blowout_loss
    assert draw == pytest.approx(0.5)

    mu_big, _ = fit_fast_rank([(150.0, blowout_win)], prior_mu=145.0, prior_sigma=85.0)
    mu_small, _ = fit_fast_rank([(150.0, close_win)], prior_mu=145.0, prior_sigma=85.0)
    assert mu_big > mu_small > 145.0


def test_fast_rank_separates_weak_and_strong_in_4_games(tmp_path: Path) -> None:
    # Weak player loses decisively every game; strong player wins decisively every game.
    def run_sim(name: str, win_scores: tuple[int, int]) -> dict:
        sess = FastRankSession(
            opponents=POOL,
            anchors=ANCHORS,
            directory=tmp_path / name,
            session_id=name,
            config=FastRankConfig.from_preset("quick"),
            rng=random.Random(42),
        )
        sess.begin()
        while True:
            sched = sess.next_game()
            if sched is None:
                break
            own, opp = win_scores
            scores = (own, opp) if sched.seat == 0 else (opp, own)
            sess.commit_game(
                sched,
                scores=scores,
                trace={"final_scores": list(scores)},
                trace_path=tmp_path / name / f"g{sched.index}.json",
            )
        rep = sess.finish()
        assert rep is not None
        return rep

    weak = run_sim("weak", (20, 80))
    strong = run_sim("strong", (80, 20))
    assert weak["human"]["n"] <= 4
    assert strong["human"]["n"] <= 4
    assert strong["human"]["mu"] - weak["human"]["mu"] > 180.0
    assert strong["human"]["sigma"] < 65.0
    assert weak["human"]["sigma"] < 65.0
    assert strong["tier"]["key"] != weak["tier"]["key"]
    assert tier_for_mu(276.0)["key"] == "legend"
    assert tier_for_mu(20.0)["key"] == "bronze"


def test_fast_rank_extend_and_career_continuation(tmp_path: Path) -> None:
    cfg = FastRankConfig.from_preset(
        "quick", prior_mu=225.0, prior_sigma=36.0, prior_games=4, continued_from_career=True
    )
    sess = FastRankSession(
        opponents=POOL,
        anchors=ANCHORS,
        directory=tmp_path / "ext",
        session_id="ext",
        config=cfg,
        rng=random.Random(7),
    )
    sess.begin()
    # First opponent should start near the saved career bracket (lv5/lv6), not lv0.
    first = sess.next_game()
    assert first is not None
    assert first.opponent.mu >= 190.0

    # Play through initial leg
    sched = first
    while sched is not None:
        scores = (65, 35) if sched.seat == 0 else (35, 65)
        sess.commit_game(
            sched,
            scores=scores,
            trace={"final_scores": list(scores)},
            trace_path=tmp_path / "ext" / f"g{sched.index}.json",
        )
        sched = sess.next_game()
    n_before = len(sess.records)
    assert n_before <= 4
    rep1 = sess.finish()
    assert rep1 is not None and rep1["continued_from_career"] is True

    # Extend by +2 games and finish both
    sess.extend(2)
    extra_played = 0
    while True:
        sched = sess.next_game()
        if sched is None:
            break
        scores = (70, 30) if sched.seat == 0 else (30, 70)
        sess.commit_game(
            sched,
            scores=scores,
            trace={"final_scores": list(scores)},
            trace_path=tmp_path / "ext" / f"g{sched.index}.json",
        )
        extra_played += 1
    assert extra_played == 2
    assert len(sess.records) == n_before + 2
    rep2 = sess.finish()
    assert rep2 is not None
    assert rep2["human"]["total_career_games"] == 4 + n_before + 2


def test_profile_store_persistence_and_achievements(tmp_path: Path) -> None:
    p = tmp_path / "profile.json"
    store = ProfileStore(p)
    assert len(ACHIEVEMENTS) == 8

    # A 3-player 85-point win vs lv5 should only unlock first_win.
    unlocked_partial = store.record_game_outcome(
        won=True,
        draw=False,
        human_score=85,
        num_players=3,
        hand_size=7,
        opponent_id="lv5",
        opponent_mu=265.3,
        opponent_is_universal=True,
        is_ranked=True,
    )
    assert {a["id"] for a in unlocked_partial} == {"first_win"}

    # A 4-player 100-point win vs lv6 unlocks high_score_100, beat_universal_150m, multiplayer_win.
    unlocked = store.record_game_outcome(
        won=True,
        draw=False,
        human_score=100,
        num_players=4,
        hand_size=7,
        opponent_id="lv6",
        opponent_mu=274.6,
        opponent_is_universal=True,
        is_ranked=True,
    )
    ids = {a["id"] for a in unlocked}
    assert ids == {"high_score_100", "beat_universal_150m", "multiplayer_win"}

    # Streak milestones: 5 wins -> streak_5, 10 wins -> streak_10.
    streak_ids: set[str] = set()
    for _ in range(3):
        res = store.record_game_outcome(
            won=True, draw=False, human_score=60, num_players=2, hand_size=7,
            opponent_id="lv3", opponent_mu=218.0,
        )
        streak_ids.update(a["id"] for a in res)
    assert streak_ids == {"streak_5"}
    for _ in range(5):
        res = store.record_game_outcome(
            won=True, draw=False, human_score=60, num_players=2, hand_size=7,
            opponent_id="lv3", opponent_mu=218.0,
        )
        streak_ids.update(a["id"] for a in res)
    assert streak_ids == {"streak_5", "streak_10"}

    # Immortal tier requires mu >= 250.
    rank_below = store.update_career_rank(
        mu=240.0, sigma=28.0, ci_half_width=54.9, games_played=4, preset="single"
    )
    assert rank_below == []

    rank_immortal = store.update_career_rank(
        mu=250.0, sigma=25.0, ci_half_width=49.0, games_played=5, preset="single"
    )
    assert {a["id"] for a in rank_immortal} == {"tier_immortal"}

    rank_legend = store.update_career_rank(
        mu=275.0, sigma=22.0, ci_half_width=43.1, games_played=6, preset="single"
    )
    assert {a["id"] for a in rank_legend} == {"tier_legend"}

    saved = store.save_rank_snapshot(
        mu=275.0, sigma=22.0, ci_half_width=43.1, games_played=6, wins=5, losses=1
    )
    assert len(saved["saved_scores"]) == 1
    assert saved["peak_mu"] == pytest.approx(275.0)

    store.set_player_name("雀圣")
    # Reload from disk
    reloaded = ProfileStore(p).to_dict()
    assert reloaded["player_name"] == "雀圣"
    assert reloaded["current_rank"]["mu"] == pytest.approx(275.0)
    assert len(reloaded["saved_scores"]) == 1
    assert len(reloaded["achievements"]) == 8

    # Reset clears cleanly
    empty = store.reset()
    assert empty["stats"]["games_played"] == 0
    assert empty["saved_scores"] == []


def test_single_game_ranking_and_seamless_checkpoint_continuation(tmp_path: Path) -> None:
    mu = 145.0
    sigma = 85.0
    games_played = 0
    last_opp: str | None = None
    last_y: float | None = None
    seen_seats: list[int] = []
    seen_sigmas: list[float] = []
    seen_opps: list[str] = []

    for i in range(4):
        cfg = FastRankConfig.from_preset(
            "single",
            prior_mu=mu,
            prior_sigma=sigma,
            prior_games=games_played,
            seat_start=games_played % 2,
            continued_from_career=(i > 0),
            last_opponent_id=last_opp,
            last_soft_score=last_y,
        )
        sess = FastRankSession(
            opponents=POOL,
            anchors=ANCHORS,
            directory=tmp_path / f"s{i}",
            session_id=f"s{i}",
            config=cfg,
            rng=random.Random(100 + i),
        )
        sess.begin()
        sched = sess.next_game()
        assert sched is not None
        seen_seats.append(sched.seat)
        if last_opp is not None:
            assert sched.opponent.id != last_opp
        seen_opps.append(sched.opponent.id)
        scores = (68, 32) if sched.seat == 0 else (32, 68)
        rec = sess.commit_game(
            sched,
            scores=scores,
            trace={"final_scores": list(scores)},
            trace_path=tmp_path / f"s{i}" / "g0.json",
        )
        assert sess.next_game() is None
        rep = sess.finish()
        assert rep is not None
        mu = rec.mu_after
        sigma = rec.sigma_after
        last_opp = rec.opponent_id
        last_y = rec.soft_score
        games_played = int(rep["human"]["total_career_games"])
        seen_sigmas.append(sigma)

    assert seen_seats == [0, 1, 0, 1]
    assert games_played == 4
    assert seen_sigmas[0] > seen_sigmas[1] > seen_sigmas[2] > seen_sigmas[3]
