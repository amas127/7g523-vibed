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
    select_fast_opponent,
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
    assert len(ACHIEVEMENTS) == 12
    ach_by_id = {a["id"]: a for a in ACHIEVEMENTS}
    assert "streak_5" not in ach_by_id
    assert "tier_immortal" not in ach_by_id
    assert ach_by_id["first_win"]["desc"] == "赢得一场对局"
    assert ach_by_id["tier_legend"]["desc"] == "排位等级达到传说牌圣"

    # A 4-player 100-point win vs lv3 (< Lv.4) should only unlock first_win.
    unlocked_low = store.record_game_outcome(
        won=True,
        draw=False,
        human_score=100,
        num_players=4,
        hand_size=7,
        opponent_id="lv3",
        opponent_mu=218.0,
        opponent_is_universal=True,
        is_ranked=False,
    )
    assert {a["id"] for a in unlocked_low} == {"first_win"}

    # A 4-player 100-point win vs lv4 (>= Lv.4) unlocks high_score_100 and multiplayer_win.
    unlocked_lv4 = store.record_game_outcome(
        won=True,
        draw=False,
        human_score=100,
        num_players=4,
        hand_size=7,
        opponent_id="lv4",
        opponent_mu=251.6,
        opponent_is_universal=True,
        is_ranked=False,
    )
    assert {a["id"] for a in unlocked_lv4} == {"high_score_100", "multiplayer_win"}

    # Beating lv6 in free play must NOT unlock beat_universal_150m; ranked win DOES.
    unlocked_lv6_free = store.record_game_outcome(
        won=True,
        draw=False,
        human_score=60,
        num_players=2,
        hand_size=7,
        opponent_id="lv6",
        opponent_mu=274.6,
        opponent_is_universal=True,
        is_ranked=False,
    )
    assert unlocked_lv6_free == []

    # 6 free-play wins in a row must NOT unlock streak_10 (ranked-only).
    for _ in range(6):
        res = store.record_game_outcome(
            won=True, draw=False, human_score=60, num_players=2, hand_size=7,
            opponent_id="lv3", opponent_mu=218.0, is_ranked=False,
        )
        assert res == []

    # 5 ranked wins + 1 ranked loss resets ranked_streak; 6 consecutive ranked wins unlocks streak_10.
    for _ in range(5):
        res = store.record_game_outcome(
            won=True, draw=False, human_score=60, num_players=2, hand_size=7,
            opponent_id="lv3", opponent_mu=218.0, is_ranked=True,
        )
        assert res == []
    store.record_game_outcome(
        won=False, draw=False, human_score=40, num_players=2, hand_size=7,
        opponent_id="lv3", opponent_mu=218.0, is_ranked=True,
    )
    streak_ids: set[str] = set()
    for _ in range(5):
        res = store.record_game_outcome(
            won=True, draw=False, human_score=60, num_players=2, hand_size=7,
            opponent_id="lv3", opponent_mu=218.0, is_ranked=True,
        )
        streak_ids.update(a["id"] for a in res)
    assert streak_ids == set()
    res_6 = store.record_game_outcome(
        won=True, draw=False, human_score=60, num_players=2, hand_size=7,
        opponent_id="lv6", opponent_mu=274.6, opponent_is_universal=True, is_ranked=True,
    )
    assert {a["id"] for a in res_6} == {"streak_10", "beat_universal_150m"}

    # Only tier_legend remains (tier_immortal removed).
    rank_mid = store.update_career_rank(
        mu=250.0, sigma=25.0, ci_half_width=49.0, games_played=5, preset="single"
    )
    assert rank_mid == []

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
    assert set(reloaded["achievements"].keys()) == {
        "first_win",
        "high_score_100",
        "multiplayer_win",
        "beat_universal_150m",
        "streak_10",
        "tier_legend",
    }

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
    assert len(set(seen_opps)) >= 2
    assert mu > 200.0
    assert seen_sigmas[0] > seen_sigmas[1] > seen_sigmas[2] > seen_sigmas[3]


def test_select_fast_opponent_prefers_closer_allows_nearby_mismatch() -> None:
    ladder = (
        Opponent("lv1", 83.0, spec="random"),
        Opponent("lv2", 160.7, spec="random"),
        Opponent("lv3", 218.0, spec="random"),
        Opponent("lv4", 251.6, spec="random"),
        Opponent("lv5", 265.3, spec="random"),
        Opponent("lv6", 274.6, spec="random"),
    )
    rng = random.Random(12345)
    counts: dict[str, int] = {o.id: 0 for o in ladder}
    for _ in range(2000):
        opp = select_fast_opponent(
            252.0,
            25.0,
            ladder,
            played_ids=["lv3"],
            rng=rng,
        )
        counts[opp.id] += 1

    # Closer opponents are matched much more frequently than farther ones.
    assert counts["lv4"] > counts["lv5"] > counts["lv6"] > counts["lv3"]
    # Nearby misaligned opponents remain genuinely possible.
    assert counts["lv5"] > 200
    assert counts["lv6"] > 80
    assert counts["lv3"] > 30
    # Very distant rungs are effectively excluded.
    assert counts["lv1"] == 0
    assert counts["lv2"] < 25


def test_fast_rank_sliding_window_drops_old_history(tmp_path: Path) -> None:
    from seven523.placement import RANK_WINDOW_SIZE

    assert RANK_WINDOW_SIZE == 20

    # Player A starts with 20 losses against lv1 (81.6), then wins 20 games vs lv6 (265.4).
    old_losses = [(81.6, soft_outcome(20, 80)) for _ in range(RANK_WINDOW_SIZE)]
    cfg_a = FastRankConfig.from_preset(
        "single",
        games=RANK_WINDOW_SIZE,
        window_size=RANK_WINDOW_SIZE,
        initial_obs=old_losses,
    )
    sess_a = FastRankSession(
        opponents=(Opponent("lv6", 265.4, spec="random"),),
        anchors={},
        directory=tmp_path / "win_a",
        session_id="win_a",
        config=cfg_a,
        rng=random.Random(1),
    )
    sess_a.begin()
    sess_a._allow_early_stop = False
    for i in range(RANK_WINDOW_SIZE):
        sched = sess_a.next_game()
        assert sched is not None
        scores = (75, 25) if sched.seat == 0 else (25, 75)
        sess_a.commit_game(
            sched,
            scores=scores,
            trace={"final_scores": list(scores)},
            trace_path=tmp_path / "win_a" / f"g{i}.json",
        )

    # Player B has NO old losses and plays the exact same 20 wins vs lv6.
    cfg_b = FastRankConfig.from_preset(
        "single",
        games=RANK_WINDOW_SIZE,
        window_size=RANK_WINDOW_SIZE,
    )
    sess_b = FastRankSession(
        opponents=(Opponent("lv6", 265.4, spec="random"),),
        anchors={},
        directory=tmp_path / "win_b",
        session_id="win_b",
        config=cfg_b,
        rng=random.Random(1),
    )
    sess_b.begin()
    sess_b._allow_early_stop = False
    for i in range(RANK_WINDOW_SIZE):
        sched = sess_b.next_game()
        assert sched is not None
        scores = (75, 25) if sched.seat == 0 else (25, 75)
        sess_b.commit_game(
            sched,
            scores=scores,
            trace={"final_scores": list(scores)},
            trace_path=tmp_path / "win_b" / f"g{i}.json",
        )

    # Old losses completely aged out: Player A matches Player B's rating!
    assert sess_a.mu == pytest.approx(sess_b.mu, abs=1e-4)
    assert sess_a.sigma == pytest.approx(sess_b.sigma, abs=1e-4)
    assert sess_a.mu > 275.0

    # ProfileStore caps persisted recent_obs to RANK_WINDOW_SIZE.
    store = ProfileStore(tmp_path / "prof.json")
    for idx in range(RANK_WINDOW_SIZE + 5):
        store.update_career_rank(
            mu=200.0 + idx,
            sigma=25.0,
            ci_half_width=49.0,
            games_played=idx + 1,
            latest_obs=(200.0 + idx, 0.8),
        )
    saved_obs = store.to_dict()["current_rank"]["recent_obs"]
    assert len(saved_obs) == RANK_WINDOW_SIZE
    assert saved_obs[0]["opp_mu"] == pytest.approx(205.0)
    assert saved_obs[-1]["opp_mu"] == pytest.approx(200.0 + RANK_WINDOW_SIZE + 4)


def test_robust_student_t_prior_releases_superhuman_and_protects_unlucky(
    tmp_path: Path,
) -> None:
    from seven523.placement.fast_rank import twin_deal_luck

    # 1. Superhuman player (> Lv.6 = 274.6) beats Lv.6 70% of the time while
    #    disagreeing with Lv.6 (trace_mu = 210.0, 65 Elo below Lv.6).
    #    Must experience ZERO downward drag and climb well above 275.
    superhuman_obs = [(274.6, 0.92)] * 7 + [(274.6, 0.08)] * 3
    mu_out, _ = fit_fast_rank(superhuman_obs)
    mu_rob, _ = fit_fast_rank(
        superhuman_obs,
        trace_mu=210.0,
        trace_sigma=30.0,
        teacher_mu=274.6,
    )
    assert mu_out > 290.0
    assert mu_rob == pytest.approx(mu_out, abs=1e-4)

    # 2. Unlucky strong player loses 1 game to Lv.4 despite playing Lv.5-level
    #    (trace_mu = 260 > outcome): left tail protects them above outcome-only.
    unlucky_obs = [(251.6, 0.15)]
    mu_unlucky_out, _ = fit_fast_rank(unlucky_obs)
    mu_unlucky_rob, _ = fit_fast_rank(
        unlucky_obs,
        trace_mu=260.0,
        trace_sigma=45.0,
        teacher_mu=274.6,
    )
    assert mu_unlucky_rob > mu_unlucky_out + 15.0

    # 3. Lucky 1-game beginner wins 1 fluke game vs Lv.3 (218) with random-like
    #    play (trace_mu = 25): right-tail Student-t still dampens the 1-game fluke.
    fluke_obs = [(218.0, 0.85)]
    mu_fluke_out, _ = fit_fast_rank(fluke_obs)
    mu_fluke_rob, _ = fit_fast_rank(
        fluke_obs,
        trace_mu=25.0,
        trace_sigma=48.0,
        teacher_mu=274.6,
    )
    assert mu_fluke_rob < mu_fluke_out - 10.0

    # 4. Twin-deal control variate: bad deal (+credit) > monster deal (-credit),
    #    and forfeited games NEVER receive luck credit (anti-exploit).
    def _run_one(name: str, luck_val: float, *, forfeited: bool = False) -> tuple[float, float]:
        sess = FastRankSession(
            opponents=(Opponent("lv4", 251.6, spec="random"),),
            anchors={},
            directory=tmp_path / name,
            session_id=name,
            config=FastRankConfig.from_preset("single"),
            rng=random.Random(9),
            twin_luck_fn=lambda _seed, _seat: luck_val,
        )
        sess.begin()
        sched = sess.next_game()
        assert sched is not None
        scores = (0, 100) if (forfeited and sched.seat == 0) else (
            (100, 0) if forfeited else ((60, 40) if sched.seat == 0 else (40, 60))
        )
        rec = sess.commit_game(
            sched,
            scores=scores,
            trace={"final_scores": list(scores)},
            trace_path=tmp_path / name / "g0.json",
            forfeited=forfeited,
        )
        return rec.deal_luck, rec.mu_after

    luck_bad, mu_bad_deal = _run_one("bad_deal", -0.45)
    luck_good, mu_good_deal = _run_one("good_deal", +0.45)
    luck_forfeit, _ = _run_one("forfeit_bad_deal", -0.45, forfeited=True)
    assert luck_bad == pytest.approx(-0.45)
    assert luck_good == pytest.approx(+0.45)
    assert mu_bad_deal > mu_good_deal
    assert luck_forfeit == 0.0

    # 5. Deterministic mirror deal is strictly antisymmetric across seats (E=0).
    class _FirstLegalPolicy:
        def act(self, view):
            m = int(view.mask)
            return (m & -m).bit_length() - 1, None

    det_pol = _FirstLegalPolicy()
    for seed in (1, 7, 42, 99):
        l0 = twin_deal_luck(seed, 0, det_pol)
        l1 = twin_deal_luck(seed, 1, det_pol)
        assert l0 is not None and l1 is not None
        assert l0 + l1 == pytest.approx(0.0, abs=1e-9)

    # 6. ProfileStore persists recent_traj_mus within RANK_WINDOW_SIZE.
    store = ProfileStore(tmp_path / "traj_prof.json")
    for idx in range(25):
        store.update_career_rank(
            mu=220.0,
            sigma=25.0,
            ci_half_width=49.0,
            games_played=idx + 1,
            latest_obs=(218.0, 0.6),
            latest_traj_mu=200.0 + idx,
        )
    saved_trajs = store.to_dict()["current_rank"]["recent_traj_mus"]
    assert len(saved_trajs) == 20
    assert saved_trajs[0] == pytest.approx(205.0)
    assert saved_trajs[-1] == pytest.approx(224.0)



