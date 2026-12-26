"""Tests for fast adaptive ranking and persistent player career profile/achievements."""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from seven523.placement import (
    BRAVERY_PER_SHIELD,
    COLD_START_MU,
    COLD_START_SIGMA,
    DEFAULT_RANK_SCALE,
    HIGH_ELO_DAMP_MIN,
    LEGEND_GATE_MU,
    LEGEND_TRIAL_FAIL_DROP,
    LEGEND_TRIAL_GATE_CAP,
    LEGEND_TRIAL_PASS_MU,
    MASTER_MIN_MU,
    MAX_SHIELD_CARDS,
    PLACEMENT_TRACE_GAMES,
    RANK_TIERS,
    FastRankConfig,
    FastRankSession,
    Opponent,
    bravery_gain_for_game,
    fit_fast_rank,
    high_elo_damping,
    margin_info_weight,
    select_fast_opponent,
    soft_outcome,
    tier_for_mu,
    update_fast_rank,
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
    assert tier_for_mu(260.0)["key"] == "legend"
    assert tier_for_mu(259.9)["key"] == "master"
    assert tier_for_mu(240.0)["key"] == "master"
    assert tier_for_mu(215.0)["key"] == "diamond"
    assert tier_for_mu(175.0)["key"] == "platinum"
    assert tier_for_mu(125.0)["key"] == "gold"
    assert tier_for_mu(80.0)["key"] == "silver"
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

    # Only tier_legend remains (tier_immortal removed), aligned to legend >= 260.
    rank_mid = store.update_career_rank(
        mu=259.5, sigma=25.0, ci_half_width=49.0, games_played=5, preset="single"
    )
    assert rank_mid == []

    rank_legend = store.update_career_rank(
        mu=262.0, sigma=22.0, ci_half_width=43.1, games_played=6, preset="single"
    )
    assert {a["id"] for a in rank_legend} == {"tier_legend"}

    saved = store.save_rank_snapshot(
        mu=262.0, sigma=22.0, ci_half_width=43.1, games_played=6, wins=5, losses=1
    )
    assert len(saved["saved_scores"]) == 1
    assert saved["peak_mu"] == pytest.approx(262.0)

    store.set_player_name("雀圣")
    # Reload from disk
    reloaded = ProfileStore(p).to_dict()
    assert reloaded["player_name"] == "雀圣"
    assert reloaded["current_rank"]["mu"] == pytest.approx(262.0)
    assert reloaded["current_rank"]["tier"]["key"] == "legend"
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
    assert counts["lv3"] > 20
    # Very distant rungs are effectively excluded (tight Gaussian kernel).
    assert counts["lv1"] == 0
    assert counts["lv2"] == 0

    # Real refitted ladder check: no Lv.6 whiplash at mu=189 and no Lv.3 drop at mu=234.
    real_ladder = (
        Opponent("lv1", 81.4, spec="random"),
        Opponent("lv2", 142.0, spec="random"),
        Opponent("lv3", 188.9, spec="random"),
        Opponent("lv4", 230.4, spec="random"),
        Opponent("lv5", 248.0, spec="random"),
        Opponent("lv6", 256.7, spec="random"),
    )
    c189: dict[str, int] = {o.id: 0 for o in real_ladder}
    c234: dict[str, int] = {o.id: 0 for o in real_ladder}
    for _ in range(1000):
        c189[select_fast_opponent(189.0, 28.0, real_ladder, ["lv3"], last_soft_score=0.85, rng=rng).id] += 1
        c234[select_fast_opponent(234.0, 25.0, real_ladder, ["lv4"], last_soft_score=0.15, rng=rng).id] += 1
    assert c189["lv6"] == 0
    assert c189["lv5"] <= 5
    assert c234["lv3"] <= 20
    assert c234["lv4"] > c234["lv5"] > c234["lv6"]


def test_fast_rank_smooth_aging_forgets_old_history(tmp_path: Path) -> None:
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
        rec = sess_a.commit_game(
            sched,
            scores=scores,
            trace={"final_scores": list(scores)},
            trace_path=tmp_path / "win_a" / f"g{i}.json",
        )
        # Online Glicko filter: every non-trial win strictly increases rank
        # (during Bo5 trial progress, mu is pinned at the 259.9 gate).
        if rec.trial_event == "progress":
            assert rec.mu_after == pytest.approx(LEGEND_TRIAL_GATE_CAP)
        else:
            assert rec.delta_mu > 0.0

    # Smooth process-noise aging lets an improving player recover from 20 old losses
    # all the way past the Bo5 trial into Legend (>= 260.0) without eviction shocks.
    assert sess_a.mu >= LEGEND_GATE_MU
    assert sess_a.sigma < 45.0

    # ProfileStore caps persisted recent_obs audit log to RANK_WINDOW_SIZE.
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


def test_online_glicko_strict_sign_monotonicity_and_margins() -> None:
    assert DEFAULT_RANK_SCALE == pytest.approx(83.0)

    # 1. Fixed state: blowout win > close win > draw > close loss > 0:100 loss,
    #    with strict sign guarantees across weak, equal, and strong opponents.
    for cur_mu in (60.0, 145.0, 230.0, 285.0):
        for opp_mu in (81.4, 188.9, 256.7):
            mu_100, _ = update_fast_rank(cur_mu, 35.0, opp_mu, 100, 0, career_games=10)
            mu_55, _ = update_fast_rank(cur_mu, 35.0, opp_mu, 55, 45, career_games=10)
            mu_50, _ = update_fast_rank(cur_mu, 35.0, opp_mu, 50, 50, career_games=10)
            mu_45, _ = update_fast_rank(cur_mu, 35.0, opp_mu, 45, 55, career_games=10)
            mu_0, _ = update_fast_rank(cur_mu, 35.0, opp_mu, 0, 100, career_games=10)

            assert mu_100 > mu_55 > cur_mu
            assert cur_mu > mu_45 > mu_0
            if opp_mu > cur_mu + 1e-6:
                assert mu_50 > cur_mu
            elif opp_mu < cur_mu - 1e-6:
                assert mu_50 < cur_mu

    # 2. Extreme deal luck (±1.0) and extreme placement traj_mu still NEVER invert
    #    a win into a loss or a 0:100 loss into a gain (even on Game 1!).
    for cg in (0, 2, 10):
        for luck in (-1.0, 0.0, 1.0):
            for traj in (None, 10.0, 260.0):
                mu_win, _ = update_fast_rank(
                    230.0, 40.0, 142.0, 55, 45,
                    career_games=cg, deal_luck=luck, traj_mu=traj,
                )
                mu_loss, _ = update_fast_rank(
                    180.0, 40.0, 256.7, 0, 100,
                    career_games=cg, deal_luck=luck, traj_mu=traj,
                )
                assert mu_win > 230.0
                assert mu_loss < 180.0

    # 3. Bad deal boosts wins & cushions losses compared to good deal,
    #    while forfeit disables deal luck completely.
    w_win_bad = margin_info_weight(65, 35, deal_luck=-0.8)
    w_win_good = margin_info_weight(65, 35, deal_luck=+0.8)
    assert w_win_bad > w_win_good > 0.0

    w_loss_bad = margin_info_weight(35, 65, deal_luck=-0.8)
    w_loss_good = margin_info_weight(35, 65, deal_luck=+0.8)
    assert 0.0 < w_loss_bad < w_loss_good

    w_forfeit_bad = margin_info_weight(0, 100, deal_luck=-0.8, forfeited=True)
    w_forfeit_zero = margin_info_weight(0, 100, deal_luck=0.0, forfeited=True)
    assert w_forfeit_bad == pytest.approx(w_forfeit_zero)


def test_placement_only_trajectory_prior_fades_to_zero() -> None:
    # During cold-start placement (career_games == 0), strong trajectory boosts wins
    # and cushions losses without ever flipping the sign.
    mu_win_good, _ = update_fast_rank(
        145.0, 100.0, 188.9, 55, 45, career_games=0, traj_mu=245.0
    )
    mu_win_bad, _ = update_fast_rank(
        145.0, 100.0, 188.9, 55, 45, career_games=0, traj_mu=30.0
    )
    assert mu_win_good > mu_win_bad > 145.0

    mu_loss_strong, _ = update_fast_rank(
        145.0, 100.0, 188.9, 40, 60, career_games=0, traj_mu=245.0
    )
    mu_loss_weak, _ = update_fast_rank(
        145.0, 100.0, 188.9, 40, 60, career_games=0, traj_mu=30.0
    )
    assert mu_loss_weak < mu_loss_strong < 145.0

    # Once career_games >= PLACEMENT_TRACE_GAMES, traj_mu has exact zero effect.
    mu_post_low, sd_post_low = update_fast_rank(
        220.0, 35.0, 230.4, 70, 30,
        career_games=PLACEMENT_TRACE_GAMES, traj_mu=10.0,
    )
    mu_post_high, sd_post_high = update_fast_rank(
        220.0, 35.0, 230.4, 70, 30,
        career_games=PLACEMENT_TRACE_GAMES, traj_mu=260.0,
    )
    mu_post_none, sd_post_none = update_fast_rank(
        220.0, 35.0, 230.4, 70, 30,
        career_games=PLACEMENT_TRACE_GAMES, traj_mu=None,
    )
    assert mu_post_low == pytest.approx(mu_post_none, abs=1e-12)
    assert mu_post_high == pytest.approx(mu_post_none, abs=1e-12)
    assert sd_post_low == pytest.approx(sd_post_none, abs=1e-12)
    assert sd_post_high == pytest.approx(sd_post_none, abs=1e-12)


def test_long_career_continuation_and_save_snapshot_preserves_games(tmp_path: Path) -> None:
    from seven523.web.table import TableSession, WebConfig

    manifest_path = tmp_path / "manifest.json"
    import json

    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "rules_id": "2e36dbea44893696",
                "anchors": [{"id": "lv0", "mu": 0.0}],
                "levels": {
                    "lv0": 0.0,
                    "lv3": 188.9,
                    "lv4": 230.4,
                    "lv5": 248.0,
                    "lv6": 256.7,
                },
                "subjects": [
                    {"id": "lv0", "spec": "random", "mu": 0.0, "sigma": 0.0},
                    {"id": "lv3", "spec": "random", "mu": 188.9, "sigma": 3.4},
                    {"id": "lv4", "spec": "random", "mu": 230.4, "sigma": 3.8},
                    {"id": "lv5", "spec": "random", "mu": 248.0, "sigma": 4.0},
                    {"id": "lv6", "spec": "random", "mu": 256.7, "sigma": 4.2},
                ],
            }
        ),
        encoding="utf-8",
    )
    table = TableSession.from_config(
        WebConfig(
            manifest=manifest_path,
            sessions_dir=tmp_path / "ranked",
            free_traces_dir=tmp_path / "free",
            profile_path=tmp_path / "profile.json",
            seed=7,
        )
    )
    # Play 25 single-game continued sessions + save snapshots periodically:
    # verify zero sign inversions and that save_rank never clobbers career games_played.
    for g in range(25):
        table.start(
            {
                "mode": "ranking",
                "preset": "single",
                "games": 1,
                "continue_career": g > 0,
                "use_prior": False,
            }
        )
        while table.phase == "human":
            aid = table.snapshot()["legal"][0]["action_id"]
            table.apply_action({"action_id": aid, "suit": None})
        assert table.phase == "session_over"
        rec = table.snapshot()["ranking"]["records"][-1]
        if rec["result"] == "win":
            if rec.get("trial_event") == "progress":
                assert rec["mu_after"] == pytest.approx(LEGEND_TRIAL_GATE_CAP)
            else:
                assert rec["delta_mu"] > 0.0
        elif rec["result"] == "loss":
            if rec.get("trial_event") == "progress":
                assert rec["mu_after"] == pytest.approx(LEGEND_TRIAL_GATE_CAP)
            elif rec.get("shield_used"):
                assert rec["delta_mu"] == pytest.approx(0.0)
                assert rec["unprotected_delta_mu"] < 0.0
            else:
                assert rec["delta_mu"] < 0.0
        if g in (4, 14, 24):
            prof = table.save_profile_action({"action": "save_rank", "label": f"snap-{g}"})
            assert prof["current_rank"]["games_played"] == g + 1
            assert prof["saved_scores"][0]["games_played"] == g + 1


def test_use_prior_preference_persists_across_restarts_and_disables_trajectory(
    tmp_path: Path,
) -> None:
    import json
    from seven523.web.table import TableSession, WebConfig

    bundle_dir = Path("packaging/bundle")
    if not (bundle_dir / "manifest.json").is_file() or not (bundle_dir / "prior.json").is_file():
        pytest.skip("packaging/bundle not present")

    prof_path = tmp_path / "profile.json"
    cfg = WebConfig(
        manifest=bundle_dir / "manifest.json",
        prior=bundle_dir / "prior.json",
        sessions_dir=tmp_path / "ranked",
        free_traces_dir=tmp_path / "free",
        profile_path=prof_path,
        seed=11,
    )
    table1 = TableSession.from_config(cfg)
    # Persist user toggling "仅看得分" (use_prior=False)
    prof = table1.save_profile_action({"action": "set_prefs", "use_prior": False})
    assert prof["preferences"]["use_prior"] is False

    # Simulate desktop app restart (fresh TableSession reading the same profile.json)
    table2 = TableSession.from_config(cfg)
    assert table2.profile_document()["preferences"]["use_prior"] is False

    # Omitting use_prior in /api/start honors the saved preference (False)
    table2.start({"mode": "ranking", "preset": "single", "games": 1})
    while table2.phase == "human":
        aid = table2.snapshot()["legal"][0]["action_id"]
        table2.apply_action({"action_id": aid, "suit": None})
    assert table2.phase == "session_over"
    rk = table2.snapshot()["ranking"]
    assert rk["use_prior"] is False
    assert rk["report"]["use_prior"] is False
    rec = rk["records"][-1]
    assert rec["traj_mu"] is None
    assert rec["deal_luck"] == 0.0
    sdoc = json.loads((Path(rk["session_dir"]) / "session.json").read_text(encoding="utf-8"))
    assert sdoc["use_prior"] is False


def test_rescaled_rank_tiers_contiguity_and_profile_rehydration(tmp_path: Path) -> None:
    import json

    # 1. Tiers are strictly contiguous with zero gaps or overlaps.
    assert len(RANK_TIERS) == 7
    for cur, nxt in zip(RANK_TIERS, RANK_TIERS[1:]):
        assert float(cur["max_mu"]) == pytest.approx(float(nxt["min_mu"]))
        t_cur = tier_for_mu(float(cur["max_mu"]) - 0.01)
        assert t_cur["key"] == cur["key"]
        assert t_cur["next_mu"] == pytest.approx(float(nxt["min_mu"]))
    assert tier_for_mu(260.0)["next_mu"] is None

    # 2. Refitted 2-player model series maps cleanly onto the 7 tiers:
    #    Lv.1(81.4)->silver, Lv.2(142.0)->gold, Lv.3(188.9)->platinum,
    #    Lv.4(230.4)->diamond, Lv.5(248.0)->master, Lv.6(256.7)->high master,
    #    Legend (>= 260.0) requires conquering the Bo5 trial vs Lv.6.
    assert tier_for_mu(0.0)["key"] == "bronze"
    assert tier_for_mu(81.37)["key"] == "silver"
    assert tier_for_mu(141.98)["key"] == "gold"
    assert tier_for_mu(188.93)["key"] == "platinum"
    assert tier_for_mu(230.41)["key"] == "diamond"
    assert tier_for_mu(247.98)["key"] == "master"
    assert tier_for_mu(256.73)["key"] == "master"
    assert tier_for_mu(260.0)["key"] == "legend"

    # 3. Existing profile.json with stale tier metadata re-hydrates automatically on load.
    p = tmp_path / "stale_profile.json"
    p.write_text(
        json.dumps(
            {
                "schema": "seven523.profile.v1",
                "player_name": "老玩家",
                "current_rank": {
                    "mu": 248.5,
                    "sigma": 26.0,
                    "tier": {"key": "diamond", "label": "钻石大师", "next_mu": 255.0},
                },
            }
        ),
        encoding="utf-8",
    )
    reloaded = ProfileStore(p).to_dict()
    assert reloaded["current_rank"]["tier"]["key"] == "master"
    assert reloaded["current_rank"]["tier"]["next_mu"] == pytest.approx(260.0)


def test_high_elo_damping_prevents_4k_catapult_near_lv6() -> None:
    teacher_mu = 256.73
    # Damping curve properties: 1.0 well below Lv.6, monotonically decreases, floors at HIGH_ELO_DAMP_MIN.
    assert high_elo_damping(150.0, teacher_mu) == pytest.approx(1.0)
    assert high_elo_damping(230.0, teacher_mu) == pytest.approx(1.0)
    assert HIGH_ELO_DAMP_MIN < high_elo_damping(250.0, teacher_mu) < 1.0
    assert high_elo_damping(270.0, teacher_mu) == pytest.approx(HIGH_ELO_DAMP_MIN)

    # A 4-win streak (70:30) from 250 vs Lv.5 or Lv.6 must NOT catapult to 270.
    for opp_mu in (247.98, 256.73):
        m, s = 250.0, 30.0
        for k in range(4):
            m_next, s = update_fast_rank(
                m, s, opp_mu, 70, 30, career_games=20 + k, teacher_mu=teacher_mu
            )
            assert m_next > m  # strict win monotonicity preserved
            m = m_next
        assert m < 265.0, f"4K from 250 vs {opp_mu} jumped too far: {m:.2f}"

    # Below the high-Elo zone (150 vs Lv.2), 4 wins still move rapidly for fast progression.
    m_mid, s_mid = 150.0, 30.0
    for k in range(4):
        m_mid, s_mid = update_fast_rank(
            m_mid, s_mid, 141.98, 70, 30, career_games=20 + k, teacher_mu=teacher_mu
        )
    assert (m_mid - 150.0) > 20.0

    # Symmetric at Lv.6: winning vs losing by the same margin vs equal Lv.6 has equal |delta| (zero bias).
    m_win, _ = update_fast_rank(
        teacher_mu, 25.0, teacher_mu, 70, 30, career_games=20, teacher_mu=teacher_mu
    )
    m_loss, _ = update_fast_rank(
        teacher_mu, 25.0, teacher_mu, 30, 70, career_games=20, teacher_mu=teacher_mu
    )
    assert (m_win - teacher_mu) == pytest.approx(teacher_mu - m_loss, abs=1e-4)


def test_newcomer_game1_not_overrated() -> None:
    # A newcomer beating Lv.2 (142.0) 85:15 on Game 1 even with strong trajectory (249)
    # should land cleanly in Gold (< 175), NOT jump straight to Diamond (215+).
    mu_win, sd_win = update_fast_rank(
        COLD_START_MU, COLD_START_SIGMA, 142.0, 85, 15, career_games=0, traj_mu=249.0
    )
    assert tier_for_mu(mu_win)["key"] == "gold"
    assert mu_win < 175.0
    assert sd_win < COLD_START_SIGMA

    # A newcomer losing 15:85 to Lv.2 on Game 1 lands in Silver (not Gold),
    # even with a high trajectory score.
    mu_loss, _ = update_fast_rank(
        COLD_START_MU, COLD_START_SIGMA, 142.0, 15, 85, career_games=0, traj_mu=260.0
    )
    assert mu_loss < COLD_START_MU
    assert tier_for_mu(mu_loss)["key"] == "silver"


def test_rank_protection_card_modes_earning_and_anti_exploit(tmp_path: Path) -> None:
    # 1. Rank Protection Card triggers strictly on tier demotion across ALL tiers.
    def _run_loss(name: str, *, prior_mu: float, prior_games: int, cards: int, forfeited: bool = False):
        cfg = FastRankConfig.from_preset(
            "single",
            prior_mu=prior_mu,
            prior_sigma=30.0,
            prior_games=prior_games,
            continued_from_career=(prior_games > 0),
            shield_cards=cards,
        )
        sess = FastRankSession(
            opponents=(Opponent("lv5", 248.0, spec="random"),),
            anchors={},
            directory=tmp_path / name,
            session_id=name,
            config=cfg,
            rng=random.Random(3),
        )
        sess.begin()
        sched = sess.next_game()
        assert sched is not None
        scores = (20, 80) if sched.seat == 0 else (80, 20)
        return sess.commit_game(
            sched,
            scores=scores,
            trace={"final_scores": list(scores)},
            trace_path=tmp_path / name / "g0.json",
            forfeited=forfeited,
        )

    assert MAX_SHIELD_CARDS == 1

    # Non-demotion losses NEVER consume the protection card (even below Master, e.g. Diamond 225).
    rec_diamond_safe = _run_loss("diamond_safe", prior_mu=225.0, prior_games=10, cards=3)
    assert rec_diamond_safe.shield_used is False
    assert rec_diamond_safe.mu_after < 225.0
    assert rec_diamond_safe.shields_after == 1  # clamped to MAX_SHIELD_CARDS

    rec_master_safe = _run_loss("master_safe", prior_mu=250.0, prior_games=10, cards=1)
    assert rec_master_safe.shield_used is False
    assert rec_master_safe.mu_after < 250.0
    assert rec_master_safe.shields_after == 1

    # Demotion losses DO trigger the card across tiers (Diamond->Platinum, Master->Diamond, Legend->Master).
    rec_diamond_drop = _run_loss("diamond_drop", prior_mu=216.0, prior_games=10, cards=1)
    assert rec_diamond_drop.shield_used is True
    assert rec_diamond_drop.mu_after == pytest.approx(216.0)
    assert rec_diamond_drop.delta_mu == pytest.approx(0.0)
    assert rec_diamond_drop.unprotected_delta_mu < -2.0
    assert rec_diamond_drop.shields_after == 0

    rec_master_drop = _run_loss("master_drop", prior_mu=240.5, prior_games=10, cards=1)
    assert rec_master_drop.shield_used is True
    assert rec_master_drop.mu_after == pytest.approx(240.5)
    assert rec_master_drop.shields_after == 0

    rec_legend_drop = _run_loss("legend_drop", prior_mu=261.0, prior_games=10, cards=1)
    assert rec_legend_drop.shield_used is True
    assert rec_legend_drop.mu_after == pytest.approx(261.0)
    assert rec_legend_drop.shields_after == 0

    # Forfeit NEVER triggers a protection card (anti-rage-quit).
    rec_forf = _run_loss("forf", prior_mu=261.0, prior_games=10, cards=1, forfeited=True)
    assert rec_forf.shield_used is False
    assert rec_forf.mu_after < 261.0
    assert rec_forf.shields_after == 1

    # Game 1 (career_games == 0) never triggers a shield.
    rec_g0 = _run_loss("g0", prior_mu=COLD_START_MU, prior_games=0, cards=1)
    assert rec_g0.shield_used is False
    assert rec_g0.mu_after < COLD_START_MU

    # 2. Bravery points earning rules & Master+ close-loss cutoff.
    pts_forf, _ = bravery_gain_for_game(result="loss", margin=-100, opp_mu=250.0, mu_before=230.0, forfeited=True)
    assert pts_forf == 0
    pts_blow_loss, _ = bravery_gain_for_game(result="loss", margin=-60, opp_mu=250.0, mu_before=230.0)
    assert pts_blow_loss == 0
    pts_close_loss_below, _ = bravery_gain_for_game(result="loss", margin=-10, opp_mu=250.0, mu_before=230.0)
    assert pts_close_loss_below == 5
    pts_close_loss_master, _ = bravery_gain_for_game(result="loss", margin=-10, opp_mu=250.0, mu_before=MASTER_MIN_MU)
    assert pts_close_loss_master == 0
    pts_big_upset, reasons = bravery_gain_for_game(
        result="win", margin=70, opp_mu=250.0, mu_before=230.0, ranked_streak_after=3
    )
    assert pts_big_upset == 45  # 15 win + 10 upset + 10 blowout + 10 streak
    assert len(reasons) == 4

    # 3. ProfileStore settlement: bravery freezes at 0 while holding MAX_SHIELD_CARDS (1).
    store = ProfileStore(tmp_path / "shield_prof.json")
    reloaded = ProfileStore(tmp_path / "shield_prof.json").to_dict()
    assert reloaded["shields"]["max_cards"] == 1
    assert reloaded["shields"]["mode"] == "demotion"

    # First promotion to Gold grants +1 card AND freezes bravery at 0 while at cap.
    s1 = store.settle_ranked_shields(
        result="win", margin=40, opp_mu=142.0, mu_before=115.0, mu_after=155.0
    )
    assert s1["shields_earned"] == 1
    assert s1["cards"] == 1
    assert s1["bravery"] == 0

    # Demote to Silver then promote back to Gold -> no second promotion gift, bravery stays frozen at 0.
    store.settle_ranked_shields(result="loss", margin=-40, opp_mu=142.0, mu_before=155.0, mu_after=118.0)
    s2 = store.settle_ranked_shields(
        result="win", margin=40, opp_mu=142.0, mu_before=118.0, mu_after=145.0
    )
    assert s2["shields_earned"] == 0
    assert s2["cards"] == 1
    assert s2["bravery"] == 0
    assert s2["bravery_gained"] == 0

    # Winning repeatedly while holding 1/1 card keeps bravery strictly frozen at 0.
    for _ in range(5):
        res = store.settle_ranked_shields(
            result="win", margin=70, opp_mu=250.0, mu_before=220.0, mu_after=230.0
        )
    assert res["cards"] == MAX_SHIELD_CARDS == 1
    assert res["bravery"] == 0
    assert res["bravery_gained"] == 0

    # Using the single card drops to 0; bravery then accumulates from 0 -> 100 to earn +1 card.
    used = store.settle_ranked_shields(
        result="loss", margin=-40, opp_mu=250.0, mu_before=230.0, mu_after=230.0, shield_used=True
    )
    assert used["cards"] == 0
    assert used["bravery"] == 0
    for _ in range(2):
        mid = store.settle_ranked_shields(
            result="win", margin=70, opp_mu=250.0, mu_before=220.0, mu_after=230.0
        )
    assert mid["cards"] == 0
    assert mid["bravery"] == 70  # 2 * (15 win + 10 upset + 10 blowout)
    refill = store.settle_ranked_shields(
        result="win", margin=70, opp_mu=250.0, mu_before=220.0, mu_after=230.0
    )
    assert refill["shields_earned"] == 1
    assert refill["cards"] == 1
    assert refill["bravery"] == 0  # frozen again at cap


def test_legend_bo5_promotion_trial_lifecycle(tmp_path: Path) -> None:
    pool = (
        Opponent("lv4", 230.4, spec="random"),
        Opponent("lv5", 248.0, spec="random"),
        Opponent("lv6", 256.73, spec="random"),
    )
    store = ProfileStore(tmp_path / "trial_prof.json")

    # 0. Gate snap mercy: winning into [259.5, 260.0) immediately enters Bo5 trial
    #    (no more 259.7/259.8 teasing), while a loss landing in [259.5, 260.0) does NOT.
    cfg_snap = FastRankConfig.from_preset(
        "single",
        games=4,
        prior_mu=258.4,
        prior_sigma=22.0,
        prior_games=25,
        continued_from_career=True,
    )
    sess_snap = FastRankSession(
        opponents=(Opponent("lv5", 248.0, spec="random"), Opponent("lv6", 256.73, spec="random")),
        anchors={},
        directory=tmp_path / "trial_snap",
        session_id="trial_snap",
        config=cfg_snap,
        rng=random.Random(5),
    )
    sess_snap.begin()
    sc_snap = sess_snap.next_game()
    assert sc_snap is not None
    # Modest 60:40 win from 258.4 -> ~259.62 (< 260.0, >= 259.5) must snap into Bo5 trial.
    pts_snap = (60, 40) if sc_snap.seat == 0 else (40, 60)
    rec_snap = sess_snap.commit_game(
        sc_snap, scores=pts_snap, trace={"final_scores": list(pts_snap)}, trace_path=tmp_path / "snap.json"
    )
    assert rec_snap.trial_event == "entered"
    assert rec_snap.mu_after == pytest.approx(LEGEND_TRIAL_GATE_CAP)
    assert sess_snap.legend_trial_state()["active"] is True

    # 1. Reaching 260 from 259.0 enters Bo5 trial instead of instant Legend.
    cfg = FastRankConfig.from_preset(
        "single",
        games=12,
        prior_mu=259.0,
        prior_sigma=25.0,
        prior_games=25,
        continued_from_career=True,
        shield_cards=1,
    )
    sess = FastRankSession(
        opponents=pool,
        anchors={},
        directory=tmp_path / "trial_fail",
        session_id="trial_fail",
        config=cfg,
        rng=random.Random(7),
    )
    sess.begin()
    sess._allow_early_stop = False

    s0 = sess.next_game()
    assert s0 is not None
    win_scores = (80, 20) if s0.seat == 0 else (20, 80)
    r0 = sess.commit_game(
        s0, scores=win_scores, trace={"final_scores": list(win_scores)}, trace_path=tmp_path / "g0.json"
    )
    assert r0.trial_event == "entered"
    assert r0.mu_after == pytest.approx(LEGEND_TRIAL_GATE_CAP)
    assert r0.tier_after["key"] == "master"
    assert sess.legend_trial_state()["active"] is True
    assert sess.legend_trial_state()["target_wins"] == 3
    assert sess.legend_trial_state()["max_games"] == 5
    store.set_legend_trial(sess.legend_trial_state(), event=r0.trial_event)
    assert store.to_dict()["legend_trial"]["attempts"] == 1

    # 2. Inside trial: opponent is locked to Lv.6; draws don't advance W/L; shields never fire;
    #    forfeits count as trial losses; 3 losses fail and reset mu to 255.0.
    s_draw = sess.next_game()
    assert s_draw is not None and s_draw.opponent.id == "lv6"
    r_draw = sess.commit_game(
        s_draw, scores=(50, 50), trace={"final_scores": [50, 50]}, trace_path=tmp_path / "g_draw.json"
    )
    assert r_draw.trial_event == "progress"
    assert r_draw.trial_wins == 0 and r_draw.trial_losses == 0
    assert r_draw.mu_after == pytest.approx(LEGEND_TRIAL_GATE_CAP)

    # 1 win + 2 normal losses + 1 forfeit loss = 1-3 -> trial fails, card untouched.
    for idx, (outcome, forf) in enumerate([("win", False), ("loss", False), ("loss", False), ("loss", True)]):
        sc = sess.next_game()
        assert sc is not None and sc.opponent.id == "lv6"
        if outcome == "win":
            pts = (75, 25) if sc.seat == 0 else (25, 75)
        else:
            pts = (25, 75) if sc.seat == 0 else (75, 25)
        rec = sess.commit_game(
            sc,
            scores=pts,
            trace={"final_scores": list(pts)},
            trace_path=tmp_path / f"tf_{idx}.json",
            forfeited=forf,
        )
        assert rec.shield_used is False
        assert rec.shields_after == 1

    assert rec.trial_event == "failed"
    assert rec.trial_wins == 1 and rec.trial_losses == 3
    assert rec.mu_after == pytest.approx(LEGEND_GATE_MU - LEGEND_TRIAL_FAIL_DROP)
    assert sess.legend_trial_state()["active"] is False

    # 3. Cross-session persistence & passing Bo5 (3-2) promotes to Legend (>= 262.0) and unlocks tier_legend.
    store.set_legend_trial(
        {"active": True, "wins": 1, "losses": 2, "history": ["W", "L", "L"]},
        event="entered",
    )
    persisted_trial = ProfileStore(tmp_path / "trial_prof.json").to_dict()["legend_trial"]
    assert persisted_trial["active"] is True
    assert persisted_trial["wins"] == 1 and persisted_trial["losses"] == 2

    cfg_pass = FastRankConfig.from_preset(
        "single",
        games=5,
        prior_mu=LEGEND_TRIAL_GATE_CAP,
        prior_sigma=22.0,
        prior_games=35,
        continued_from_career=True,
        legend_trial=persisted_trial,
    )
    sess_pass = FastRankSession(
        opponents=pool,
        anchors={},
        directory=tmp_path / "trial_pass",
        session_id="trial_pass",
        config=cfg_pass,
        rng=random.Random(11),
    )
    sess_pass.begin()
    sess_pass._allow_early_stop = False

    for k in range(2):
        sc = sess_pass.next_game()
        assert sc is not None and sc.opponent.id == "lv6"
        pts = (75, 25) if sc.seat == 0 else (25, 75)
        rec_p = sess_pass.commit_game(
            sc, scores=pts, trace={"final_scores": list(pts)}, trace_path=tmp_path / f"tp_{k}.json"
        )
    assert rec_p.trial_event == "passed"
    assert rec_p.trial_wins == 3 and rec_p.trial_losses == 2
    assert rec_p.mu_after >= LEGEND_TRIAL_PASS_MU
    assert rec_p.tier_after["key"] == "legend"
    assert sess_pass.legend_trial_state()["active"] is False

    store.set_legend_trial(sess_pass.legend_trial_state(), event=rec_p.trial_event)
    unlocked = store.update_career_rank(
        mu=rec_p.mu_after, sigma=rec_p.sigma_after, ci_half_width=40.0, games_played=37, preset="single"
    )
    assert {a["id"] for a in unlocked} == {"tier_legend"}
    assert store.to_dict()["legend_trial"]["passed_count"] == 1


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


def test_ranked_only_stats_trace_deltas_and_trend_history(tmp_path: Path) -> None:
    import json
    from seven523.placement import RANK_WINDOW_SIZE

    store = ProfileStore(tmp_path / "stats_prof.json")

    # 1. Free-play games appear in recent_traces (mode="free", no delta_mu)
    #    but NEVER enter stats["ranked_stats"].
    store.record_game_outcome(
        won=True,
        draw=False,
        human_score=90,
        num_players=2,
        hand_size=7,
        opponent_id="lv3",
        opponent_label="Lv.3 高手",
        opponent_mu=188.9,
        is_ranked=False,
        mode="free",
        scores=[90, 10],
        human_seat=0,
        trace_path="traces/free/f0.json",
    )
    doc_after_free = store.to_dict()
    assert doc_after_free["stats"]["ranked_stats"]["games"] == 0
    assert doc_after_free["stats"]["ranked_stats"]["by_players"] == {}
    assert len(doc_after_free["recent_traces"]) == 1
    assert doc_after_free["recent_traces"][0]["mode"] == "free"
    assert "mu_after" not in doc_after_free["recent_traces"][0]
    assert doc_after_free["rank_window_size"] == RANK_WINDOW_SIZE

    # 2. Ranked games populate stats["ranked_stats"] and attach mu_before/mu_after/delta_mu.
    store.record_game_outcome(
        won=True,
        draw=False,
        human_score=75,
        num_players=2,
        hand_size=7,
        opponent_id="lv5",
        opponent_label="Lv.5 大师",
        opponent_mu=248.0,
        is_ranked=True,
        mode="ranking",
        scores=[75, 25],
        human_seat=0,
        trace_path="traces/ranked/r0.json",
        mu_before=240.0,
        mu_after=245.5,
        delta_mu=5.5,
        shield_used=False,
    )
    store.update_career_rank(
        mu=245.5,
        sigma=24.0,
        ci_half_width=47.0,
        games_played=1,
        delta_mu=5.5,
        result="win",
        opponent_label="Lv.5 大师",
        score_text="75:25",
    )
    # save_rank_snapshot must NOT duplicate a history dot.
    store.save_rank_snapshot(
        mu=245.5, sigma=24.0, ci_half_width=47.0, games_played=1, wins=1, losses=0
    )

    reloaded = ProfileStore(tmp_path / "stats_prof.json").to_dict()
    rs = reloaded["stats"]["ranked_stats"]
    assert rs["games"] == 1
    assert rs["wins"] == 1
    assert rs["by_players"]["2"]["games"] == 1
    assert rs["by_players"]["2"]["by_opponent"]["lv5"]["games"] == 1
    assert "lv3" not in rs["by_players"]["2"]["by_opponent"]

    tr_ranked = reloaded["recent_traces"][0]
    assert tr_ranked["mode"] == "ranking"
    assert tr_ranked["mu_before"] == pytest.approx(240.0)
    assert tr_ranked["mu_after"] == pytest.approx(245.5)
    assert tr_ranked["delta_mu"] == pytest.approx(5.5)

    hist = reloaded["current_rank"]["history"]
    assert len(hist) == 1
    assert hist[0]["mu"] == pytest.approx(245.5)
    assert hist[0]["delta_mu"] == pytest.approx(5.5)
    assert hist[0]["result"] == "win"
    assert hist[0]["opponent_label"] == "Lv.5 大师"

    # 3. Legacy profile without ranked_stats backfills strictly from ranked traces (ignoring free).
    legacy_p = tmp_path / "legacy_ranked_stats.json"
    legacy_p.write_text(
        json.dumps(
            {
                "schema": "seven523.profile.v1",
                "player_name": "老号",
                "stats": {"games_played": 2, "wins": 2},
                "recent_traces": [
                    {
                        "mode": "free",
                        "table": "2x7",
                        "opponent_id": "lv1",
                        "opponent_label": "Lv.1 入门",
                        "human_score": 100,
                        "result": "win",
                    },
                    {
                        "mode": "ranking",
                        "table": "2x7",
                        "opponent_id": "lv4",
                        "opponent_label": "Lv.4 精英",
                        "human_score": 65,
                        "result": "win",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    mig = ProfileStore(legacy_p).to_dict()["stats"]["ranked_stats"]
    assert mig["games"] == 1
    assert mig["wins"] == 1
    assert set(mig["by_players"]["2"]["by_opponent"].keys()) == {"lv4"}




