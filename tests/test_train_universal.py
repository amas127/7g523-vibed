"""End-to-end smoke tests for ``seven523.universal_ppo`` and ``seven523.train_universal``."""
from __future__ import annotations

import csv
import random

from seven523.game import Game
from seven523.match import Match
from seven523.networks import NeuralPolicy, load_any_agent
from seven523.policies import RandomBot
from seven523.train_universal import main as train_universal_main, parse_args
from seven523.universal import rules_for_table


def test_train_universal_3x7_and_all_tables_smoke(tmp_path) -> None:
    # 1. 3x7 league self-play smoke
    rc = train_universal_main(
        [
            "--exp-name", "smoke_3x7",
            "--run-dir", str(tmp_path),
            "--nh-tables", "3x7",
            "--total-timesteps", "512",
            "--num-envs", "4",
            "--num-steps", "32",
            "--num-minibatches", "2",
            "--update-epochs", "2",
            "--hidden-size", "64",
            "--allow-low-rank-direct", "true",
            "--belief-aux-coef", "0.1",
            "--opponent", "league",
            "--league-snapshot-every", "2",
            "--snapshot-interval", "0",
            "--log-interval", "2",
            "--cuda", "false",
        ]
    )
    assert rc == 0
    runs_3x7 = list(tmp_path.glob("smoke_3x7__*"))
    assert len(runs_3x7) == 1
    ckpt = runs_3x7[0] / "agent.pt"
    assert ckpt.is_file()
    rows = list(csv.DictReader((runs_3x7[0] / "metrics.csv").open("r", encoding="utf-8")))
    assert len(rows) == 4
    assert all(float(r["spurious_inert_clipfrac"]) == 0.0 for r in rows)

    # 2. All-65-table stratified universal training + cross-(N, H) inference
    rc2 = train_universal_main(
        [
            "--exp-name", "smoke_all",
            "--run-dir", str(tmp_path),
            "--nh-tables", "all",
            "--total-timesteps", "512",
            "--num-envs", "8",
            "--num-steps", "32",
            "--num-minibatches", "2",
            "--update-epochs", "2",
            "--hidden-size", "64",
            "--allow-low-rank-direct", "true",
            "--belief-aux-coef", "0.1",
            "--opponent", "random",
            "--snapshot-interval", "0",
            "--log-interval", "2",
            "--cuda", "false",
        ]
    )
    assert rc2 == 0
    runs_all = list(tmp_path.glob("smoke_all__*"))
    assert len(runs_all) == 1
    agent, extra = load_any_agent(runs_all[0] / "agent.pt", device="cpu")
    assert "belief_state_dict" in extra

    # Play full games across (2, 7), (3, 7), (5, 5), and (2, 16) with the SAME checkpoint
    for n, h in [(2, 7), (3, 7), (5, 5), (2, 16)]:
        r = rules_for_table(n, h)
        pol = NeuralPolicy(agent, r, device="cpu", sample=False)
        pols = [pol] + [RandomBot(random.Random(k)) for k in range(n - 1)]
        final = Match(r, pols, rng=random.Random(n * 100 + h)).run_to_end()
        assert sum(final.scores) == 100


def test_train_universal_cohort_rotation_and_eviction(tmp_path) -> None:
    rc = train_universal_main(
        [
            "--exp-name", "smoke_cohort",
            "--run-dir", str(tmp_path),
            "--nh-tables", "3x7",
            "--total-timesteps", "1024",
            "--num-envs", "4",
            "--num-steps", "32",
            "--num-minibatches", "2",
            "--update-epochs", "2",
            "--hidden-size", "64",
            "--allow-low-rank-direct", "true",
            "--belief-aux-coef", "0.15",
            "--opponent", "league",
            "--league-slots", "3",
            "--league-cohort-size", "2",
            "--league-cohort-rotate", "1",
            "--league-snapshot-every", "1",
            "--snapshot-interval", "0",
            "--log-interval", "2",
            "--cuda", "false",
        ]
    )
    assert rc == 0
    runs = list(tmp_path.glob("smoke_cohort__*"))
    assert len(runs) == 1
    rows = list(csv.DictReader((runs[0] / "metrics.csv").open("r", encoding="utf-8")))
    assert len(rows) == 8
    assert all(float(r["spurious_inert_clipfrac"]) == 0.0 for r in rows)


def test_train_universal_default_args() -> None:
    from seven523.universal import core_nh_tables, stratified_nh_weights

    ns = parse_args([])
    assert ns.nh_tables == "core"
    assert ns.total_timesteps == 150_000_000
    assert (ns.snapshot_interval, ns.log_interval) == (200, 50)
    assert ns.compile is True
    assert (ns.num_envs, ns.num_steps, ns.num_minibatches) == (256, 64, 8)
    assert (ns.learning_rate, ns.lr_floor, ns.ent_coef) == (8e-4, 2e-5, 0.01)
    assert (ns.event_dim, ns.opp_dim, ns.act_dim) == (64, 128, 64)
    assert ns.nh_table_weights == "sqrt_n"
    assert ns.belief_aux_coef == 0.15
    assert ns.reward_shaping == "arcsin_nzs"
    assert ns.arcsin_mix == 0.5
    assert ns.self_play_refresh == 25
    assert (ns.league_snapshot_every, ns.league_cohort_size, ns.league_cohort_rotate) == (30, 0, 20)

    core = core_nh_tables()
    w_sqrt = stratified_nh_weights(core, "sqrt_n")
    w_lin = stratified_nh_weights(core, "linear_n")
    w_uni = stratified_nh_weights(core, "uniform")
    assert abs(float(w_sqrt.sum()) - 1.0) < 1e-12
    assert abs(float(w_lin.sum()) - 1.0) < 1e-12
    assert abs(float(w_uni.sum()) - 1.0) < 1e-12
    # 2p share increases monotonically: linear_n (2/9) < sqrt_n < uniform (1/3)
    assert float(w_lin[:5].sum()) < float(w_sqrt[:5].sum()) < float(w_uni[:5].sum())


def test_persistent_league_never_swaps_mid_episode_opponent() -> None:
    from seven523.rules import DEFAULT_RULES
    from seven523.train_universal import (
        _build_persistent_opponent_slots,
        _update_persistent_league_weights,
    )
    from seven523.universal import UniversalPfspTracker
    from seven523.universal_net import UniversalAgent

    ag = UniversalAgent(hidden=64, blocks=1, use_direct=True, allow_low_rank_direct=True).eval()
    latest_pol = NeuralPolicy(ag, DEFAULT_RULES, device="cpu", sample=True, seed=1)
    hist_pols = [
        NeuralPolicy(ag, DEFAULT_RULES, device="cpu", sample=True, seed=2 + s)
        for s in range(3)
    ]
    slot_ids = ["init_0", "init_1", "init_2"]
    pfsp = UniversalPfspTracker()
    opp_slots = _build_persistent_opponent_slots(
        4, "league", 1, latest_pol=latest_pol, hist_pols=hist_pols, slot_snap_ids=slot_ids, random_frac=0.05
    )

    before_current = [(pol._current, pol.current_id) for row in opp_slots for pol in row]
    slot_ids[0] = "snap_30"
    for row in opp_slots:
        for pol in row:
            pol.members[2] = (pol.members[2][0], hist_pols[0], "snap_30")
    _update_persistent_league_weights(
        opp_slots, slot_ids, 1, pfsp, latest_frac=0.5, random_frac=0.05, cohort_size=0, seed=99
    )
    after_current = [(pol._current, pol.current_id) for row in opp_slots for pol in row]
    assert after_current == before_current

    # Only after start_episode() on episode reset can new IDs be drawn
    drawn_ids = set()
    for _ in range(30):
        for row in opp_slots:
            for pol in row:
                drawn_ids.add(pol.start_episode())
    assert "snap_30" in drawn_ids


def test_lagging_latest_policy_uses_distinct_pid_and_weights() -> None:
    import copy
    import torch
    from seven523.fastenv_nh import FastUniversalCVecEnv
    from seven523.rules import DEFAULT_RULES
    from seven523.train_universal import (
        _build_persistent_opponent_slots,
        _update_persistent_league_weights,
    )
    from seven523.universal import UniversalPfspTracker
    from seven523.universal_net import UniversalAgent

    ag = UniversalAgent(hidden=64, blocks=1, use_direct=True, allow_low_rank_direct=True).eval()
    latest_pol = NeuralPolicy(copy.deepcopy(ag).eval(), DEFAULT_RULES, device="cpu", sample=True, seed=1)
    pfsp = UniversalPfspTracker()
    opp_slots = _build_persistent_opponent_slots(
        4, "league", 1, latest_pol=latest_pol, hist_pols=[], slot_snap_ids=[], random_frac=0.0
    )
    _update_persistent_league_weights(
        opp_slots, [], 0, pfsp, latest_frac=1.0, random_frac=0.0, cohort_size=0, seed=1
    )
    vec = FastUniversalCVecEnv(4, tables=[(2, 7)], seed=1, opponent_slots=opp_slots, pfsp=pfsp)
    try:
        vec.set_latest_policy(latest_pol)
        assert 1 not in vec._pid_to_policy
        assert any(pol is latest_pol and pid >= 2 for pid, pol in vec._pid_to_policy.items())
        with torch.no_grad():
            ag.critic.weight.add_(5.0)
        # Lagging latest_pol weights remain unchanged until refreshed
        assert not torch.allclose(ag.critic.weight, latest_pol.agent.critic.weight)
    finally:
        vec.close()
