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
    ns = parse_args([])
    assert ns.nh_tables == "core"
    assert ns.compile is True
    assert (ns.num_envs, ns.num_steps, ns.num_minibatches) == (512, 64, 16)
    assert ns.learning_rate == 8e-4
    assert ns.belief_aux_coef == 0.15
    assert ns.reward_shaping == "arcsin_nzs"
    assert ns.arcsin_mix == 0.5
    assert (ns.league_snapshot_every, ns.league_cohort_size, ns.league_cohort_rotate) == (20, 3, 1)
