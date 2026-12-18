"""Unit tests for ``tools/eval_universal.py``."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from seven523.networks import NeuralPolicy
from seven523.rules import DEFAULT_RULES
from seven523.universal import rules_for_table
from seven523.universal_net import UniversalAgent, save_universal_agent
from tools.eval_universal import eval_symmetric_2pol_table, main as eval_universal_main


def test_symmetric_2pol_table_identical_policies_exact_tie() -> None:
    torch.manual_seed(42)
    agent = UniversalAgent(hidden=64, blocks=2, use_direct=True, allow_low_rank_direct=True).eval()
    pol_a = NeuralPolicy(agent, DEFAULT_RULES, device="cpu", sample=False)
    pol_b = NeuralPolicy(agent, DEFAULT_RULES, device="cpu", sample=False)
    policies = {"cand": pol_a, "ref": pol_b}

    for n, h in [(2, 7), (3, 7)]:
        stats, played, moves = eval_symmetric_2pol_table(
            rules_for_table(n, h),
            "cand",
            "ref",
            policies,
            deals=4,
            seed_base=77 + n,
            bootstrap=50,
            chunk_size=4,
        )
        assert stats["games"] == (8 if n == 2 else 24)
        assert moves > 0
        assert stats["winrate"] == 0.5
        assert stats["mean_score_diff"] == 0.0
        assert abs(stats["elo_diff"]) < 1e-9


def test_eval_universal_smoke_cli(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    out_dir = tmp_path / "out"
    agent = UniversalAgent(hidden=64, blocks=2, use_direct=True, allow_low_rank_direct=True).eval()
    save_universal_agent(run_dir / "agent.pt", agent)

    rc = eval_universal_main(
        [
            "--run-dir", str(run_dir),
            "--out-dir", str(out_dir),
            "--device", "cpu",
            "--chunk-size", "4",
            "--smoke",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["audit"]["illegal_moves"] == 0
    assert summary["audit"]["total_games"] > 0
    assert (out_dir / "REPORT.md").is_file()


def test_c99_fast_eval_bit_exact_parity_with_python_game() -> None:
    import random

    from seven523.fastenv_nh import nh_c_available, run_fast_eval_games
    from seven523.game import Game
    from seven523.networks import Agent

    if not nh_c_available():
        return

    torch.manual_seed(123)
    u_agent = UniversalAgent(hidden=64, blocks=2, use_direct=True, allow_low_rank_direct=True).eval()
    u_pol = NeuralPolicy(u_agent, DEFAULT_RULES, device="cpu", sample=False)

    # Also test mixed UniversalAgent vs legacy obs_v5 Agent on 2x7
    r2 = rules_for_table(2, 7)
    v5_agent = Agent(obs_dim=161, hidden=64, nvec=(134, 4)).eval()
    v5_pol = NeuralPolicy(v5_agent, r2, device="cpu", sample=False)

    for r, sched, pols in [
        (r2, [(900 + i, ("u", "v5")) for i in range(6)] + [(900 + i, ("v5", "u")) for i in range(6)], {"u": u_pol, "v5": v5_pol}),
        (rules_for_table(3, 7), [(950 + i, ("u", "u", "u")) for i in range(4)], {"u": u_pol}),
        (rules_for_table(5, 6), [(980 + i, ("u",) * 5) for i in range(3)], {"u": u_pol}),
    ]:
        g = Game(r)
        py_out = []
        py_moves = 0
        for ds, seats in sched:
            st = g.new(random.Random(ds))
            while not st.done:
                s = st.current
                v = g.view(st, s)
                aid, suit = pols[seats[s]].act(v)
                py_moves += 1
                st, _ = g.step(st, aid, suit=suit)
            py_out.append((ds, seats, tuple(st.scores)))

        c_res = run_fast_eval_games(r, sched, pols, chunk_size=8, amp=False)
        assert c_res is not None
        c_out, c_moves = c_res
        assert c_moves == py_moves
        assert c_out == py_out
