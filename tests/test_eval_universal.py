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
