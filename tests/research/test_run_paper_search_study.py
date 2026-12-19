"""Smoke tests for the Experiment E3 search study script."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")


def _load_tool():
    name = "run_paper_search_study"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[2] / "research" / "run_paper_search_study.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_ladder_models_exist_and_have_valid_critic_scales() -> None:
    mod = _load_tool()
    assert len(mod.LADDER_MODELS) == 5
    for m in mod.LADDER_MODELS:
        assert Path(m.ckpt_path).is_file(), f"missing checkpoint: {m.ckpt_path}"
        assert m.terminal_mode in ("margin", "arcsin")
        assert m.value_scale > 0.0


def test_e3c_endgame_audit_smoke_exact_minimax_zero_regret() -> None:
    mod = _load_tool()
    res = mod.run_endgame_audit(
        mod.MODEL_BY_ID["F1_40m"], n_states=5, seed=123, device="cpu"
    )
    assert res["n_solved"] == 5
    assert res["solve_rate"] == 1.0
    # Theorem 3.1: exact minimax must achieve strictly zero regret on every solved state!
    eg_arm = res["arms"]["exact_minimax"]
    assert eg_arm["mean_regret_pts"] == 0.0
    assert eg_arm["outcome_flips"] == 0


def test_e3_crn_variance_smoke() -> None:
    mod = _load_tool()
    res = mod.run_crn_variance_study(
        mod.MODEL_BY_ID["F1_40m"],
        n_states=3,
        num_worlds=8,
        n_reps=6,
        trunc_ply=3,
        seed=456,
        device="cpu",
    )
    assert res["n_states_valid"] >= 1
    assert res["pooled_variance_reduction_ratio"] > 0.0


def test_run_paired_duel_inprocess_smoke() -> None:
    from seven523.policies import RandomBot

    mod = _load_tool()
    res = mod.run_paired_duel_inprocess(
        "left_bot",
        RandomBot(),
        "right_bot",
        RandomBot(),
        deal_seeds=[0, 1],
        pairs=4,
        bootstrap=50,
    )
    assert res["deals"] == 8
    assert "combined" in res
