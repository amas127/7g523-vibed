"""Tests for the synthetic theoretical verification suite (Experiment E1)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def _load_tool():
    name = "verify_theory_synthetic"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[2] / "research" / "verify_theory_synthetic.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_theorem1_exact_covariance_identity() -> None:
    mod = _load_tool()
    res = mod.verify_theorem1_exact_identity(seed=0)
    assert res["max_mean_diff"] < 1e-12
    assert res["trace_identity_abs_err"] < 1e-12
    assert res["min_eig_cov_diff"] > -1e-12
    assert res["trace_cov_naive"] > res["trace_cov_mask"]


def test_e1a_spurious_clip_and_multiplicity_bias() -> None:
    mod = _load_tool()
    naive = mod._run_e1a_trial(
        method="naive_multidiscrete", p_inert=0.90, seed=0, n_updates=40
    )
    quot = mod._run_e1a_trial(
        method="flattened_quotient", p_inert=0.90, seed=0, n_updates=40
    )
    masked = mod._run_e1a_trial(
        method="inert_masked", p_inert=0.90, seed=0, n_updates=40
    )
    # Theorem 1.2: masked has identically zero spurious inert clipping, naive > 0
    assert masked.spurious_inert_clip_frac == 0.0
    assert naive.spurious_inert_clip_frac > 0.0
    # Theorem 1.1: gradient variance ratio > 1 when p_inert = 0.90
    assert masked.grad_var_trace_ratio_init > 1.0
    # Theorem 1.3: flattened quotient induces positive active logit bias on tied pair
    assert quot.active_logit_bias > masked.active_logit_bias + 0.15


def test_e1b_hybrid_beats_flat_on_rare_and_lowrank_on_common() -> None:
    mod = _load_tool()
    flat = mod._run_e1b_trial(method="flat", zipf_gamma=1.4, seed=0, n_epochs=20)
    lowrank = mod._run_e1b_trial(
        method="lowrank_afterstate", zipf_gamma=1.4, seed=0, n_epochs=20
    )
    hybrid = mod._run_e1b_trial(
        method="hybrid_actcond", zipf_gamma=1.4, seed=0, n_epochs=20
    )
    # Theorem 2.2: afterstate sharing slashes rare-action MSE under heavy Zipf skew
    assert hybrid.rare_q_mse < flat.rare_q_mse
    assert lowrank.rare_q_mse < flat.rare_q_mse
    # Full-rank direct residual beats low-rank-only on common actions (and overall)
    assert hybrid.common_q_mse < lowrank.common_q_mse


def test_run_suite_writes_artifacts(tmp_path: Path) -> None:
    mod = _load_tool()
    doc = mod.run_suite(
        seeds=[0, 1],
        p_inerts=[0.0, 0.9],
        gammas=[0.0, 1.4],
        e1a_updates=10,
        e1b_epochs=5,
        out_dir=tmp_path,
    )
    assert (tmp_path / "summary.json").is_file()
    assert (tmp_path / "e1a_trials.csv").is_file()
    assert (tmp_path / "e1b_trials.csv").is_file()
    assert (tmp_path / "REPORT.md").is_file()
    assert doc["theorem1_exact_identity"]["trace_identity_abs_err"] < 1e-12
