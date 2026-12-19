"""Unit tests for Phase 5 paper scripts (`run_paper_e4_3p.py` and `run_paper_e5_placement.py`)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


def _load_tool(filename: str, mod_name: str):
    path = Path(__file__).resolve().parents[2] / "research" / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_e4_3p_parameter_matching_within_one_percent() -> None:
    mod = _load_tool("run_paper_e4_3p.py", "run_paper_e4_3p_test")
    counts = {arm.arm_id: mod.param_count_3p(arm) for arm in mod.E4_ARMS}
    assert counts["ours_3p"] == counts["no_suitmask_3p"]
    rel_diff = abs(counts["no_actcond_3p"] - counts["ours_3p"]) / counts["ours_3p"]
    assert rel_diff < 0.01, f"3p parameter mismatch too large: {counts}"


def test_e4_3p_train_cmd_passes_num_players_and_suitmask() -> None:
    mod = _load_tool("run_paper_e4_3p.py", "run_paper_e4_3p_test2")
    by_id = {arm.arm_id: arm for arm in mod.E4_ARMS}
    cmd_ours = mod.build_train_cmd_3p(
        by_id["ours_3p"], seed=1, total_timesteps=500_000, run_dir=Path("/tmp/r"), cuda=False
    )
    cmd_nomask = mod.build_train_cmd_3p(
        by_id["no_suitmask_3p"], seed=1, total_timesteps=500_000, run_dir=Path("/tmp/r"), cuda=False
    )
    assert "--num-players" in cmd_ours and cmd_ours[cmd_ours.index("--num-players") + 1] == "3"
    assert cmd_ours[cmd_ours.index("--mask-inert-suit") + 1] == "true"
    assert cmd_nomask[cmd_nomask.index("--mask-inert-suit") + 1] == "false"


def test_e5_impute_fold_uses_train_median_only() -> None:
    mod = _load_tool("run_paper_e5_placement.py", "run_paper_e5_placement_test")
    x_tr = np.array([[1.0, np.nan], [3.0, 10.0], [5.0, 20.0]], dtype=np.float64)
    x_te = np.array([[np.nan, np.nan], [100.0, 200.0]], dtype=np.float64)
    tr_imp, te_imp = mod._impute_fold(x_tr, x_te)
    assert np.all(np.isfinite(tr_imp))
    assert np.all(np.isfinite(te_imp))
    assert tr_imp[0, 1] == 15.0
    assert te_imp[0, 0] == 3.0
    assert te_imp[0, 1] == 15.0


def test_e5_cv_scheme_grouped_vs_lolo_exposes_style_leakage() -> None:
    mod = _load_tool("run_paper_e5_placement.py", "run_paper_e5_placement_test2")
    rng = np.random.default_rng(7)
    # 4 levels with true ratings y and pure level-specific style fingerprint columns
    # that are orthogonal to y across unseen levels -> Grouped CV memorizes, LOLO fails.
    rows_x, rows_y, rows_lvl, rows_deal = [], [], [], []
    mus = [0.0, 80.0, 160.0, 240.0]
    for k, mu in enumerate(mus):
        for d in range(20):
            # One-hot style ID + noisy true signal
            style = [1.0 if j == k else 0.0 for j in range(4)]
            rows_x.append(style + [mu / 100.0 + rng.normal(0, 1.5)])
            rows_y.append(mu)
            rows_lvl.append(f"L{k}")
            rows_deal.append(d)
    x = np.asarray(rows_x, dtype=np.float64)
    y = np.asarray(rows_y, dtype=np.float64)
    lvls = np.asarray(rows_lvl)
    deals = np.asarray(rows_deal)
    grp = mod._eval_cv_scheme(x, y, lvls, deals, scheme="grouped", alpha=1.0, session_ns=(1, 5), reps=20)
    lolo = mod._eval_cv_scheme(x, y, lvls, deals, scheme="lolo", alpha=1.0, session_ns=(1, 5), reps=20)
    assert grp["sessions"]["5"]["rmse"] < 20.0
    assert lolo["sessions"]["5"]["rmse"] > 3.0 * grp["sessions"]["5"]["rmse"]
