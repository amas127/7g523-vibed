"""Tests for Tier-2 orthogonal control arms, factorial stats, and reviewer checks."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research.run_paper_ablations import (
    E2_ARMS,
    TIER2_ARMS,
    arm_param_count,
    build_train_command,
    main as ablations_main,
)
from research.run_paper_review_checks import run_solver_parity
from research.run_paper_tier2 import (
    _load_e2_vs_f1,
    compute_ctde_2x2,
    compute_factorial_2x2,
    main as tier2_main,
    student_t_95_ci,
)


def test_tier2_arm_registry_and_param_counts() -> None:
    assert len(E2_ARMS) == 8
    assert len(TIER2_ARMS) == 7
    f1_params = arm_param_count(E2_ARMS["F1_full"])
    a1_params = arm_param_count(E2_ARMS["A1_no_actcond"])
    c1_params = arm_param_count(TIER2_ARMS["C1_flat_no_suitmask"])
    c2_params = arm_param_count(TIER2_ARMS["C2_ratio_mask_only"])
    c3_params = arm_param_count(TIER2_ARMS["C3_combo_only_no_res"])
    c4_params = arm_param_count(TIER2_ARMS["C4_legal_lambda1"])
    c6_params = arm_param_count(TIER2_ARMS["C6_raw_hand_move_res"])

    assert c1_params == a1_params
    assert c2_params == f1_params
    assert c4_params == f1_params
    assert c6_params == f1_params
    assert c3_params == f1_params - 23 * 64


def test_tier2_train_commands_include_new_flags(tmp_path: Path) -> None:
    cmd_c2 = build_train_command(
        TIER2_ARMS["C2_ratio_mask_only"],
        seed=1,
        total_timesteps=1000,
        run_dir=tmp_path,
    )
    assert "--mask-inert-suit" in cmd_c2
    assert "--mask-inert-entropy" in cmd_c2
    assert cmd_c2[cmd_c2.index("--mask-inert-entropy") + 1] == "false"

    cmd_c3 = build_train_command(
        TIER2_ARMS["C3_combo_only_no_res"],
        seed=1,
        total_timesteps=1000,
        run_dir=tmp_path,
    )
    assert "--actcond-no-residual" in cmd_c3
    assert cmd_c3[cmd_c3.index("--actcond-no-residual") + 1] == "true"

    cmd_c4 = build_train_command(
        TIER2_ARMS["C4_legal_lambda1"],
        seed=1,
        total_timesteps=1000,
        run_dir=tmp_path,
    )
    assert "--gae-lambda" in cmd_c4
    assert cmd_c4[cmd_c4.index("--gae-lambda") + 1] == "1.0"

    cmd_c6 = build_train_command(
        TIER2_ARMS["C6_raw_hand_move_res"],
        seed=1,
        total_timesteps=1000,
        run_dir=tmp_path,
    )
    assert "--actcond-raw-hand-move" in cmd_c6
    assert cmd_c6[cmd_c6.index("--actcond-raw-hand-move") + 1] == "true"


def test_tier2_dry_run_and_ablations_backward_compat(tmp_path: Path) -> None:
    out_e2 = tmp_path / "e2"
    rc_e2 = ablations_main(
        ["--arms", "all", "--out-dir", str(out_e2), "--dry-run"]
    )
    assert rc_e2 == 0
    assert tier2_main(["--out-dir", str(tmp_path / "t2"), "--dry-run"]) == 0


def test_student_t_ci_and_factorial_2x2() -> None:
    st = student_t_95_ci([10.0, 20.0, 30.0])
    assert math.isclose(st["mean"], 20.0, rel_tol=1e-9)
    assert math.isclose(st["sd"], 10.0, rel_tol=1e-9)
    expected_half = 4.302652729696142 * (10.0 / math.sqrt(3.0))
    assert math.isclose(st["ci_high"] - st["mean"], expected_half, rel_tol=1e-6)

    fac = compute_factorial_2x2(
        c1_vs_f1=[-100.0, -100.0, -100.0],
        a1_vs_f1=[-40.0, -40.0, -40.0],
        a3_vs_f1=[-50.0, -50.0, -50.0],
    )
    # y00=-100, y01=-40, y10=-50, y11=0
    # ActCond main = 0.5 * ((0 - -40) + (-50 - -100)) = 45
    # SuitMask main = 0.5 * ((0 - -50) + (-40 - -100)) = 55
    # Interaction = (0 - -50) - (-40 - -100) = 50 - 60 = -10
    assert math.isclose(fac["main_effect_actcond"]["mean"], 45.0, rel_tol=1e-9)
    assert math.isclose(fac["main_effect_suitmask"]["mean"], 55.0, rel_tol=1e-9)
    assert math.isclose(
        fac["interaction_actcond_x_suitmask"]["mean"], -10.0, rel_tol=1e-9
    )

    ctde = compute_ctde_2x2(
        a4_vs_f1=[-10.0, -10.0, -10.0],
        c4_vs_f1=[-18.0, -18.0, -18.0],
        c5_vs_f1=[-14.0, -14.0, -14.0],
        b2_vs_f1=[-26.0, -26.0, -26.0],
    )
    # Main oracle = 0.5 * ((-14 - -10) + (-26 - -18)) = -6.0
    # Main lambda1 = 0.5 * ((-18 - -10) + (-26 - -14)) = -10.0
    # Interaction = (-26 - -14) - (-18 - -10) = -4.0
    assert math.isclose(ctde["main_effect_oracle"]["mean"], -6.0, rel_tol=1e-9)
    assert math.isclose(ctde["main_effect_lambda1"]["mean"], -10.0, rel_tol=1e-9)
    assert math.isclose(ctde["interaction_oracle_x_lambda1"]["mean"], -4.0, rel_tol=1e-9)


def test_solver_parity_smoke(tmp_path: Path) -> None:
    res = run_solver_parity(
        out_dir=tmp_path / "parity",
        num_states=10,
        max_total_cards=8,
        seed_start=5000,
    )
    assert res["total_compared"] == 10
    assert res["matches"] == 10
    assert res["mismatches"] == []
    assert (tmp_path / "parity" / "solver_parity.json").is_file()
    doc = json.loads((tmp_path / "parity" / "solver_parity.json").read_text(encoding="utf-8"))
    assert doc["parity_rate"] == 1.0


def test_load_e2_vs_f1_reads_comparisons_schema(tmp_path: Path) -> None:
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "comparisons": {
                    "A1_no_actcond_vs_F1_full": {
                        "per_seed": [
                            {"elo_diff": -58.3},
                            {"elo_diff": -52.7},
                            {"elo_diff": -50.8},
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    elos = _load_e2_vs_f1(
        summary_path,
        "A1_no_actcond",
        seeds=[1, 2, 3],
        steps=20_000_000,
        run_dir=tmp_path,
        baseline_run_dir=tmp_path,
        h2h_dir=tmp_path,
        deal_seeds="0,1,2",
        pairs=400,
        eval_workers=1,
        force=False,
    )
    assert elos == [-58.3, -52.7, -50.8]
