"""Unit tests for `research/run_paper_master_ladder.py`."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


def _load_tool():
    path = Path(__file__).resolve().parents[2] / "research" / "run_paper_master_ladder.py"
    spec = importlib.util.spec_from_file_location("run_paper_master_ladder_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_paper_master_ladder_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_remap_jsonl_bank_maps_ids_and_enforces_rules_id(tmp_path: Path) -> None:
    mod = _load_tool()
    src = tmp_path / "src.jsonl"
    dst = tmp_path / "dst.jsonl"
    row = {
        "seed": 123,
        "seats": ["F1_full", "A1_no_actcond"],
        "scores": [60, 40],
        "subject": "A1_no_actcond",
        "opponent": "F1_full",
        "rules_id": mod.EXPECTED_RULES_ID,
    }
    src.write_text(json.dumps(row) + "\n", encoding="utf-8")
    n = mod.remap_jsonl_bank(
        [src], dst, {"F1_full": "F1_full_20m", "A1_no_actcond": "A1_no_actcond_20m"}
    )
    assert n == 1
    out_row = json.loads(dst.read_text(encoding="utf-8").strip())
    assert out_row["seats"] == ["F1_full_20m", "A1_no_actcond_20m"]
    assert out_row["subject"] == "A1_no_actcond_20m"
    assert out_row["opponent"] == "F1_full_20m"

    bad = tmp_path / "bad.jsonl"
    bad_row = dict(row, rules_id="0000000000000000")
    bad.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rules_id"):
        mod.remap_jsonl_bank([bad], dst)


def test_format_master_report_smoke() -> None:
    mod = _load_tool()
    doc = {
        "meta": {
            "rules_revision": 3,
            "rules_id": mod.EXPECTED_RULES_ID,
            "total_games": 84400,
            "historical_games": 19600,
            "bridge_games": 14400,
            "e2_games": 50400,
            "bootstrap": 1000,
            "elapsed_seconds": 12.3,
        },
        "bridge_h2h": {
            "F1_full_20m_vs_bres221_9M": {
                "combined": {
                    "elo_diff": {"mean": 115.0, "ci": [105.0, 125.0], "seed_sd": 3.0},
                    "winrate": {"mean": 0.66},
                    "mean_score_diff": {"mean": 12.5},
                    "deal_sign": {"p_value": 1e-10},
                }
            },
            "F1_full_20m_vs_F1_actcond_h512_40m": {
                "combined": {
                    "elo_diff": {"mean": -10.0, "ci": [-18.0, -2.0], "seed_sd": 2.0},
                    "winrate": {"mean": 0.485},
                    "mean_score_diff": {"mean": -1.2},
                    "deal_sign": {"p_value": 0.01},
                }
            },
        },
        "mle_pooled": {
            "converged": True,
            "separation": [],
            "estimator": {"draw_margin": 14.77},
            "levels": {"random": 0.0, "F1_full_20m": 255.0},
            "sigmas": {"random": 0.0, "F1_full_20m": 4.2},
            "ci": {"random": [0.0, 0.0], "F1_full_20m": [247.0, 263.0]},
            "n": {"random": 4800, "F1_full_20m": 64800},
        },
        "arm_seed_stats": {
            "F1_full_20m": {"seed_sd_mu": 2.5},
        },
    }
    md = mod.format_master_report(doc)
    assert "F1_full_20m" in md
    assert "84,400" in md
