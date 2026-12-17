"""Tests for the pre-registered E2 paper ablation runner."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")


def _load_runner():
    name = "run_paper_ablations"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[1] / "tools" / "run_paper_ablations.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_a1_no_actcond_is_parameter_matched_to_f1() -> None:
    mod = _load_runner()
    f1_p = mod.arm_param_count(mod.E2_ARMS["F1_full"])
    a1_p = mod.arm_param_count(mod.E2_ARMS["A1_no_actcond"])
    rel = abs(a1_p - f1_p) / f1_p
    assert rel < 0.002  # within 0.2% of F1_full


def test_dry_run_writes_valid_manifest(tmp_path: Path) -> None:
    mod = _load_runner()
    out_dir = tmp_path / "e2"
    rc = mod.main(
        [
            "--arms",
            "all",
            "--seeds",
            "1,2,3",
            "--run-dir",
            str(tmp_path / "runs"),
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    manifest_path = out_dir / "manifest_e2.json"
    assert manifest_path.is_file()
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert doc["rules_revision"] == 3
    assert doc["obs_version"] == 5
    assert len(doc["arms"]) == 8
    by_id = {a["arm_id"]: a for a in doc["arms"]}
    assert by_id["A2_no_direct"]["actcond_no_direct"] is True
    assert by_id["A3_no_suitmask"]["mask_inert_suit"] is False
    assert by_id["B1_rnad"]["rnad_coef"] == 0.02
    assert by_id["B2_oracle_critic"]["oracle_critic"] is True


def test_flatten_h2h_adapts_multi_deal_seed_output_for_combine_duel_seeds() -> None:
    from seven523.duel import combine_duel_seeds

    mod = _load_runner()
    sample_deal_run = {
        "left_id": "A1_no_actcond",
        "right_id": "F1_full",
        "deals": 1200,
        "games": 2400,
        "bootstrap": 4000,
        "confidence": 0.95,
        "combined": {
            "elo_diff": {"mean": -50.0, "ci": [-62.0, -38.0]},
            "winrate": {"mean": 0.43, "ci": [0.41, 0.45]},
            "mean_score_diff": {"mean": -6.5, "ci": [-8.0, -5.0]},
            "deal_sign": {
                "left_net_wins": 400,
                "left_net_losses": 550,
                "ties": 250,
                "p_value": 1e-6,
            },
        },
    }
    sample_deal_run_2 = json.loads(json.dumps(sample_deal_run))
    sample_deal_run_2["combined"]["elo_diff"] = {"mean": -56.0, "ci": [-68.0, -44.0]}
    flat = [
        mod.flatten_h2h_for_train_seed_combine(sample_deal_run),
        mod.flatten_h2h_for_train_seed_combine(sample_deal_run_2),
    ]
    merged = combine_duel_seeds(flat, seeds=[1, 2])
    assert merged["k"] == 2
    assert merged["deals"] == 2400
    assert merged["combined"]["elo_diff"]["mean"] == pytest.approx(-53.0)
