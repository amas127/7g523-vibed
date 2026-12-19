"""Unit tests for `research/make_paper_figures.py`."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_tool():
    path = Path(__file__).resolve().parents[2] / "research" / "make_paper_figures.py"
    spec = importlib.util.spec_from_file_location("make_paper_figures_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_paper_figures_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_make_paper_figures_generates_and_passes_check(tmp_path: Path) -> None:
    mod = _load_tool()
    rc_gen = mod.main(["--out-dir", str(tmp_path)])
    assert rc_gen == 0
    expected = {
        "fig_architecture.tex",
        "fig_master_ladder.tex",
        "fig_e1_synthetic.tex",
        "fig_e2_curves.tex",
        "fig_e3_search.tex",
        "tab_e2_ablations.tex",
        "tab_e3c_endgame.tex",
        "tab_e4_3p.tex",
        "tab_review_checks.tex",
        "tab_tier2_controls.tex",
        "fig_e5_placement.tex",
        "tab_e5_placement.tex",
        "tab_path1_multidomain.tex",
        "tab_path1_v2_controls.tex",
        "fig_control_curves.tex",
        "tab_universal_diag.tex",
    }
    assert {p.name for p in tmp_path.glob("*.tex")} == expected
    assert mod.main(["--out-dir", str(tmp_path), "--check"]) == 0

    # Mutating one file must trigger non-zero exit under --check
    target = tmp_path / "tab_e2_ablations.tex"
    target.write_text(target.read_text(encoding="utf-8") + "\n% drift\n", encoding="utf-8")
    assert mod.main(["--out-dir", str(tmp_path), "--check"]) == 1
