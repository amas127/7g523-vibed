# Reproduction Guide — Executed-Action Ratios in Clipped Policy Optimization

All commands assume the repository root as working directory and an active `.venv` Python 3.12 environment (`uv sync --group dev --group train --group paper`).

## Prerequisites

- **Python / PyTorch:** `.venv/bin/python` with `torch`, `numpy`, `scipy`, `gymnasium`, `pytest`, `pytest-xdist`.
- **C99 extensions:** `src/seven523/_fastcore.so`, `_fastcore_nh.so`, and `_fastmcts.so` (pre-built when developing locally).
- **LaTeX:** TeX Live with `pdflatex`, `bibtex`, `tikz`, `pgfplots`, `natbib`, `booktabs`, `microtype`, `hyperref`.
- **Resource safety:** Local CPU controls use `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1` and `max_workers=4` to stay well under ~2–3 GB RAM.

---

## Tier 1 — Fast Local CPU Reproduction (~10–15 min)

Reproduces all synthetic, multi-domain, frozen-batch enumeration, learning-curve, and pipeline invariance results, regenerates every LaTeX asset, compiles the PDF, and runs the decoupled research test suite:

```bash
# 1. Exact float64 identity checks & E1a/E1b synthetic experiments
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -u research/verify_theory_synthetic.py \
  --out artifacts/paper/e1_synthetic

# 2. Multi-domain Path 1 suite (KeyDoor, ResourceDispatch, 10k invariance audit, search duels)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -u research/run_paper_review_checks.py \
  --checks path1_experiments --device cpu

# 3. Mechanism & boundary controls (clip vs. unclipped-KL 2x2, bal_kl + tied payoff,
#    PlatformHybridEnv, non-inert boundary, 256-episode end-to-end C99 pipeline invariance)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -u research/run_paper_review_checks.py \
  --checks path1_v2_controls --device cpu

# 4. Held-out M=32 enumeration, factored bal_kl vs. flat entropy, PlatformHardEnv 3-arm,
#    and exact pooled 20-seed KeyDoor eps=0.1 contrast
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -u research/run_paper_review_checks.py \
  --checks path1_v3_polish --device cpu

# 5. Per-update 10-seed learning curves for PlatformHardEnv & KeyDoorParamEnv
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -u research/run_paper_review_checks.py \
  --checks path1_curves --device cpu

# 6. Zero-training diagnostic on production 150M universal (N, H) model
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -u research/run_paper_review_checks.py \
  --checks universal_diagnostic --device cpu

# 6. Regenerate & verify all LaTeX tables and pgfplots figures
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python research/make_paper_figures.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python research/make_paper_figures.py --check

# 7. Compile paper/main.pdf and export copy
(cd paper && rm -f main.aux main.out main.bbl main.blg main.log \
  && pdflatex -interaction=nonstopmode main.tex > /dev/null \
  && bibtex main \
  && pdflatex -interaction=nonstopmode main.tex > /dev/null \
  && pdflatex -interaction=nonstopmode main.tex > /dev/null \
  && pdflatex -interaction=nonstopmode main.tex > /dev/null \
  && cp main.pdf manuscript_export.pdf)

# 8. Verify decoupled test suites
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/pytest tests/research -q -n 4
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/pytest \
  tests/test_networks.py tests/test_ppo.py tests/test_mcts.py \
  tests/test_universal_slice1.py tests/test_universal_slice2.py -q -n 4
```

*Note:* `run_paper_review_checks.py` caches each sub-control inside `artifacts/paper/review_checks/_cache_*.json`, so re-running after an interruption skips completed sub-controls automatically.

---

## Tier 2 — Full 20M `7g523` GPU Training & Paired H2H Evaluation

All 14 arms (`42` runs $\times$ `19,988,480` steps) are pre-registered in `research/run_paper_ablations.py`.

```bash
# Inspect exact command manifest without launching training
.venv/bin/python research/run_paper_ablations.py --dry-run

# Cloud multi-GPU training launchers
GPUS=0,1,2,3 SLOTS_PER_GPU=2 bash research/cloud_run_tier2.sh
GPUS=0,1,2   SLOTS_PER_GPU=1 bash research/cloud_run_c6.sh
# Optional Path 1 extension (C7_canonical_quotient 20M + k=5 seed expansion)
GPUS=0,1,2,3 SLOTS_PER_GPU=2 bash research/cloud_run_path1.sh

# CPU eval-only reproduction from existing checkpoints in runs/paper_e2/
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -u research/run_paper_tier2.py \
  --stage eval --eval-workers 4
```

---

## Tier 3 — Secondary Testbed Studies (Appendices C–E)

```bash
.venv/bin/python -u research/run_paper_search_study.py --help
.venv/bin/python -u research/run_paper_e4_3p.py --help
.venv/bin/python -u research/run_paper_e5_placement.py --help
.venv/bin/python -u research/run_paper_master_ladder.py --help
```

---

## Artifact-to-PDF Provenance Map

Every figure and table in `paper/main.pdf` is generated deterministically by `research/make_paper_figures.py` from committed JSON summaries:

| Artifact JSON | Generator Function | Generated `.tex` | Paper Reference |
| :--- | :--- | :--- | :--- |
| `artifacts/paper/review_checks/path1_v2_controls.json` + `path1_v3_polish.json` | `render_tab_path1_v2_controls` | `paper/generated/tab_path1_v2_controls.tex` | Table 2 |
| `artifacts/paper/review_checks/path1_experiments.json` | `render_tab_path1_multidomain` | `paper/generated/tab_path1_multidomain.tex` | Table 3 |
| `artifacts/paper/e1_synthetic/summary.json` | `render_fig_e1_synthetic` | `paper/generated/fig_e1_synthetic.tex` | Figure 1 |
| *(static diagram)* | `render_fig_architecture` | `paper/generated/fig_architecture.tex` | Appendix B |
| `artifacts/paper/e2_ablations/summary.json` | `render_tab_e2_ablations` | `paper/generated/tab_e2_ablations.tex` | Appendix B |
| `artifacts/paper/tier2/summary.json` | `render_tab_tier2_controls` | `paper/generated/tab_tier2_controls.tex` | Appendix B |
| `artifacts/paper/review_checks/learning_curves.json` | `render_fig_e2_curves` | `paper/generated/fig_e2_curves.tex` | Appendix B |
| `artifacts/paper/review_checks/{solver_parity,crn_audit,equal_compute_search,v4_diagnostics,v6_diagnostics}.json` | `render_tab_review_checks` | `paper/generated/tab_review_checks.tex` | Appendix B |
| `artifacts/paper/master_ladder/summary.json` | `render_fig_master_ladder` | `paper/generated/fig_master_ladder.tex` | Appendix B |
| `artifacts/paper/e3_search/summary.json` | `render_fig_e3_search`, `render_tab_e3c_endgame` | `paper/generated/fig_e3_search.tex`, `tab_e3c_endgame.tex` | Appendix C |
| `artifacts/paper/e4_3p/summary.json` | `render_tab_e4_3p` | `paper/generated/tab_e4_3p.tex` | Appendix D |
| `artifacts/paper/e5_placement/summary.json` | `render_e5_placement` | `paper/generated/fig_e5_placement.tex`, `tab_e5_placement.tex` | Appendix E |
| `artifacts/paper/review_checks/path1_curves.json` | `render_fig_control_curves` | `paper/generated/fig_control_curves.tex` | Appendix G |
| `artifacts/paper/review_checks/universal_diagnostic.json` | `render_tab_universal_diag` | `paper/generated/tab_universal_diag.tex` | Appendix F |

Always verify zero drift before compiling:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python research/make_paper_figures.py --check
```
