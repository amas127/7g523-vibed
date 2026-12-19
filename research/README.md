# Research Codebase — Executed-Action Ratios in Clipped Policy Optimization

This directory contains **all paper-specific experiment drivers, reviewer controls, cloud launch scripts, and LaTeX table/figure generators**, cleanly separated from the production `7g523` game, web/desktop app, and universal $(N, H)$ model code.

## Production vs. Research Boundary

| Area | Location | Role |
| :--- | :--- | :--- |
| **Production core & game engine** | `src/seven523/` | Pure rules, C99 runners (`_fastcore.c`, `_fastcore_nh.c`, `_fastmcts.c`), networks, PPO, web/desktop UI, packaging |
| **Production utilities** | `tools/` | Arena, ladder builder, human evaluation, NPZ export, MLE refit |
| **Universal $(N, H)$ model series** | `src/seven523/universal*.py`, `src/seven523/fastenv_nh.py`, `tools/eval_universal.py` | **Production release** covering all 65 valid $(N, H)$ tables. Referenced in Appendix F solely as a factual 150M-step deployment telemetry note (`univ_core_final_150m`: `95.1%` inert-suit rate overall, `95.9%` late training, `mean_clip=0.0883`, `0.0000` spurious clips under `mask_inert_suit=True`) |
| **Research scripts** | `research/` | Paper experiment runners, reviewer mechanism controls, LaTeX asset generator, cloud launch wrappers |
| **Research tests** | `tests/research/` | Decoupled unit tests for `research/` scripts |
| **Paper artifacts & manuscript** | `artifacts/paper/`, `paper/` | Committed JSON/CSV summaries, generated `.tex` tables/figures, `main.tex`, `appendix.tex`, `main.pdf` |

Production code (`src/seven523/`, `packaging/`, `tools/`) has **zero imports** from `research/`.

## Scripts in `research/`

| File | Purpose |
| :--- | :--- |
| `verify_theory_synthetic.py` | Exact float64 identity checks and 10-seed `E1a` / `E1b` synthetic suites |
| `run_paper_review_checks.py` | All mechanism/boundary controls (`path1_experiments`, `path1_v2_controls`, `path1_v3_polish`, `path1_curves`), learning curves, solver parity, CRN audit, `v4`/`v6` diagnostics |
| `run_paper_ablations.py` | 14-arm 20M-step `7g523` ablation registry and launcher (`E2` + Tier-2) |
| `run_paper_tier2.py` | Tier-2 orthogonal controls (`C1`–`C6`, optional `C7_canonical_quotient`), direct H2H bridge duels, $2\times 2$ factorial aggregation |
| `run_paper_search_study.py` | Evaluation-time `E3` search study and exact $\alpha$-$\beta$ minimax regret audit |
| `run_paper_e4_3p.py` | 3-player `7g523` generalization study (`E4`) |
| `run_paper_e5_placement.py` | Trajectory-aware LOLO skill placement study (`E5`) |
| `run_paper_master_ladder.py` | Cross-version Elo ladder evaluation |
| `make_paper_figures.py` | Deterministically generates all 15 `.tex` figures/tables in `paper/generated/` from `artifacts/paper/` JSONs (supports `--check`) |
| `cloud_run_tier2.sh` | Multi-GPU cloud launcher for Tier-2 20M runs |
| `cloud_run_c6.sh` | Multi-GPU cloud launcher for `C6_raw_hand_move_res` |
| `cloud_run_path1.sh` | Multi-GPU cloud launcher for optional `C7_canonical_quotient` 20M run and $k=5$ expansion |

See [REPRODUCE.md](REPRODUCE.md) for step-by-step reproduction commands and the full artifact-to-PDF provenance map.
