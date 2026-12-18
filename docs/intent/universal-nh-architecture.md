# Statement of Intent: Universal Stateless `(N, H)`-Invariant Architecture (`54 × 1` Deck)

> **Status:** Confirmed by user (2026-12-17) on risk-isolated extension branch.
> **Baseline preserved:** Existing `RULES_REVISION = 3` (`rules_id = 2e36dbea44893696`) and `OBS_VERSION = 5` checkpoints (`F1_40m`, 7-level ladder, `runs/paper_e2/`) remain untouched and reproducible.

## Intent Summary

- **Outcome:** A stateless, $(N, H)$-invariant generalization of `obs_v5` + `ActCond` on the `54 × 1` standard deck — combining an invariant ego/table core with a causal public-event & turn-ordered opponent RNN/GRU, per-opponent `BeliefAuxHead`, catalog-agnostic FiLM + full-rank universal action scoring, and exact inert suit masking — so one architecture (and one jointly-trained checkpoint) handles any free-for-all $(N, H)$ table ($N \ge 2$, $H \in \{5, 6, 7, 8, \dots\}$ with $N \times H \le 54$).
- **User:** Authors and paper reviewers — unifying the completed 2-player results (`E1–E3, E5`) and multi-player / arbitrary-hand-size generalization into one coherent scientific story.
- **Why now:** Flat `obs_v5` (`119 + 21N`) hardcodes $N$ into layer shapes, disables `BeliefAuxHead` for $N \ge 3$, leaves `last_player` unrotated, and locks the policy head to `H = 7`'s 134-action catalog; building the clean extension on this forked branch completes the publication story without risking the baseline paper.
- **Success:**
  1. Coheres mathematically and architecturally with `obs_v5` + `ActCond` at $(N = 2, H = 7)$ as the $N - 1 = 1$ singleton-opponent special case.
  2. One weight-shape-invariant model trains and plays across contiguous $(N, H)$ tables ($N \in \{2, 3, 4, \dots\}$, $H \in \{5, 6, 7, 8, \dots\}$ with $N \times H \le 54$).
  3. Demonstrably beats history-blind, non-FiLM, and unmasked ablations across $(N, H)$.
- **Constraint:** Speak **one unified story** with `obs_v5` and Theorems 1–2 (free to modify the architectural route cleanly where needed without drifting from the core thesis), remain strictly **stateless** (`View` → policy/value/belief), and keep existing `obs_v5` checkpoints and tests 100% intact.
- **Out of scope:** Multi-deck (`54 × D` for $D \ge 2$) or non-`7g523` card sets, team/partnership modes (2v2), stateful private-draw `(h_t, c_t)` deception across turns, and re-running the completed 2-player 20M cloud runs (`E2`).
