# Unified Anchored Probit-MLE Master Ladder (`revision 3`, `Random = 0`)

> **Status:** Complete (`84,400` pooled `revision 3` games, `converged = True`, `separation = []`).
> **Contract:** `RULES_REVISION = 3` (`rules_id = 2e36dbea44893696`), `OBS_VERSION = 5`, anchored at `random = 0.0` (`beta = 100.0`).
> **Raw artifacts:** [`artifacts/paper/master_ladder/summary.json`](../../artifacts/paper/master_ladder/summary.json), [`artifacts/paper/master_ladder/REPORT.md`](../../artifacts/paper/master_ladder/REPORT.md), [`artifacts/paper/master_ladder/mle_pooled.json`](../../artifacts/paper/master_ladder/mle_pooled.json), [`artifacts/paper/master_ladder/mle_per_seed.json`](../../artifacts/paper/master_ladder/mle_per_seed.json).
> **Repro command:**
> ```bash
> CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -u tools/run_paper_master_ladder.py \
>     --workers 3 --bootstrap 1000 --out-dir artifacts/paper/master_ladder
> ```

---

## 1. Bridge Head-to-Head (`F1_full_20m` 3 Seeds × 1,200 Paired Deals = 3,600 Deals Each)

To place all Phase 3 E2 ablation models (`20M` steps, `3` seeds) onto the exact same `Random = 0.0` probit-MLE scale as the `revision 3` milestone ladder (`random`, `lvl1`–`lvl4`, `bres221_9M`, `F1_actcond_h512_40m`, `search_F1_actcond_h512_40m`), we evaluated `F1_full_20m` (seeds `1, 2, 3`) directly against `bres221_9M` and `F1_actcond_h512_40m` using paired seat-swapped CRN deals (`14,400` bridge games total):

| Matchup | Paired Deals | $\Delta$ Elo (95% CI) | Win Rate | Score Diff (pts) | Seed SD (Elo) | Sign $p$-val |
|---|---:|---:|---:|---:|---:|---:|
| `F1_full_20m` vs. `bres221_9M` (flat plateau) | `3,600` | **`+101.2 [+93.0, +109.3]`** | `64.2%` | `+17.76` | `2.5` | `1.09e-141` |
| `F1_full_20m` vs. `F1_actcond_h512_40m` (`40M`) | `3,600` | **`−29.5 [−38.5, −20.5]`** | `45.8%` | `−5.19` | `7.9` | `1.30e-16` |

---

## 2. Unified Master Ladder (`Random = 0.0`, Anchored Probit-MLE $\beta = 100$)

Jointly fitting `seven523.mle.fit_mle` across `84,400` games (`19,600` historical `revision 3` calibration + `14,400` bridge + `50,400` E2 H2H) converges cleanly (`converged = True`, `separation = []`, `draw_margin = 13.08`, `1,000` deal-clustered bootstrap replicates). Between-seed SDs for the 8 E2 `20M` arms come from a parallel `84,400`-game per-seed Laplace fit (`mle_per_seed.json`) treating each training seed (`s1, s2, s3`) as a distinct node:

| ID | Category | Probit $\mu$ | Laplace $\sigma$ | Deal-Clustered 95% CI | Games $n$ | Seed SD ($\mu$) |
|---|---|---:|---:|---|---:|---:|
| `search_F1_actcond_h512_40m` | Search (`E3` / Ladder) | **`271.60`** | `6.65` | `[259.48, 283.19]` | `1,200` | — |
| `F1_actcond_h512_40m` | Raw RL `40M` | **`264.95`** | `4.46` | `[256.38, 274.04]` | `14,200` | — |
| `B1_rnad_20m` | E2 Baseline (`R-NaD`) | **`252.69`** | `5.11` | `[243.09, 262.19]` | `7,200` | `0.7` |
| **`F1_full_20m`** | **E2 Reference (`20M`)** | **`249.89`** | `4.69` | `[240.53, 259.40]` | `64,800` | `2.5` |
| `A2_no_direct_20m` | E2 Ablation (`no direct`) | **`247.27`** | `5.11` | `[237.51, 256.83]` | `7,200` | `1.8` |
| `A5_no_pfsp_20m` | E2 Ablation (`no PFSP`) | **`247.17`** | `5.11` | `[237.14, 257.24]` | `7,200` | `3.4` |
| `A4_no_belief_20m` | E2 Ablation (`no belief`) | **`244.60`** | `5.11` | `[234.62, 254.91]` | `7,200` | `4.0` |
| `B2_oracle_critic_20m` | E2 Baseline (`oracle critic`) | **`236.51`** | `5.11` | `[226.18, 246.88]` | `7,200` | `7.2` |
| `A3_no_suitmask_20m` | E2 Ablation (`no suitmask`) | **`227.22`** | `5.11` | `[217.42, 237.57]` | `7,200` | `3.3` |
| `A1_no_actcond_20m` | E2 Ablation (`deep_lnres h=883`) | **`222.36`** | `5.11` | `[211.68, 232.31]` | `7,200` | `4.3` |
| `bres221_9M` | Flat ResNet Plateau (`11M`) | **`198.22`** | `4.74` | `[188.55, 207.79]` | `10,700` | — |
| `lvl4` | Ladder Rung (`1M`) | **`169.17`** | `4.33` | `[160.14, 177.29]` | `6,700` | — |
| `lvl3` | Ladder Rung (`65k`) | **`122.08`** | `4.45` | `[113.28, 130.76]` | `4,800` | — |
| `lvl2` | Ladder Rung (`8k`) | **`108.08`** | `5.36` | `[97.30, 118.29]` | `1,600` | — |
| `lvl1` | Ladder Rung (`2k`) | **`81.85`** | `4.75` | `[71.98, 91.58]` | `3,200` | — |
| `random` | Gauge Anchor | **`0.00`** | `0.00` | `[0.00, 0.00]` | `4,800` | — |

*(Note: `search_F1_actcond_h512_40m` here reflects the `1,200`-game historical manifest calibration; in the dedicated `1,600`-paired-deal `E3a` study, `search_F1_40m` achieves `+21.0 [+12.7, +29.2]` logistic Elo over `F1_40m`, corresponding to `~275.7` probit-$\mu$.)*
