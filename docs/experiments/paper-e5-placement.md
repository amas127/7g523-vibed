# Experiment E5: Rapid Skill Placement — Outcome-Only CRLB & LOLO Style Leakage (`revision 3`)

> **Status:** Complete (`1,680` recorded paired games across the active `revision 3` 7-level ladder, `rules_id = 2e36dbea44893696`).
> **Theory verified:** Theorem 4 (Propositions 4.1 & 4.2) in [theory.md](../paper/theory.md).
> **Raw artifacts:** [`artifacts/paper/e5_placement/summary.json`](../../artifacts/paper/e5_placement/summary.json), [`artifacts/paper/e5_placement/REPORT.md`](../../artifacts/paper/e5_placement/REPORT.md).
> **Repro command:**
> ```bash
> CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -u tools/run_paper_e5_placement.py \
>     --deals-per-level 120 --out-dir artifacts/paper/e5_placement
> ```

---

## 1. Protocol & Contract

Every evaluation in E5 uses strictly the active `RULES_REVISION = 3` (`rules_id = 2e36dbea44893696`, `OBS_VERSION = 5`) 7-level ladder spanning `265.4` probit-$\mu$ points:

| Level ID | Checkpoint / Policy | Published Probit-$\mu$ ($\beta=100$) |
|---|---|---:|
| `random` | Uniform legal `RandomBot` | `0.00` |
| `lvl1` | `runs/t17early2k__1__1790439615/agent.pt` | `81.64` |
| `lvl2` | `runs/t17early8k__1__1790439629/agent.pt` | `108.04` |
| `lvl3` | `runs/t17pool__1__1790439615/snapshots/checkpoint_step65536.pt` | `121.96` |
| `lvl4` | `runs/t17long__1__1790439615/snapshots/checkpoint_step1024000.pt` | `169.13` |
| `bres221_9M` | `runs/bres/cont/selected/bres221_cont10m_9M.pt` | `197.93` |
| `F1_40m` | `runs/innov_exp/F1_actcond_h512_40m__1__1797328958/agent.pt` | `265.35` |

Each level plays `120` shared seat-swapped CRN deals (`240` games/level, `1,680` games total) against alternating fixed anchor probes (`lvl1`, `lvl4`). We compare two trajectory feature families:

- **Trajectory S1 (trick/pace):** The 15 game-mechanics features in `seven523.prior.MODEL_FEATURES` plus normalized opponent anchor rating and `trick_win_rate × anchor` (17 features total), with training-fold median imputation (zero test-fold leakage).
- **Trajectory S3 (policy agreement):** Mean chosen-action log-probability and top-1 argmax agreement rate against reference ladder models (`lvl1`, `lvl4`, `F1_40m`) plus normalized opponent rating (7 features total).

We evaluate both under **5-fold Grouped-by-Deal CV** (deals held out, but every player level appears in both train and test) versus **Leave-One-Level-Out (LOLO)** CV (entire target player level held out from training).

---

## 2. Style Leakage Under Grouped-CV vs. LOLO (Proposition 4.2)

Proposition 4.2 decomposes the MSE of a trajectory estimator on an unseen player over an $n$-game session as

$$\operatorname{MSE}_{\text{LOLO}}(n) = \sigma_{\text{style}}^2 + \frac{\sigma_{\text{deal}}^2}{n},$$

whereas Grouped-by-Deal CV allows a high-capacity or policy-fingerprint feature family to memorize each training player's style residual $\eta_k$ and underestimate error by $\sigma_{\text{style}}^2$.

### Table 1: $n=10$-Game Session Error & Effective Sample Size ($m_{\text{eff}} = (\operatorname{SE}_1 / \operatorname{RMSE})^2$, $\operatorname{SE}_1 = \sqrt{\pi}\beta = 177.25$)

| Signal Family | Grouped-CV RMSE (10g) | Grouped $m_{\text{eff}}$ | **LOLO RMSE (10g)** | **LOLO $m_{\text{eff}}$** | Optimism Ratio (LOLO / Grp) | Est. $\sigma_{\text{style}}$ (LOLO) | Est. $\sigma_{\text{deal}}$ (LOLO) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Trajectory S1** (trick/pace) | `51.0` | `12.1` | **`70.3`** | **`6.4`** | `1.38×` | `69.2` | `36.2` |
| **Trajectory S3** (policy agreement) | `20.6` | `74.2` | **`66.7`** | **`7.1`** | **`3.24×`** | `66.3` | `28.8` |

### Table 2: Per-Level Bias Breakdown & Session-Length Scaling

Under LOLO, error hits a hard floor at $\sigma_{\text{style}}$ as $n$ grows from $1 \to 20$, directly confirming $\sigma_{\text{style}}^2 + \sigma_{\text{deal}}^2 / n$:

| Session Length $n$ | S1 Grouped RMSE | S1 LOLO RMSE | S3 Grouped RMSE | S3 LOLO RMSE |
|---:|---:|---:|---:|---:|
| 1 | 61.0 | 76.9 | 35.0 | 70.9 |
| 3 | 54.0 | 72.5 | 25.1 | 68.5 |
| 5 | 52.0 | 71.1 | 22.6 | 67.6 |
| 10 | 51.0 | 70.3 | 20.6 | 66.7 |
| 15 | 50.3 | 69.9 | 20.0 | 66.8 |
| 20 | 50.1 | 69.7 | 19.5 | 66.5 |

**Mechanism diagnosis:**
1. **S3's `10.5×` apparent $m_{\text{eff}}$ collapse:** Under Grouped-CV, S3 achieves `RMSE = 20.6` (`m_eff = 74.2` — seemingly worth 74 games of outcome data from 10 games!) because its policy-agreement features memorize the exact action fingerprint of each training policy (e.g., `F1_40m` bias is `-20.5`, `lvl4` is `+0.5`). Under LOLO, `F1_40m` bias jumps `5.3×` to `-109.2` and `random` jumps `3.7×` to `+131.1`, collapsing $m_{\text{eff}}$ by **90.5%** (`74.2 → 7.1`).
2. **Hard style floor vs. deal noise:** Moving from $n=1$ to $n=20$ games cuts the deal-noise term $\sigma_{\text{deal}} / \sqrt{n}$ by `4.5×`, yet S3 LOLO RMSE barely moves (`70.9 → 66.5`), matching $\sqrt{66.3^2 + 28.8^2 / n}$ (`72.3 → 66.6`) to within 2%.
3. **Interior vs. endpoint extrapolation:** Across the five interior ladder levels (`lvl1`–`bres221_9M`), S1 LOLO per-level biases are modest (`+31.4, +13.2, +22.8, -10.8, -43.6`, RMS `26.8` $\mu$), while the two extreme endpoints (`random` at `0.0` and `F1_40m` at `265.4`) account for `+121.8` and `-122.7` linear extrapolation shrinkage.

---

## 3. Placement RMSE vs. Outcome-Only CRLB & Cost of Leaky Priors (Proposition 4.1)

Proposition 4.1 proves that any unbiased outcome-only estimator under the probit model ($\beta = 100$) obeys the Cramér–Rao Lower Bound

$$\operatorname{SE}(\hat{\mu}_{\text{outcome}}) \ge \frac{\sqrt{\pi}\,\beta}{\sqrt{n}} = \frac{177.25}{\sqrt{n}}.$$

We simulate `120` random $n$-game sessions per level (`840` sessions per $n$) comparing:
1. **Outcome-Only MAP:** `seven523.mle.fit_mle` with a weakly informative cold-start prior $\mathcal{N}(135, 150^2)$.
2. **Hybrid LOLO-S1 + Outcome MAP:** `fit_mle` initialized with the honest LOLO-S1 trajectory prior $\mathcal{N}(\hat{\mu}_{\text{S1,LOLO}}, \sigma_{\text{LOLO}}(n)^2)$.
3. **Leaky S3 Grouped-CV Prior + Outcome MAP:** `fit_mle` initialized with S3's LOLO prediction but trusting S3's **Grouped-CV** standard deviation $\sigma_{\text{Grp}}(n) \approx 20.6$ as if it were valid for unseen players.

### Table 3: Placement RMSE (Probit-$\mu$) & Empirical 95% CI Coverage

| Games $n$ | Unbiased Outcome CRLB ($\sqrt{\pi}\beta/\sqrt{n}$) | Outcome-Only MAP RMSE (CI95 cov) | **Hybrid LOLO-S1 + Outcome MAP (CI95 cov)** | Leaky S3 Grouped-CV Prior (CI95 cov) |
|---:|---:|---:|---:|---:|
| 3 | `102.3` | `78.9` (`97.6%`) | **`65.9` (`92.4%`)** | `66.5` (`68.7%`) |
| 5 | `79.3` | `67.5` (`97.4%`) | **`56.6` (`93.1%`)** | `63.3` (`68.3%`) |
| 10 | `56.0` | `55.3` (`96.1%`) | **`49.9` (`91.4%`)** | `60.4` (`69.5%`) |
| 15 | `45.8` | `45.5` (`95.1%`) | **`43.0` (`92.6%`)** | `58.1` (`69.5%`) |
| 20 | `39.6` | `40.0` (`95.4%`) | **`38.2` (`92.4%`)** | `55.7` (`68.3%`) |

### Key Conclusions

1. **Outcome-Only MAP saturates the Proposition 4.1 CRLB:** For $n \ge 10$, Outcome-Only MAP tracks $\sqrt{\pi}\beta/\sqrt{n}$ almost identically (`55.3` vs `56.0` at $n=10$; `45.5` vs `45.8` at $n=15$; `40.0` vs `39.6` at $n=20$) with calibrated `95.1%–96.1%` 95%-CI coverage.
2. **Honest LOLO-S1 breaks below the outcome-only CRLB across every budget:** Hybrid LOLO-S1 + Outcome MAP cuts placement RMSE by **16.5%** at $n=3$ (`78.9 → 65.9`), **16.1%** at $n=5$ (`67.5 → 56.6`), and **9.8%** at $n=10$ (`55.3 → 49.9`, `10.9%` below the unbiased outcome-only CRLB of `56.0`), while preserving `91.4%–93.1%` empirical 95%-CI coverage.
3. **Operational danger of Grouped-CV leakage:** Deploying S3 calibrated under Grouped-CV (`sigma ≈ 20.6`) causes **catastrophic uncertainty miscalibration** (`68.3%–69.5%` empirical coverage on nominal 95% intervals) AND **worse RMSE than outcome-only MAP for all $n \ge 10$** (`60.4` vs `55.3` at $n=10$; `55.7` vs `40.0` at $n=20$), because the overconfident style-biased prior overwhelms real match outcomes.
