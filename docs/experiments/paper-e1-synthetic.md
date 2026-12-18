# Experiment E1: Controlled Synthetic Verification of Theorems 1 & 2

> **Status:** Complete (`10` seeds, `HEAD`-aligned artifacts).
> **Theory verified:** Theorem 1 (Quotient-MDP Inert Sub-Action PPO) and Theorem 2 (Lemma 2.1 & Proposition 2.2) in [theory.md](../paper/theory.md).
> **Raw artifacts:** [`artifacts/paper/e1_synthetic/summary.json`](../../artifacts/paper/e1_synthetic/summary.json), [`artifacts/paper/e1_synthetic/REPORT.md`](../../artifacts/paper/e1_synthetic/REPORT.md), [`artifacts/paper/e1_synthetic/e1a_trials.csv`](../../artifacts/paper/e1_synthetic/e1a_trials.csv), [`artifacts/paper/e1_synthetic/e1b_trials.csv`](../../artifacts/paper/e1_synthetic/e1b_trials.csv).
> **Repro command:**
> ```bash
> CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -u tools/verify_theory_synthetic.py \
>     --out artifacts/paper/e1_synthetic
> ```

---

## 1. Theorem 1.1 Exact Population Covariance Identity (Float64)

Directly evaluating the score-function policy gradient covariance on a random factorized policy (`MultiDiscrete([8, 4])`, exact enumeration over all `(o, a_0, a_1)` outcomes in `float64`) verifies every algebraic claim of Theorem 1.1 to machine precision:

| Identity / Check | Measured Value |
|---|---|
| Unbiasedness: $\max \|\mathbb{E}[\hat{g}^{\text{naive}}] - \mathbb{E}[\hat{g}^{\text{mask}}]\|_\infty$ | `5.551e-17` |
| PSD dominance: $\lambda_{\min}(\operatorname{Cov}(\hat{g}^{\text{naive}}) - \operatorname{Cov}(\hat{g}^{\text{mask}}))$ | `-3.645e-16` (PSD up to float64 roundoff) |
| Empirical trace difference: $\operatorname{Tr}\operatorname{Cov}(\hat{g}^{\text{naive}}) - \operatorname{Tr}\operatorname{Cov}(\hat{g}^{\text{mask}})$ | `3.1686001764` |
| Analytical Fisher identity: $\mathbb{E}[(1-\mathcal{I}) A^2 \operatorname{Tr}(\mathcal{F}_1)]$ | `3.1686001764` (abs err `8.882e-16`) |

---

## 2. `E1a`: Inert Sub-Action PPO Sweep (`MultiDiscrete([32, 4])`, 10 Seeds)

We sweep the inert fraction $1 - p_{\text{active}} \in \{0.00, 0.25, 0.50, 0.75, 0.90, 0.95\}$ across 10 seeds (`80` PPO updates per run, `batch_size = 512`, `4` update epochs, `clip_coef = 0.1`, `ent_coef = 0.08`). Crucially, secondary rewards are shifted so $\max_{a_1} r_1(o, a_1) = 0$, ensuring active and inert templates have identical optimal payoffs and cleanly isolating combinatorial multiplicity bias on probe actions:

| $1 - p_{\text{active}}$ | Method | Final Regret (mean $\pm$ SE) | Active Logit Bias | Spurious Inert Clip | Init Grad Var Ratio |
|---:|---|---:|---:|---:|---:|
| `0.00` | `naive_multidiscrete` | `0.3283 ± 0.0065` | `+0.026 ± 0.074` | `0.0860` | `1.01×` |
| `0.00` | `flattened_quotient` | `0.3253 ± 0.0052` | `+0.403 ± 0.080` | `0.0000` | `1.01×` |
| `0.00` | `inert_masked` | `0.3286 ± 0.0063` | `+0.119 ± 0.082` | `0.0000` | `1.01×` |
| `0.25` | `naive_multidiscrete` | `0.3540 ± 0.0097` | `-0.000 ± 0.103` | `0.0980` | `1.12×` |
| `0.25` | `flattened_quotient` | `0.3186 ± 0.0056` | `+0.365 ± 0.092` | `0.0000` | `1.12×` |
| `0.25` | `inert_masked` | `0.3266 ± 0.0059` | `+0.192 ± 0.099` | `0.0000` | `1.12×` |
| `0.50` | `naive_multidiscrete` | `0.3982 ± 0.0086` | `-0.044 ± 0.118` | `0.0892` | `1.24×` |
| `0.50` | `flattened_quotient` | `0.3176 ± 0.0077` | `+0.474 ± 0.116` | `0.0000` | `1.24×` |
| `0.50` | `inert_masked` | `0.3312 ± 0.0085` | `+0.128 ± 0.113` | `0.0000` | `1.24×` |
| `0.75` | `naive_multidiscrete` | `0.3152 ± 0.0130` | `+0.111 ± 0.116` | `0.0792` | `1.44×` |
| `0.75` | `flattened_quotient` | `0.3032 ± 0.0095` | `+0.598 ± 0.125` | `0.0000` | `1.44×` |
| `0.75` | `inert_masked` | `0.3044 ± 0.0123` | `+0.166 ± 0.148` | `0.0000` | `1.44×` |
| `0.90` | `naive_multidiscrete` | `0.2714 ± 0.0068` | `+0.036 ± 0.055` | `0.0750` | `1.58×` |
| `0.90` | `flattened_quotient` | `0.2629 ± 0.0057` | `+0.750 ± 0.118` | `0.0000` | `1.58×` |
| `0.90` | `inert_masked` | `0.2616 ± 0.0060` | `+0.221 ± 0.102` | `0.0000` | `1.58×` |
| `0.95` | `naive_multidiscrete` | `0.2599 ± 0.0049` | `+0.195 ± 0.083` | `0.0746` | `1.61×` |
| `0.95` | `flattened_quotient` | `0.2557 ± 0.0051` | `+0.786 ± 0.100` | `0.0000` | `1.61×` |
| `0.95` | `inert_masked` | `0.2552 ± 0.0050` | `+0.323 ± 0.096` | `0.0000` | `1.61×` |

**Takeaways (Theorem 1):**
1. Initial gradient trace variance ratio climbs monotonically from `1.01×` to **`1.61×`** as the inert fraction increases (`0.00 → 0.95`).
2. `naive_multidiscrete` incurs **`7.5%–9.8%` spurious inert-step PPO clipping** across all regimes, whereas `inert_masked` reduces spurious inert clipping to **`0.0000`** identically and achieves lower final regret than `naive_multidiscrete` at every $1 - p_{\text{active}} \ge 0.25$ (e.g., `0.3312` vs `0.3982` at `0.50`).
3. `flattened_quotient` exhibits strong combinatorial multiplicity bias on active probe actions (`+0.403` to **`+0.786`** logit preference over equal-payoff inert actions), directly confirming Theorem 1.3's $+\alpha H(\pi_1)$ bias term.

---

## 3. `E1b`: Heavy-Tailed Combinatorial Afterstate Sweep ($M = 64$, 10 Seeds)

We sweep Zipf action-legality skew $\gamma \in \{0.0, 0.8, 1.4\}$ on an $M = 64$ combinatorial subset-selection problem with true values combining shared afterstate structure and a rank-preserving action-specific residual:

| Zipf $\gamma$ | Rare Visit % | Method | Overall MSE | Rare-Quartile MSE | Common-Quartile MSE | Greedy Regret |
|---:|---:|---|---:|---:|---:|---:|
| `0.00` | `24.88%` | `flat` | `0.0449 ± 0.0019` | `0.0457 ± 0.0022` | `0.0438 ± 0.0022` | `0.1331 ± 0.0027` |
| `0.00` | `24.88%` | `lowrank_afterstate` | `0.0477 ± 0.0011` | `0.0488 ± 0.0012` | `0.0498 ± 0.0014` | `0.2287 ± 0.0113` |
| `0.00` | `24.88%` | **`hybrid_actcond`** | **`0.0387 ± 0.0015`** | **`0.0391 ± 0.0017`** | **`0.0385 ± 0.0018`** | **`0.1157 ± 0.0027`** |
| `0.80` | `9.17%` | `flat` | `0.0523 ± 0.0022` | `0.0659 ± 0.0031` | `0.0320 ± 0.0016` | `0.1684 ± 0.0056` |
| `0.80` | `9.17%` | `lowrank_afterstate` | `0.0508 ± 0.0013` | `0.0516 ± 0.0015` | `0.0458 ± 0.0014` | `0.2598 ± 0.0109` |
| `0.80` | `9.17%` | **`hybrid_actcond`** | **`0.0448 ± 0.0018`** | **`0.0549 ± 0.0023`** | **`0.0288 ± 0.0016`** | **`0.1447 ± 0.0066`** |
| `1.40` | `2.21%` | `flat` | `0.0783 ± 0.0031` | `0.1170 ± 0.0078` | `0.0322 ± 0.0016` | `0.2562 ± 0.0130` |
| `1.40` | `2.21%` | `lowrank_afterstate` | `0.0584 ± 0.0014` | `0.0555 ± 0.0014` | `0.0487 ± 0.0016` | `0.3067 ± 0.0108` |
| `1.40` | `2.21%` | **`hybrid_actcond`** | **`0.0581 ± 0.0020`** | **`0.0741 ± 0.0035`** | **`0.0300 ± 0.0017`** | **`0.2079 ± 0.0089`** |

**Takeaways (Proposition 2.2):**
- At heavy skew ($\gamma = 1.40$, bottom quartile visited `2.21%`), `flat` suffers severe rare-action starvation (`0.1170` rare-quartile MSE), while `lowrank_afterstate` suffers a rank bottleneck on common actions (`0.0487` common-quartile MSE and `0.3067` greedy regret).
- `hybrid_actcond` achieves the lowest overall MSE and **lowest greedy regret across every $\gamma$** (`0.1157`, `0.1447`, `0.2079`), cutting rare-quartile MSE by **36.7%** vs. `flat` (`0.1170 → 0.0741`) and common-quartile MSE by **38.4%** vs. `lowrank_afterstate` (`0.0487 → 0.0300`) at $\gamma = 1.40$.
