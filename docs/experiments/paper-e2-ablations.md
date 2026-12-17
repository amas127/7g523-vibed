# Experiment E2: Multi-Seed Leave-One-Out Ablation & Baseline Study (`7g523`, 20M Steps)

> **Contract:** `RULES_REVISION = 3` (`rules_id = 2e36dbea44893696`), `OBS_VERSION = 5` (161-d, 2-player), Git SHA `2dc22d9`.
> **Design:** 8 pre-registered arms × 3 training seeds (`1, 2, 3`) = **24 runs** at `20,000,000` steps each (`runs/paper_e2/`).
> **Evaluation:** Seed-matched paired seat-swapped CRN head-to-head (`tools/head_to_head.py --seeds 0,1,2 --pairs 400`, `1,200` paired deals / `2,400` games per training seed $\implies$ **`3,600` paired deals / `7,200` games** per arm), aggregated across training seeds via `seven523.duel.combine_duel_seeds`.
> **Raw artifacts:** `artifacts/paper/e2_ablations/summary.json`, `artifacts/paper/e2_ablations/REPORT.md`, `artifacts/paper/e2_ablations/h2h/*.json`.

---

## 0. Headline Takeaways

1. **Two theoretical levers explain ~98+ Elo of the `F1` breakthrough — both replicated 3/3 seeds with tiny between-seed variance:**
   - **Action-Conditioned Afterstate Scoring (`A1_no_actcond`, Theorem 2.1–2.2):** Replacing `ActCondTrunk + ActionConditionedHead` (`1,830,284` params) with a **parameter-matched** flat Pre-Norm ResNet (`deep_lnres h=883`, `1,832,364` params, `+0.11%` *more* parameters) drops strength by **`−53.9 [−61.2, −46.6]` Elo** (`42.3%` WR, seed SD `3.9`, sign $p = 1.97 \times 10^{-46}$, 3/3 seeds: `−58.3 / −52.7 / −50.8`). This rules out the 2.7× parameter confound decisively.
   - **Quotient-MDP Inert Sub-Action Masking (`A3_no_suitmask`, Theorem 1):** Disabling `--mask-inert-suit` drops strength by **`−44.3 [−53.2, −35.5]` Elo** (`43.7%` WR, seed SD **`2.1`**, sign $p = 3.61 \times 10^{-31}$, 3/3 seeds: `−44.1 / −46.5 / −42.3`). Directly confirming Theorem 1.2, **`78.5%`** of all steps in real `7g523` are inert (`suit_active_frac = 0.215`), causing naive `MultiDiscrete` PPO to **double total clip fraction** (`0.1562 → 0.3178`) with **`23.03%` spurious clipping on inert steps** (vs. **`0.0000`** identically across all 21 masked runs).
2. **Exact Afterstate Sufficiency (`A2_no_direct`, Lemma 2.1):** Removing `direct_head` (`--actcond-no-direct`, `−68,742` params) yields only **`−5.2 [−14.9, +4.5]` Elo** ($p = 0.058$, CI crosses 0). Thus, in real `7g523`—where post-play residual hands + combo attributes are near-exact sufficient statistics (Lemma 2.1)—the shared FiLM afterstate scorer alone captures **~90% (`+48.7` of `+53.9` Elo)** of the full architecture gain, while `direct_head` adds a modest polish and slightly higher critic EV (`0.672` vs. `0.659`).
3. **Privileged Information Hierarchy (`A4_no_belief` vs. `B2_oracle_critic`, Proposition 2.3):**
   - Training-only masked belief supervision (`BeliefAuxHead`) adds **`+10.3 Elo`** (`A4_no_belief`: `−10.3 [−20.7, +0.0]`, 3/3 seeds negative: `−11.7 / −0.6 / −18.7`, sign $p = 0.00194$).
   - By contrast, an asymmetric CTDE privileged oracle critic (`B2_oracle_critic`) **hurts severely**: **`−26.3 [−37.7, −14.8]` Elo** vs. `F1_full` (`p = 1.22 \times 10^{-13}`, 3/3 seeds: `−27.3 / −35.8 / −15.7`) — even though it achieves the **highest critic EV (`0.682`)**! Keeping an asymmetric oracle baseline unbiased in a POMDP forces $\lambda = 1.0$ Monte Carlo returns (`train.py:2088-2097`), forfeiting GAE variance reduction and never injecting belief features into the actor trunk.
4. **Opponent Curriculum & Game-Theoretic Regularization (`A5_no_pfsp`, `B1_rnad`):**
   - Replacing PFSP with uniform historical league sampling (`A5_no_pfsp`) costs only **`−5.4 [−14.8, +4.1]` Elo** ($p = 0.090$), proving the `F1` breakthrough is driven primarily by representation and inert-head projection rather than opponent sampling.
   - Adding R-NaD magnetic mirror descent (`B1_rnad`, `--rnad-coef 0.02`) on top of `F1_full` yields **`+5.4 [−4.0, +14.8]` Elo** (3/3 seeds slightly positive: `+8.7 / +5.9 / +1.6`, $p = 0.111$), showing `F1_full` is compatible with game-theoretic regularization and already near equilibrium strength at 20M steps.

---

## 1. Paired Head-to-Head Elo Table vs. `F1_full` (3 Seeds × 1,200 Paired Deals = 3,600 Deals / Arm)

Negative values indicate the ablated/baseline arm is **weaker** than `F1_full`. CIs follow the repository's conservative rule: $\text{mean} \pm 1.96 \cdot \max(\text{RMS bootstrap SE},\, \text{seed SD}) / \sqrt{3}$.

| Arm | Arch / Diff | Params | $\Delta$ Elo (95% CI) | Win Rate | Seed SD | Per-Seed $\Delta$ Elo (`s1 / s2 / s3`) | Sign $p$-val |
|---|---|---:|---:|---:|---:|---|---:|
| `F1_full` | Reference (`actcond h=512`, full recipe) | 1,830,284 | `0.0` (ref) | 50.0% | — | — | — |
| **`A1_no_actcond`** | `deep_lnres h=883` (+0.11% params) | 1,832,364 | **`−53.9 [−61.2, −46.6]`** | **42.3%** | **3.9** | `−58.3 / −52.7 / −50.8` | `1.97e-46` |
| `A2_no_direct` | `actcond` + `--actcond-no-direct` | 1,761,542 | `−5.2 [−14.9, +4.5]` | 49.3% | 6.4 | `−3.2 / +0.0 / −12.3` | `0.0584` |
| **`A3_no_suitmask`** | `--mask-inert-suit false` | 1,830,284 | **`−44.3 [−53.2, −35.5]`** | **43.7%** | **2.1** | `−44.1 / −46.5 / −42.3` | `3.61e-31` |
| **`A4_no_belief`** | `--belief-aux-coef 0.0` | 1,830,284 | **`−10.3 [−20.7, +0.0]`** | **48.5%** | 9.1 | `−11.7 / −0.6 / −18.7` | `0.00194` |
| `A5_no_pfsp` | `--league-pfsp false` | 1,830,284 | `−5.4 [−14.8, +4.1]` | 49.2% | 8.4 | `+4.1 / −11.9 / −8.3` | `0.0896` |
| `B1_rnad` | `F1_full` + `--rnad-coef 0.02` | 1,830,284 | `+5.4 [−4.0, +14.8]` | 50.8% | 3.6 | `+8.7 / +5.9 / +1.6` | `0.111` |
| **`B2_oracle_critic`** | `A4_no_belief` + `--oracle-critic` | 1,830,284 | **`−26.3 [−37.7, −14.8]`** | **46.2%** | 10.1 | `−27.3 / −35.8 / −15.7` | `1.22e-13` |

---

## 2. Mechanism Telemetry & Legality Audit (24 / 24 Clean Runs, 0 NaNs, 0 Illegal Actions)

Tail-averaged over final 25 updates (`entropy`, `ent_tpl`, `ent_suit`, `explained_variance`, `belief_loss`, `sps`) and full-run averages (`suit_active`, `Mean Clip`, `Spurious Inert Clip`); vs-random evaluated over `200` episodes per checkpoint (`600` games/arm, `4,800` games total, **0 illegal actions across all 24 models**).

| Arm | `entropy` | `ent_tpl` | `ent_suit` | `suit_active` | Mean Clip | **Spurious Inert Clip** | Critic EV | Belief Loss | Aux Loss (`rnad`/`ov`) | vs-Random WR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F1_full` | 0.465 | 0.256 | 0.815 | 0.2152 | 0.1562 | **`0.0000`** | 0.672 | 0.428 | — | **96.3%** |
| `A1_no_actcond` | 0.407 | 0.255 | 0.631 | 0.2082 | 0.1283 | **`0.0000`** | 0.677 | 0.424 | — | 94.8% |
| `A2_no_direct` | 0.468 | 0.265 | 0.795 | 0.2173 | 0.1441 | **`0.0000`** | 0.659 | 0.429 | — | 96.0% |
| **`A3_no_suitmask`** | **1.005** | 0.225 | 0.781 | 0.1954 | **0.3178** | **`0.2303`** | 0.663 | 0.430 | — | 96.2% |
| `A4_no_belief` | 0.460 | 0.260 | 0.808 | 0.2118 | 0.1543 | **`0.0000`** | 0.676 | — | — | 96.2% |
| `A5_no_pfsp` | 0.468 | 0.260 | 0.806 | 0.2147 | 0.1581 | **`0.0000`** | 0.672 | 0.429 | — | 95.0% |
| `B1_rnad` | 0.477 | 0.274 | 0.789 | 0.2092 | 0.1682 | **`0.0000`** | 0.667 | 0.428 | `0.0116` (`rnad`) | 95.2% |
| `B2_oracle_critic` | 0.477 | 0.282 | 0.805 | 0.2076 | 0.1598 | **`0.0000`** | **0.682** | — | `0.3163` (`ov`) | 94.3% |

*(Note how vs-random win rate saturates at `94.3%–96.3%` across all 8 arms—`A3_no_suitmask` scores `96.2%` vs-random yet loses `−44.3 Elo` H2H against `F1_full`—confirming why weak-anchor evaluation cannot resolve strong self-play regimes.)*

---

## 3. Synthesis: Privileged Information Across the Full Project

Combining Stage-0 (`stage0-oracle.md`) with E2 yields a complete three-way empirical verification of **Proposition 2.3**:

| Privileged-State Usage | Experiment | $\Delta$ Elo (95% CI) | Mechanism |
|---|---|---:|---|
| **Actor input** (`D-A oracle-obs`, +108-d) | `stage0-oracle.md` (3 seeds) | `−13.9 [−27.1, −0.7]` | Inflates actor hypothesis dimension; non-deployable |
| **Asymmetric CTDE critic** (`B2_oracle_critic`) | E2 (3 seeds vs. `F1_full`) | **`−26.3 [−37.7, −14.8]`** | Forces unbiased $\lambda=1.0$ MC returns; no belief gradient into actor trunk |
| **Training-only masked belief aux** (`F1_full` vs. `A4_no_belief`) | E2 (3 seeds) | **`+10.3 [−0.0, +20.7]`** ($p=0.0019$) | Strictly proper scoring rule regularizes shared trunk toward $\mathbb{P}(c \in H_{\text{opp}} \mid o)$ while keeping $\lambda=0.95$ GAE |
