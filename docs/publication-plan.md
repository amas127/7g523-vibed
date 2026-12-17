# Publication & Theoretical Research Plan: Turning `7g523` into a Peer-Reviewed Paper

> **Status:** Draft r0 (2026-12-16) — Awaiting author review on venue track (§1) and compute budget (§5).
> **Baseline Contract:** `RULES_REVISION = 3` (`rules_id = 2e36dbea44893696`), `OBS_VERSION = 5` (161-d for 2-player), paired seat-swapped Common Random Numbers (CRN) head-to-head (`tools/head_to_head.py`) and joint anchored probit-MLE (`src/seven523/mle.py`).

---

## 0. Executive Thesis: From "Custom Card-Game Bot" to General RL Theory + Empirical Science

As an engineering artifact, `7g523` already contains an unusually disciplined negative-result record (30+ pre-registered experiments) followed by a +137 Elo RL scaling breakthrough (`F1_actcond_h512_40m`) and a C99 phase-transition search engine (`_fastmcts.c`). However, top ML/RL reviewers reject papers framed around a single house-rule card game unless the game serves as a **sharp experimental lens for general mathematical phenomena**.

Fortunately, the exact mechanisms behind your breakthroughs—and your negative results—admit **clean, self-contained theoretical formalizations** that apply broadly to structured Reinforcement Learning and Imperfect-Information Games:

1. **Quotient-MDP Policy Optimization with Inert Sub-Actions (Theorem 1):** Why standard `MultiDiscrete` PPO suffers from additive gradient variance, spurious multi-epoch ratio clipping, and entropy misallocation whenever secondary action heads (e.g., suit tie-breakers, optional tool arguments, unit parameters) are state-conditionally inert (`87%` of steps in `7g523`), and why sampled inert masking (`--mask-inert-suit`) is simultaneously unbiased, lower-variance, and free of combinatorial multiplicity bias.
2. **Afterstate Sufficiency, Heavy-Tailed Action Starvation, and Privileged-Input Overfitting (Theorem 2):** Why flat $|\mathcal{A}|$-way actor heads starve rare combinatorial actions while actor-side oracle hidden state (`D-A oracle-obs`, $-13.87$ Elo) hurts finite-sample generalization—and why decomposing action scoring into a **shared post-play afterstate FiLM scorer + full-rank direct residual** (`ActionConditionedHead`) plus **training-only belief supervision** (`--belief-aux-coef`) breaks the plateau.
3. **Phase-Transition Search in Depleting-Stock Imperfect-Information Games (Theorem 3):** Formalizing the class of **Depleting-Stock IIGs (DSIIGs)** that collapse at stopping time $\tau_{\text{empty}} = \inf\{t : |D_t| = 0\}$ into exact perfect-information games. Proves: (a) strategy-fusion freedom and CRN variance reduction of root-committed $H$-step rollouts, (b) existence of an interior truncation horizon $H^* \in [3, 5]$ due to hidden-draw variance vs. critic bias, (c) compression of search gain as $\pi_\theta \to \pi^*$ (`+65.8` probit-$\mu$ on `bres221_9M` vs. `+6.6` on `F1`), and (d) why exact empty-stock $\alpha$-$\beta$ minimax eliminates irreducible critic bias ($2\epsilon_{\text{end}}$) in the perfect-information phase.
4. **Cramér–Rao Limits & Style Leakage in Rapid Skill Placement (Theorem 4 — Optional Main Section or Companion Paper):** Proves information-theoretic impossibility of $\pm 50$ Elo in 10 outcome-only games, derives effective sample size $m_{\text{eff}}$ of trajectory priors, and decomposes within-policy variance vs. cross-policy style bias $\sigma_{\text{style}}^2$ to explain why policy-agreement priors (S3) collapse under Leave-One-Level-Out (LOLO) validation ($m_{\text{eff}}: 46.6 \to 8.0$).

---

## 1. Publication Strategy & Target Venue Tracks

Avoid cramming unrelated contributions into a single 9-page submission ("kitchen-sink risk"). Choose one of two clean packaging tracks:

| Track | Format & Target Venues | Scope Included | Best When |
|---|---|---|---|
| **Track A (Recommended Flagship): 9-Page ML / RL Conference Paper** | **RLC (Reinforcement Learning Conference)**, **NeurIPS / ICML / ICLR**, **AAAI** | **Theorems 1, 2, 3** + Synthetic `MultiDiscrete` verification + Full `7g523` ablation & scaling study + 1 external/multi-player transfer check (CRN Probit-MLE summarized in 0.5 page as evaluation methodology). *Theorem 4 spun out as a short companion paper.* | You want maximum ML visibility and a tight, unified algorithmic/theoretical story on RL + Search in structured POMDPs. |
| **Track B: Long-Form Journal / Transaction Paper (16–24 pages)** | **TMLR (Transactions on Machine Learning Research)** or **IEEE Transactions on Games (ToG)** | **All 4 Theorems (1–4)** + Complete negative-result taxonomy + C99 systems & search architecture + 10-game human placement study. | You want fast, rolling-deadline peer review (**TMLR** averages ~6–10 weeks, values rigorous negative results + theory + reproducibility, no page cap) and want the entire project published as one definitive work. |

> **Recommendation:** Draft for **TMLR** or **RLC** first. TMLR rewards statistical rigor, honest negative results, and clean theory-to-code alignment without forcing artificial 8-page cuts; alternatively, split Theorems 1–3 for **RLC / NeurIPS** and Theorem 4 for **IEEE CoG / ToG**.

---

## 2. Detailed Theoretical Framework (Ready to Formalize & Prove)

Every theoretical claim below maps directly to existing modules in `src/seven523/` and yields a quantitative, falsifiable plot.

### 2.1 Theorem 1: Quotient-MDP Policy Optimization under State-Dependent Inert Sub-Actions
*Code anchor:* `src/seven523/networks.py:1353-1368`, `src/seven523/ppo.py:286-340`.

- **Formal Model:** Let $\mathcal{M}$ be an MDP/POMDP with factorized action space $\mathcal{A} = \mathcal{A}_0 \times \mathcal{A}_1$ and factorized policy $\pi_\theta(a_0, a_1 \mid o) = \pi_{\theta,0}(a_0 \mid o)\,\pi_{\theta,1}(a_1 \mid o)$. Let $\mathcal{I}(o, a_0) \in \{0, 1\}$ be a known relevance predicate such that whenever $\mathcal{I}(o, a_0) = 0$, transition dynamics and rewards are invariant to $a_1$:
  $$P(\cdot \mid s, a_0, a_1) = P(\cdot \mid s, a_0, a_1'), \quad r(s, a_0, a_1) = r(s, a_0, a_1') \quad \forall a_1, a_1' \in \mathcal{A}_1.$$
  This induces a state-dependent quotient action space $\mathcal{A} / \!\sim_o$. Define the inert-masked log-probability $\ell_\theta^{\text{mask}}(a_0, a_1 \mid o) := \log \pi_{\theta,0}(a_0 \mid o) + \mathcal{I}(o, a_0)\log \pi_{\theta,1}(a_1 \mid o)$.
- **Claims to Prove:**
  1. **Unbiasedness & Exact Covariance Reduction:** For any $o$-measurable baseline $b(o)$, $\mathbb{E}[\hat{g}^{\text{mask}}] = \mathbb{E}[\hat{g}^{\text{naive}}] = \nabla_\theta J(\pi_\theta)$, and by the law of total covariance conditioning on $(o, a_0)$:
     $$\operatorname{Cov}(\hat{g}^{\text{naive}}) - \operatorname{Cov}(\hat{g}^{\text{mask}}) = \mathbb{E}_{o, a_0}\!\left[(1 - \mathcal{I}(o, a_0))\,(Q^\pi(o, a_0) - b(o))^2 \, \operatorname{Cov}_{a_1 \sim \pi_{\theta,1}}\!\big(\nabla_\theta \log \pi_{\theta,1}(a_1 \mid o)\big)\right] \succeq 0.$$
     Hence trace variance drops proportionally to the inert rate $1 - p_{\text{active}} = \mathbb{P}(\mathcal{I}=0)$ (`~0.87` in `7g523`).
  2. **Elimination of Spurious Multi-Epoch PPO Clipping:** Under naive factorized PPO, the ratio $r_t(\theta) = r_{t,0}(\theta)\,r_{t,1}(\theta)$ fluctuates on inert steps ($\mathcal{I}_t = 0$) whenever shared-trunk updates perturb $\pi_{\theta,1}$, triggering false clipping even when $r_{t,0}(\theta) = 1$. Under $\ell_\theta^{\text{mask}}$, $r_t^{\text{mask}}(\theta) = r_{t,0}(\theta)\,r_{t,1}(\theta)^{\mathcal{I}_t} \equiv r_{t,0}(\theta)$ on all inert steps.
  3. **Elimination of Multiplicity Bias vs. Trunk Entropy Pollution:**
     - Flattening $\mathcal{A}_0 \times \mathcal{A}_1$ (or differentiating exact quotient entropy $H(\pi_0) + \sum_{a_0}\pi_0(a_0)\mathcal{I}(o,a_0)H(\pi_1)$ through $\pi_0$) adds an artificial $+\alpha H(\pi_1) \le +\alpha \log |\mathcal{A}_1|$ logit bonus to multi-suit actions ($\mathcal{I}=1$).
     - Naive `MultiDiscrete` entropy $H(\pi_0) + H(\pi_1)$ avoids the multiplicity bonus on $\pi_0$ but injects $\alpha \nabla_\theta H(\pi_1)$ into the shared trunk even when $p_{\text{active}}(o) = 0$.
     - Sampled inert-masked entropy $H(\pi_{\theta,0}) + \mathcal{I}(o, a_0)\,H(\pi_{\theta,1})$ with $a_0$ detached (`suit_active` indicator) has expected gradient $\nabla_\theta H(\pi_{\theta,0}) + p_{\text{active}}(o)\nabla_\theta H(\pi_{\theta,1})$: **zero multiplicity bias on $\pi_0$** and **zero trunk gradient on completely inert states**.

### 2.2 Theorem 2: Exact Afterstate Sufficiency, Full-Rank Action Scoring, and Privileged Overfitting
*Code anchor:* `src/seven523/networks.py:578-735` (`ActCondTrunk`, `ActionConditionedHead`), `docs/experiments/stage0-oracle.md`.

- **Lemma 2.1 (Afterstate Sufficiency in Shedding / Trick-Taking Card Games):** Given public state $o_{\text{pub}}$ and unseen card pool $U$, for any opponent policy $\pi_{-i}$, the action-value function $Q^\pi(o, a)$ depends on $(H_{\text{own}}, a)$ exclusively through the public combo descriptor $\xi(a)$ and the deterministic post-play residual hand $H_{\text{own}}' = H_{\text{own}} \setminus \operatorname{cards}(a)$ (and up to non-top suit symmetry, residual rank counts $r(H_{\text{own}}, a) = \operatorname{counts}(H_{\text{own}}) - \operatorname{need}(a)$).
- **Proposition 2.2 (Heavy-Tailed Action Starvation vs. Full-Rank Afterstate Scoring):**
  - Let legal action frequencies $p(a) = \mathbb{P}(a \in \mathcal{L}(o))$ be heavy-tailed (e.g., rare straights/bombs have $p(a) \ll 1/|\mathcal{A}|$). A flat head $f_{\text{flat}}(o, a) = w_a^\top \phi(o)$ updates $w_a$ only on $N_a \approx N p(a)$ visits, incurring per-action estimation error $\Omega(\sqrt{d / N_a})$ with zero cross-action transfer.
  - Conversely, a pure low-rank bilinear scorer $u(o)^\top v(a)$ with embedding width $d_{\text{act}} < |\mathcal{A}|$ restricts the state-logit Jacobian rank to $\le d_{\text{act}}$.
  - The hybrid scorer $f(o, a) = w_{\text{score}}^\top (\gamma(o) \odot e(\xi(a), \psi(o, a)) + \beta(o)) + w_{\text{direct}, a}^\top \phi(o)$ preserves **full rank $|\mathcal{A}|$** while pooling all $N$ transitions across all actions to estimate the shared afterstate value map $e(\xi, \psi)$.
- **Proposition 2.3 (Information Sufficiency vs. Actor-Side Oracle Variance):**
  - In a POMDP where hidden state $z \sim P(\cdot \mid I)$ is conditionally independent of the agent's action given $I$, the Bayes-optimal deployable policy maximizes $Q^*(I, a) = \mathbb{E}_{z \mid I}[Q^{\text{full}}(I, z, a)]$, which is $I$-measurable. Feeding $z \in \{0,1\}^{d_z}$ directly to the actor (`D-A oracle-obs`) expands hypothesis dimension by $d_z$ without deployable signal, whereas predicting $z$ via an auxiliary head $\mathcal{L}_{\text{belief}}(\phi(o), z)$ (`--belief-aux-coef`) pushes $\phi(o)$ toward the sufficient statistic $\mathbb{E}[z \mid I]$ at zero inference-time dimensional cost (and notice `--oracle-critic` is unbiased *only* at $\lambda = 1.0$, whereas $\lambda < 1$ leaks future $z_{t+1}$).

### 2.3 Theorem 3: Phase-Transition Search in Depleting-Stock Imperfect-Information Games (DSIIGs)
*Code anchor:* `src/seven523/_fastmcts.c`, `src/seven523/mcts.py`, `docs/experiments/endgame-minimax-audit.md`, `docs/experiments/stage0-critic-ceiling.md`.

- **Definition (DSIIG):** A 2-player zero-sum imperfect-information game with initial private hands, finite draw stock $D_0$, public play history, and monotone depletion $|D_{t+1}| \le |D_t|$.
- **Claims to Prove:**
  1. **Exact Perfect-Information Collapse at $\tau_{\text{empty}}$:** At $\tau_{\text{empty}} = \inf\{t : |D_t| = 0\}$, the opponent's hand $H_{-i,t} = \mathcal{D} \setminus (H_{i,t} \cup P_t \cup T_t)$ is uniquely identified ($|I_{i,t}| = 1$). Every subgame for $t \ge \tau_{\text{empty}}$ has a unique perfect-information minimax value $V^*(s_t)$. Any neural value head with uniform approximation floor $\epsilon_{\text{end}} = \sup_{s \in \mathcal{S}_{\text{empty}}} |V_\theta(s) - V^*(s)| > 0$ can incur up to $2\epsilon_{\text{end}}$ endgame regret even as world sampling $K \to \infty$, whereas switching to exact $\alpha$-$\beta$ minimax at $|D_t| = 0$ yields **zero endgame regret**.
  2. **Strategy-Fusion Gap vs. Root-Committed CRN Rollouts:** Multi-ply per-world determinized search satisfies $\mathbb{E}_\omega[\max_{a_1}\min_{b_1}\max_{a_2(\omega)} V] \ge \max_{a_1}\mathbb{E}_\omega[\dots]$ with strict strategy-fusion bias $\Delta_{\text{SF}} > 0$ whenever optimal future actions depend on $\omega$. Root-committed $H$-step rollouts using information-respecting observations $o(s_h)$ have $\Delta_{\text{SF}} = 0$, and sharing worlds $\{\omega_k\}_{k=1}^K$ across root candidates $\mathcal{C}$ (Common Random Numbers) reduces pairwise estimator variance to $\frac{1}{K}(\sigma_a^2 + \sigma_{a'}^2 - 2\rho_{a,a'}\sigma_a\sigma_{a'})$.
  3. **Interior Horizon $H^*$ & Diminishing Search Gain Bound:**
     With $H$-step critic bias $\epsilon_V(H)$, world-draw variance $\sigma_{\Delta, H}^2$ (monotone non-decreasing in $H$ across stock refills), and KL weight $\tau_{\text{KL}}$:
     $$\text{Regret}_H(\hat{a}_K) \;\le\; 2\gamma^H \epsilon_V(H) + 2\sqrt{\frac{2\sigma_{\Delta, H}^2 \log |\mathcal{C}|}{K}} + \tau_{\text{KL}} \Delta_{\log \pi},$$
     explaining why an interior $H^* \in [3, 5]$ minimizes total error when $\epsilon_V(H)$ drops across trick completion while $\sigma_{\Delta, H}^2$ grows across draw-pile refills. Moreover, 1-step/truncated policy improvement over $\pi_\theta$ is upper-bounded by the local suboptimality gap $\delta_{\text{pol}}(\pi_\theta) = \max_a Q^{\pi_\theta}(I, a) - V^{\pi_\theta}(I)$, which shrinks as $\pi_\theta \to \pi^*$.

### 2.4 Theorem 4 (Track B Main Text / Track A Companion Paper): Cramér–Rao Bound & Style-Leakage Decomposition for $n$-Game Placement
*Code anchor:* `src/seven523/mle.py`, `src/seven523/prior.py`, `src/seven523/placement/`, `docs/experiments/human-elo-10-games-research.md`.

- **Outcome-Only CRLB:** Under ordered-probit / Bradley–Terry outcomes with scale $\beta$, single-game Fisher information satisfies $I_1(\theta; \theta_{\text{opp}}) \le I_{\max}$ (attained at $\theta = \theta_{\text{opp}}$ with $\varepsilon_{\text{draw}} = 0$), forcing $\operatorname{RMSE}(\hat{\theta}_n) \ge (n I_{\max})^{-1/2}$ for any unbiased outcome-only estimator (proving 10-game $\pm 50$ Elo 95% CI is impossible without trajectory side-information).
- **LOLO Style-Leakage Bound:** Modeling trajectory regression predictions as $\hat{\mu}(\phi_{1:n}) = \theta + b(\eta) + \bar{\varepsilon}_n$ with policy-style effect $b(\eta) \sim (0, \sigma_{\text{style}}^2)$ and deal noise $\bar{\varepsilon}_n \sim (0, \sigma_{\text{deal}}^2 / n)$:
  - Grouped-by-deal CV evaluates on $\eta \in \mathcal{E}_{\text{train}}$, underestimating MSE when style $b(\eta)$ is memorized across features (e.g., S3 policy agreement);
  - Leave-One-Policy-Out (LOLO) estimates the true out-of-family risk $\sigma_{\text{style}}^2 + \sigma_{\text{deal}}^2 / n$ relevant to unseen human players ($\eta_{\text{human}} \notin \mathcal{E}_{\text{train}}$).

---

## 3. Proposed Paper Structure (Flagship Track A / TMLR Blueprint)

**Working Title Options:**
1. *Breaking Self-Play Plateaus in Imperfect-Information Card Games via Inert Sub-Action Projection, Afterstate Scoring, and Phase-Transition Search*
2. *From Representation Plateaus to Exact Endgames: Theory and Scaling of RL and Search in Depleting-Stock Card Games*

**Section-by-Section Outline:**
1. **Introduction (1.25 pp):** The empirical puzzle in combinatorial imperfect-information card games—why standard PPO self-play hits a hard ceiling despite reward shaping, sequence encoders, deeper trunks, and even oracle hidden-card inputs; summary of theoretical insights and empirical breakthroughs.
2. **Preliminaries & Depleting-Stock Imperfect-Information Games (1.0 p):** Formalism of factorized `MultiDiscrete` POMDPs, quotient action spaces, local afterstates, and the `7g523` benchmark (cyclic straights, disjoint combo families, instant-dig terminal cliff, and exact deck-depletion phase transition at $|D_t|=0$).
3. **Theory of Factorized Policy Optimization & Afterstate Representation (2.25 pp):**
   - §3.1 Inert Sub-Action Pollution & Quotient-MDP PPO (**Theorem 1**).
   - §3.2 Exact Afterstate Sufficiency, Rare-Action Starvation, and Full-Rank Residual FiLM Scoring (**Theorem 2.1–2.2**).
   - §3.3 Privileged Information Sufficiency: Actor Oracle Overfitting vs. Auxiliary Belief Supervision (**Proposition 2.3**).
4. **Phase-Transition Search: Truncated CRN Rollouts to Exact Minimax (1.5 pp):**
   - §4.1 Information Collapse at $|D_t|=0$ & Irreducible Neural Endgame Regret (**Theorem 3.1**).
   - §4.2 Strategy-Fusion-Free Root-Committed CRN Rollouts, Optimal Horizon $H^*$, and Diminishing Search Gains (**Theorem 3.2–3.3**).
5. **Experiments (2.5 pp + Appendix):**
   - §5.1 Statistical Evaluation Protocol: Seat-Swapped CRN Duels & Anchored Ordered-Probit MLE (summary of `duel.py` + `mle.py` + seat-phase bias audit).
   - §5.2 Synthetic Controlled Verification of Theorems 1 & 2 (sweeping inert fraction $1 - p_{\text{active}}$ and Zipf action skew).
   - §5.3 Pre-Registered Negative-Result Taxonomy & Stage-0 Bottleneck Diagnostics (`D-A` oracle-obs, `D-C` critic ceiling, history/reward nulls).
   - §5.4 Multi-Seed `F1` Scaling & Leave-One-Out Ablation Matrix + External Baseline Comparison (`R-NaD` / `DMC`).
   - §5.5 Search Scaling, Horizon Curve $H \in \{0,1,3,5,7,\infty\}$, CRN Variance Reduction, and Exact Endgame Solver Audit.
   - §5.6 Generalization Check (3-player `7g523` where $|D_t|=0$ does *not* collapse to perfect information, and/or RLCard secondary domain).
   - *(Track B / TMLR adds §6: Cramér–Rao Limits & 10-Game Human Placement with LOLO Style-Leakage Validation.)*
6. **Related Work & Conclusion (0.5–1.0 p):** Positioning vs. DouZero, PerfectDou, DanZero+/Guandan, ReBeL, Student of Games, R-NaD, PIMC/IS-MCTS pathology literature (Frank & Basin; Long et al.), and CleanRL `MultiDiscrete` action masking.

---

## 4. Closing Experimental Matrix (What Must Be Run Before Submission)

All evaluations follow the repository's frozen statistical gate (`docs/plans.md` §1.2): **paired seat-swapped CRN deals**, $\ge 3$ training seeds $\times \ge 1{,}200$ paired deals per matchup, reporting `mean ± 1.96 * max(bootstrap_SE, seed_sd) / sqrt(k)`.

### 4.1 Experiment E1: Synthetic Controlled Verification of Theorems 1 & 2 (CPU, <15 min)
Build a self-contained 150-line script `tools/verify_theory_synthetic.py`:
- **E1a (Inert Sub-Action Sweep):** Contextual bandit / multi-step MDP with `MultiDiscrete([64, 4])`, sweeping inert probability $1 - p_{\text{active}} \in \{0.0, 0.25, 0.5, 0.75, 0.90, 0.95\}$. Measure exact empirical gradient trace variance, spurious PPO clip rate on inert steps, and primary-action logit bias across (i) Flattened $256$-way, (ii) Naive `MultiDiscrete`, and (iii) `--mask-inert-suit`.
- **E1b (Heavy-Tailed Afterstate Sweep):** Combinatorial subset-selection task with Zipf action legality $p(a) \propto a^{-\gamma}$ ($\gamma \in \{0, 0.8, 1.4\}$) and known afterstate $\psi(s, a)$. Compare sample efficiency on rare actions (bottom quartile) across Flat head, Low-rank-only afterstate head ($d_{\text{act}}=8$), and Full-rank Hybrid (`ActionConditionedHead`).

### 4.2 Experiment E2: Multi-Seed `F1` Leave-One-Out Ablation Matrix (GPU, Core Table of Paper)
Currently `F1_actcond_h512_40m` exists only at `seed=1`. Run **3 seeds (`seeds 1, 2, 3`)** at a matched compute budget (**20M steps** for the full 6-arm ablation matrix—with **40M steps × 3 seeds** on the headline `F1_full` vs. `D_flat_ctrl` pair; `_fastcore.c` runs 256-env league training at ~87k sps, so 20M steps takes ~4 minutes and 40M steps takes ~8–12 minutes per run on RTX 4060!):

| Arm ID | Description | Key CLI Diff from `F1_full` (`runs/innov_exp/F1_actcond_h512_40m.../args.json`) | Tests Hypothesis |
|---|---|---|---|
| `F1_full` | Full breakthrough recipe | `--arch actcond --mask-inert-suit --opponent league --league-pfsp --belief-aux-coef 0.15` | Headline model (seeds 1, 2, 3 @ 20M & 40M) |
| `A1_no_actcond` | Flat head + Pre-Norm ResNet | `--arch deep_lnres` (parameter-matched `hidden_size`) | Effect of `ActCondTrunk` + `ActionConditionedHead` (Thm 2.2) |
| `A2_no_direct` | Pure low-rank FiLM (no `direct_head`) | Add `--actcond-no-direct` ablation flag (3 lines in `networks.py`) | Necessity of full-rank residual term (Thm 2.2) |
| `A3_no_suitmask` | Standard `MultiDiscrete` suit loss | `--mask-inert-suit False` | Effect of inert sub-action pollution (Thm 1) |
| `A4_no_belief` | No auxiliary belief loss | `--belief-aux-coef 0.0` | Effect of privileged belief supervision (Prop 2.3) |
| `A5_no_pfsp` | Naive self-play / uniform league | `--league-pfsp False` (and `--opponent self` control) | Effect of frontier PFSP opponent curriculum |
| `B1_rnad` | Regularized Nash Dynamics baseline | `F1_full` + `--rnad-coef 0.02` (and flat `deep_lnres` + `--rnad-coef 0.02`) | Game-theoretic regularized RL baseline |
| `B2_oracle_critic` | Asymmetric CTDE baseline | `F1_full` / `A4_no_belief` + `--oracle-critic` | Compares belief-aux vs. asymmetric oracle critic (Prop 2.3) |

*(Optional high-value external baseline `B3_dmc`: a lightweight ~200-line DouZero-style Deep Monte-Carlo $\varepsilon$-greedy Q-learning script using `fastenv.py`, showing PPO+ActCond vs. standard card-game DMC at matched 40M frames.)*

### 4.3 Experiment E3: Powered Search & Phase-Transition Ablations (CPU+GPU)
Power the search claims cleanly on `revision 3`:
1. **Diminishing Search Gain Curve:** Evaluate identical C99 search config (`c_expectimax`, $t=3, K=128, C=6$, `endgame=1`) across **5 base policy checkpoints spanning 200+ probit-$\mu$** (`lvl1`, `lvl3`, `lvl4`, `bres221_9M`, `F1_actcond_h512_40m`), **1,600 paired deals each** (3,200 games) vs. its own raw base policy. Plot $\Delta \text{Elo}_{\text{search}}(\mu_{\text{base}})$ vs. base strength $\mu_{\text{base}}$ (directly validating Theorem 3.3 and resolving the underpowered 300-deal CI on `search_F1` vs. `F1`).
2. **Search Mechanism Decomposition (1,600 paired deals each on `bres221_9M` and `F1`):**
   - Truncation horizon sweep: $H \in \{0, 1, 3, 5, 7, \infty\}$ at fixed $K=64$.
   - Paired CRN worlds vs. independent per-candidate worlds: empirical $\operatorname{Var}(\hat{\Delta}_K)$ and Elo at $K \in \{8, 32, 128\}$.
   - Multi-ply per-world determinized MCTS (`search_mode="mcts"`) vs. root-committed rollout (`search_mode="rollout"`): empirical strategy-fusion tax.
   - Exact empty-draw $\alpha$-$\beta$ minimax (`endgame=1` vs. `endgame=0`) + exact regret audit over 500 sampled `draw_count == 0` states (scaling `endgame-minimax-audit.md` from 40 convenience decisions to an i.i.d. state bank).

### 4.4 Experiment E4: Second-Setting Generalization Check
Choose at least one (both are cheap):
1. **3-Player `7g523` (`--num-players 3`):** Note that in 3-player `7g523`, when `draw_count == 0`, two opponents still hold private cards unknown to seat 0—so **the game does NOT collapse to perfect information at $\tau_{\text{empty}}$** ($|\Omega(I_t)| = \binom{|H_1|+|H_2|}{|H_1|} > 1$), whereas Theorems 1 & 2 (`--mask-inert-suit` + `actcond`) STILL hold! Running a 3-seed 3-player ablation (`actcond + mask_inert_suit` vs. `deep_lnres` naive `MultiDiscrete`) is an elegant internal control that tests Theorems 1, 2, and 3's boundary conditions simultaneously. *(Check `fastenv.py` / `env.py` 3-player support first; Python `Seven523Env` already supports `num_players=3`.)*
2. **External Benchmark (for NeurIPS/ICML/ICLR):** Apply `ActionConditionedHead` (residual-hand scoring) and/or inert modifier masking to one standard RLCard / OpenSpiel game (e.g., DouDizhu or Gin Rummy).

### 4.5 Experiment E5 (Optional / Track B): Small Human Benchmark & Placement Calibration
- Collect **15–20 human 10-game placement sessions** (even 10–15 lab/peer volunteers playing via `7g523-web` / standalone Windows bundle) against the frozen 8-level manifest ladder (`random` through `search_F1_actcond_h512_40m`).
- Anchors `F1` against real human skill AND validates the LOLO trajectory-prior estimator on genuine out-of-distribution human trajectories.

---

## 5. Dependency Graph & Ordered Task Breakdown

```
Phase 1: Theory & Synthetic Proofs (Tasks 1–2)
    │
    ├──► Phase 2: Minimal Code Hooks & Repro Harness (Task 3)
    │        │
    │        ├──► Phase 3: Core RL Ablation Matrix E2 (Tasks 4–5)
    │        │        │
    │        │        └──► Phase 4: Search & Phase-Transition Study E3 (Task 6)
    │        │                 │
    │        └──► Phase 5: Generalization & External Baseline (Tasks 7–8)
    │                          │
    └──────────────────────────┴──► Phase 6: Unified Calibration, Figures & Manuscript (Tasks 9–10)
```

### Phase 1: Mathematical Proofs & Synthetic Verification

#### Task 1: Draft Formal Proofs for Theorems 1–3 (and Theorem 4 for Appendix/Track B)
**Description:** Write self-contained mathematical definitions, lemmas, and full proofs (LaTeX-ready markdown in `docs/paper/theory.md`) for Quotient-MDP Inert Sub-Action PPO (Theorem 1), Afterstate Sufficiency & Full-Rank Hybrid Scoring (Theorem 2), and DSIIG Phase-Transition Search (Theorem 3), cross-checking every equation against `networks.py`, `ppo.py`, and `mcts.py`.

**Acceptance criteria:**
- [ ] Every symbol and assumption (e.g., $\mathcal{I}(o,a_0)$ invariance, detached `suit_active` indicator, singleton information set at $|D_t|=0$) matches the exact implementation in `src/seven523/`.
- [ ] Proof of Theorem 1 explicitly covers (a) exact covariance difference PSD matrix, (b) PPO ratio identity $r_t^{\text{mask}} = r_{t,0}$ when $\mathcal{I}_t=0$, and (c) absence of $+\alpha \log |\mathcal{A}_1|$ multiplicity bias.
- [ ] Proof of Theorem 3 explicitly derives both the interior horizon bound and the $\delta_{\text{pol}}(\pi_\theta)$ upper bound on 1-step/truncated search improvement.

**Verification:**
- [ ] Symbolic/numerical sanity check of each identity on small random tensors via Python one-liner checks.
- [ ] Manual check: verify zero unproved leaps or hidden assumptions.

**Dependencies:** None
**Files likely touched:**
- `docs/paper/theory.md`
**Estimated scope:** Small (1 file)

---

#### Task 2: Build Synthetic Controlled Benchmark (`E1a` + `E1b`)
**Description:** Create `tools/verify_theory_synthetic.py` (+ unit smoke test) that runs fast CPU experiments on a controllable `MultiDiscrete([64, 4])` inert-subaction MDP and a Zipf-skewed combinatorial afterstate task, outputting CSV tables and publication plots verifying Theorems 1 and 2 across parameter sweeps.

**Acceptance criteria:**
- [ ] Sweeps inert rate $1 - p_{\text{active}} \in \{0, 0.25, 0.5, 0.75, 0.9, 0.95\}$ across 10 seeds and logs gradient variance, spurious PPO clip rate, and action-multiplicity bias.
- [ ] Sweeps Zipf skew $\gamma \in \{0, 0.8, 1.4\}$ across 10 seeds and logs bottom-quartile rare-action MSE / regret for Flat, Low-Rank Afterstate, and Full-Rank Hybrid heads.
- [ ] Finishes full run in $< 15$ minutes on CPU with deterministic seeds.

**Verification:**
- [ ] Tests pass: `uv run pytest tests/ -q -n 8`
- [ ] Script runs cleanly: `uv run --group train python tools/verify_theory_synthetic.py --out artifacts/paper/e1_synthetic`

**Dependencies:** Task 1
**Files likely touched:**
- `tools/verify_theory_synthetic.py`
- `tests/test_verify_theory_synthetic.py`
**Estimated scope:** Small (2 files)

---

### Checkpoint: After Tasks 1–2 (Theory & Synthetic Foundation)
- [ ] Proofs in `docs/paper/theory.md` verified against synthetic numerical curves
- [ ] `uv run pytest -q -n 8` passes with 0 regressions
- [ ] Review theoretical framing and venue choice (Track A vs. Track B) with author before launching GPU runs

---

### Phase 2: Minimal Ablation Hooks & Reproducibility Harness

#### Task 3: Add `--actcond-no-direct` Ablation Hook & Paper Experiment Runner
**Description:** `train.py` already supports `--arch actcond`, `--mask-inert-suit`, `--belief-aux-coef`, `--league-pfsp`, `--rnad-coef`, and `--oracle-critic`. Add the one missing 5-line ablation flag `--actcond-no-direct` (disabling `ActionConditionedHead.direct_head` to isolate low-rank afterstate FiLM vs. full-rank residual for Theorem 2.2) plus a reproducible driver script `tools/run_paper_ablations.py` that logs exact git SHA, `rules_id`, parameter counts, and wall-clock sps.

**Acceptance criteria:**
- [ ] `--actcond-no-direct` defaults to `False` (bit-exact backward compatibility with existing `actcond` checkpoints and `.npz` export).
- [ ] Parameter-matched `--hidden-size` computed and asserted for `A1_no_actcond` (`deep_lnres`) vs. `F1_full` (`actcond` at `h=512`).
- [ ] `tools/run_paper_ablations.py --dry-run` prints the complete pre-registered command manifest for E2.

**Verification:**
- [ ] Tests pass: `uv run pytest tests/test_networks.py tests/test_train.py -q`
- [ ] Dry-run succeeds: `uv run --group train python tools/run_paper_ablations.py --dry-run`

**Dependencies:** Task 1
**Files likely touched:**
- `src/seven523/networks.py`
- `src/seven523/train.py`
- `tests/test_networks.py`
- `tools/run_paper_ablations.py`
**Estimated scope:** Medium (4 files)

---

### Phase 3: Core RL Scaling & Ablation Matrix (E2)

#### Task 4: Execute Multi-Seed `F1` Leave-One-Out Ablation Runs (`F1_full`, `A1`–`A5`)
**Description:** Run 3 training seeds (`1, 2, 3`) for each of the 6 core arms (`F1_full`, `A1_no_actcond`, `A2_no_direct`, `A3_no_suitmask`, `A4_no_belief`, `A5_no_pfsp`) at 20M steps, plus seeds `2, 3` of `F1_full` and `A1_no_actcond` at 40M steps (complementing existing `seed=1` 40M). Save checkpoints, `metrics.csv` (entropy, clipfrac, explained variance, sps), and 10M-step snapshots.

**Acceptance criteria:**
- [ ] All runs complete with 0 NaNs under `RULES_REVISION = 3` and `OBS_VERSION = 5`.
- [ ] Every arm evaluated against `F1_full` (seed-matched and cross-seed) on $\ge 1{,}200$ paired seat-swapped deals (`3 deal seeds × 400 pairs`) via `tools/head_to_head.py`, aggregated via `duel.combine_duel_seeds`.
- [ ] Mechanism telemetry (inert clip fraction, template vs. suit entropy, critic EV, rare-combo play rate) extracted into `artifacts/paper/e2_ablations.json`.

**Verification:**
- [ ] H2H aggregation script reproduces exact `mean`, `z-CI`, `t-CI`, `bootstrap_SE`, and `between_seed_sd`.
- [ ] All checkpoints pass `7g523-eval --episodes 200` with `illegal_action_rate == 0.0`.

**Dependencies:** Task 3
**Files likely touched:**
- `tools/run_paper_ablations.py`
- `docs/experiments/paper-e2-ablations.md`
**Estimated scope:** Small (2 tracked files + gitignored `runs/` & `artifacts/` outputs)

---

#### Task 5: Execute External/Game-Theoretic Baselines (`B1_rnad`, `B2_oracle_critic`, and optional `B3_dmc`)
**Description:** Run 3 seeds of `B1_rnad` (`--rnad-coef 0.02`, magnetic mirror descent / R-NaD regularization) and `B2_oracle_critic` (`--oracle-critic`, asymmetric CTDE baseline), and optionally implement a compact DouZero-style Deep Monte-Carlo baseline (`tools/train_dmc_baseline.py`) on `fastenv.py` at matched 20M/40M frames so the paper compares against non-vanilla-PPO card-game paradigms.

**Acceptance criteria:**
- [ ] 3 seeds each of `B1_rnad` and `B2_oracle_critic` trained and evaluated in 1,200-deal paired H2H against `F1_full` and `A1_no_actcond`.
- [ ] If `B3_dmc` is included: verified 0 illegal actions and evaluated on the same 1,200-deal paired H2H bank.
- [ ] Results appended to `docs/experiments/paper-e2-ablations.md`.

**Verification:**
- [ ] Tests pass: `uv run pytest -q -n 8`
- [ ] H2H JSON artifacts pass deal-pairing and `rules_id == "2e36dbea44893696"` checks.

**Dependencies:** Task 3
**Files likely touched:**
- `tools/train_dmc_baseline.py` (if `B3_dmc` selected)
- `docs/experiments/paper-e2-ablations.md`
**Estimated scope:** Small–Medium (1–2 files)

---

### Checkpoint: After Tasks 3–5 (Core RL Empirical Table Complete)
- [ ] Multi-seed `F1` vs. flat baseline and leave-one-out attribution CIs finalized
- [ ] Mechanism metrics confirm Theorem 1 (clipfrac/variance drop) and Theorem 2 (rare-combo & afterstate transfer)
- [ ] Decide whether any arm needs $k=5$ seed extension if between-seed SD exceeds 12 Elo

---

### Phase 4: Search Scaling & Phase-Transition Audit (E3)

#### Task 6: Run Search Scaling Law, Horizon/CRN Ablations, and 500-State Exact Endgame Audit
**Description:** Write and execute `tools/run_paper_search_study.py` to measure: (1) search gain $\Delta\text{Elo}_{\text{search}}$ across 5 base policies (`lvl1`, `lvl3`, `lvl4`, `bres221_9M`, `F1_actcond_h512_40m`) at **1,600 paired deals each**; (2) horizon sweep $H \in \{0,1,3,5,7,\infty\}$, CRN vs. independent worlds, and `mcts` vs. `rollout` on `bres221_9M` and `F1`; and (3) exact $\alpha$-$\beta$ minimax regret audit across 500 i.i.d. `draw_count == 0` states sampled from self-play and human traces.

**Acceptance criteria:**
- [ ] `search_F1` vs. `F1` reaches $\ge 1{,}600$ paired deals (SE $\lesssim 3.5$ logistic Elo, resolving the current 300-deal CI).
- [ ] Empirical pairwise variance ratio $\operatorname{Var}(\hat{\Delta}_{\text{indep}}) / \operatorname{Var}(\hat{\Delta}_{\text{CRN}})$ measured and compared against Theorem 3.2's $1 / (1 - \rho)$ formula.
- [ ] 500-state empty-draw audit reports exact solve rate (target 100%), median/p99 solve latency, and exact score-point regret distribution for Raw Policy, Truncated Rollout (`endgame=0`), Full Rollout, and Exact Minimax (`endgame=1`).

**Verification:**
- [ ] Script completes cleanly and writes `docs/experiments/paper-e3-search.md`.
- [ ] Every sampled `draw_count == 0` state verified bit-exact between `_fastmcts.c` minimax and Python `Game.step`.

**Dependencies:** Task 4
**Files likely touched:**
- `tools/run_paper_search_study.py`
- `docs/experiments/paper-e3-search.md`
**Estimated scope:** Small (2 files)

---

### Phase 5: Generalization Beyond 2-Player `7g523` (E4)

#### Task 7: Run 3-Player `7g523` Boundary-Condition Experiment (and/or External RLCard Task)
**Description:** Validate that Theorem 1 (`--mask-inert-suit`) and Theorem 2 (`--arch actcond`) generalize beyond the 2-player perfect-information-endgame setting by running a 3-seed comparison (`actcond + mask_inert_suit` vs. parameter-matched `deep_lnres` without suit masking) in **3-player `7g523`** (`--num-players 3`, where `OBS_DIM = 182` and $|D_t|=0$ still leaves hidden opponent splits!). Verify whether `ActCondTrunk` / `ActionConditionedHead` indexing (`obs[:, -55:-1]` and `obs[:, 80:81]`) is parameterized by `num_players` first, fixing any hardcoded 2-player offset if present.

**Acceptance criteria:**
- [ ] `ActCondTrunk` and `ActionConditionedHead` verified (and unit-tested) for arbitrary `num_players >= 2` using segment offsets from `env.py` rather than 2-player-only indices.
- [ ] 3 seeds × 2 arms trained in 3-player mode and evaluated with seat-rotated 3-player CRN deals (`fit_mle` supports $N$ seats natively).
- [ ] Results documented in `docs/experiments/paper-e4-generalization.md`.

**Verification:**
- [ ] Tests pass: `uv run pytest tests/test_networks.py tests/test_env.py -q`
- [ ] 3-player evaluation runs with `illegal_action_rate == 0.0`.

**Dependencies:** Task 3
**Files likely touched:**
- `src/seven523/networks.py` (if `ActCondTrunk` segment indices need `num_players`-aware slicing)
- `tests/test_networks.py`
- `docs/experiments/paper-e4-generalization.md`
**Estimated scope:** Medium (3 files)

---

#### Task 8 (Optional / Track B): Re-Anchor 10-Game Placement Study on Active `revision 3` Ladder
**Description:** Re-run the LOLO vs. grouped-CV trajectory-prior evaluation (S1 vs. S2 vs. S3 vs. outcome-only CRLB) strictly on the active `revision 3` 8-level manifest ladder (`random` through `search_F1`), and summarize any opt-in real human sessions from `traces/web` or `traces/sessions` if available.

**Acceptance criteria:**
- [ ] All placement RMSE, CI coverage, and $m_{\text{eff}}$ numbers regenerated on `rules_id = 2e36dbea44893696` (zero mixing with retired `revision 1/2` numbers).
- [ ] Empirical RMSE curve for $n = 1 \dots 20$ overlaid directly against Theorem 4's outcome-only Cramér–Rao Lower Bound.

**Verification:**
- [ ] Tests pass: `uv run pytest tests/test_prior.py tests/test_placement.py -q`

**Dependencies:** Task 4, Task 6
**Files likely touched:**
- `docs/experiments/paper-e5-placement.md`
**Estimated scope:** Small (1–2 files)

---

### Checkpoint: After Tasks 6–8 (All Empirical Evidence Locked)
- [ ] All tables in E1–E4 (and optional E5) use `revision 3` (`rules_id = 2e36dbea44893696`) exclusively
- [ ] Joint anchored probit-MLE calibration table refit cleanly across all paper models with 0 separation warnings

---

### Phase 6: Reproducibility Release & Manuscript Drafting

#### Task 9: Synchronize Repository Documentation & One-Command Paper Reproduction Suite
**Description:** Update `README.md` (adding an academic English overview, architecture summary, C99 throughput table, and citation block) and `docs/experiments/README.md` (adding Oct–Dec `F1`, `_fastcore.c`, and `_fastmcts.c` entries), and add `tools/make_paper_figures.py` generating all publication PDFs/LaTeX tables directly from `artifacts/paper/`.

**Acceptance criteria:**
- [ ] `tools/make_paper_figures.py` deterministically regenerates every table and figure from committed JSON/CSV summaries.
- [ ] `README.md` documents exact hardware benchmarks, rules contract, and reproduction commands in clean academic prose.
- [ ] Full test suite passes (`uv run pytest -q -n 8`).

**Verification:**
- [ ] `uv run pytest -q -n 8`
- [ ] `uv run python tools/make_paper_figures.py --check`

**Dependencies:** Tasks 2, 4, 5, 6, 7
**Files likely touched:**
- `README.md`
- `docs/experiments/README.md`
- `tools/make_paper_figures.py`
**Estimated scope:** Medium (3 files)

---

#### Task 10: Write Complete LaTeX Paper Manuscript (`paper/main.tex`)
**Description:** Draft the complete LaTeX manuscript (`paper/main.tex`, `paper/references.bib`, `paper/appendix.tex`) in the chosen venue template (TMLR or RLC/NeurIPS), integrating Theorems 1–3 (and 4 if Track B), proof appendices, negative-result taxonomy table, multi-seed ablation tables, search scaling plots, and reproducibility checklist.

**Acceptance criteria:**
- [ ] Every empirical claim in `paper/main.tex` traces to a `revision 3` artifact with paired deal-clustered CIs.
- [ ] Full mathematical proofs in `paper/appendix.tex` match main-text theorem statements symbol-for-symbol.
- [ ] Compiles cleanly via `pdflatex`/`latexmk` with zero undefined references or overfull table warnings.

**Verification:**
- [ ] LaTeX build succeeds cleanly (`latexmk -pdf paper/main.tex` if TeX toolchain is installed, plus automated citation/label check).
- [ ] Self-audit against venue checklist (seed counts, error bars, compute budget reported, limitations section explicit).

**Dependencies:** Tasks 1, 9
**Files likely touched:**
- `paper/main.tex`
- `paper/appendix.tex`
- `paper/references.bib`
**Estimated scope:** Medium (3 files)

---

## 6. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| **Reviewers dismiss `7g523` as a custom house-rule domain** | High | Anchor the paper on general RL/game-theory theorems (Inert Sub-Action PPO + Afterstate Sufficiency + DSIIG Phase-Transition Search) and include **E1 (synthetic `MultiDiscrete` benchmark)** + **E4 (3-player `7g523` where $|D_t|=0$ does *not* collapse to perfect info, or an RLCard domain)**. |
| **`ActCondTrunk` has hardcoded 2-player slice indices (`x[:, -55:-1]`, `x[:, 80:81]`)** | Med | Inspected in `src/seven523/networks.py:609-614` & `673`: `x[:, 80:81]` (`draw`) and `x[:, -55:-1]` (`unseen`) happen to be invariant across `num_players` in `v5` (`draw` sits after `54+15+4+6+1 = 80`, `unseen` sits right before `last_player` at `-55:-1`!), **verify via unit test in Task 7** before running 3-player training. |
| **One single component (e.g., PFSP league or `actcond` alone) accounts for 95% of `F1`'s gain, while another is near-zero** | Med | Because the experiment matrix E2 is pre-registered as a clean leave-one-out study, *any* outcome is publishable: if `actcond` + `mask_inert_suit` dominate and `belief_aux` is small, report that honestly—it sharpens the paper rather than hurting it, and E1 still proves each mechanism's exact regime. |
| **`search_F1` vs. `F1` remains small (+6 to +15 Elo) at 1,600 deals** | Low | That **supports** Theorem 3.3 (diminishing search improvement $\le \delta_{\text{pol}}(\pi_\theta)$ as policy scales from `lvl1` $\to$ `bres221` $\to$ `F1`), while the 500-state exact endgame audit still demonstrates strict deterministic regret elimination when $|D_t|=0$. |
| **Mixing historical `revision 1/2` numbers with `revision 3` numbers** | High | Enforce strict provenance check: main empirical tables report `revision 3` (`rules_id = 2e36dbea44893696`) exclusively; earlier waves are summarized in a clearly labeled historical motivation / diagnostic table. |

---

## 7. Open Decisions for Author

1. **Venue Track (§1):** Do you prefer **Track A** (9-page ML/RL conference like **RLC / NeurIPS / AAAI** focusing on Theorems 1–3, spinning Human Placement Theorem 4 into a separate short paper) or **Track B** (**TMLR / IEEE ToG** ~18-page unified paper covering all 4 theorems)?
2. **External Baseline / Second Domain (§4.2 & §4.4):** Are 3-player `7g523` + synthetic `MultiDiscrete` + `R-NaD` / `Oracle-Critic` sufficient for your target venue, or would you also like us to add a compact DouZero-style DMC baseline and/or an RLCard external game (e.g., DouDizhu / Gin Rummy)?
3. **Human Study (§4.5):** Do you want to include a small real-human evaluation (e.g., 10–15 volunteers playing 10 games via your standalone desktop/web build), or keep the paper purely computational + theoretical?
