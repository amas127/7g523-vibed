# Theoretical Foundations & Formal Proofs

> **Document role:** LaTeX-ready mathematical definitions, theorems, and complete proofs for the `7g523` publication ([publication-plan.md](../publication-plan.md)).
> **Code alignment:** Every assumption, operator, and objective below is cross-checked directly against `src/seven523/networks.py`, `src/seven523/ppo.py`, `src/seven523/mcts.py`, `src/seven523/_fastmcts.c`, `src/seven523/mle.py`, and `src/seven523/prior.py`.

---

## 0. Unified Notation

| Symbol | Meaning | Code Reference |
|---|---|---|
| $\mathcal{M} = (\mathcal{S}, \mathcal{O}, \mathcal{A}, P, R, \gamma)$ | Finite-horizon POMDP / extensive-form game with discount $\gamma \in (0, 1]$ | `game.py`, `env.py` |
| $\mathcal{A} = \mathcal{A}_0 \times \mathcal{A}_1$ | Factorized action space: primary template $a_0 \in \mathcal{A}_0$ ($|\mathcal{A}_0|=134$) and secondary modifier $a_1 \in \mathcal{A}_1$ ($|\mathcal{A}_1|=4$ suits) | `actions.py` (`nvec_for`) |
| $\mathcal{L}(o) \subseteq \mathcal{A}_0$ | State-dependent legal primary-action set (`view.mask`) | `actions.py:action_mask` |
| $\mathcal{I}(o, a_0) \in \{0, 1\}$ | Observable secondary-head relevance indicator (`suit_active`: non-bomb/non-PASS/non-joker and $\ge 2$ held suits of `top_rank(a_0)`) | `networks.py:1353-1361` |
| $p_{\text{active}}(o) := \sum_{a_0 \in \mathcal{L}(o)} \pi_{\theta,0}(a_0 \mid o)\,\mathcal{I}(o, a_0)$ | Probability under $\pi_{\theta,0}$ that the secondary head is active at observation $o$ | — |
| $o = (H_{\text{own}}, o_{\text{pub}})$ | Player observation (`OBS_VERSION = 5`, 161-d for $n=2$), partitioning private hand $H_{\text{own}}$ and public info $o_{\text{pub}}$ (including unseen set $U_t$ and draw count $|D_t|$) | `env.py:_SEGMENTS` |
| $z_t = (H_{\text{opp},t}, D_t)$ | Hidden state (opponent hand + draw pile, 110-d training-only `oracle_obs`) | `_fastcore.c`, `networks.py:730-788` |
| $\psi(o, a_0)$ | Deterministic post-play local afterstate features (residual hand counts, `empties_hand`, `triggers_dig`, residual points, broken pairs/bombs) | `networks.py:670-714` |
| $\xi(a_0)$ | Static public combo attributes (kind, family, size, top rank, natural span) | `networks.py:655-658` |
| $\tau_{\text{empty}} := \inf\{t : |D_t| = 0\}$ | Stopping time when the draw stock empties | `mcts.py:909` |

---

## 1. Theorem 1: Quotient-MDP Policy Optimization under State-Dependent Inert Sub-Actions

### 1.1 Setting and Quotient Equivalence

**Definition 1.1 (State-Conditionally Inert Factorized Action Space).**
Consider a POMDP $\mathcal{M}$ with factorized action space $\mathcal{A} = \mathcal{A}_0 \times \mathcal{A}_1$ and factorized stochastic policy
$$\pi_\theta(a_0, a_1 \mid o) = \pi_{\theta,0}(a_0 \mid o)\,\pi_{\theta,1}(a_1 \mid o),$$
where $\pi_{\theta,0}$ is masked to $\mathcal{L}(o) \subseteq \mathcal{A}_0$ and both heads share trunk parameters $\theta_{\text{trunk}} \subseteq \theta = (\theta_{\text{trunk}}, \theta_0, \theta_1)$. Suppose there is an observable relevance indicator $\mathcal{I}: \mathcal{O} \times \mathcal{A}_0 \to \{0, 1\}$ such that whenever $\mathcal{I}(o, a_0) = 0$, the environment kernel and reward are invariant to $a_1$:
$$P(\cdot \mid s, a_0, a_1) = P(\cdot \mid s, a_0, a_1'), \qquad R(s, a_0, a_1) = R(s, a_0, a_1') \qquad \forall a_1, a_1' \in \mathcal{A}_1.$$
Equivalently, $\mathcal{I}$ defines a state-dependent equivalence relation $(a_0, a_1) \sim_o (a_0, a_1') \iff \mathcal{I}(o, a_0) = 0$ (or $a_1 = a_1'$), inducing the **quotient action space** $\tilde{\mathcal{A}}(o) := \mathcal{A} / \!\sim_o$. Consequently, for every policy $\pi$, the action-value function satisfies $Q^\pi(o, a_0, a_1) = Q^\pi(o, a_0)$ whenever $\mathcal{I}(o, a_0) = 0$.

Define the **inert-masked log-probability** (`networks.py:1362-1364`):
$$\ell_\theta^{\text{mask}}(a_0, a_1 \mid o) := \log \pi_{\theta,0}(a_0 \mid o) + \mathcal{I}(o, a_0)\,\log \pi_{\theta,1}(a_1 \mid o),$$
contrasted with the **naive factorized log-probability** $\ell_\theta^{\text{naive}}(a_0, a_1 \mid o) := \log \pi_{\theta,0}(a_0 \mid o) + \log \pi_{\theta,1}(a_1 \mid o)$.

### 1.2 Statement of Theorem 1

**Theorem 1 (Inert Sub-Action Pollution & Quotient-MDP Masking).**
*Under Definition 1.1, let $A^\pi(o, a_0, a_1) := Q^\pi(o, a_0, a_1) - b(o)$ for any $o$-measurable baseline $b(o)$, and let $\hat{g}^{\text{naive}} := A^\pi \nabla_\theta \ell_\theta^{\text{naive}}$ and $\hat{g}^{\text{mask}} := A^\pi \nabla_\theta \ell_\theta^{\text{mask}}$ denote the single-step score-function policy gradient estimators evaluated at $(o, a_0, a_1) \sim d^\pi \times \pi_\theta$. Then:*

1. **(Unbiasedness & Strict Covariance Dominance):** Both estimators are unbiased for $\nabla_\theta J(\pi_\theta)$, and their covariance matrices satisfy the Loewner-order identity
   $$\operatorname{Cov}(\hat{g}^{\text{naive}}) - \operatorname{Cov}(\hat{g}^{\text{mask}}) = \mathbb{E}_{o \sim d^\pi,\, a_0 \sim \pi_{\theta,0}}\!\Big[(1 - \mathcal{I}(o, a_0))\, A^\pi(o, a_0)^2 \, \mathcal{F}_{\theta,1}(o)\Big] \succeq 0,$$
   where $\mathcal{F}_{\theta,1}(o) := \operatorname{Cov}_{a_1 \sim \pi_{\theta,1}(\cdot \mid o)}\!\big(\nabla_\theta \log \pi_{\theta,1}(a_1 \mid o)\big) = \mathbb{E}_{a_1}[\nabla_\theta \log \pi_{\theta,1}\,\nabla_\theta \log \pi_{\theta,1}^\top]$ is the Fisher information matrix of head 1 w.r.t. $\theta$. In particular, whenever $\mathbb{P}(\mathcal{I}=0) > 0$ (`~0.785` measured across all 24 E2 runs in `7g523`), $A^\pi \not\equiv 0$ on inert pairs, and $\pi_{\theta,1}$ is non-degenerate, $\operatorname{Tr}\operatorname{Cov}(\hat{g}^{\text{naive}}) > \operatorname{Tr}\operatorname{Cov}(\hat{g}^{\text{mask}})$.

2. **(Elimination of Spurious Multi-Epoch PPO Clipping):** Let $r_t^{\text{naive}}(\theta) = \exp(\ell_\theta^{\text{naive}} - \ell_{\theta_{\text{old}}}^{\text{naive}}) = r_{t,0}(\theta)\,r_{t,1}(\theta)$ and $r_t^{\text{mask}}(\theta) = \exp(\ell_\theta^{\text{mask}} - \ell_{\theta_{\text{old}}}^{\text{mask}}) = r_{t,0}(\theta)\,r_{t,1}(\theta)^{\mathcal{I}_t}$. Whenever $\mathcal{I}(o_t, a_{t,0}) = 0$:
   - $r_t^{\text{mask}}(\theta) \equiv r_{t,0}(\theta)$, so the clipped PPO surrogate $\min(r_t^{\text{mask}} A_t,\, \operatorname{clip}(r_t^{\text{mask}}, 1-\epsilon, 1+\epsilon) A_t)$ depends solely on $\pi_{\theta,0}$;
   - Under $r_t^{\text{naive}}(\theta)$, even if $\pi_{\theta,0} \equiv \pi_{\theta_{\text{old}},0}$ (so $r_{t,0}(\theta) = 1$ and the environment transition distribution is unchanged), any perturbation with $|r_{t,1}(\theta) - 1| > \epsilon$ triggers spurious clipping and biases the expected multi-epoch objective whenever $A_t \neq 0$, because $\mathbb{E}_{a_1}[\operatorname{clip}(r_{t,0} r_{t,1}, 1-\epsilon, 1+\epsilon)] \neq \operatorname{clip}(r_{t,0}, 1-\epsilon, 1+\epsilon)$ in general (by Jensen's inequality / concavity of $\min(\cdot, 1+\epsilon)$).

3. **(Entropy Regularization without Combinatorial Multiplicity Bias or Inert Trunk Pollution):** Consider three entropy regularizers weighted by $\alpha > 0$:
   - *(i) Quotient / Flattened entropy* $H_{\text{quot}}(\pi_\theta(\cdot \mid o)) := H(\pi_{\theta,0}(\cdot \mid o)) + \sum_{a_0 \in \mathcal{L}(o)} \pi_{\theta,0}(a_0 \mid o)\,\mathcal{I}(o, a_0)\,H(\pi_{\theta,1}(\cdot \mid o))$. Differentiating w.r.t. primary logits $z_0$ adds an implicit advantage bias $+\alpha \mathcal{I}(o, a_0) H(\pi_{\theta,1}(\cdot \mid o))$ to every active template ($\mathcal{I}=1$) relative to inert templates ($\mathcal{I}=0$), shifting the unconstrained optimal policy ratio by $\frac{\pi_0^*(a_0)}{\pi_0^*(a_0')} = \exp\!\big(\frac{Q(a_0)-Q(a_0')}{\alpha} + (\mathcal{I}(a_0) - \mathcal{I}(a_0')) H(\pi_1)\big)$.
   - *(ii) Naive factorized entropy* $H_{\text{naive}}(\pi_\theta(\cdot \mid o)) := H(\pi_{\theta,0}) + H(\pi_{\theta,1})$ has zero multiplicity bias on $z_0$, but contributes full gradient $\alpha \nabla_{\theta_{\text{trunk}}} H(\pi_{\theta,1}(\cdot \mid o))$ to the shared trunk even on states where $p_{\text{active}}(o) = 0$.
   - *(iii) Sampled inert-masked entropy* (`networks.py:1365-1367`):
     $$\widehat{H}^{\text{mask}}(o, a_0; \theta) := H(\pi_{\theta,0}(\cdot \mid o)) + \operatorname{sg}\!\big(\mathcal{I}(o, a_0)\big)\,H(\pi_{\theta,1}(\cdot \mid o)),$$
     where $\operatorname{sg}(\cdot)$ denotes stop-gradient (satisfied automatically because $\mathcal{I}(o, a_0)$ is a binary indicator of sampled integer $a_0$). Its expected gradient satisfies
     $$\mathbb{E}_{a_0 \sim \pi_{\theta,0}}\!\left[\nabla_\theta \widehat{H}^{\text{mask}}(o, a_0; \theta)\right] = \nabla_\theta H(\pi_{\theta,0}(\cdot \mid o)) + p_{\text{active}}(o)\,\nabla_\theta H(\pi_{\theta,1}(\cdot \mid o)),$$
     which **simultaneously** has zero multiplicity bias on primary logits $z_0$ and vanishes on $\pi_{\theta,1}$ whenever $p_{\text{active}}(o) = 0$.

### 1.3 Proof of Theorem 1

*Proof.*

**Part 1 (Unbiasedness & Covariance Dominance).**
Write $\hat{g}^{\text{naive}} = \hat{g}^{\text{mask}} + \xi$, where the residual noise vector is
$$\xi := (1 - \mathcal{I}(o, a_0))\, A^\pi(o, a_0)\, \nabla_\theta \log \pi_{\theta,1}(a_1 \mid o).$$
Here we used $A^\pi(o, a_0, a_1) = Q^\pi(o, a_0) - b(o) =: A^\pi(o, a_0)$ whenever $\mathcal{I}(o, a_0) = 0$. Conditioning on $(o, a_0)$, the scalar factor $(1 - \mathcal{I}(o, a_0)) A^\pi(o, a_0)$ is deterministic, while $a_1 \sim \pi_{\theta,1}(\cdot \mid o)$ is independent of $a_0$ given $o$ by factorization. By the standard score-function identity (assuming differentiation under the sum over finite $\mathcal{A}_1$),
$$\mathbb{E}_{a_1 \sim \pi_{\theta,1}}[\nabla_\theta \log \pi_{\theta,1}(a_1 \mid o) \mid o, a_0] = \sum_{a_1 \in \mathcal{A}_1} \nabla_\theta \pi_{\theta,1}(a_1 \mid o) = \nabla_\theta 1 = 0.$$
Hence $\mathbb{E}[\xi \mid o, a_0] = 0$, which immediately implies $\mathbb{E}[\hat{g}^{\text{naive}}] = \mathbb{E}[\hat{g}^{\text{mask}}] = \nabla_\theta J(\pi_\theta)$ (unbiasedness).

Next, observe that on the event $\mathcal{I}(o, a_0) = 1$, $\xi = 0$ identically; on the event $\mathcal{I}(o, a_0) = 0$, $\hat{g}^{\text{mask}} = A^\pi(o, a_0) \nabla_\theta \log \pi_{\theta,0}(a_0 \mid o)$ is $(o, a_0)$-measurable (does not depend on $a_1$). Therefore, for every $(o, a_0)$,
$$\mathbb{E}[\hat{g}^{\text{mask}} \xi^\top \mid o, a_0] = \hat{g}^{\text{mask}}\,\mathbb{E}[\xi^\top \mid o, a_0] = 0,$$
and similarly $\mathbb{E}[\xi (\hat{g}^{\text{mask}})^\top] = 0$. Since $\mathbb{E}[\xi] = 0$, the covariance decomposes orthogonally:
$$\operatorname{Cov}(\hat{g}^{\text{naive}}) = \operatorname{Cov}(\hat{g}^{\text{mask}} + \xi) = \operatorname{Cov}(\hat{g}^{\text{mask}}) + \operatorname{Cov}(\xi) = \operatorname{Cov}(\hat{g}^{\text{mask}}) + \mathbb{E}[\xi \xi^\top].$$
Taking conditional expectation over $a_1 \mid (o, a_0)$ inside $\mathbb{E}[\xi \xi^\top]$ yields
$$\mathbb{E}[\xi \xi^\top] = \mathbb{E}_{o, a_0}\!\left[(1 - \mathcal{I}(o, a_0))\, A^\pi(o, a_0)^2 \, \mathbb{E}_{a_1 \sim \pi_{\theta,1}}\!\big[\nabla_\theta \log \pi_{\theta,1}(a_1 \mid o)\,\nabla_\theta \log \pi_{\theta,1}(a_1 \mid o)^\top\big]\right].$$
Because $\mathbb{E}_{a_1}[\nabla_\theta \log \pi_{\theta,1}] = 0$, the inner expectation equals $\mathcal{F}_{\theta,1}(o) = \operatorname{Cov}_{a_1}(\nabla_\theta \log \pi_{\theta,1}(a_1 \mid o)) \succeq 0$. Taking traces gives
$$\operatorname{Tr}\operatorname{Cov}(\hat{g}^{\text{naive}}) - \operatorname{Tr}\operatorname{Cov}(\hat{g}^{\text{mask}}) = \mathbb{E}_{o, a_0}\!\left[(1 - \mathcal{I}(o, a_0))\, A^\pi(o, a_0)^2 \, \operatorname{Tr}\mathcal{F}_{\theta,1}(o)\right] \ge 0,$$
with strict inequality whenever the integrand is positive on a set of positive probability.

**Part 2 (Multi-Epoch PPO Clipping Bias).**
When $\mathcal{I}(o_t, a_{t,0}) = 0$, $\ell_\theta^{\text{mask}} - \ell_{\theta_{\text{old}}}^{\text{mask}} = \log \frac{\pi_{\theta,0}(a_{t,0}\mid o_t)}{\pi_{\theta_{\text{old}},0}(a_{t,0}\mid o_t)} = \log r_{t,0}(\theta)$, so $r_t^{\text{mask}}(\theta) = r_{t,0}(\theta)$ identically. For the naive ratio $r_t^{\text{naive}}(\theta) = r_{t,0}(\theta) r_{t,1}(\theta)$, fix $(o_t, a_{t,0})$ with $\mathcal{I}_t = 0$ and $A_t > 0$. The function $g_+(r) := \min(r, 1+\epsilon)$ is concave in $r$, and $\mathbb{E}_{a_1 \sim \pi_{\theta_{\text{old}},1}}[r_{t,1}(\theta)] = \sum_{a_1} \pi_{\theta,1}(a_1 \mid o_t) = 1$. By Jensen's inequality,
$$\mathbb{E}_{a_1 \sim \pi_{\theta_{\text{old}},1}}\!\big[A_t \min(r_{t,0} r_{t,1}, 1+\epsilon)\big] \le A_t \min(r_{t,0}, 1+\epsilon),$$
with strict inequality whenever $r_{t,0} r_{t,1}$ takes values on both sides of $1+\epsilon$ with positive probability (even at $r_{t,0} = 1$ whenever $\max_{a_1} r_{t,1} > 1+\epsilon$). Symmetrically for $A_t < 0$, $\min(r A_t, \operatorname{clip}(r) A_t) = A_t \max(r, 1-\epsilon)$, and convexity of $\max(\cdot, 1-\epsilon)$ yields a strict downward bias on the surrogate objective whenever $\min_{a_1} r_{t,1} < 1-\epsilon$. In both cases, inert head drift clips valid primary-head gradients and introduces a non-zero surrogate bias.

**Part 3 (Entropy Regularization).**
By the chain rule of Shannon entropy on the quotient space $\tilde{\mathcal{A}}(o)$, the probability of a quotient element is $\pi_{\theta,0}(a_0 \mid o)$ if $\mathcal{I}(o, a_0) = 0$ and $\pi_{\theta,0}(a_0 \mid o)\pi_{\theta,1}(a_1 \mid o)$ if $\mathcal{I}(o, a_0) = 1$, yielding
$$H_{\text{quot}}(\pi_\theta(\cdot \mid o)) = -\sum_{\mathcal{I}=0} \pi_0 \log \pi_0 - \sum_{\mathcal{I}=1} \sum_{a_1} \pi_0 \pi_1 (\log \pi_0 + \log \pi_1) = H(\pi_{\theta,0}) + \sum_{a_0 \in \mathcal{L}(o)} \pi_{\theta,0}(a_0 \mid o)\,\mathcal{I}(o, a_0)\,H(\pi_{\theta,1}).$$
Consider maximizing the entropy-regularized single-step objective $J_{\text{quot}}(\pi_0) := \sum_{a_0 \in \mathcal{L}(o)} \pi_0(a_0) Q(o, a_0) + \alpha H_{\text{quot}}(\pi_0, \pi_1)$ over $\pi_0 \in \Delta(\mathcal{L}(o))$ for fixed $\pi_1$:
$$J_{\text{quot}}(\pi_0) = \sum_{a_0 \in \mathcal{L}(o)} \pi_0(a_0)\Big[Q(o, a_0) + \alpha \mathcal{I}(o, a_0) H(\pi_1)\Big] + \alpha H(\pi_0).$$
By standard Gibbs variational optimality, the unique maximizer is $\pi_0^*(a_0) \propto \exp\!\big((Q(o, a_0) + \alpha \mathcal{I}(o, a_0) H(\pi_1)) / \alpha\big)$, establishing the $+\alpha \mathcal{I}(o, a_0) H(\pi_1)$ multiplicity bonus on active templates. By contrast, for $\widehat{H}^{\text{mask}}(o, a_0; \theta) = H(\pi_{\theta,0}(\cdot \mid o)) + \operatorname{sg}(\mathcal{I}(o, a_0)) H(\pi_{\theta,1}(\cdot \mid o))$, the derivative w.r.t. $\theta$ treats $\mathcal{I}(o, a_0)$ as constant:
$$\nabla_\theta \widehat{H}^{\text{mask}}(o, a_0; \theta) = \nabla_\theta H(\pi_{\theta,0}(\cdot \mid o)) + \mathcal{I}(o, a_0)\,\nabla_\theta H(\pi_{\theta,1}(\cdot \mid o)).$$
Taking expectation over $a_0 \sim \pi_{\theta,0}(\cdot \mid o)$ gives $\nabla_\theta H(\pi_{\theta,0}) + p_{\text{active}}(o)\,\nabla_\theta H(\pi_{\theta,1})$, whose derivative w.r.t. primary logits $z_0$ is identically $\nabla_{z_0} H(\pi_{\theta,0})$ (zero multiplicity bias), and whose contribution to $\theta_{\text{trunk}}$ via $\pi_{\theta,1}$ scales by $p_{\text{active}}(o)$ and vanishes identically whenever $p_{\text{active}}(o) = 0$. $\blacksquare$

---

## 2. Theorem 2: Exact Afterstate Sufficiency, Full-Rank Action Scoring, and Privileged-Information Variance

### 2.1 Afterstate Sufficiency in Shedding / Trick-Taking Card Games

**Lemma 2.1 (Exact Post-Play Afterstate Sufficiency).**
*Consider a shedding / trick-taking card game (including `7g523`, DouDizhu, Big 2, and Guandan) where an agent observes $o_t = (H_{\text{own},t}, o_{\text{pub},t})$ (with $o_{\text{pub},t}$ recording incumbent combo, scores, hand counts, draw count, revealed cards, and public discard/play history) and plays a legal card combination $c = \operatorname{resolve}(a_0, a_1, H_{\text{own},t})$. Let $H'_{\text{own},t} := H_{\text{own},t} \setminus c$ denote the deterministic post-play residual hand, and let $\xi(c)$ denote the public combo transition summary (combo kind, size, top card key, points played, and empty-hand flag). Then for any fixed opponent policy profile $\pi_{-i}$ measurable w.r.t. opponent observations, the distribution of all future states and returns depends on $(H_{\text{own},t}, c)$ solely through $\big(o_{\text{pub},t},\, \xi(c),\, H'_{\text{own},t}\big)$:*
$$Q^{\pi}(H_{\text{own},t}, o_{\text{pub},t}, c) = \widetilde{Q}^{\pi}\big(o_{\text{pub},t},\, \xi(c),\, H'_{\text{own},t}\big).$$

*Proof.*
Let $s_t = (H_{\text{own},t}, o_{\text{pub},t}, z_t)$ be the full game state, where hidden state $z_t = (H_{\text{opp},t}, D_t)$ partitions the unseen card pool $U_t = \mathcal{D} \setminus (H_{\text{own},t} \cup P_t \cup T_t)$. Upon playing $c \subseteq H_{\text{own},t}$:
1. **Immediate state transition:** The new private hand is $H'_{\text{own},t} = H_{\text{own},t} \setminus c$. The updated public table state $o_{\text{pub},t}^+$ (new incumbent, trick cards/points, scores, draw-pile refill trigger, and instant-dig terminal condition) is a deterministic function of $(o_{\text{pub},t}, \xi(c), |H'_{\text{own},t}|)$ and, if a refill occurs, the top cards of $D_t$.
2. **Unseen-pool preservation:** Observe that $H_{\text{own},t} \cup c = H'_{\text{own},t} \cup c$, and $c$ moves from $H_{\text{own},t}$ into the public trick/played set $T_t^+$. Therefore, the unseen card pool $U_t^+ = \mathcal{D} \setminus (H'_{\text{own},t} \cup P_t^+ \cup T_t^+) = U_t$ is **invariant** to the move (prior to any draw). Thus the conditional posterior $P(z_t \mid H_{\text{own},t}, o_{\text{pub},t})$ equals $P(z_t \mid U_t, o_{\text{pub},t})$, which depends on $(H_{\text{own},t}, c)$ only through $U_t = \mathcal{D} \setminus (H'_{\text{own},t} \cup c \cup P_t \cup T_t)$ — already determined by $(o_{\text{pub},t}, \xi(c), H'_{\text{own},t})$!
3. **Future opponent behavior:** Because $\pi_{-i}$ observes only $o_{\text{pub},t}^+$ and $H_{\text{opp},t}$, future opponent actions depend on $(H_{\text{own},t}, c)$ solely through $o_{\text{pub},t}^+$ and $z_t$.

Hence the entire post-action trajectory distribution—and therefore $Q^\pi(o_t, c)$—factors through $(o_{\text{pub},t}, \xi(c), H'_{\text{own},t})$. Moreover, in `7g523`, because non-top cards in pairs/straights/bombs never affect tie-breaking (`actions.py:resolve`), rank-multiplicity counts $r(H_{\text{own},t}, a_0) = \operatorname{counts}(H_{\text{own},t}) - \operatorname{need}(a_0)$ capture the residual hand up to top-card suit order. $\blacksquare$

---

### 2.2 Full-Rank Expressivity vs. Heavy-Tailed Action Starvation

Consider a combinatorial action space $\mathcal{A}_0$ with $|\mathcal{A}_0| = M$ (`M = 134`), where the visitation probability $p(a) := \mathbb{P}(a \in \mathcal{L}(o), a_t = a)$ is heavy-tailed across $a \in \mathcal{A}_0$. Compare three linear/neural action-scoring families over a trunk representation $\phi(o) \in \mathbb{R}^d$:
1. **Flat head:** $f_{\text{flat}}(o, a) = w_a^\top \phi(o)$, with independent parameter vector $w_a \in \mathbb{R}^d$ per action ($M d$ parameters).
2. **Static low-rank head:** $f_{\text{lr}}(o, a) = u(o)^\top v(a)$, where $u(o) \in \mathbb{R}^{d_a}$ and $v(a) \in \mathbb{R}^{d_a}$ with $d_a < M$.
3. **Hybrid Afterstate FiLM + Full-Rank Residual (`ActionConditionedHead`, `networks.py:716-724`):**
   $$f_{\text{hyb}}(o, a) = \underbrace{w_{\text{score}}^\top \sigma\!\Big(e_\omega(\xi(a), \psi(o, a)) \odot (1 + \gamma(o)) + \beta(o)\Big)}_{f_{\text{after}}(o, a; \omega)} + \underbrace{w_{\text{direct}, a}^\top \phi(o)}_{f_{\text{dir}}(o, a)},$$
   where $e_\omega(\xi(a), \psi(o, a)) \in \mathbb{R}^{d_a}$ is shared across all $M$ actions.

**Proposition 2.2 (Rank Preservation & Rare-Action Excess Risk Decomposition).**
1. *(Expressivity / Rank Bottleneck):* For any batch of $B \ge M$ observations, let $Z \in \mathbb{R}^{B \times M}$ be the logit matrix $Z_{b,a} = f(o_b, a)$. Any static low-rank head $f_{\text{lr}}$ satisfies $\operatorname{rank}(Z_{\text{lr}}) \le d_a < M$, incurring nonzero approximation error $\inf_{u, v} \|Q - Z_{\text{lr}}\|_F^2 = \sum_{k=d_a+1}^M \sigma_k^2(Q)$ whenever the true preference matrix $Q$ has effective rank $> d_a$. In contrast, both $f_{\text{flat}}$ and $f_{\text{hyb}}$ achieve **full rank $M$** (since $W_{\text{direct}} \in \mathbb{R}^{M \times d}$ is unconstrained whenever $d \ge M$).
2. *(Rare-Action Estimation Error under Linearized / Fixed-Feature Regression):* Suppose true action values decompose as $Q^*(o, a) = \langle \theta_{\text{shared}}^*, \Phi_{\text{after}}(o, a) \rangle + \langle w_a^*, \phi(o) \rangle$, where $\Phi_{\text{after}}(o, a) \in \mathbb{R}^{d_a}$ are shared afterstate features and $\|w_a^*\|_2 \le \delta_a$ represents the action-specific residual not explained by afterstate features ($\delta_a \ll \|\theta_{\text{shared}}^*\|_2$ by Lemma 2.1). Given $N$ i.i.d. transitions with noisy returns $y_i = Q^*(o_i, a_i) + \varepsilon_i$ ($\operatorname{Var}(\varepsilon_i) = \sigma^2$) and action count $N_a = \sum_{i=1}^N \mathbb{I}[a_i = a]$:
   - The flat ridge/OLS estimator fits each $a$ separately and has per-action excess MSE $\Theta\!\big(\frac{\sigma^2 d}{N_a}\big)$, which diverges as $p(a) \to 0$ (even if $\delta_a = 0$!).
   - The hybrid estimator fits $\hat{\theta}_{\text{shared}}$ pooled across all $N$ samples and regularizes the residual head $\hat{w}_a$ toward $0$ (matching `layer_init(..., std=0.01)` + weight decay/small step norm), achieving per-action excess MSE:
     $$\mathcal{R}_a(f_{\text{hyb}}) = \mathcal{O}\!\left(\frac{\sigma^2 d_a}{N} + \min\!\left(\delta_a^2,\; \frac{\sigma^2 d}{N_a}\right)\right).$$
     Thus, on rare actions ($N_a \ll N$) where afterstate sufficiency holds ($\delta_a \approx 0$), `ActionConditionedHead` reduces estimation error by a factor of $\approx \frac{N}{N_a} \cdot \frac{d}{d_a} = \frac{1}{p(a)} \cdot \frac{d}{d_a}$ while retaining asymptotic zero-bias expressivity as $N_a \to \infty$.

*Proof sketch.*
(1) Follows directly from the Eckart–Young–Mirsky theorem for $Z_{\text{lr}} = U V^\top$ of rank $\le d_a$, whereas for $f_{\text{hyb}} = Z_{\text{after}} + \Phi W_{\text{direct}}^\top$, given any target residual $R = Q - Z_{\text{after}}$ and linearly independent trunk features $\Phi$ ($d \ge M$), $W_{\text{direct}} = R^\top \Phi (\Phi^\top \Phi)^{-1}$ matches $Q$ exactly, giving full rank $M$.
(2) Under standard fixed-design ridge regression with penalty $\lambda_{\text{dir}}$ on $w_a$, solving the block system shows the shared block $\hat{\theta}_{\text{shared}}$ pools all $N$ observations (variance $\mathcal{O}(\sigma^2 d_a / N)$), while the per-action residual block $\hat{w}_a$ solves a ridge problem on the $N_a$ samples of action $a$ with target norm $\|w_a^*\| \le \delta_a$, whose minimax ridge risk is bounded by $\min(\delta_a^2, \sigma^2 d / N_a)$ (by choosing $\lambda_{\text{dir}} \propto \sigma^2 / \delta_a^2$). Meanwhile, a flat head has no shared block and must estimate the full projection of $Q^*$ per action using only $N_a$ samples, giving standard OLS/ridge variance $\Omega(\sigma^2 d / N_a)$. $\blacksquare$

---

### 2.3 Privileged Information: Actor Oracle Overfitting vs. Auxiliary Belief Supervision

**Proposition 2.3 (Information Sufficiency of Belief Aux vs. Privileged Actor Input).**
*In a POMDP with observation $o_t$ and hidden state $z_t = (H_{\text{opp},t}, D_t)$:*
1. *(Bayes Optimality of Legal Policies):* Among all policies measurable w.r.t. $o_t$, an optimal action satisfies $a^* \in \arg\max_{a \in \mathcal{L}(o_t)} \mathbb{E}_{z_t \sim P(\cdot \mid o_t)}[Q^{\text{full}}(o_t, z_t, a)]$, which depends on $z_t$ **only through the belief posterior** $b(o_t) = P(\cdot \mid o_t)$. Passing $z_t \in \{0,1\}^{d_z}$ directly as an actor input (`D-A oracle-obs`) creates a non-deployable policy class whose input dimension increases by $d_z = 108$, inflating finite-sample estimation variance by $\mathcal{O}(d_z / N)$ (explaining `D-A oracle-obs` $= -13.87$ Elo at 500k steps in `stage0-oracle.md`).
2. *(Proper Scoring Rule Property of `BeliefAuxHead`, `networks.py:762-788`):* The masked binary cross-entropy loss over unseen cards $U_t = \{c : \text{unseen}(o_t)_c = 1\}$ plus hidden-points MSE,
   $$\mathcal{L}_{\text{belief}}(\phi(o_t), z_t) = \frac{1}{|U_t|}\sum_{c \in U_t} \operatorname{BCE}\!\big(\hat{q}_c(\phi(o_t)),\, \mathbb{I}[c \in H_{\text{opp},t}]\big) + \big\|\hat{p}(\phi(o_t)) - p_{\text{hid}}(z_t)\big\|_2^2,$$
   is a **strictly proper scoring rule** on the marginal posterior: its unique population minimizer is $\hat{q}_c^*(o_t) = \mathbb{P}(c \in H_{\text{opp},t} \mid o_t)$ for all $c \in U_t$ and $\hat{p}^*(o_t) = \mathbb{E}[p_{\text{hid}}(z_t) \mid o_t]$. Crucially, masking to $U_t$ prevents trivial zero-loss shortcuts on visible cards ($c \notin U_t$), forcing the shared trunk $\phi(o_t)$ to extract marginal belief statistics while keeping inference-time actor dimension strictly $|o_t|$.
3. *(Asymmetric Oracle Critic Bias Boundary, `train.py:595-605`):* For an asymmetric privileged critic $V_{\text{oracle}}(o_t, z_t)$, the policy-gradient baseline subtraction $\mathbb{E}_{a_t \sim \pi(\cdot \mid o_t)}[\nabla_\theta \log \pi_\theta(a_t \mid o_t)\, V_{\text{oracle}}(o_t, z_t) \mid o_t, z_t] = 0$ is **exact** when returns are Monte Carlo ($\lambda = 1.0$) because $a_t \perp z_t \mid o_t$. However, for TD bootstrapping ($\lambda < 1.0$), the bootstrap target $r_t + \gamma V_{\text{oracle}}(o_{t+1}, z_{t+1})$ depends on hidden realizations $z_{t+1}$ correlated with $(a_t, z_t)$, which preserves unbiasedness for $\mathbb{E}[V_{\text{oracle}}(o_{t+1}, z_{t+1}) \mid o_t, a_t]$ only if $V_{\text{oracle}}$ is exact—otherwise function-approximation bias in $V_{\text{oracle}}$ leaks privileged correlations into the actor gradient.

*Proof.*
(1) Immediate from the tower property of conditional expectation: for any $o_t$-measurable $\pi$, $\mathbb{E}[Q^{\text{full}}(o_t, z_t, a_t) \mid o_t] = \sum_a \pi(a \mid o_t)\,\mathbb{E}[Q^{\text{full}}(o_t, z_t, a) \mid o_t]$.
(2) For each $c \in U_t$, let $q_c^* = \mathbb{P}(c \in H_{\text{opp},t} \mid o_t)$. Conditional on $o_t$, $\mathbb{E}[\operatorname{BCE}(\hat{q}_c, Y_c) \mid o_t] = H(q_c^*) + D_{\text{KL}}(\operatorname{Bern}(q_c^*) \,\|\, \operatorname{Bern}(\hat{q}_c))$, uniquely minimized at $\hat{q}_c = q_c^*$ by Gibbs' inequality; likewise $\mathbb{E}[\|\hat{p} - p_{\text{hid}}\|_2^2 \mid o_t] = \|\hat{p} - \mathbb{E}[p_{\text{hid}} \mid o_t]\|_2^2 + \operatorname{Tr}\operatorname{Cov}(p_{\text{hid}} \mid o_t)$, uniquely minimized at $\hat{p} = \mathbb{E}[p_{\text{hid}} \mid o_t]$.
(3) Condition on $(o_t, z_t)$: since $a_t \sim \pi_\theta(\cdot \mid o_t)$ is independent of $z_t$ given $o_t$, $\mathbb{E}[\nabla_\theta \log \pi_\theta(a_t \mid o_t) V_{\text{oracle}}(o_t, z_t) \mid o_t, z_t] = V_{\text{oracle}}(o_t, z_t) \mathbb{E}[\nabla_\theta \log \pi_\theta(a_t \mid o_t) \mid o_t] = 0$. At $\lambda = 1$, $\mathbb{E}[G_t - V_{\text{oracle}}(o_t, z_t) \mid o_t, a_t] = Q^\pi(o_t, a_t) - \mathbb{E}[V_{\text{oracle}}(o_t, z_t) \mid o_t]$, which is an exact unbiased advantage estimator. $\blacksquare$

---

## 3. Theorem 3: Phase-Transition Search in Depleting-Stock Imperfect-Information Games (DSIIGs)

### 3.1 Formal Definition of DSIIGs

**Definition 3.1 (Depleting-Stock Imperfect-Information Game).**
A finite $N$-player zero-sum extensive-form game with deck $\mathcal{D}$ ($|\mathcal{D}| = 54$) is a **Depleting-Stock IIG (DSIIG)** if at every decision step $t$:
1. The deck is partitioned as $\mathcal{D} = \bigsqcup_{j=0}^{N-1} H_{j,t} \;\sqcup\; D_t \;\sqcup\; P_t \;\sqcup\; T_t$ (private hands, hidden draw stock $D_t$, public played/collected cards $P_t$, and current trick cards $T_t$).
2. Each player $i$ observes $(H_{i,t}, P_t, T_t, |D_t|, \{|H_{j,t}|\}_{j \neq i})$ and public play history.
3. Stock size is monotone non-increasing: $|D_{t+1}| \le |D_t|$.

### 3.2 Statement of Theorem 3

**Theorem 3 (Phase-Transition Search: Exact Collapse, Strategy Fusion, Interior Horizon, and Diminishing Gains).**
*Consider a 2-player DSIIG ($N=2$) with stopping time $\tau_{\text{empty}} := \inf\{t : |D_t| = 0\}$.*

1. **(Exact Information Collapse & Irreducible Neural Endgame Regret):**
   For every $t \ge \tau_{\text{empty}}$, the information set $I_{i,t}$ is a **singleton** ($|I_{i,t}| = 1$), with opponent hand uniquely identified as $H_{-i,t} = \mathcal{D} \setminus (H_{i,t} \cup P_t \cup T_t)$. Every subgame starting at $t \ge \tau_{\text{empty}}$ is a finite 2-player zero-sum perfect-information game with unique minimax value $V^*(s_t)$. Any determinized rollout / search policy that terminates in a neural critic $V_\theta$ with approximation error $\epsilon_{\text{end}} := \max_{s \in \mathcal{S}_{\text{empty}}} |V_\theta(s) - V^*(s)| > 0$ suffers worst-case decision regret up to $2\epsilon_{\text{end}}$ **even as determinizations $K \to \infty$** (because every determinization samples the identical world $\omega_k \equiv s_t$). Switching to exact $\alpha$-$\beta$ minimax at $|D_t|=0$ achieves **zero endgame regret**. *(By contrast, for $N \ge 3$, $|I_{i,t}| = \binom{|U_t|}{|H_{j_1,t}|, \dots} > 1$ even at $|D_t|=0$, so no perfect-information collapse occurs.)*

2. **(Zero Strategy Fusion & CRN Pairwise Variance Reduction for $t < \tau_{\text{empty}}$):**
   Let $\Omega(I_t)$ be the set of worlds consistent with $I_t$, and let $Q_H(I_t, a) := \mathbb{E}_{\omega \sim P(\cdot \mid I_t)}[V_H(I_t, a, \omega; \pi_\theta, V_\theta)]$ be the root-committed $H$-step rollout value where all continuation moves $h \ge 1$ are generated solely from legal observations $o(s_h)$ (never peeking at $\omega$).
   - *(Strategy-fusion gap):* In open-hand per-world determinized search (PIMC / deep per-world MCTS), the planner chooses continuation policies $a_2(\omega)$ conditioned on the hidden world $\omega$, producing optimistic bias
     $$\Delta_{\text{SF}} := \mathbb{E}_\omega\!\Big[\max_{a_1} \min_{b_1} \max_{a_2(\omega)} V(\omega, a_1, b_1, a_2(\omega))\Big] - \max_{a_1} \mathbb{E}_\omega\!\Big[\min_{b_1} \max_{a_2 \in \mathcal{A}(I_2)} V(\omega, a_1, b_1, a_2)\Big] \ge 0,$$
     strictly positive whenever the optimal continuation depends on hidden cards. Because root-committed rollouts execute fixed information-respecting $\pi_\theta(\cdot \mid o_h)$ inside every world, their root strategy-fusion bias is identically $\Delta_{\text{SF}} = 0$.
   - *(CRN variance reduction):* Let $\hat{Q}_K^{\text{CRN}}(a) := \frac{1}{K}\sum_{k=1}^K \hat{V}_H(I_t, a, \omega_k)$ share the same $K$ sampled worlds $\{\omega_k\}_{k=1}^K$ across all candidates $a \in \mathcal{C}$ (`mcts.py:791-815`), versus independent world samples $\hat{Q}_K^{\text{ind}}(a)$. For any pair $a, a' \in \mathcal{C}$ with per-world value standard deviations $\sigma_a, \sigma_{a'}$ and cross-action correlation $\rho_{a,a'} := \operatorname{Corr}_\omega(\hat{V}_H(a,\omega), \hat{V}_H(a',\omega))$,
     $$\operatorname{Var}\!\big(\hat{Q}_K^{\text{CRN}}(a) - \hat{Q}_K^{\text{CRN}}(a')\big) = \frac{\sigma_a^2 + \sigma_{a'}^2 - 2\rho_{a,a'}\sigma_a\sigma_{a'}}{K} < \frac{\sigma_a^2 + \sigma_{a'}^2}{K} = \operatorname{Var}\!\big(\hat{Q}_K^{\text{ind}}(a) - \hat{Q}_K^{\text{ind}}(a')\big)$$
     whenever $\rho_{a,a'} > 0$ (satisfied whenever world-level opponent hand strength shifts values of $a$ and $a'$ in the same direction).

3. **(Truncated Rollout Regret Bound, Interior Horizon $H^*$, & Diminishing Search Gains):**
   Consider the KL-prior-regularized root selector (`mcts.py:878-879`):
   $$\hat{a}_K := \arg\max_{a \in \mathcal{C}} \Big(\hat{Q}_K^{\text{CRN}}(I_t, a) + \tau_{\text{KL}} \log \pi_\theta(a \mid I_t)\Big).$$
   Suppose per-world pairwise differences $\Delta_H(a, a'; \omega) := \hat{V}_H(a, \omega) - \hat{V}_H(a', \omega)$ are sub-Gaussian with variance proxy $\sigma_{\Delta, H}^2$, the $H$-step critic truncation bias satisfies $|Q_H(I_t, a) - Q^{\pi_\theta}(I_t, a)| \le \gamma^H \epsilon_V(H)$ for all $a \in \mathcal{C}$, and $\Delta_{\log \pi} := \max_{a, a' \in \mathcal{C}} |\log \pi_\theta(a \mid I_t) - \log \pi_\theta(a' \mid I_t)|$. Then:
   - *(Finite-sample regret w.r.t. $Q^{\pi_\theta}$-best candidate $a^*_{\mathcal{C}}$):* With probability at least $1 - \delta$,
     $$Q^{\pi_\theta}(I_t, a^*_{\mathcal{C}}) - Q^{\pi_\theta}(I_t, \hat{a}_K) \;\le\; 2\gamma^H \epsilon_V(H) + 2\sqrt{\frac{2\sigma_{\Delta, H}^2 \log(2|\mathcal{C}|/\delta)}{K}} + \tau_{\text{KL}} \Delta_{\log \pi}.$$
     When mid-trick critic error $\epsilon_V(H)$ decays sharply over the first trick completion ($H = 0 \to 3\text{–}7$) while stock-refill draw variance $\sigma_{\Delta, H}^2$ grows monotonically across subsequent refills ($H \to \infty$), minimizing the regret bound at moderate $K$ or under a fixed per-decision compute budget ($K \cdot H \le B$) yields an **interior optimal horizon $H^* \in [3, 7]$**; as $K$ grows large ($1/\sqrt{K}$ suppression of rollout variance), $H^*(K)$ shifts rightward toward full rollouts at the cost of wider CIs and higher latency (`E3b`).
   - *(Diminishing search gain as $\pi_\theta \to \pi^*$):* Let $\pi_{\text{search}}$ be any 1-step (or truncated) policy improvement operator maximizing $Q^{\pi_\theta}(I_t, a)$ over $\mathcal{C} \subseteq \mathcal{L}(I_t)$. By the Performance Difference Lemma (Kakade & Langford, 2002),
     $$V^{\pi_{\text{search}}}(I_0) - V^{\pi_\theta}(I_0) = \frac{1}{1-\gamma}\,\mathbb{E}_{I \sim d^{\pi_{\text{search}}}}\!\Big[Q^{\pi_\theta}(I, \pi_{\text{search}}(I)) - V^{\pi_\theta}(I)\Big] \le \frac{1}{1-\gamma}\,\mathbb{E}_{I \sim d^{\pi_{\text{search}}}}\!\Big[\delta_{\text{pol}}(\pi_\theta; I)\Big],$$
     where $\delta_{\text{pol}}(\pi_\theta; I) := \max_{a \in \mathcal{L}(I)} Q^{\pi_\theta}(I, a) - V^{\pi_\theta}(I)$ is the local policy suboptimality gap. As raw RL scales ($\pi_\theta \to \pi^*$), $\delta_{\text{pol}}(\pi_\theta; I) \to 0$, compressing the maximum achievable gain of 1-step/truncated rollout search (explaining the `1,600`-deal `E3a` scaling curve: after an uncalibrated-critic collapse of `−256.1` logistic Elo on `lvl1`, search gain compresses monotonically from `+182.3` on `lvl3` $\to$ `+65.4` on `lvl4` $\to$ `+34.6` on `bres221_9M` $\to$ `+21.0` on `F1_40m`).

### 3.3 Proof of Theorem 3

*Proof.*
**Part 1 (Information Collapse & Endgame Regret).**
In a 2-player DSIIG, $\mathcal{D} = H_{0,t} \sqcup H_{1,t} \sqcup D_t \sqcup P_t \sqcup T_t$. At $t \ge \tau_{\text{empty}}$, $|D_t| = 0$ so $D_t = \emptyset$, and player $i$ observes $H_{i,t}, P_t, T_t$. By set complementarity, $H_{-i,t} = \mathcal{D} \setminus (H_{i,t} \cup P_t \cup T_t)$ is uniquely determined, so $|I_{i,t}| = 1$. Finite game length and zero-sum terminal payoffs imply by Zermelo's theorem that every subgame $t \ge \tau_{\text{empty}}$ has a unique minimax value $V^*(s_t)$ computed exactly by $\alpha$-$\beta$ minimax. For any neural critic with $|V_\theta(s) - V^*(s)| \le \epsilon_{\text{end}}$, consider a root state where $a^*$ has exact value $V^*(s')$ and suboptimal $a'$ has $V^*(s'') = V^*(s') - 2\epsilon_{\text{end}} + \eta$ ($\eta > 0$); if $V_\theta(s') = V^*(s') - \epsilon_{\text{end}}$ and $V_\theta(s'') = V^*(s'') + \epsilon_{\text{end}}$, then $V_\theta(s'') > V_\theta(s')$, causing regret $2\epsilon_{\text{end}} - \eta$. Because every determinization samples the same singleton world $\omega_k = s_t$, increasing $K \to \infty$ produces zero variance reduction and cannot remove this bias.

**Part 2 (Strategy Fusion & CRN Variance).**
The strategy-fusion inequality follows from repeated application of $\mathbb{E}[\max_x f(x, \omega)] \ge \max_x \mathbb{E}[f(x, \omega)]$ (Jensen's inequality for the convex $\max$ operator), with strict inequality whenever no single $a_2 \in \mathcal{A}(I_2)$ achieves the maximum across all $\omega \in \operatorname{supp}(P(\cdot \mid I_2))$. In root-committed rollouts, continuation policy $\pi_\theta(\cdot \mid o(s_h))$ is measurable w.r.t. the legal observation $o(s_h)$, never accessing hidden fields of $\omega$; hence no action after the root cheats on $\omega$ and $\Delta_{\text{SF}} = 0$.
For CRN variance, let $X_k := \hat{V}_H(a, \omega_k)$ and $Y_k := \hat{V}_H(a', \omega_k)$. Since $\{\omega_k\}_{k=1}^K$ are i.i.d. draws from $P(\cdot \mid I_t)$,
$$\operatorname{Var}\!\Big(\frac{1}{K}\sum_{k=1}^K (X_k - Y_k)\Big) = \frac{1}{K}\operatorname{Var}(X_1 - Y_1) = \frac{\sigma_a^2 + \sigma_{a'}^2 - 2\operatorname{Cov}(X_1, Y_1)}{K} = \frac{\sigma_a^2 + \sigma_{a'}^2 - 2\rho_{a,a'}\sigma_a\sigma_{a'}}{K},$$
whereas independent sampling across candidates gives $\operatorname{Cov}(X_1, Y_1') = 0$, yielding $(\sigma_a^2 + \sigma_{a'}^2)/K$.

**Part 3 (Regret Bound & Performance Difference Compression).**
Let $a^* := a^*_{\mathcal{C}}$ and $\hat{a} := \hat{a}_K$. By optimality of $\hat{a}$ for the KL-penalized empirical score,
$$\hat{Q}_K^{\text{CRN}}(\hat{a}) + \tau_{\text{KL}}\log \pi_\theta(\hat{a} \mid I_t) \ge \hat{Q}_K^{\text{CRN}}(a^*) + \tau_{\text{KL}}\log \pi_\theta(a^* \mid I_t),$$
which rearranges to
$$Q_H(a^*) - Q_H(\hat{a}) \le \Big[\big(\hat{Q}_K^{\text{CRN}}(\hat{a}) - \hat{Q}_K^{\text{CRN}}(a^*)\big) - \big(Q_H(\hat{a}) - Q_H(a^*)\big)\Big] + \tau_{\text{KL}}\big(\log \pi_\theta(\hat{a}) - \log \pi_\theta(a^*)\big).$$
The bracketed term is the centered sample mean of $K$ i.i.d. sub-Gaussian pairwise differences $\Delta_H(\hat{a}, a^*; \omega_k) - \mathbb{E}[\Delta_H(\hat{a}, a^*; \omega)]$. By Hoeffding's / sub-Gaussian tail inequality and a union bound over all $|\mathcal{C}|$ candidates $a \in \mathcal{C}$ against $a^*$, with probability $\ge 1 - \delta$,
$$\max_{a \in \mathcal{C}} \Big|\big(\hat{Q}_K^{\text{CRN}}(a) - \hat{Q}_K^{\text{CRN}}(a^*)\big) - \big(Q_H(a) - Q_H(a^*)\big)\Big| \le \sqrt{\frac{2\sigma_{\Delta, H}^2 \log(2|\mathcal{C}|/\delta)}{K}} \le 2\sqrt{\frac{2\sigma_{\Delta, H}^2 \log(2|\mathcal{C}|/\delta)}{K}}$$
(the tighter factor $1\times$ holds directly for the pairwise difference; $2\times$ holds if bounding each $\hat{Q}_K(a) - Q_H(a)$ individually). Finally, adding the truncation bias $|Q^{\pi_\theta}(a^*) - Q_H(a^*)| + |Q^{\pi_\theta}(\hat{a}) - Q_H(\hat{a})| \le 2\gamma^H \epsilon_V(H)$ and bounding $\log\pi_\theta(\hat{a}) - \log\pi_\theta(a^*) \le \Delta_{\log \pi}$ yields the stated regret bound.
The diminishing-gain upper bound is a direct application of the Performance Difference Lemma (Kakade & Langford, 2002) with $A^{\pi_\theta}(I, \pi_{\text{search}}(I)) = Q^{\pi_\theta}(I, \pi_{\text{search}}(I)) - V^{\pi_\theta}(I) \le \max_{a \in \mathcal{L}(I)} Q^{\pi_\theta}(I, a) - V^{\pi_\theta}(I) = \delta_{\text{pol}}(\pi_\theta; I)$. $\blacksquare$

---

## 4. Theorem 4 (Track B / Companion Paper): Cramér–Rao Lower Bound & Style-Leakage Decomposition in Rapid Skill Placement

*Code anchors:* `src/seven523/mle.py`, `src/seven523/prior.py`, `docs/experiments/human-elo-10-games-research.md`.

### 4.1 Outcome-Only Cramér–Rao Lower Bound

**Proposition 4.1 (Information-Theoretic Floor of $n$-Game Outcome-Only Placement).**
*Consider estimating an unknown subject rating $\theta \in \mathbb{R}$ from $n$ independent games against known anchor ratings $\{\theta_j\}_{j=1}^n$ under either:*
- *(a) Bradley–Terry logistic link* $p_j(\theta) = \sigma(\beta(\theta - \theta_j))$ with $\beta = \frac{\ln 10}{400}$, or
- *(b) Homoscedastic ordered-probit link (`mle.py:15-27`)* with per-seat scale $\beta_p$, pairwise scale $s = \sqrt{2}\beta_p$, and draw margin $\varepsilon \ge 0$:
  $$P(\text{win} \mid d) = \Phi\!\left(\frac{d - \varepsilon}{s}\right), \quad P(\text{loss} \mid d) = \Phi\!\left(\frac{-d - \varepsilon}{s}\right), \quad P(\text{tie} \mid d) = \Phi\!\left(\frac{\varepsilon - d}{s}\right) - \Phi\!\left(\frac{-\varepsilon - d}{s}\right), \quad d = \theta - \theta_j.$$
*Then the single-game Fisher information $I_1(\theta; \theta_j)$ is uniformly bounded above by:*
- *(Logistic):* $I_1^{\text{BT}}(\theta; \theta_j) = \beta^2 p_j(1 - p_j) \le \frac{\beta^2}{4}$, attained uniquely at $\theta_j = \theta$. Hence for any unbiased outcome-only estimator $\hat{\theta}_n$,
  $$\operatorname{Var}(\hat{\theta}_n) \ge \frac{4}{n\beta^2}, \qquad \text{95\% CI half-width} \ge \frac{1.96 \cdot 2}{\beta\sqrt{n}} \approx \frac{680.8}{\sqrt{n}}\text{ Elo}.$$
  At $n = 10$, the 95% CI half-width is at least $\pm 215.3$ Elo (and reaching $\pm 50$ Elo requires $n \ge \lceil (680.8/50)^2 \rceil = 186$ games!).
- *(Ordered-Probit, $\varepsilon = 0$):* $I_1^{\text{probit}}(\theta; \theta_j) = \frac{\phi(d/s)^2}{s^2 \Phi(d/s)(1-\Phi(d/s))} \le \frac{2}{\pi s^2} = \frac{1}{\pi \beta_p^2}$, attained at $d = 0$, giving $\operatorname{Var}(\hat{\theta}_n) \ge \frac{\pi \beta_p^2}{n}$ (at $\beta_p = 100$, $\operatorname{SE}_1 \ge 177.25$ probit-$\mu$, 95% CI $\ge \pm 109.9$ probit-$\mu$ in 10 games; locally near parity $d=0$, matching slopes gives $1\text{ probit-}\mu \approx \frac{8 \cdot 400}{100\sqrt{\pi}\ln 10} \approx 1.960\text{ logistic Elo}$, or $\approx 1.95$ at draw margin $\varepsilon = 14.77$, reconciling the probit-MLE ladder and pairwise logistic Elo scales).

*Proof.*
For the logistic Bernoulli log-likelihood $\ell_j(\theta) = y_j \log p_j + (1-y_j)\log(1-p_j)$, $\frac{\partial \ell_j}{\partial \theta} = \beta(y_j - p_j)$ and $-\mathbb{E}[\frac{\partial^2 \ell_j}{\partial \theta^2}] = \beta^2 p_j(1-p_j) \le \beta^2/4$. For the binary probit ($\varepsilon=0$), $\ell_j(\theta) = y_j \log \Phi(z) + (1-y_j)\log(1-\Phi(z))$ with $z = (\theta-\theta_j)/s$; differentiating twice gives $I_1(z) = \frac{1}{s^2}\frac{\phi(z)^2}{\Phi(z)(1-\Phi(z))}$. Since $\phi(z)^2 / (\Phi(z)(1-\Phi(z)))$ is symmetric, unimodal, and maximized at $z=0$ where $\phi(0)=1/\sqrt{2\pi}$ and $\Phi(0)=1/2$, $I_1(0) = \frac{2}{\pi s^2} = \frac{1}{\pi \beta_p^2}$. Summing Fisher information over $n$ independent games and invoking the Cramér–Rao inequality gives the variance floor. *(Note: adaptive opponent selection $\theta_j \approx \hat{\theta}_{j-1}$ maximizes $p_j(1-p_j)$, which is why `placement/opponents.py` chooses $\arg\max_j \hat{p}_j(1-\hat{p}_j)$.)* $\blacksquare$

### 4.2 Trajectory-Prior Effective Sample Size & LOLO Style-Leakage Decomposition

**Proposition 4.2 (Grouped-CV Optimism vs. LOLO Style-Leakage Risk).**
*Suppose a player belongs to a policy family / style $\eta$ with true skill $\theta(\eta)$ and generates $n$ game trajectories $\{T_i\}_{i=1}^n$ with feature summaries $\phi(T_i)$. Let a calibrated trajectory regressor $\hat{\mu}(\phi)$ produce per-game skill estimates decomposing as*
$$\hat{\mu}(\phi(T_i)) = \theta(\eta) + b(\eta) + \varepsilon_i,$$
*where $b(\eta)$ is a zero-mean policy-specific style bias ($\mathbb{E}_\eta[b(\eta)] = 0$, $\operatorname{Var}_\eta(b(\eta)) = \sigma_{\text{style}}^2$) shared across all games played by policy $\eta$, and $\varepsilon_i$ are zero-mean within-policy deal/game errors ($\operatorname{Var}(\varepsilon_i \mid \eta) = \sigma_{\text{deal}}^2$, $\operatorname{Cov}(\varepsilon_i, \varepsilon_j \mid \eta) = 0$ for $i \neq j$). Then for the $n$-game session average $\bar{\mu}_n(\eta) = \frac{1}{n}\sum_{i=1}^n \hat{\mu}(\phi(T_i))$:*

1. *(True Out-of-Family Risk — Estimated by Leave-One-Policy-Out, LOLO):* For a new unseen player $\eta_{\text{new}} \notin \mathcal{E}_{\text{train}}$ (such as a human player),
   $$\operatorname{MSE}_{\text{OOD}}(n) = \mathbb{E}\!\big[(\bar{\mu}_n(\eta_{\text{new}}) - \theta(\eta_{\text{new}}))^2\big] = \sigma_{\text{style}}^2 + \frac{\sigma_{\text{deal}}^2}{n}.$$
   Crucially, the style variance $\sigma_{\text{style}}^2$ **does not decay with $n$**, placing an irreducible ceiling $m_{\text{eff}}^{\text{OOD}}(n) = \frac{\operatorname{SE}_1^2}{\sigma_{\text{style}}^2 + \sigma_{\text{deal}}^2/n} \le \frac{\operatorname{SE}_1^2}{\sigma_{\text{style}}^2}$ on the trajectory prior's effective sample size!
2. *(Grouped-by-Deal CV Optimism):* When the regressor $\hat{\mu}$ is trained and evaluated across the same finite policy pool $\mathcal{E}_{\text{train}}$ (splitting by deal seed rather than by policy $\eta$), any feature correlating with policy identity $\eta$ (such as S3 policy-agreement with reference checkpoints) allows $\hat{\mu}$ to memorize $\theta(\eta)$ on $\mathcal{E}_{\text{train}}$, driving in-pool bias $b_{\text{in}}(\eta) \approx 0$ so that grouped CV observes only $\operatorname{MSE}_{\text{grouped}}(n) \approx \frac{\sigma_{\text{deal}}^2}{n} \ll \sigma_{\text{style}}^2 + \frac{\sigma_{\text{deal}}^2}{n}$.
3. *(Bayesian Posterior Gain under Calibrated LOLO Prior):* Feeding the LOLO-calibrated prior $\theta \sim \mathcal{N}(\bar{\mu}_n, \sigma_{\text{traj}}^2(n))$ with $\sigma_{\text{traj}}^2(n) = \sigma_{\text{style}}^2 + \sigma_{\text{deal}}^2/n$ into the outcome MAP estimator (`prior.py:prior_for_session`) yields asymptotic posterior variance $\big(n I_1(\theta) + \sigma_{\text{traj}}^{-2}(n)\big)^{-1}$, strictly improving upon outcome-only placement while preserving nominal 95% CI coverage ($\approx 0.94$ empirically in `human-elo-10-games-research.md`).

*Proof.*
Expanding $\bar{\mu}_n(\eta) - \theta(\eta) = b(\eta) + \bar{\varepsilon}_n$ where $\bar{\varepsilon}_n = \frac{1}{n}\sum_{i=1}^n \varepsilon_i$, independence of $b(\eta)$ and zero-mean deal noise $\bar{\varepsilon}_n$ gives $\mathbb{E}[(b(\eta) + \bar{\varepsilon}_n)^2] = \mathbb{E}[b(\eta)^2] + \mathbb{E}[\bar{\varepsilon}_n^2] = \sigma_{\text{style}}^2 + \sigma_{\text{deal}}^2 / n$. Under LOLO, $\eta_{\text{new}}$ is held out from training, so its style residual $b(\eta_{\text{new}})$ is never absorbed by the regressor, yielding an unbiased estimator of $\sigma_{\text{style}}^2 + \sigma_{\text{deal}}^2/n$. Under grouped-by-deal CV on a fixed ladder $\mathcal{E}_{\text{train}}$, the same $\eta$ appears in both train and test folds, allowing high-dimensional or policy-identifying features (e.g., S3 checkpoint log-likelihood agreement) to act as a policy-ID classifier with $\hat{b}_{\text{in}}(\eta) \to 0$, collapsing apparent MSE toward $\sigma_{\text{deal}}^2/n$ and artificially inflating apparent $m_{\text{eff}}$ (empirically `46.6` grouped vs. `8.0` LOLO for S3 in `human-elo-10-games-research.md`). Finally, combining a Gaussian prior of precision $\sigma_{\text{traj}}^{-2}(n)$ with $n$ independent outcome observations of Fisher information $I_1(\theta)$ adds precisions under the Laplace approximation, yielding posterior variance $(n I_1 + \sigma_{\text{traj}}^{-2}(n))^{-1}$. $\blacksquare$

---

## 5. Verification Map: Theory $\leftrightarrow$ Code $\leftrightarrow$ Experiments

| Result | Exact Formula / Prediction | Code Anchor | Verification Experiment |
|---|---|---|---|
| **Thm 1.1** | $\operatorname{Tr}\operatorname{Cov}(\hat{g}^{\text{naive}}) - \operatorname{Tr}\operatorname{Cov}(\hat{g}^{\text{mask}}) = \mathbb{E}[(1-\mathcal{I}) A^2 \operatorname{Tr}\mathcal{F}_{\theta,1}]$ | `networks.py:1353-1368` | **E1a** (`tools/verify_theory_synthetic.py`) + **E2** (`A3_no_suitmask`) |
| **Thm 1.2** | Spurious inert PPO clip rate $= 0$ under `mask_inert_suit=True`, $>0$ under `False` | `ppo.py:302-324` | **E1a** + **E2** clipfrac telemetry |
| **Thm 1.3** | Flattened/quotient entropy shifts active vs. inert logits by $+\alpha H(\pi_1)$; sampled mask has $0$ shift | `networks.py:1365-1367` | **E1a** logit-shift check |
| **Thm 2.1–2.2** | Full rank $M$ + rare-action MSE reduction $\mathcal{O}(1/N)$ vs. $\mathcal{O}(1/N_a)$ | `networks.py:578-727` | **E1b** (Zipf skew sweep) + **E2** (`A1_no_actcond`, `A2_no_direct`) |
| **Prop 2.3** | `BeliefAuxHead` converges to exact marginal posterior $\mathbb{P}(c \in H_{\text{opp}} \mid o)$ on $U_t$ | `networks.py:762-788` | **E2** (`A4_no_belief`, `B2_oracle_critic`) + `stage0-oracle.md` |
| **Thm 3.1–3.3** | Interior $H^*$, CRN variance factor $1-\rho$, diminishing search gain $\le \delta_{\text{pol}}(\pi_\theta)$, exact endgame regret $= 0$ | `mcts.py:751-917`, `_fastmcts.c` | **E3** (5-level search curve, horizon/CRN sweep, 500-state audit) |
| **Prop 4.1–4.2** | Outcome-only CRLB $\ge 680.8/\sqrt{n}$ Elo; LOLO captures $\sigma_{\text{style}}^2$ missed by grouped CV | `mle.py`, `prior.py` | **E5** (`revision 3` placement curve vs. CRLB) |
