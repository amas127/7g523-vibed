# Adversarial Architecture Audit (Cycle 1): Universal Stateless `(N, H)`-Invariant Architecture

> **Method:** `doubt-driven-development` (Steps 1–3 complete; Step 4 `RECONCILE` pending user response on cross-model second opinion).
> **Reviewer:** Fresh-context Adversarial Architecture Auditor (`28940d21-9769-4b26-9070-a1c00f5f05a2`).
> **Note:** `CLAIM` was withheld from the reviewer; only `ARTIFACT` + `CONTRACT` were passed.

---

## Step 1: Claim Under Scrutiny

- **CLAIM:** The proposed stateless `UniversalActCond` architecture generalizes `obs_v5` + `ActCond` + Theorems 1 & 2 across all free-for-all `(N, H)` tables (`N >= 2`, `H >= 5`, `N * H <= 54`) on the `54 × 1` deck using one weight-shape-invariant checkpoint without breaking any existing `obs_v5` / `RULES_REVISION = 3` contracts or tests.
- **WHY THIS MATTERS:** Any silent shape bug, action-ID shift, `NaN` gradient on edge states, or violation of Theorems 1–2 would either break existing paper artifacts or invalidate multi-`(N, H)` training hours into GPU runs.

---

## Step 2: Audited Artifact & Contract (Cycle 1 Draft)

### ARTIFACT (Passed to Reviewer)
1. **Table family & Universal Action Superset (`54 × 1` deck):**
   - Table config `(N, H)` spans free-for-all `N >= 2`, `H in {5, 6, 7, 8, ...}` with `N * H <= 54`, mapped to `rules_for_table(N, H) = Rules(num_players=N, hand_size=H, straight_max=min(H, 13), consecutive_pairs_max=min(H // 2, 13))`.
   - Modify `actions.py:build_catalog`:
     (a) change `max_pairs = min(rules.consecutive_pairs_max, cycle // 2)` to `min(rules.consecutive_pairs_max, cycle)`;
     (b) when `length == cycle` (13) for straights or `pairs == cycle` (13) for consecutive pairs, emit only `start = 0` (1 canonical template instead of 13 cyclic rotations).
   - Define `UNIVERSAL_CATALOG = catalog_for(rules_for_table(2, 27))` (`318` templates) + `4` suits (`MultiDiscrete([318, 4])`). Any table `(N, H)` projects its local `action_mask` into the `318`-bit universal mask via an injective lookup table `local_to_univ[rules]`, and maps chosen universal template IDs back to local IDs before `env.step`.

2. **Stateless Input Encoding (`View` → structured tensors, padded across heterogeneous `(N, H)` batches):**
   - Ego/table core (`143`-d + `45`-d card projections): the `139` `N`-invariant dims of `obs_v5` (`hand[54]`, `inc_rank[15]`, `inc_suit[4]`, `inc_kind[6]`, `inc_size/H`, `draw/54`, `own_score/100`, `trick_pts/100`, `rem_pts/100`, `point_hold/100`, `unseen[54]`) + `[1/N, (N-2)/8, H/27, own_hand_count/H]`.
   - Public-event stream (`View.plays`, length `T <= 54 * N`): each `Play(seat, cards, opens_trick, went_out)` encoded as `64`-d event features (`cards[54]`, `kind[6]`, `size/27`, `is_pass`, `opens_trick`, `went_out`) concatenated with `8`-d `N`-invariant relative-seat features for `r = (play.seat - view.seat) % N`: `[r==0, r==1, r==N-1, r/N, (N-r)/N, sin(2*pi*r/N), cos(2*pi*r/N), 1/N]`. Fed through a causal `GRU_global` to yield global summary `z_global` plus per-opponent scatter-pooled `(z_last_k, z_mean_k)` at timestamps where `r == k`.
   - Opponent ring (`k = 1 .. N-1` in clockwise order `(view.seat + k) % N`, padded to `N_max - 1` with `opp_mask`): per-opponent `obs_v5` slice (`opp_score`, `opp_count/H`, `opp_revealed[19]`), `opp_count/27`, `is_empty`, seat-rotated `owns_incumbent = (view.last_player == (view.seat + k) % N)`, relative turn features, per-seat public tallies from `View.plays`, and `(z_last_k, z_mean_k)`. Processed by a masked `BiGRU_opp` across `k = 1 .. N-1` to produce contextualized per-opponent embeddings `u_tilde[k]` and pooled ring summary `u_pool`.

3. **Heads, Belief Supervision, and Multi-`(N, H)` PPO Training:**
   - Shared Pre-Norm residual trunk fuses `(ego_enriched, z_global, u_pool) -> hidden`.
   - `UniversalActionConditionedHead`: vectorized post-play afterstate FiLM scorer over all `318` templates using dual normalizations `(tot/H, tot/27)` and `(cards_left/H, cards_left/27)` plus a factorized `(kind_emb + top_rank_emb + size_proj)` residual (no unstructured `Linear(hidden, 318)`), paired with `--mask-inert-suit` over the `318`-template tables.
   - `UniversalBeliefAuxHead`: for each unseen card `c` (`unseen[b, c] == 1`), applies a shared linear head to each active opponent embedding `u_tilde[b, k]` (`k = 1..N-1`) and a stock head to `hidden` (`1` draw-pile logit, masked to `-inf` when `draw_count == 0`), optimizing `N`-way categorical cross-entropy over the true hidden location `{Opp_1, ..., Opp_{N-1}, Stock}` plus per-opponent hidden point MSE.
   - Joint training samples `(N, H)` tables across vectorized Python `FastVecEnv` workers with league self-play (`PFSP`), storing padded `(ego, opp_feats, opp_mask, events, event_mask)` in `RolloutBatch`.

### CONTRACT
- One single weight-shape-invariant neural architecture and single trained `.pt` checkpoint must run valid forward, backward, PPO update, and inference passes across any free-for-all `(N, H)` configuration on the standard `54 × 1` `7-Gui-5-2-3` deck (`N >= 2`, `H in {5, 6, 7, 8, ...}`, `N * H <= 54`, `RULES_REVISION = 3`).
- Strictly stateless policy/value interface (`View, Rules -> action_logits, value`).
- Must cohere mathematically with `obs_v5` + `ActCond` + Theorems 1 & 2 (`N=2, H=7` as the `N-1 = 1` special case) while leaving all existing `obs_v5` checkpoints (`F1_40m`, `runs/paper_e2/`, ladder), tests, and `DEFAULT_RULES` behavior 100% unbroken and bit-exact.
- Zero action-multiplicity bias, zero test/oracle leakage at inference, and well-defined gradients for all valid `(N, H)` game states (including empty hands, empty draw piles, all-pass sequences, and heterogeneous `(N, H)` minibatches).

---

## Step 3: Fresh-Context Adversarial Findings (8 Code-Verified Issues)

1. **F1 — `rules_for_table(N, 5)` crashes `Rules.__post_init__`, and relaxing `Rules` breaks `tests/test_rules.py`**
   - `H = 5` (`N in 2..10`, 9 of the valid `(N, H)` tables including `N = 10`) sets `consecutive_pairs_max = min(5 // 2, 13) = 2 < consecutive_pairs_min (3)`.
   - `src/seven523/rules.py:35-36` raises `ValueError("bad consecutive-pair bounds")` whenever `consecutive_pairs_max < consecutive_pairs_min`.
   - Relaxing `Rules.__post_init__` to accept `(3, 2)` breaks `tests/test_rules.py:45-51` (`test_rejects_bad_consecutive_pair_bounds`), violating the contract that all existing tests stay 100% unbroken.

2. **F2 — Modifying `actions.py:build_catalog` breaks `tests/test_actions.py` and violates `ADR-0013` / `RULES_REVISION = 3` identity invariance**
   - Emitting only `start = 0` when `length == 13` changes `len(build_catalog(Rules(straight_max=13)))` from `212` to `200` and `len(build_catalog(Rules(straight_max=13, consecutive_pairs_max=6)))` from `251` to `239`, failing `tests/test_actions.py:264-281` (`test_custom_rules_resize_the_catalog`).
   - Mutating `build_catalog` shifts integer `action_id`s of `SMALL_BOMB`, `BIG_BOMB`, and `PASS` under the same `rules_id` and `RULES_REVISION = 3`, silently corrupting trace replay (`src/seven523/trace.py:151`, `src/seven523/play.py:238-248`) and rating separation (`ADR-0013`).
   - Note: `src/seven523/actions.py:88` already caps `max_pairs = min(rules.consecutive_pairs_max, 6)`, so under unmodified `RULES_REVISION = 3`, the maximal catalog `Rules(straight_max=13, consecutive_pairs_max=6)` has `251` actions (`239` unique rank-multiset templates + `12` cyclic shifts of the 13-card straight).

3. **F3 — `Policy.act(view)` lacks `H` / `Rules` & `Match._clamp` silent-corruption hazard across heterogeneous `(N, H)` workers**
   - `Policy.act(view: View) -> JointAction` (`src/seven523/policies.py:41-42`) and `NeuralPolicy.act_batch(views: Sequence[View])` take **only `View`**.
   - `View` (`src/seven523/game.py:121-141`) does not carry `H` (`rules.hand_size`) or `rules`, and `H` is unrecoverable mid-game once `draw_count == 0` and hands hold 1–3 cards, yet `inc_size/H`, `H/27`, `own_hand_count/H`, `opp_count/H`, `tot/H`, `cards_left/H`, `local_to_univ`, and `univ_to_local` all depend on `H`.
   - In `League` (`src/seven523/league.py:171-208`) and `_FastVecEnv._advance_batched` (`src/seven523/train.py:1017-1054`), a single `NeuralPolicy` is shared across `num_envs` workers; if it encodes/unmaps using a fixed `self.rules` instead of per-`View` `rules`, heterogeneous workers get wrong normalizations and wrong action IDs.
   - Returning universal IDs instead of local IDs before `Match._clamp` (`src/seven523/match.py:144-151`) silently clamps out-of-range universal IDs to `legal[0]` or executes the wrong combo.

4. **F4 — Factorized `(kind_emb + top_rank_emb + size_proj)` residual contradicts Theorem 2 (`Proposition 2.2`), collides on straights, and breaks on empty hands / large `H`**
   - `Proposition 2.2` (`docs/paper/theory.md:126-136`) proves low-rank static action embeddings incur irreducible Eckart–Young rank-bottleneck error unless paired with an unconstrained full-rank residual $W_{\text{direct}} \in \mathbb{R}^{M \times d}$. A factorized residual has rank $\le 49$ (or $\le 24$), violating Proposition 2.2.
   - Because `top_rank` uses **point order** (`7` highest, then `5`, `2`, `3`, `A`, ...) while straights use the **natural cycle** (`3-4-...-2`), distinct templates collide identically on `(kind, top_rank, size)` (e.g., `5-6-7`, `6-7-8`, `7-8-9` all share `(STRAIGHT, R7, 3)`).
   - Inherited `(2, 7)` hardcodings in `ActCondTrunk` / `ActionConditionedHead` (`src/seven523/networks.py:535-538, 608-615, 686-719`) break if copied: `unseen54 = x[:, -55:-1]` slices the wrong indices on the `143`-d ego vector (`unseen[54]` is at `85:139`); `pts_spent/40`, `pairs_after/3`, `singletons_after/7`, `tot/7`, `hand_size/7` overflow `[0, 1]`; and on an empty hand (`len(view.hand) == 0`), `cards_left = (0 - act_size).clamp(min=0) = 0` falsely fires `empties_hand = 1.0` and `triggers_dig = draw_empty` on `PASS`. Zero-initialized dummy `ego` rows also divide `tot / 0 = NaN` if `H` is read unclamped from `ego[:, 141]`.

5. **F5 — `--mask-inert-suit` violates Theorem 1 (`Definition 1.1`) on `PAIR` & `CONSECUTIVE_PAIRS` and crashes `_suit_mask_tables`**
   - Existing `Agent.get_action_and_value` (`src/seven523/networks.py:568, 1368, 1406`) hardcodes `nvec_list[0] == 134` and indexes `_suit_mask_tables` over `134` templates (`IndexError` for `tpl >= 134`).
   - Existing `suit_active` (`src/seven523/networks.py:1373-1376`) checks `hand_counts[top_r] >= 1.5` (`>= 2` cards of `top_r`). For `PAIR` and `CONSECUTIVE_PAIRS`, `action.need` requires `2` cards of `top_r`. When `hand_counts[top_r] == 2`, both cards must be played ($\binom{2}{2} = 1$, `src/seven523/actions.py:180-192`), so all 4 suit choices collapse to the **identical `Combo`, transition, and reward** — violating `Definition 1.1` (`docs/paper/theory.md:29-34`). Exact inertness requires `hand_counts[top_r] > act_top_need[tpl]` (`>= 3` for pair-family), and when following a same-`(family, size, top_rank)` incumbent, requires $\ge 2$ held cards of `top_r` strictly beating `incumbent.top_suit` (`src/seven523/game.py:236-243`).

6. **F6 — `NaN` gradients & padding leakage in `GRU_global`, scatter-pooling, `BiGRU_opp`, and §2.3 features**
   - Turn 0 (`T = 0`), 1-move instant-撬底 deals (`N * H = 54`), and all-pass sequences leave `event_mask` all-`False` or `count_k = 0` for unacted opponents, causing `0 / 0 = NaN` in scatter-mean / ratio tallies and `RuntimeError` in `pack_padded_sequence` (or phantom ego bias if `lengths.clamp(min=1)` runs on a pad row with `r = 0`).
   - `N_max` was implicit (`(N-2)/8` implies `N_max = 10`, overflowing for `N = 11, H = 4`). Running reverse `BiGRU_opp` over zero-padded opponent slots leaks `bias_ih_l0_reverse` / `bias_hh_l0_reverse` into `u_tilde[k]`, diverging between single-instance (`K_pad = N-1`) and padded-batch (`K_pad = N_max-1`) passes unless packed.
   - §2.3 omitted exact widths/normalizations for *"relative turn features"*, *"per-seat public tallies"*, and `u_pool`, and modifying `src/seven523/history.py:115` in-place breaks `tests/test_history.py:452, 465`.

7. **F7 — `UniversalBeliefAuxHead` `0 * inf = NaN`, zero-unseen endgame states (`|U_t| == 0`), unmasked padded/empty opponents, and missing `_FastVecEnv` oracle plumbing**
   - Multiplying unreduced `ce * unseen_mask` when `Stock` logit is `-inf` produces `(+inf) * 0.0 = NaN` on visible cards.
   - When `draw_count == 0` and every opponent's remaining card(s) are opening `revealed` cards (`_write_unseen` zeroes `view.revealed` at `src/seven523/env.py:178`), live non-terminal states have `|U_t| == 0`, causing `0 / 0 = NaN` in mean cross-entropy.
   - Heterogeneous-`N` logits of width `N_max` must mask inactive padded opponent slots `~opp_mask[b, k]` (`k >= N_b`) and empty-hand seats (`opp_count[b, k] == 0`), not only `Stock` when `draw_count == 0`, in both card CE and hidden-point MSE.
   - Python `_FastVecEnv` (`src/seven523/train.py:1575-1580`) lacks oracle targets (`true_card_loc[54]`, `opp_hidden_pts`) and `RolloutBatch` omitted them.

8. **F8 — Multi-`(N, H)` reward-scale distortion, `1/N` PFSP collapse, `2.55 GB` dense event VRAM, double GRU pass, and checkpoint persistence**
   - `Game.returns` (`src/seven523/game.py:407-409`) maps `own_score in [0, 100]` to `[-1/(N-1), +1]`. Default `reward_shaping="arcsin"` + `win_jump * seat_outcome` (`src/seven523/env.py:655-663`) shifts symmetric self-play return negative for `N >= 3` (`-0.80` at `N = 10`), distorting global `norm_adv`.
   - `PfspController` (`src/seven523/policies.py:235`) and `--league-pfsp` (`src/seven523/train.py:1653, 1690`) hardcode `0.50` parity (`1/N` at `N >= 3`), and `train.py:1912-1945` misattributes a single winner's win to all `N - 1` seats equally; resampling `N` per episode desynchronizes fixed `episode_mixtures[idx]`.
   - Dense float32 `(steps, envs, 540, 72)` rollout storage at `16,384` steps/update uses `2.55 GB` VRAM (>90% padding); `ppo_update` (`src/seven523/ppo.py:327, 532`) must not run a second full `GRU_global` + `BiGRU_opp` pass for `belief_head`.
   - `load_agent` (`src/seven523/networks.py:1535-1541`) rejects `obs_version != 5`, and `train.py` does not persist `belief_head` inside `agent.pt`.

---

## Draft Architectural Resolutions (Ready for Step 4 `RECONCILE`)

- **R1 & R2 (Zero-drift `Rules` & `239`-template `UNIVERSAL_CATALOG`):** Keep `src/seven523/rules.py` and `src/seven523/actions.py:build_catalog` **100% untouched** (`0` test or `rules_id` drift). Define `rules_for_table(N, H) = Rules(num_players=N, hand_size=H, straight_max=min(H, 13), consecutive_pairs_max=max(3, min(H // 2, 6)))` (keeping `consecutive_pairs_max >= 3` cleanly; at `H = 5`, `action_mask` naturally disables 3-pair combos because hand size `< 6`). Build `UNIVERSAL_CATALOG` (`239` unique rank-multiset templates, collapsing only the 12 cyclic rotations of the 13-card straight) with precomputed `local_to_univ[rules]` and `univ_to_local[rules]`.
- **R3 (Stateless `View.rules` + Policy-side ID translation):** Add keyword-defaulted `rules: Rules = DEFAULT_RULES` on `View` (`Game.view` populates `self.rules`, backward-compatible with all callers). `UniversalNeuralPolicy.act` / `act_batch` reads `view.rules`, projects `view.mask` to `239`-d universal mask, and maps universal template IDs back to local IDs via `univ_to_local[view.rules]` before returning.
- **R4 (Full-rank `direct_head` + Safe FiLM Normalizations):** Retain **full-rank `direct_head = Linear(hidden, 239)`** alongside the shared FiLM afterstate scorer (satisfying Proposition 2.2, zero straight collisions, while FiLM provides cross-`H` afterstate generalization), fix explicit `ego` slice indices, mask `empties_hand = (hand_size > 0.5) & (cards_left <= 0.5) & (~is_pass)`, and scale card/point features cleanly up to `H <= 27` / `pts <= 50`.
- **R5 (Exact Quotient-MDP `suit_active`):** Over `239` templates, compute `suit_active` from `hand_counts[top_r] > act_top_need[tpl]` (`>= 3` for pair-family), and when responding to a same-`(family, size, top_rank)` incumbent, require `>= 2` held cards of `top_r` with `suit > incumbent.top_suit`.
- **R6 (Zero-`NaN` Packed Recurrence & Explicit Ring Features):** Use learned `z_global_init` when `T = 0` (packing only `T >= 1` rows), learned `z_no_event` + `has_acted_k` when `count_k = 0`, safe zero-denominator tallies, explicit `N_max = 10` (covering all `H >= 5` tables since `10 * 5 = 50 <= 54`), and `pack_padded_sequence` (`lengths = N - 1 >= 1`) on `BiGRU_opp` so padded-batch and single-row outputs match bit-for-bit. Leave `history.py` untouched.
- **R7 (Sparse `UniversalBeliefAuxHead` + Masked Softmax + `_FastVecEnv` Oracle):** Gather only active `(b_idx, c_idx) = nonzero(unseen_mask)` (returning `0.0 * logits.sum()` when `|U_t| == 0`), mask `~opp_mask`, `opp_count == 0`, and `Stock` (when `draw_count == 0`) to `-1e9` before `F.cross_entropy`, and emit compact `int8[54]` card-location + `float32[N_max-1]` hidden-point targets from `_FastVecEnv`.
- **R8 (`N`-Symmetric Reward, `1/N` PFSP, Compact Int64 Events, Single-Pass PPO, `UniversalAgent` Schema):** Center `N`-player reward shaping so symmetric self-play expected return is `0` for all `N`; calibrate PFSP around `1/N` parity with winner-only credit; store compact `int64` `(seat, card_lo, card_hi, flags)` events (~`29×` less VRAM, expanded on-the-fly per minibatch); share one trunk/GRU pass between PPO and `UniversalBeliefAuxHead`; and persist `UniversalAgent` (`schema="universal_nh_v1"`, including `UniversalBeliefAuxHead`) cleanly alongside untouched `obs_version == 5` loading.
