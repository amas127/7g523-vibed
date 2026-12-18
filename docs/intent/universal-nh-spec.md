# Specification: Universal Stateless `(N, H)`-Invariant Architecture (`54 × 1` Deck)

> **Status:** Reconciled across 3 adversarial `doubt-driven-development` audit cycles (`31 / 31` findings resolved; ready for incremental TDD implementation).
> **Intent anchor:** [`docs/intent/universal-nh-architecture.md`](./universal-nh-architecture.md).
> **Audit log:** [`docs/intent/universal-nh-audit.md`](./universal-nh-audit.md).
> **Baseline contract:** Existing `RULES_REVISION = 3` (`rules_id = 2e36dbea44893696`), `OBS_VERSION = 5` checkpoints (`F1_40m`, 7-level ladder, `runs/paper_e2/`), and all existing tests remain 100% intact.

---

## 1. Overview & Unified Publication Story

This design lifts `obs_v5` + `ActCond` (`src/seven523/env.py`, `src/seven523/networks.py`) from a fixed $(N=2, H=7)$ vector layout to a **single weight-shape-invariant, stateless architecture** (`UniversalAgent`) covering the entire free-for-all `54 × 1` `7-Gui-5-2-3` table family:

$$\mathcal{T} = \big\{(N, H) \in \mathbb{Z}^2 : N \ge 2,\; H \ge 5,\; N \cdot H \le 54\big\} \quad (|\mathcal{T}| = 65 \text{ tables},\; N_{\max}=10,\; H_{\max}=27).$$

At $(N = 2, H = 7)$, the architecture specializes cleanly to the `obs_v5` + `ActCond` baseline:
- **Opponent ring:** cardinality $N - 1 = 1$ singleton sequence.
- **`UniversalBeliefAuxHead`:** $N$-way softmax over $\{Opp_1, \dots, Opp_{N-1}, \text{Stock}\}$ reduces at $N = 2$ to the 2-class `{Opp_1, Stock}` equivalent of `BeliefAuxHead` (with strict proper-scoring calibration, Proposition 2.3).
- **`UniversalActionConditionedHead`:** preserves full-rank `direct_head` ($d \ge M_{\text{univ}} = 318$, Proposition 2.2) plus shared FiLM afterstate scoring over dual $/H$ and $/27$ normalizations.
- **Exact Quotient-MDP masking (`--mask-inert-suit`):** extends Theorem 1 (`Definition 1.1`) algebraically to `PAIR` and `CONSECUTIVE_PAIRS` ($3\text{--}13$ pairs) and same-rank incumbent responses.
- **Reward (`terminal_win_nzs`):** reduces bit-for-bit to `terminal_win` at $N = 2$ while remaining strictly zero-sum ($\sum_i R_i \equiv 0$) for all $N \in \{2,\dots,10\}$.

---

## 2. Table Rules & `318`-Template `UNIVERSAL_CATALOG`

Module: `src/seven523/universal.py` (plus a 1-line bugfix in `src/seven523/actions.py:88`).

### 2.1 Domain & `rules_for_table(N, H)`
- `N_MAX = 10`, `H_MAX = 27`, `K_MAX = 9`, `T_MAX = 540` (`54 * N_MAX`).
- `rules_for_table(N, H) -> Rules`:
  - Rejects `bool` / non-integer types (`isinstance(x, (int, np.integer)) and not isinstance(x, bool)`), casts to builtin `int` so `rules_id()` JSON serialization never fails.
  - Enforces `N >= 2`, `H >= 5`, `N * H <= 54` (`ValueError` otherwise).
  - Returns:
    ```python
    Rules(
        num_players=N,
        hand_size=H,
        straight_max=min(H, 13),
        consecutive_pairs_max=max(3, min(H // 2, 13)),
    )
    ```
  - Note: Keeping `consecutive_pairs_max >= 3` leaves `Rules.__post_init__` (`src/seven523/rules.py:35-36`) and `tests/test_rules.py` untouched; at $H = 5$, `action_mask` disables 3-pair combos automatically because `len(hand) <= 5 < 6`.

### 2.2 Single Engine Fix (`src/seven523/actions.py:88`)
- Change `max_pairs = min(rules.consecutive_pairs_max, cycle // 2)` $\to$ `max_pairs = min(rules.consecutive_pairs_max, cycle)`.
- For every `Rules` with `consecutive_pairs_max <= 6` (including `DEFAULT_RULES`, all existing tests `134/121/173/212/251`, traces, and ratings), `build_catalog(rules)` is **bit-for-bit unchanged**.
- For $H \in \{14, \dots, 27\}$ (`consecutive_pairs_max` $\in \{7, \dots, 13\}$), `7..13` consecutive pairs (`14..26` cards) become playable per `RULES.md` §2 and `combos.py:classify`.

### 2.3 Canonical `318`-Template `UNIVERSAL_CATALOG`
- `MASTER_RULES = Rules(num_players=2, hand_size=27, straight_max=13, consecutive_pairs_max=13)` (`342` actions in `catalog_for(MASTER_RULES)`).
- `UNIVERSAL_CATALOG` filters out:
  - the `12` non-canonical cyclic rotations of the 13-card straight (`kind == STRAIGHT and len(ranks) == 13 and ranks[0] != NATURAL_ORDER[0]`), and
  - the `12` non-canonical cyclic rotations of the 13-pair consecutive pairs (`kind == CONSECUTIVE_PAIRS and len(ranks) == 13 and ranks[0] != NATURAL_ORDER[0]`).
- Result: **`M_univ = 318`** unique rank-multiset templates (`PASS` at index `317`) + `4` suits (`MultiDiscrete([318, 4])`).
- Canonical lookup key `_canonical_key(a) = (a.kind, tuple(sorted((int(r), c) for r, c in a.need)))` provides `@cache`-backed mappings for any valid `rules` (`2 <= N <= 10`, `1 <= H <= 27`, `N * H <= 54`):
  - `local_to_univ(rules) -> tuple[int, ...]`
  - `univ_to_local(rules) -> tuple[int, ...]` (maps canonical 13-rank full-cycle straight/pairs to local `start = 0`, and `-1` when absent in `catalog_for(rules)`).
  - `project_mask_to_univ(mask: int, rules: Rules) -> list[bool]` (length `322`: `0..317` projected from active local bits `< len(catalog_for(rules))`, `318..321` set to `True`).

---

## 3. Stateless `View.rules` Seam, Safety Guards, & Checkpoint Separation

### 3.1 `View.rules` (`src/seven523/game.py:122-141`)
- Add trailing keyword-defaulted `rules: Rules | None = None` to `View`.
- `Game.view` passes `rules=self.rules`. Synthetic `View(...)` callers without `rules=` get `None` (never silently assuming `H = 7`).

### 3.2 `NeuralPolicy` Universal Dispatch & Legacy Structural Guard (`src/seven523/networks.py`)
- `NeuralPolicy.__init__` sets `self._is_universal = bool(getattr(agent, "is_universal", False))` and skips `self.agent.obs_dim` buffer allocation when `True`.
- **Universal path (`act`, `act_batch`, `value_and_outcome`):**
  1. Effective rules: `r = v.rules if v.rules is not None else self.rules`.
  2. Validate: `2 <= r.num_players <= 10`, `1 <= r.hand_size <= 27`, `r.num_players * r.hand_size <= 54`, `r.total_points > 0`, `len(v.scores) == len(v.counts) == len(v.revealed) == r.num_players`, `0 <= v.seat < r.num_players`, `v.mask >= 0`.
  3. In `act` / `act_batch`, check `(v.mask & ((1 << len(catalog_for(r))) - 1)) != 0` — if `0`, raise `ValueError("NeuralPolicy was asked to act with no legal action")` (matching legacy behavior).
  4. Project `v.mask` via `project_mask_to_univ(v.mask, r)`, run batched `UniversalEncoder` + `UniversalAgent`, sample/argmax `(u, suit)`, and map `local_aid = univ_to_local(r)[u]` (`>= 0` and legal in `v.mask`).
  5. `value_and_outcome(v)` encodes `v` via `UniversalEncoder` and returns `(value, outcome)`.
- **Legacy path (`not self._is_universal`):**
  - In `act`, `act_batch`, and `value_and_outcome`, resolve `r = v.rules if v.rules is not None else self.rules` and assert `observation_dim(r.num_players) == self.agent.obs_dim` and `len(catalog_for(r)) == self._n0` (raising `ValueError` immediately if an `obs_v5` `(2, 7)` checkpoint is placed at `(2, 10)` or `(3, 7)`).

### 3.3 `FastCVecEnv` Guard (`src/seven523/fastenv.py:210-248`)
- `_can_use_fast_c` returns `False` whenever any opponent policy (direct `NeuralPolicy` or member inside `EpisodeMixturePolicy` / `MixturePolicy`) has `getattr(pol.agent, "is_universal", False)`, routing cleanly to Python vec-env.

### 3.4 Checkpoint Separation & CLI/Web Integration
- `save_agent` and `load_agent` stay strictly typed to legacy `obs_v5` `Agent` (zero impact on `warm_start_from`, `npnet.export_checkpoint`, `ismcts_policy_from_ckpt`, or `test_load_agent_rejects_a_missing_or_foreign_obs_version`).
- `save_universal_agent(path, agent, *, extra=None)` and `load_universal_agent(path, device="cpu")` handle `schema = "universal_nh_v1"` (restoring `reward_shaping` and `win_jump` attributes).
- `load_any_agent(path, device="cpu")`:
  - Loads payload with `weights_only=True`.
  - If `isinstance(payload, Mapping)` and `"schema"` in `payload`:
    - If `payload["schema"] == "universal_nh_v1"` $\to$ `load_universal_agent(path, device=device)`.
    - Else $\to$ `raise ValueError(f"unsupported checkpoint schema {payload['schema']!r}")`.
  - Else $\to$ calls `seven523.networks.load_agent(path, device=device)` via module attribute lookup (preserving `tests/test_arena.py`'s monkeypatch on `networks.load_agent`).
- `policies.py:policy_from_spec`, `play.py`, and `eval.py` call `load_any_agent`.
- `desktop.py` checks `is_universal_checkpoint(ckpt)` before `ismcts_policy_from_ckpt` and falls back to `policy_from_spec` for universal checkpoints.
- `web/table.py:1120` includes `"terminal_win_nzs"` in the `unified_jump` reward modes so live point-margin scaling (`1 + win_jump`) and `win_prob` remain exact.

---

## 4. Stateless Structured Input Encoding (`UniversalEncoder`, Zero-`NaN` & Pad-Exact)

### 4.1 Ego Core (`ego: float32[B, 165]` $\to$ `210`-d Trunk Input)
| Slice | Width | Contents |
|---|---:|---|
| `0:54` | 54 | `hand54` (binary multi-hot) |
| `54:69` | 15 | `inc_rank` (one-hot) |
| `69:73` | 4 | `inc_suit` (one-hot) |
| `73:79` | 6 | `inc_kind` (one-hot) |
| `79` | 1 | `inc_size / H` |
| `80` | 1 | `draw_count / 54.0` |
| `81` | 1 | `own_score / total_pts` |
| `82` | 1 | `trick_pts / total_pts` |
| `83` | 1 | `rem_pts / total_pts` |
| `84` | 1 | `point_hold / total_pts` |
| `85:139` | 54 | `unseen54` (binary multi-hot) |
| `139` | 1 | `1.0 / N` |
| `140` | 1 | `(N - 2) / 8.0` |
| `141` | 1 | `H / 27.0` |
| `142` | 1 | `len(hand) / H` |
| `143` | 1 | `inc_size / 27.0` |
| `144` | 1 | `float(v.last_player == v.seat)` |
| `145:164` | 19 | `ego_revealed` (`rank[15] + suit[4]` of `v.revealed[v.seat]`) |
| `164` | 1 | `float(v.revealed[v.seat] in v.hand)` |

Trunk enrichment (`+45` dims $\to$ `210`-d) reads explicit slices `ego[:, 0:54]`, `ego[:, 85:139]`, `ego[:, 80:81]`, and `H = (ego[:, 141:142] * 27.0).clamp(min=1.0)`:
- `hand_ranks = (hand54 @ card_to_rank) / 4.0` (15)
- `unseen_ranks = (unseen54 @ card_to_rank) / 4.0` (15)
- `hand_nat = ((hand54 @ card_to_nat) > 0.5).float()` (13)
- `hand_size_abs = hand54.sum(-1, keepdim=True) / 27.0` (1)
- `draw_empty = (ego[:, 80:81] <= 1e-6).float()` (1)

### 4.2 Compact $O(1)$-Cached Public Events (`event_records: int64[B, T_batch, 2]`, `event_lengths: int64[B]`)
- Truncates `plays = v.plays[-540:]` if `len(v.plays) > 540`.
- `@lru_cache(maxsize=65536)` `_card_tuple_info(cards: tuple[Card, ...]) -> tuple[int, int, int]` computes `(card_bitmask, kind_id, n_cards)` once per distinct played card tuple using `classify(cards, MASTER_RULES)` (`0..5` for `ComboKind`, `6` for pass/unclassified), eliminating $O(T^2)$ Python `classify` calls per episode.
- `word0` = 54-bit `card_bitmask`.
- `word1` bitfields:
  - `bits 0..3`: `rel_seat = (play.seat - v.seat) % N` (`0..9`)
  - `bits 4..7`: `N` (`2..10`)
  - `bits 8..10`: `kind_id` (`0..6`)
  - `bits 11..16`: `min(n_cards, 54)` (`0..54`)
  - `bit 17`: `is_pass`
  - `bit 18`: `opens_trick`
  - `bit 19`: `went_out`
- **NaN-safe GPU expansion (`float32[B, T_mb, 72]`, `T_mb = max(1, int(event_lengths.max().item()))`):**
  - Clamp `N_safe = N_unpacked.clamp(min=2).float()` and compute `valid_mask = (t_idx < event_lengths.unsqueeze(1))`.
  - Expand `cards[54]`, `kind[6]` (`kind_id < 6`), `size / 27.0`, `is_pass`, `opens_trick`, `went_out`, `[r==0, r==1, r==N-1, r/N_safe, (N_safe-r)/N_safe, sin(2*pi*r/N_safe), cos(2*pi*r/N_safe), 1/N_safe]`.
  - Multiply by `valid_mask.unsqueeze(-1).float()` **before** `event_mlp = Linear(72, 64) + SiLU + Linear(64, 64)` (`0` risk of `0.0 * NaN` in forward or backward).

### 4.3 Continuous, Zero-Pad-Leakage `GRU_global` (`d_e = 64`)
- Initialize `z_global = z_global_init.unsqueeze(0).expand(B, 64).clone()` and `h_seq = torch.zeros(B, T_mb, 64, device=device, dtype=dtype)`.
- `nz = torch.nonzero(event_lengths > 0, as_tuple=True)[0]`.
- Only `if nz.numel() > 0:`:
  - `packed = pack_padded_sequence(ev_emb[nz], event_lengths[nz].cpu(), batch_first=True, enforce_sorted=False)`
  - `h0 = z_global_init.view(1, 1, 64).expand(1, nz.numel(), 64).contiguous()`
  - `packed_out, h_n = gru_global(packed, h0)`
  - `unpacked, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=T_mb)`
  - `z_global[nz] = h_n.squeeze(0)` and `h_seq[nz] = unpacked`.
- For each opponent slot `k in 1..9`, `m_bk = valid_mask & (r_unpacked == k)`:
  - Where `count_bk = m_bk.sum(1, keepdim=True) > 0`: `z_mean_k = (h_seq * m_bk.unsqueeze(-1)).sum(1) / count_bk.clamp(min=1)` and `z_last_k` gathered from `h_seq` at `(m_bk.long() * (t_idx + 1)).argmax(dim=1)`.
  - Where `count_bk == 0`: learned `z_no_event (64,)`.
  - `has_acted_k = (count_bk > 0).float()`.

### 4.4 Opponent Ring (`opp_feats: float32[B, 9, 54]` + `opp_mask: bool[B, 9]`) $\to$ Packed `BiGRU_opp`
For `k in 1 .. N-1` (`s_k = (v.seat + k) % N`, `opp_mask[b, k-1] = True`; `False` and zeroed for `k >= N`):
1. `obs_v5` slice (`21`): `scores[s_k]/total_pts` (1), `counts[s_k]/H` (1), `revealed[s_k]` (`rank[15] + suit[4] = 19`).
2. Status & turn order (`4`): `counts[s_k]/27.0` (1), `float(counts[s_k] == 0)` (1), `float(v.last_player == s_k)` (1), `active_ahead_k = sum(1 for m in range(1, k) if counts[(v.seat + m) % N] > 0) / max(sum(1 for m in range(1, N) if counts[(v.seat + m) % N] > 0), 1)` (1).
3. Relative geometry (`6`): `[k==1, k==N-1, k/N, (N-k)/N, sin(2*pi*k/N), cos(2*pi*k/N)]`.
4. Constant-denominator tallies from `v.plays` (`23`): `played_ranks_by_k[15]/4` (15), `pts_played_by_k/100` (1), `cards_played_by_k/54` (1), `non_pass_by_k/27` (1), `passes_by_k/27` (1), `tricks_opened_by_k/27` (1), `went_out_by_k/5` (1), plus current-trick pass flags (both `0.0` whenever `v.incumbent is None`; when `v.incumbent is not None`, scan `v.plays` backward stopping at the latest `opens_trick == True` entry: `passed_in_current_trick_k` [1] and `passed_vs_current_incumbent_k` [1]).

Concatenated with `[z_last_k (64), z_mean_k (64), has_acted_k (1)]` (`183`-d) $\to$ `Linear(183, 128) + SiLU` (multiplied by `opp_mask.unsqueeze(-1).float()`) $\to$ `pack_padded_sequence(..., lengths=opp_mask.sum(1).clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)` $\to$ `BiGRU_opp(128, 64, bidirectional=True)` $\to$ `pad_packed_sequence(..., batch_first=True, total_length=9)` $\to$ `u_tilde: float32[B, 9, 128]` (masked by `opp_mask`), and `u_pool = concat(h_n[0], h_n[1], u_tilde.sum(1) / opp_mask.sum(1, keepdim=True).clamp(min=1))` (`256`-d).

---

## 5. `UniversalAgent`, `UniversalActionConditionedHead`, Exact `suit_active`, & `UniversalBeliefAuxHead`

### 5.1 Trunk & `UniversalActionConditionedHead` (`hidden = 512 >= 318`)
- `UniversalAgent(hidden=512, ...)` fuses `concat(ego_enriched [210], z_global [64], u_pool [256])` (`530`-d) through a 3-block Pre-Norm residual trunk $\to$ `hidden`.
- Enforces `hidden >= 318` whenever `use_direct=True` (Proposition 2.2 full-rank `direct_head`; optional `allow_low_rank_direct=False` override for small unit-test smoke networks).
- `UniversalActionConditionedHead` (`318` templates + `4` suits):
  - `act_static: float32[318, 25]`: `kind_onehot[7]`, `tot/27`, `top_rank/14`, `pts_spent/50`, `is_bomb`, `is_joker_bomb`, `natural_ranks_present[13]`.
  - `dyn_feat: float32[B, 318, 32]`:
    - `res_counts * 0.25` (15)
    - `tot / H` (1), `cards_left / H` (1), `cards_left / 27` (1)
    - `empties_hand = (hand_size > 0.5) & (cards_left <= 0.5) & (~act_is_pass)` (1)
    - `triggers_dig = empties_hand * draw_empty` (1)
    - `pts_left` (1)
    - `pairs_after / (0.5 * H)` (1), `pairs_after / 13.0` (1)
    - `bombs3_after / 6.0` (1), `bombs4_after / 6.0` (1), `joker_bomb_after` (1: `(res_counts[:,:,12] >= 0.5) & (res_counts[:,:,13] >= 0.5)`)
    - `breaks_pair` (1: pair count drops on a single-family `act_family == 0` play)
    - `breaks_bomb3` (1: `>=3`-count rank drops on non-bomb play)
    - `breaks_bomb4` (1: `4`-count rank drops on non-big-bomb play)
    - `breaks_joker_bomb` (1: joker bomb lost on single-joker play)
    - `singletons_after / H` (1), `singletons_after / 15.0` (1)
  - FiLM fusion (`state_film(hidden) -> gate, bias`) + `direct_head = Linear(hidden, 318)` + `extra_head = Linear(hidden, 4)`.

### 5.2 Exact Quotient-MDP `suit_active` (`mask_inert_suit=True` default)
Over the `318` templates:
- `top_r = act_top_rank[tpl]`, `top_need = act_top_need[tpl]` (`1` single/straight, `2` pair/consecutive_pairs, `0` bombs/pass).
- `same_rank_inc` is `True` iff incumbent is present (`ego[:, 73:79].sum(-1) > 0.5`), non-bomb (`ego[:, 77:79].sum(-1) < 0.5`), `inc_family == act_family[tpl]`, `round(ego[:, 143] * 27) == act_size[tpl]`, and `inc_top_rank == top_r`.
- `avail_above_inc` = count of held cards of `top_r` with `suit > inc_top_suit`.
- Exact Theorem 1 active condition:
  $$\text{suit\_active} = \text{act\_suit\_eligible}[\text{tpl}] \;\land\; (\text{hand\_counts}_{\text{top}} > \text{top\_need} + 0.5) \;\land\; \big(\neg\,\text{same\_rank\_inc} \lor (\text{avail\_above\_inc} > 1.5)\big).$$

### 5.3 Separate Training-Only `UniversalBeliefAuxHead`
- Kept outside `UniversalAgent.parameters()` (optionally persisted in `extra["belief_state_dict"]`).
- Modules: `card_opp_head = Linear(128, 54)` (`u_tilde -> [B, 9, 54].transpose(1, 2)`), `card_stock_head = Linear(hidden, 54)` (`[B, 54, 1]`), `pts_opp_head = Linear(128, 1)` (`[B, 9]`), `pts_stock_head = Linear(hidden, 1)` (`[B]`).
- Targets emitted on live decision states (`not state.done`) by `_UniversalVecEnv`:
  - `card_loc: int8[B, 54]` (`-1` if `unseen54[c] == 0`, `0..N-2` if in opponent `k=1..N-1`'s hand, `9` if in `draw_pile`)
  - `opp_hidden_pts: float32[B, 9]` (sum of point values of unseen cards in opponent `k`'s hand `/ total_pts`, `0.0` for `k >= N`)
  - `stock_pts: float32[B]` (sum of point values in `draw_pile` `/ total_pts`)
- Loss:
  - `dest_valid` (`bool[B, 10]`): columns `0..8` = `opp_mask & (opp_feats[:, :, 21] > 1e-6)`, column `9` = `(ego[:, 80] > 1e-6)`.
  - Active pairs `(b_idx, c_idx) = nonzero(card_loc >= 0)`: if `b_idx.numel() == 0`, `card_loss = logits.sum() * 0.0`; else `F.cross_entropy(logits[b_idx, c_idx].masked_fill(~dest_valid[b_idx], -1e9), card_loc[b_idx, c_idx].long())`.
  - Point MSE: `(((pred_opp_pts - opp_hidden_pts) ** 2) * opp_mask).sum() / opp_mask.sum().clamp(min=1) + ((pred_stock_pts - stock_pts) ** 2).mean()`.
- Computed in `src/seven523/universal_ppo.py` (`UniversalRolloutBatch`, `universal_ppo_update`) from the **single** forward pass `(logits, value, u_tilde, hidden) = agent.forward_with_context(...)`, leaving `ppo.py` untouched.

---

## 6. C99-Accelerated Multi-`(N, H)` Vectorized Engine (`_fastcore_nh.c` + `fastenv_nh.py`), Reward, & PFSP

- **C99 Bitboard Engine (`src/seven523/_fastcore_nh.c` + `src/seven523/fastenv_nh.py` `FastUniversalCVecEnv`):** Keeps 2-player `obs_v5` `_fastcore.c` untouched while providing a dedicated C99 bitboard engine for all 65 `(N, H)` tables (`uint64_t hands[10]`, `uint16_t` `318`-template masks/actions, `req_ranks[13]`, incremental $O(1)$ per-seat public tallies and `passed_in_trick_mask` / `passed_vs_inc_mask`, C-side encoding of `ego[165]`, `opp_feats[9, 54]`, `opp_mask[9]`, `event_records[T, 2]`, `univ_mask[322]`, oracle targets `card_loc[54]`, `opp_hidden_pts[9]`, `stock_pts`, and multi-policy neural opponent batching by `policy_id`). Paired with a Python fallback `_UniversalPyVecEnv` bit-exact with `Game` + `encode_universal_view`.
- **Zero-Learner-Turn Deal Guard:** Both `reset()` and `SAME_STEP` auto-reset loop `while any_zero_turn_done:` whenever an `N * H == 54` deal ends via Turn-1 opponent 撬底 before `learner` acts (skipping 0-turn episodes from `ep_returns` and PFSP, resampling `(N_next, H_next)` and active `opp_slots` before re-dealing). Guarantees every published state has `not state.done`, `match.seat == learner`, and `view.mask != 0`.
- **Stratified Turn-Balanced `(N, H)` Sampler:** Samples $N \in \{2,\dots,N_{\max}\}$ with weight $w(N) \propto \sqrt{N}$ (compensating for shorter learner episodes at large $N$), then $H$ uniformly from $\{5,\dots,\lfloor 54/N \rfloor\}$ (plus CLI `--nh-tables` override, e.g. `3x7` for C-accelerated multi-million-step 3-player training or `all` for all 65 tables).
- **`terminal_win_nzs` Reward:** `0.0` until `done`, then `margin + win_jump * rank_outcome`, where `margin = game.returns(state)[learner]` and `rank_outcome = (1 / (N - 1)) * sum_{j != learner} (1[S_learner > S_j] - 1[S_learner < S_j])` ($\sum_i R_i \equiv 0$, bounded in $[-(1+\text{win\_jump}), +(1+\text{win\_jump})]$, bit-identical to `terminal_win` at $N = 2$).
- **Pre-Reset PFSP Snapshot & `UniversalPfspTracker`:** Snapshots `(N_done, scores_done, active_member_ids)` *before* auto-resetting into `(N_next, H_next)`, clears unused `opp_slots[N_next - 1:]`, and records pairwise `(S_0 vs S_k)` outcomes in `UniversalPfspTracker` (`dict[str, list[float]]`, leaving `PfspController` untouched) with weight `1.0 / (N_done - 1)`. Legacy non-universal `--pool-member` checkpoints are rejected at CLI startup whenever any sampled table has `(N, H) != (2, 7)`.

---

## 7. Incremental Implementation Plan (4 TDD Slices)

1. **Slice 1 — Engine, Catalog, & `UniversalEncoder`:** `actions.py:88` 1-line fix + `View.rules` + `src/seven523/universal.py` (`rules_for_table`, `UNIVERSAL_CATALOG`, `local_to_univ`/`univ_to_local`, `encode_universal_view`/`encode_universal_oracle`, `UniversalPfspTracker`) + property tests across all 65 `(N, H)` tables, `T=0`, all-pass, empty hand, and `terminal_win_nzs`.
2. **Slice 2 — `UniversalAgent`, `UniversalBeliefAuxHead`, & Seams:** `src/seven523/universal_net.py` (`UniversalAgent` `hidden=512`, `UniversalActionConditionedHead`, exact `suit_active` with brute-force `Game.step` equivalence test, `UniversalBeliefAuxHead` with `|U_t| == 0` finite-grad test), `NeuralPolicy` dispatch + legacy structural guard, `fastenv.py` guard, and `load_any_agent` (`policies`/`play`/`eval`/`desktop`/`web`).
3. **Slice 3 — C99 Multi-`(N, H)` Bitboard Engine:** `src/seven523/_fastcore_nh.c` + `src/seven523/fastenv_nh.py` (`FastUniversalCVecEnv` + `_UniversalPyVecEnv`) + bit-for-bit parity tests against Python `Game` + `encode_universal_view` across `(2, 7)`, `(3, 7)`, `(4, 9)`, `(5, 5)`, `(2, 16)`, `(6, 9)` and `(9, 6)` zero-turn stress test.
4. **Slice 4 — Multi-`(N, H)` PPO, Trainer, & Benchmark:** `src/seven523/universal_ppo.py` + `src/seven523/train_universal.py` + end-to-end tests + 16,384-step C+CUDA throughput verification on `3x7` and `all`.
