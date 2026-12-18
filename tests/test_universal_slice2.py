"""Slice 2 tests for ``UniversalAgent``, ``UniversalBeliefAuxHead``, and seams."""
from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from seven523.actions import action_mask, catalog_for
from seven523.cards import Card, Rank, Suit
from seven523.combos import ComboKind, classify
from seven523.game import Game, GameState, Phase, View
from seven523.networks import Agent, NeuralPolicy, load_agent, save_agent
from seven523.rules import DEFAULT_RULES
from seven523.universal import (
    NUM_UNIV_TEMPLATES,
    encode_universal_oracle,
    encode_universal_view,
    encode_universal_views,
    local_to_univ,
    project_mask_to_univ,
    rules_for_table,
)
from seven523.universal_net import (
    UniversalAgent,
    UniversalBeliefAuxHead,
    UniversalEventCache,
    UniversalPolicyBank,
    exact_universal_suit_active,
    is_universal_checkpoint,
    load_any_agent,
    save_universal_agent,
)


def _to_tensors(enc: dict[str, np.ndarray]):
    return (
        torch.from_numpy(enc["ego"]),
        torch.from_numpy(enc["opp_feats"]),
        torch.from_numpy(enc["opp_mask"]),
        torch.from_numpy(enc["event_records"]),
        torch.from_numpy(enc["event_lengths"]),
    )


def test_universal_agent_rank_enforcement_and_padded_batch_identity() -> None:
    with pytest.raises(ValueError, match="Proposition 2.2"):
        UniversalAgent(hidden=128, use_direct=True)

    torch.manual_seed(0)
    agent = UniversalAgent(hidden=64, use_direct=True, allow_low_rank_direct=True).eval()

    # Build 3 heterogeneous views: (2, 7) at T=0, (4, 9) mid-game, (6, 9) mid-game
    views: list[View] = []
    for n, h, steps, seed in [(2, 7, 0, 1), (4, 9, 5, 2), (6, 9, 8, 3)]:
        r = rules_for_table(n, h)
        g = Game(r)
        s = g.new(random.Random(seed))
        rng = random.Random(seed + 99)
        for _ in range(steps):
            if s.done:
                break
            m = action_mask(s.hands[s.current], s.incumbent, r)
            legal = [i for i in range(len(catalog_for(r))) if (m >> i) & 1]
            s, _ = g.step(s, rng.choice(legal))
        if s.done:
            s = g.new(random.Random(seed + 500))
        views.append(g.view(s, s.current))

    batch_enc = encode_universal_views(views)
    b_logits, b_val, b_u, b_h = agent.forward_with_context(*_to_tensors(batch_enc))
    assert b_logits.shape == (3, NUM_UNIV_TEMPLATES + 4)
    assert b_u.shape == (3, 9, 128)

    for i, v in enumerate(views):
        s_enc = encode_universal_view(v)
        s_logits, s_val, s_u, s_h = agent.forward_with_context(*_to_tensors(s_enc))
        assert torch.allclose(b_logits[i : i + 1], s_logits, atol=1e-5)
        assert torch.allclose(b_val[i : i + 1], s_val, atol=1e-5)
        assert torch.allclose(b_u[i : i + 1], s_u, atol=1e-5)
        assert torch.allclose(b_h[i : i + 1], s_h, atol=1e-5)


def test_finite_gradients_on_t0_zero_unseen_and_mixed_batches() -> None:
    torch.manual_seed(1)
    agent = UniversalAgent(hidden=64, use_direct=True, allow_low_rank_direct=True)
    belief = UniversalBeliefAuxHead(opp_dim=128, trunk_dim=64)

    # 1. T=0 + |U_t| == 0 synthetic live state (all remaining opponent cards are revealed)
    r3 = rules_for_table(3, 7)
    rev0 = Card(Rank.R4, Suit.DIAMOND)
    rev1 = Card(Rank.R4, Suit.CLUB)
    rev2 = Card(Rank.R4, Suit.HEART)
    state_zero_unseen = GameState(
        hands=(
            frozenset({Card(Rank.R7, Suit.SPADE)}),
            frozenset({rev1}),
            frozenset({rev2}),
        ),
        draw_pile=(),
        scores=(50, 30, 20),
        trick_points=0,
        trick_cards=(),
        revealed=(rev0, rev1, rev2),
        current=0,
        incumbent=None,
        last_player=None,
        collected=51,
        phase=Phase.PLAY,
        played=(),
        empty_order=(),
        plays=(),
    )
    v_zero_u = Game(r3).view(state_zero_unseen, 0)
    cloc_zu, opts_zu, spts_zu = encode_universal_oracle(state_zero_unseen, 0, r3)
    assert np.all(cloc_zu == -1)

    # 2. Normal live (5, 10) state with plays
    r5 = rules_for_table(5, 10)
    g5 = Game(r5)
    s5 = g5.new(random.Random(42))
    m5 = action_mask(s5.hands[s5.current], s5.incumbent, r5)
    s5, _ = g5.step(s5, next(i for i in range(len(catalog_for(r5))) if (m5 >> i) & 1))
    v5 = g5.view(s5, s5.current)
    cloc5, opts5, spts5 = encode_universal_oracle(s5, s5.current, r5)

    enc = encode_universal_views([v_zero_u, v5])
    ego, opp_f, opp_m, ev_r, ev_l = _to_tensors(enc)
    masks = torch.from_numpy(
        np.stack([project_mask_to_univ(v_zero_u.mask, r3), project_mask_to_univ(v5.mask, r5)])
    )
    act, lp, ent, val, u_tilde, trunk_h = agent.get_action_and_value_universal(
        ego, opp_f, opp_m, ev_r, ev_l, masks, mask_inert_suit=True
    )
    assert act.shape == (2, 2)
    b_loss = belief.loss(
        u_tilde,
        trunk_h,
        ego,
        opp_f,
        opp_m,
        torch.from_numpy(np.stack([cloc_zu, cloc5])),
        torch.from_numpy(np.stack([opts_zu, opts5])),
        torch.tensor([spts_zu, spts5], dtype=torch.float32),
    )
    loss = -(lp.mean() + 0.01 * ent.mean()) + val.pow(2).mean() + b_loss
    loss.backward()
    for p in list(agent.parameters()) + list(belief.parameters()):
        if p.grad is not None:
            assert torch.all(torch.isfinite(p.grad))


def test_exact_universal_suit_active_matches_game_step_equivalence() -> None:
    rng = random.Random(123)
    for n, h in [(2, 7), (3, 7), (4, 11), (2, 16)]:
        r = rules_for_table(n, h)
        g = Game(r)
        l2u = local_to_univ(r)
        for ep in range(4):
            s = g.new(random.Random(n * 1000 + h * 10 + ep))
            for _ in range(15):
                if s.done:
                    break
                v = g.view(s, s.current)
                enc = encode_universal_view(v)
                ego = torch.from_numpy(enc["ego"])
                legal = [i for i in range(len(catalog_for(r))) if (v.mask >> i) & 1]
                for loc_id in legal:
                    u_id = l2u[loc_id]
                    pred_active = bool(
                        exact_universal_suit_active(ego, torch.tensor([u_id])).item() > 0.5
                    )
                    outcomes = {g.step(s, loc_id, suit=st)[0] for st in range(4)}
                    true_active = len(outcomes) > 1
                    assert pred_active == true_active, (
                        f"Mismatch on ({n},{h}) loc={loc_id} ({catalog_for(r)[loc_id]}): "
                        f"pred={pred_active}, true={true_active}, inc={s.incumbent}"
                    )
                s, _ = g.step(s, rng.choice(legal))

    # Explicit synthetic test for PAIR with R7 vs lower-suit pair incumbent
    r2 = rules_for_table(2, 7)
    g2 = Game(r2)
    hand0 = frozenset({
        Card(Rank.R7, Suit.DIAMOND),
        Card(Rank.R7, Suit.HEART),
        Card(Rank.R7, Suit.SPADE),
    })
    inc = classify([Card(Rank.R7, Suit.CLUB), Card(Rank.R6, Suit.CLUB)])
    # Use valid pair incumbent: ♦4 ♣4 vs 3 sevens? No, ♦7 ♣7 incumbent vs {♦7, ♥7, ♠7}
    inc_pair = classify([Card(Rank.R7, Suit.DIAMOND), Card(Rank.R7, Suit.CLUB)])
    assert inc_pair is not None
    s_syn = GameState(
        hands=(
            frozenset({Card(Rank.R7, Suit.HEART), Card(Rank.R7, Suit.SPADE), Card(Rank.R4, Suit.DIAMOND)}),
            frozenset({Card(Rank.R6, Suit.DIAMOND)}),
        ),
        draw_pile=(),
        scores=(0, 0),
        trick_points=0,
        trick_cards=(),
        revealed=(Card(Rank.R4, Suit.DIAMOND), Card(Rank.R6, Suit.DIAMOND)),
        current=0,
        incumbent=inc_pair,
        last_player=1,
        collected=0,
        phase=Phase.PLAY,
    )
    v_syn = g2.view(s_syn, 0)
    enc_syn = encode_universal_view(v_syn)
    pair_r7_loc = next(
        i for i, a in enumerate(catalog_for(r2))
        if a.kind is ComboKind.PAIR and a.ranks == (Rank.R7,)
    )
    # Held R7s are ♥7, ♠7 (only 2 cards == top_need) -> single realization -> INERT!
    assert exact_universal_suit_active(
        torch.from_numpy(enc_syn["ego"]), torch.tensor([local_to_univ(r2)[pair_r7_loc]])
    ).item() == 0.0


def test_legacy_structural_guard_and_universal_checkpoint_roundtrip(tmp_path) -> None:
    # 1. Universal checkpoint save/load + NeuralPolicy across (2,7) and (4,9)
    agent = UniversalAgent(hidden=64, use_direct=True, allow_low_rank_direct=True)
    agent.reward_shaping = "terminal_win_nzs"
    agent.win_jump = 1.0
    pt_path = tmp_path / "univ.pt"
    save_universal_agent(pt_path, agent, extra={"args": {"reward_shaping": "terminal_win_nzs", "win_jump": 1.0}})
    assert is_universal_checkpoint(pt_path)

    loaded, _ = load_any_agent(pt_path)
    assert getattr(loaded, "is_universal", False)
    assert getattr(loaded, "reward_shaping") == "terminal_win_nzs"

    pol = NeuralPolicy(loaded, DEFAULT_RULES, sample=False)
    for n, h in [(2, 7), (4, 9), (2, 16)]:
        r = rules_for_table(n, h)
        g = Game(r)
        s = g.new(random.Random(n + h))
        v = g.view(s, s.current)
        aid, suit = pol.act(v)
        assert (v.mask >> aid) & 1
        assert suit in (0, 1, 2, 3)
        val, out = pol.value_and_outcome(v)
        assert np.isfinite(val) and out is None

    # 2. Legacy obs_v5 NeuralPolicy must fail loudly on (2, 10) and (3, 7)
    leg_agent = Agent(161, (134, 4), hidden=16)
    leg_path = tmp_path / "leg.pt"
    save_agent(leg_path, leg_agent)
    assert not is_universal_checkpoint(leg_path)
    for n, h in [(2, 10), (3, 7)]:
        r_bad = rules_for_table(n, h)
        leg_pol = NeuralPolicy(leg_agent, r_bad)
        s_bad = Game(r_bad).new(random.Random(0))
        v_bad = Game(r_bad).view(s_bad, s_bad.current)
        with pytest.raises(ValueError, match="legacy obs_v5 checkpoint"):
            leg_pol.act(v_bad)

    # 3. Unknown schema must raise ValueError cleanly
    bad_path = tmp_path / "bad_schema.pt"
    torch.save({"schema": "future_v99"}, bad_path)
    with pytest.raises(ValueError, match="unsupported checkpoint schema"):
        load_any_agent(bad_path)


def test_incremental_event_cache_matches_stateless_forward() -> None:
    from seven523.universal_net import UniversalEventCache

    torch.manual_seed(7)
    agent = UniversalAgent(hidden=64, use_direct=True, allow_low_rank_direct=True).eval()
    cache = UniversalEventCache(2, event_dim=agent.event_dim, device="cpu")

    # Play 2 concurrent games: (2, 7) and (3, 7)
    tables = [rules_for_table(2, 7), rules_for_table(3, 7)]
    games = [Game(r) for r in tables]
    states = [games[0].new(random.Random(11)), games[1].new(random.Random(22))]
    cursors = [[0] * 10, [0] * 10]
    rng = random.Random(33)

    for step in range(25):
        for env_i in range(2):
            if states[env_i].done:
                states[env_i] = games[env_i].new(random.Random(100 + step + env_i))
                cursors[env_i] = [0] * 10
                cache.reset_env(env_i)

        if step == 12:
            # Perturb weights and reset pid=1-style seat 0 cursors mid-game
            with torch.no_grad():
                agent.critic.weight.add_(0.01)
            for env_i in range(2):
                cursors[env_i][states[env_i].current] = 0
                cache.reset_slots(torch.tensor([env_i * 10 + states[env_i].current]))

        views = [games[i].view(states[i], states[i].current) for i in range(2)]
        full_enc = encode_universal_views(views)
        f_logits, f_val, _, _ = agent.forward_with_context(*_to_tensors(full_enc))

        # Build delta views with only plays[cursor:]
        delta_views = []
        slot_ids = []
        for i in range(2):
            v = views[i]
            cur = cursors[i][v.seat]
            delta_views.append(
                View(
                    seat=v.seat,
                    hand=v.hand,
                    mask=v.mask,
                    incumbent=v.incumbent,
                    current=v.current,
                    scores=v.scores,
                    counts=v.counts,
                    draw_count=v.draw_count,
                    revealed=v.revealed,
                    trick_cards=v.trick_cards,
                    played=v.played,
                    last_player=v.last_player,
                    done=v.done,
                    plays=v.plays[cur:],
                    rules=v.rules,
                )
            )
            cursors[i][v.seat] = len(v.plays)
            slot_ids.append(i * 10 + v.seat)

        d_enc = encode_universal_views(delta_views)
        d_evl = torch.from_numpy(d_enc["event_lengths"])
        c_logits, c_val = agent.forward_cached(
            torch.tensor(slot_ids, dtype=torch.long),
            torch.from_numpy(full_enc["ego"]),
            torch.from_numpy(full_enc["opp_feats"]),
            torch.from_numpy(full_enc["opp_mask"]),
            torch.from_numpy(d_enc["event_records"]),
            d_evl,
            cache,
            max_delta_len=int(d_evl.max().item()),
        )
        assert torch.allclose(c_logits, f_logits, atol=1e-5)
        assert torch.allclose(c_val, f_val, atol=1e-5)

        for i in range(2):
            legal = [a for a in range(len(catalog_for(tables[i]))) if (views[i].mask >> a) & 1]
            states[i], _ = games[i].step(states[i], rng.choice(legal))


def test_active_template_slicing_matches_full_318_masked_logits_and_grads() -> None:
    torch.manual_seed(9)
    r3 = rules_for_table(3, 7)
    active_idx = torch.tensor(sorted(set(local_to_univ(r3))), dtype=torch.long)

    g = Game(r3)
    s = g.new(random.Random(55))
    v = g.view(s, s.current)
    enc = encode_universal_view(v)
    mask = torch.from_numpy(project_mask_to_univ(v.mask, r3)).unsqueeze(0)
    ego, oppf, oppm, evr, evl = _to_tensors(enc)

    a1 = UniversalAgent(hidden=64, use_direct=True, allow_low_rank_direct=True)
    a2 = UniversalAgent(hidden=64, use_direct=True, allow_low_rank_direct=True)
    a2.load_state_dict(a1.state_dict())

    fixed_act = torch.tensor([[int(active_idx[0].item())], [2]])
    _, lp1, ent1, v1, _, _ = a1.get_action_and_value_universal(
        ego, oppf, oppm, evr, evl, mask, fixed_act, active_tpl_idx=None
    )
    _, lp2, ent2, v2, _, _ = a2.get_action_and_value_universal(
        ego, oppf, oppm, evr, evl, mask, fixed_act, active_tpl_idx=active_idx
    )
    assert torch.allclose(lp1, lp2, atol=1e-5)
    assert torch.allclose(ent1, ent2, atol=1e-5)
    assert torch.allclose(v1, v2, atol=1e-5)

    (lp1 + ent1 + v1.sum()).backward()
    (lp2 + ent2 + v2.sum()).backward()
    for (n1, p1), (_, p2) in zip(a1.named_parameters(), a2.named_parameters()):
        if p1.grad is not None or p2.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"grad mismatch on {n1}"


def test_forward_cached_turn0_nonzero_z_init_parity() -> None:
    torch.manual_seed(17)
    agent = UniversalAgent(hidden=64, use_direct=True, allow_low_rank_direct=True).eval()
    with torch.no_grad():
        agent.z_global_init.normal_(0.0, 0.5)
        agent.z_no_event.normal_(0.0, 0.5)

    r = rules_for_table(3, 7)
    g = Game(r)
    s = g.new(random.Random(42))
    v0 = g.view(s, s.current)
    enc0 = encode_universal_view(v0)
    ego0, oppf0, oppm0, evr0, evl0 = _to_tensors(enc0)

    cache = UniversalEventCache(1, max_players=10, event_dim=agent.event_dim, device="cpu")
    # Pre-poison cache slot 0 to verify Turn-0 initialization overwrites it
    cache.h_gru[0].fill_(99.0)
    cache.ev_sum[0].fill_(99.0)
    cache.ev_last[0].fill_(99.0)
    cache.ev_cnt[0].fill_(99)

    slot_ids = torch.tensor([0], dtype=torch.long)
    c_lg0, c_v0 = agent.forward_cached(
        slot_ids, ego0, oppf0, oppm0, evr0, evl0, cache, max_delta_len=int(evl0.max().item())
    )
    f_lg0, f_v0, _, _ = agent.forward_with_context(ego0, oppf0, oppm0, evr0, evl0)
    assert torch.allclose(c_lg0, f_lg0, atol=1e-5)
    assert torch.allclose(c_v0, f_v0, atol=1e-5)
    assert torch.allclose(cache.h_gru[0], agent.z_global_init, atol=1e-6)
    assert (cache.ev_cnt[0] == 0).all()

    # Advance 3 steps so delta_len > 0 on Turn 1
    rng = random.Random(43)
    for _ in range(3):
        if s.done:
            break
        v = g.view(s, s.current)
        legal = [a for a in range(len(catalog_for(r))) if (v.mask >> a) & 1]
        s, _ = g.step(s, rng.choice(legal))

    v1 = g.view(s, s.current)
    enc1 = encode_universal_view(v1)
    ego1, oppf1, oppm1, evr1, evl1 = _to_tensors(enc1)
    d_start = int(evl0.item())
    d_len = int(evl1.item()) - d_start
    d_evr = evr1[:, d_start : d_start + max(1, d_len)]
    d_evl = torch.tensor([d_len], dtype=torch.long)

    c_lg1, c_v1 = agent.forward_cached(
        slot_ids, ego1, oppf1, oppm1, d_evr, d_evl, cache, max_delta_len=d_len
    )
    f_lg1, f_v1, _, _ = agent.forward_with_context(ego1, oppf1, oppm1, evr1, evl1)
    assert torch.allclose(c_lg1, f_lg1, atol=1e-5)
    assert torch.allclose(c_v1, f_v1, atol=1e-5)


@pytest.mark.parametrize("use_direct,slice_active", [(True, True), (False, False)])
def test_universal_policy_bank_exact_parity(use_direct: bool, slice_active: bool) -> None:
    torch.manual_seed(23)
    models = []
    for _ in range(3):
        m = UniversalAgent(hidden=64, blocks=2, use_direct=use_direct, allow_low_rank_direct=True).eval()
        with torch.no_grad():
            m.z_global_init.normal_(0.0, 0.3)
            m.z_no_event.normal_(0.0, 0.3)
        models.append(m)

    r = rules_for_table(3, 7)
    active_idx = (
        torch.tensor(sorted(set(local_to_univ(r))), dtype=torch.long) if slice_active else None
    )
    g = Game(r)
    rng = random.Random(77)
    states = [g.new(random.Random(10 + i)) for i in range(6)]
    p_np = np.array([0, 1, 2, 0, 2, 1], dtype=np.int64)
    slot_ids = torch.arange(6, dtype=torch.long)

    cache_ref = UniversalEventCache(6, max_players=10, event_dim=models[0].event_dim, device="cpu")
    cache_bnk = UniversalEventCache(6, max_players=10, event_dim=models[0].event_dim, device="cpu")
    bank = UniversalPolicyBank(models, device=torch.device("cpu"), amp=False)

    prev_lens = np.zeros(6, dtype=np.int64)
    for step_idx in range(2):
        views = [g.view(st, st.current) for st in states]
        encs = [encode_universal_view(v) for v in views]
        ego = torch.from_numpy(np.concatenate([e["ego"] for e in encs], axis=0))
        oppf = torch.from_numpy(np.concatenate([e["opp_feats"] for e in encs], axis=0))
        oppm = torch.from_numpy(np.concatenate([e["opp_mask"] for e in encs], axis=0))

        # Delta events relative to previous step
        cur_lens = np.array([int(e["event_lengths"][0]) for e in encs], dtype=np.int64)
        d_lens = cur_lens - prev_lens
        max_d = int(d_lens.max())
        d_evr = torch.zeros((6, max(1, max_d), 2), dtype=torch.int64)
        for i, e in enumerate(encs):
            if d_lens[i] > 0:
                d_evr[i, : d_lens[i]] = torch.from_numpy(
                    e["event_records"][0, prev_lens[i] : cur_lens[i]]
                )
        d_evl = torch.from_numpy(d_lens)
        prev_lens = cur_lens

        ref_lg = torch.empty((6, NUM_UNIV_TEMPLATES + 4), dtype=torch.float32)
        ref_v = torch.empty((6, 1), dtype=torch.float32)
        for p in range(3):
            idx = torch.from_numpy(np.flatnonzero(p_np == p))
            lg_p, v_p = models[p].forward_cached(
                slot_ids[idx],
                ego[idx],
                oppf[idx],
                oppm[idx],
                d_evr[idx],
                d_evl[idx],
                cache_ref,
                max_delta_len=max_d,
                active_tpl_idx=active_idx,
            )
            ref_lg[idx] = lg_p
            ref_v[idx] = v_p

        bnk_lg, bnk_v = bank.forward_cached(
            p_np,
            slot_ids,
            ego,
            oppf,
            oppm,
            d_evr,
            d_evl,
            cache_bnk,
            max_delta_len=max_d,
            active_tpl_idx=active_idx,
        )

        assert torch.allclose(bnk_lg, ref_lg, atol=1e-5), f"step {step_idx} logits mismatch"
        assert torch.allclose(bnk_v, ref_v, atol=1e-5), f"step {step_idx} value mismatch"
        assert torch.allclose(cache_bnk.h_gru, cache_ref.h_gru, atol=1e-5)
        assert torch.allclose(cache_bnk.ev_sum, cache_ref.ev_sum, atol=1e-5)
        assert torch.allclose(cache_bnk.ev_last, cache_ref.ev_last, atol=1e-5)
        assert torch.equal(cache_bnk.ev_cnt, cache_ref.ev_cnt)

        # Step games 4 times so step 1 has max_d > 0
        for _ in range(4):
            for i in range(6):
                if not states[i].done:
                    v_i = g.view(states[i], states[i].current)
                    legal = [a for a in range(len(catalog_for(r))) if (v_i.mask >> a) & 1]
                    states[i], _ = g.step(states[i], rng.choice(legal))


def test_length_bucketed_event_gru_exact_grad_parity() -> None:
    torch.manual_seed(31)
    bsz, t_mb, k_w = 80, 95, 3
    a_buck = UniversalAgent(hidden=64, blocks=2, use_direct=True, allow_low_rank_direct=True)
    a_ref = UniversalAgent(hidden=64, blocks=2, use_direct=True, allow_low_rank_direct=True)
    a_ref.load_state_dict(a_buck.state_dict())

    ego = torch.rand(bsz, 165)
    oppf = torch.randn(bsz, k_w, 54)
    oppm = torch.ones(bsz, k_w, dtype=torch.bool)
    evr = torch.zeros(bsz, t_mb, 2, dtype=torch.int64)
    evr[:, :, 0] = 1  # single card bit
    evr[:, :, 1] = (1 & 0xF) | (4 << 4)  # rel_seat=1, N=4
    evl = torch.cat([torch.randint(0, 38, (45,)), torch.randint(42, 96, (35,))])

    lg1, v1, u1, th1 = a_buck.forward_with_context(ego, oppf, oppm, evr, evl)
    zg, zl, zm, ha = a_ref._encode_event_chunk(evr, evl, k_w, ego.dtype)
    lg2, v2, u2, th2 = a_ref._encode_opp_and_trunk(ego, oppf, oppm, zg, zl, zm, ha)

    assert torch.allclose(lg1, lg2, atol=1e-5)
    assert torch.allclose(v1, v2, atol=1e-5)
    assert torch.allclose(u1, u2, atol=1e-5)
    assert torch.allclose(th1, th2, atol=1e-5)

    (lg1.sum() + v1.sum()).backward()
    (lg2.sum() + v2.sum()).backward()
    for (n1, p1), (_, p2) in zip(a_buck.named_parameters(), a_ref.named_parameters()):
        if p1.grad is not None or p2.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"grad mismatch on {n1}"


def test_get_value_skips_actor_cleanly() -> None:
    torch.manual_seed(37)
    agent = UniversalAgent(hidden=64, blocks=2, use_direct=True, allow_low_rank_direct=True).eval()
    r = rules_for_table(3, 7)
    g = Game(r)
    s = g.new(random.Random(12))
    enc = encode_universal_view(g.view(s, s.current))
    ego, oppf, oppm, evr, evl = _to_tensors(enc)
    v_fast = agent.get_value(ego, oppf, oppm, evr, evl)
    _, v_full, _, _ = agent.forward_with_context(ego, oppf, oppm, evr, evl)
    assert torch.allclose(v_fast, v_full, atol=1e-6)
