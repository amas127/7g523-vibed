"""``7g523-web`` tests: the JSON projection, the table session, HTTP and CLI.

Everything here is torch-free and offline: the pool is injected (a ``random``
anchor plus one scripted rung), the trace channel is disabled, and artifacts go
to ``tmp_path``.  The free-play traces are replayed through the engine's own
replay path so the step-driven recording is verified, not just parsed.
"""
from __future__ import annotations

import json
import random
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from seven523.cards import Card, Rank, Suit
from seven523.combos import classify
from seven523.placement import Opponent
from seven523.play import replay_trace
from seven523.policies import RandomBot
from seven523.rules import DEFAULT_RULES, rules_id
from seven523.trace import load_trace
from seven523.web import (
    PROTO_VERSION,
    TableSession,
    WebConfig,
    build_parser,
    hand_key,
)
from seven523.web.server import make_handler
from seven523.web.view import combo_label

SILENT = lambda *args, **kwargs: None  # noqa: E731
ROOT = Path(__file__).resolve().parents[1]

#: Deal-twin metadata mirroring the run-local launcher's pin.
TWIN_BASE_SPEC = "ckpt:runs/ei2_value_t5/t_leafq/critic.pt"
TWIN_PARAMS = {
    "trunc_ply": 5,
    "rollout_k": 32,
    "max_candidates": 6,
    "max_rollout_ply": 400,
    "value_ckpt": "runs/ei2_value_t5/t_leafq/critic.pt",
}
RATED_SPEC = "rolloutt:runs/ei2_value_t5/t_leafq/critic.pt"
SEARCH_OPTIONS = {
    "trunc_ply": {"min": 0, "max": 40, "default": 5},
    "rollout_k": {"min": 1, "max": 64, "default": 32},
}


def _patch_no_torch_policy(monkeypatch, calls=None) -> None:
    """Route raw ``policy_from_spec`` calls to a scripted bot, pretend torch."""
    import seven523.web.table as table_module

    def fake(spec, rules=DEFAULT_RULES, seed=None, device="cpu"):
        if calls is not None:
            calls.append(spec)
        return RandomBot(random.Random(seed))

    monkeypatch.setattr(table_module, "torch_available", lambda: True)
    monkeypatch.setattr(table_module, "policy_from_spec", fake)


def _table(
    tmp_path: Path,
    *,
    opponents=None,
    prior=None,
    policy_factory=None,
    search=None,
    can_build_spec=None,
    plugin=None,
) -> TableSession:
    """A torch-free table at ``tmp_path`` with an injected pool."""
    opponents = opponents or (
        Opponent("random", 0.0, anchor=True),
        Opponent("lvl1", 100.0, spec="random"),
    )
    anchors = {"random": 0.0}
    web_config = WebConfig(
        manifest=tmp_path / "manifest.json",
        prior=None,
        sessions_dir=tmp_path / "ranked",
        free_traces_dir=tmp_path / "free",
        profile_path=tmp_path / "profile.json",
        seed=0,
        policy_factory=policy_factory,
        search=search,
        can_build_spec=can_build_spec,
        plugin=plugin,
    )
    return TableSession(
        web_config,
        opponents=opponents,
        anchors=anchors,
        prior=prior,
        rng=random.Random(0),
        run_id="test",
    )


def _first_legal(table: TableSession) -> None:
    legal = table.snapshot()["legal"]
    table.apply_action({"action_id": legal[0]["action_id"]})


def _play_free_to_end(table: TableSession, *, opponent_id="random", seat=0) -> None:
    table.start({"mode": "free", "opponent_id": opponent_id, "seat": seat, "seed": 7})
    guard = 0
    while table.phase == "human":
        _first_legal(table)
        guard += 1
        assert guard < 200, "game did not finish"
    assert table.phase == "game_over"


# -- projection --------------------------------------------------------------


def test_hand_key_is_natural_order():
    hand = [
        Card(Rank.R2, Suit.DIAMOND),
        Card(Rank.RK, Suit.CLUB),
        Card(Rank.R3, Suit.SPADE),
        Card(Rank.R5, Suit.HEART),
        Card(Rank.BIG_JOKER),
        Card(Rank.SMALL_JOKER),
        Card(Rank.RA, Suit.CLUB),
    ]
    assert [str(card) for card in sorted(hand, key=hand_key)] == [
        "♠3",
        "♥5",
        "♣K",
        "♣A",
        "♦2",
        "小王",
        "大王",
    ]


def test_combo_label_reads_runs_along_the_cycle():
    combo = classify(
        (
            Card(Rank.RQ, Suit.SPADE),
            Card(Rank.RK, Suit.HEART),
            Card(Rank.RA, Suit.CLUB),
            Card(Rank.R2, Suit.DIAMOND),
            Card(Rank.R3, Suit.SPADE),
        ),
        DEFAULT_RULES,
    )
    assert combo is not None
    assert combo_label(combo) == "顺子 Q-K-A-2-3"


def test_counter_is_public_information(tmp_path):
    table = _table(tmp_path)
    table.start({"mode": "free", "opponent_id": "random", "seat": 0, "seed": 7})
    snap = table.snapshot()
    counter = snap["counter"]
    total = sum(row["total"] for row in counter["rows"])
    unseen = sum(row["unseen"] for row in counter["rows"])
    assert total == 54
    assert unseen == counter["unseen_cards"]
    # Seen = own hand ∪ played cards ∪ every reveal (the view's public set).
    seen = {card["label"] for card in snap["your_hand"]}
    seen |= {card["label"] for play in snap["plays"] for card in play["cards"]}
    seen |= {entry["card"]["label"] for entry in snap["revealed"]}
    assert total - unseen == len(seen)
    # Mine counts reconcile with the rendered hand.
    mine = {row["rank"]: row["mine"] for row in counter["rows"]}
    for card in snap["your_hand"]:
        assert mine[card["rank"]] >= 1

    # Free play can opt out of the card counter explicitly.
    table.start({"mode": "free", "opponent_id": "random", "seat": 0, "seed": 7, "counter": False})
    assert table.snapshot()["counter"] is None


def test_snapshot_shapes_are_stable(tmp_path):
    table = _table(tmp_path)
    table.start({"mode": "free", "opponent_id": "random", "seat": 0, "seed": 7})
    snap = table.snapshot()
    assert snap["phase"] == "human"
    assert snap["tricks_completed"] == 0
    assert [seat["seat"] for seat in snap["revealed"]] == [0, 1]
    # PASS is offered only while following an incumbent, and sorts last.
    if any(action["kind_key"] == "pass" for action in snap["legal"]):
        assert snap["legal"][-1]["kind_key"] == "pass"
    # The rendered hand is exactly the engine hand in natural order.
    assert [card["label"] for card in snap["your_hand"]] == [
        str(card) for card in sorted(table.view.hand, key=hand_key)
    ]
    assert table.config_document()["proto_version"] == PROTO_VERSION


# -- free play ---------------------------------------------------------------


def test_free_game_records_a_replayable_trace(tmp_path):
    table = _table(tmp_path)
    _play_free_to_end(table)
    snap = table.snapshot()
    trace = load_trace(snap["result"]["trace_path"])
    assert trace["human_seat"] == 0
    assert trace["players"][0] == "human@seat0"
    assert trace["players"][1].startswith("anchor:random@seat1")
    assert trace["final_scores"] == snap["result"]["scores"]
    assert snap["result"]["steps"] == len(trace["steps"]) > 0
    assert replay_trace(trace, print_fn=SILENT) is True


def test_seed_reproduces_the_deal(tmp_path):
    first = _table(tmp_path)
    first.start({"mode": "free", "opponent_id": "random", "seat": 0, "seed": 7})
    second = _table(tmp_path)
    second.start({"mode": "free", "opponent_id": "random", "seat": 0, "seed": 7})
    hand = lambda table: [card["label"] for card in table.snapshot()["your_hand"]]  # noqa: E731
    assert hand(first) == hand(second)
    assert first.seed == second.seed == 7


def test_free_game_seat_one_uses_the_same_shape(tmp_path):
    table = _table(tmp_path)
    _play_free_to_end(table, seat=1)
    snap = table.snapshot()
    assert snap["human_seat"] == 1
    assert snap["names"] == ["random", "你"]
    trace = load_trace(snap["result"]["trace_path"])
    assert trace["human_seat"] == 1
    assert replay_trace(trace, print_fn=SILENT) is True


def test_trick_counter_counts_completed_tricks(tmp_path):
    table = _table(tmp_path)
    table.start({"mode": "free", "opponent_id": "random", "seat": 0, "seed": 7})
    guard = 0
    while table.phase == "human" and table.snapshot()["tricks_completed"] < 1:
        _first_legal(table)
        guard += 1
        assert guard < 200
    assert table.phase in ("human", "game_over")
    assert table.snapshot()["tricks_completed"] >= 1


def test_illegal_action_is_refused(tmp_path):
    table = _table(tmp_path)
    table.start({"mode": "free", "opponent_id": "random", "seat": 0, "seed": 7})
    legal = {action["action_id"] for action in table.snapshot()["legal"]}
    illegal = next(
        action_id
        for action_id in range(len(table.game.catalog))
        if action_id not in legal
    )
    with pytest.raises(Exception) as excinfo:
        table.apply_action({"action_id": illegal})
    assert "非法出牌" in str(excinfo.value)
    # The game survives the refused action.
    assert table.phase == "human"


# -- placement removed -------------------------------------------------------


def test_placement_mode_is_rejected_as_unknown(tmp_path):
    table = _table(tmp_path)
    with pytest.raises(Exception) as excinfo:
        table.start({"mode": "placement", "games": 2})
    assert "unknown mode" in str(excinfo.value)
    assert table.phase == "idle"


def test_quit_mid_free_game_marks_it_aborted(tmp_path):
    table = _table(tmp_path)
    table.start({"mode": "free", "opponent_id": "random", "seat": 0, "seed": 7})
    table.quit_session()
    snap = table.snapshot()
    assert snap["phase"] == "aborted"
    assert snap["result"]["aborted"] is True


def test_ckpt_opponent_needs_torch(tmp_path, monkeypatch):
    import seven523.web.table as table_module

    monkeypatch.setattr(table_module, "torch_available", lambda: False)
    table = _table(
        tmp_path,
        opponents=(
            Opponent("random", 0.0, anchor=True),
            Opponent("ckpt", 100.0, spec="ckpt:runs/nope/agent.pt"),
        ),
    )
    with pytest.raises(Exception) as excinfo:
        table.start({"mode": "free", "opponent_id": "ckpt", "seat": 0})
    assert "需要 torch" in str(excinfo.value)


def test_free_play_uses_the_policy_factory_seam(tmp_path, monkeypatch):
    import seven523.web.table as table_module

    monkeypatch.setattr(table_module, "torch_available", lambda: True)
    calls: list[tuple[str, dict]] = []

    def factory(spec, rules, seed, search):
        calls.append((spec, dict(search)))
        return RandomBot(random.Random(seed))

    search_meta = {
        "label": "t/K 可选",
        "options": {
            "trunc_ply": {"min": 0, "max": 40, "default": 5},
            "rollout_k": {"min": 1, "max": 64, "default": 16},
        },
    }
    table = _table(
        tmp_path,
        opponents=(
            Opponent("random", 0.0, anchor=True),
            Opponent("wrapped", 100.0, spec="ckpt:runs/w2m/agent.pt"),
        ),
        policy_factory=factory,
        search=search_meta,
    )
    table.start({"mode": "free", "opponent_id": "wrapped", "seat": 0, "seed": 7})
    assert [spec for spec, _ in calls] == ["ckpt:runs/w2m/agent.pt"]
    # No request parameters -> the declared defaults fill in.
    assert calls[0][1] == {"trunc_ply": 5, "rollout_k": 16}
    assert table.snapshot()["search"] == {"trunc_ply": 5, "rollout_k": 16}
    assert table.config_document()["search"] == search_meta
    # A stock table reports no search wrapper.
    assert _table(tmp_path).config_document()["search"] is None


def test_free_play_search_request_reaches_the_factory(tmp_path, monkeypatch):
    import seven523.web.table as table_module

    monkeypatch.setattr(table_module, "torch_available", lambda: True)
    seen: list[dict] = []

    def factory(spec, rules, seed, search):
        seen.append(dict(search))
        return RandomBot(random.Random(seed))

    table = _table(
        tmp_path,
        opponents=(
            Opponent("random", 0.0, anchor=True),
            Opponent("wrapped", 100.0, spec="ckpt:runs/w2m/agent.pt"),
        ),
        policy_factory=factory,
        search={
            "label": "t/K 可选",
            "options": {
                "trunc_ply": {"min": 0, "max": 40, "default": 5},
                "rollout_k": {"min": 1, "max": 64, "default": 16},
            },
        },
    )
    table.start(
        {
            "mode": "free",
            "opponent_id": "wrapped",
            "seat": 0,
            "seed": 7,
            "search": {"trunc_ply": 0, "rollout_k": 32},
        }
    )
    assert seen == [{"trunc_ply": 0, "rollout_k": 32}]
    assert table.snapshot()["search"] == {"trunc_ply": 0, "rollout_k": 32}


def test_free_play_search_request_is_validated(tmp_path, monkeypatch):
    import seven523.web.table as table_module

    monkeypatch.setattr(table_module, "torch_available", lambda: True)
    table = _table(
        tmp_path,
        opponents=(
            Opponent("random", 0.0, anchor=True),
            Opponent("wrapped", 100.0, spec="ckpt:runs/w2m/agent.pt"),
        ),
        policy_factory=lambda spec, rules, seed, search: RandomBot(random.Random(seed)),
        search={
            "label": "t/K 可选",
            "options": {
                "trunc_ply": {"min": 0, "max": 40, "default": 5},
                "rollout_k": {"min": 1, "max": 64, "default": 16},
            },
        },
    )
    base = {"mode": "free", "opponent_id": "wrapped", "seat": 0, "seed": 7}
    with pytest.raises(Exception) as unknown:
        table.start({**base, "search": {"nope": 1}})
    assert "未知搜索参数" in str(unknown.value)
    with pytest.raises(Exception) as range_:
        table.start({**base, "search": {"trunc_ply": 99}})
    assert "越界" in str(range_.value)
    with pytest.raises(Exception) as integer:
        table.start({**base, "search": {"rollout_k": "abc"}})
    assert "整数" in str(integer.value)
    # A refused request leaves no live game behind.
    assert table.phase == "idle"


def test_free_play_beta_is_a_validated_float(tmp_path, monkeypatch):
    """``outcome_blend`` is a float knob: no int truncation, finite, bounded."""
    import seven523.web.table as table_module

    monkeypatch.setattr(table_module, "torch_available", lambda: True)
    seen: list[dict] = []

    def factory(spec, rules, seed, search):
        seen.append(dict(search))
        return RandomBot(random.Random(seed))

    table = _table(
        tmp_path,
        opponents=(
            Opponent("random", 0.0, anchor=True),
            Opponent("wrapped", 100.0, spec="ckpt:runs/w2m/agent.pt"),
        ),
        policy_factory=factory,
        search={
            "label": "t/K/β 可选",
            "options": {
                "trunc_ply": {"min": 0, "max": 40, "default": 5},
                "rollout_k": {"min": 1, "max": 512, "default": 32},
                "outcome_blend": {
                    "min": 0.0,
                    "max": 8.0,
                    "default": 0.0,
                    "type": "float",
                },
            },
        },
    )
    base = {"mode": "free", "opponent_id": "wrapped", "seat": 0, "seed": 7}
    table.start({**base, "search": {"outcome_blend": 1.5}})
    assert seen == [{"trunc_ply": 5, "rollout_k": 32, "outcome_blend": 1.5}]
    assert table.snapshot()["search"] == {
        "trunc_ply": 5,
        "rollout_k": 32,
        "outcome_blend": 1.5,
    }
    with pytest.raises(Exception) as boolean:
        table.start({**base, "search": {"outcome_blend": True}})
    assert "需要是数字" in str(boolean.value)
    with pytest.raises(Exception) as out_of_range:
        table.start({**base, "search": {"outcome_blend": 9.0}})
    assert "越界" in str(out_of_range.value)
    with pytest.raises(Exception) as non_finite:
        table.start({**base, "search": {"outcome_blend": "inf"}})
    assert "越界" in str(non_finite.value)


class _ReadoutBot(RandomBot):
    """Random play plus the head readout the live estimate panel asks for."""

    def value_and_outcome(self, view):
        return 0.125, 0.5


def test_free_play_estimate_panel_is_opt_in(tmp_path, monkeypatch):
    import seven523.web.table as table_module

    class _BestReadoutBot(RandomBot):
        def value_and_outcome(self, view):
            return 0.25, 0.8

    monkeypatch.setattr(table_module, "torch_available", lambda: True)
    table = _table(
        tmp_path,
        opponents=(
            Opponent("random", 0.0, anchor=True),
            Opponent("wrapped", 100.0, spec="ckpt:runs/w2m/agent.pt"),
            Opponent("best", 260.0, spec="ckpt:runs/best/agent.pt"),
        ),
        policy_factory=lambda spec, rules, seed, search: (
            _BestReadoutBot(random.Random(seed))
            if "best" in spec
            else (
                _ReadoutBot(random.Random(seed))
                if spec.startswith("ckpt:")
                else RandomBot(random.Random(seed))
            )
        ),
    )
    base = {"mode": "free", "opponent_id": "wrapped", "seat": 0, "seed": 7}
    # Default off: the snapshot carries no estimate.
    table.start(base)
    assert table.snapshot()["model_estimate"] is None
    # Opt in: uses our best model ("best", mu=260) instead of the opponent ("wrapped", mu=100).
    table.start({**base, "estimate": True})
    assert table.snapshot()["model_estimate"] == {"margin": 25.0, "win_prob": 0.9}
    with pytest.raises(Exception) as bad:
        table.start({**base, "estimate": "yes"})
    assert "布尔" in str(bad.value)
    # Even when fighting random, value prediction still uses our best model.
    table.start({**base, "opponent_id": "random", "estimate": True})
    assert table.snapshot()["model_estimate"] == {"margin": 25.0, "win_prob": 0.9}

    # When the roster contains no neural models at all, the panel is simply absent.
    random_only = _table(
        tmp_path / "rand_only",
        opponents=(Opponent("random", 0.0, anchor=True),),
    )
    random_only.start({**base, "opponent_id": "random", "estimate": True})
    assert random_only.snapshot()["model_estimate"] is None


def test_free_play_estimate_rescales_unified_arcsin_critic_and_clamps(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    import seven523.web.table as table_module

    class _ArcsinReadoutBot(RandomBot):
        def __init__(self, rng, val: float):
            super().__init__(rng)
            self._val = val
            self.agent = SimpleNamespace(
                vf_outcome=False, reward_shaping="arcsin", win_jump=1.0
            )

        def value_and_outcome(self, view):
            return self._val, None

    monkeypatch.setattr(table_module, "torch_available", lambda: True)
    # V = +1.04 under arcsin + win_jump=1.0 (range [-2, +2]) rescales to +52.0, not +104.0
    table = _table(
        tmp_path,
        opponents=(
            Opponent("random", 0.0, anchor=True),
            Opponent("f1", 265.0, spec="ckpt:runs/f1/agent.pt"),
        ),
        policy_factory=lambda spec, rules, seed, search: (
            _ArcsinReadoutBot(random.Random(seed), 1.04)
            if spec.startswith("ckpt:")
            else RandomBot(random.Random(seed))
        ),
    )
    table.start({"mode": "free", "opponent_id": "f1", "seat": 0, "seed": 7, "estimate": True})
    est = table.snapshot()["model_estimate"]
    assert est is not None
    assert est["margin"] == pytest.approx(52.0)
    assert 0.85 < est["win_prob"] < 0.95

    # Extreme overshoot (V = +2.6) is clamped to <= +100.0 (never > +100)
    table2 = _table(
        tmp_path,
        opponents=(
            Opponent("random", 0.0, anchor=True),
            Opponent("f1", 265.0, spec="ckpt:runs/f1/agent.pt"),
        ),
        policy_factory=lambda spec, rules, seed, search: (
            _ArcsinReadoutBot(random.Random(seed), 2.6)
            if spec.startswith("ckpt:")
            else RandomBot(random.Random(seed))
        ),
    )
    table2.start({"mode": "free", "opponent_id": "f1", "seat": 0, "seed": 7, "estimate": True})
    est2 = table2.snapshot()["model_estimate"]
    assert est2 is not None
    assert -100.0 <= est2["margin"] <= 100.0
    assert est2["margin"] == pytest.approx(100.0)


def test_free_play_estimate_multiplayer_calibration_and_bounds(tmp_path: Path) -> None:
    from dataclasses import replace
    from types import SimpleNamespace
    from seven523.universal import rules_for_table

    class _UnivReadoutBot(RandomBot):
        def __init__(self, rng, val: float):
            super().__init__(rng)
            self._val = val
            self.agent = SimpleNamespace(
                vf_outcome=False, reward_shaping="arcsin_nzs", win_jump=1.0
            )

        def value_and_outcome(self, view):
            return self._val, None

    r4 = rules_for_table(4, 7)

    def _run_case(val: float, scores: tuple[int, int, int, int]) -> dict:
        table = _table(
            tmp_path,
            opponents=(Opponent("random", 0.0, spec="random", anchor=True),),
        )
        table.active_rules = r4
        table.mode = "free"
        table.show_estimate = True
        table.free_policy = _UnivReadoutBot(random.Random(0), val)
        from seven523.game import Game
        g = Game(r4)
        st = g.new(random.Random(7))
        st = replace(st, scores=scores)
        table.view = g.view(st, 0)
        est = table.free_play_estimate()
        assert est is not None
        return est

    # Neutral critic (V=0, all tied at 0): exact 1/4=25% win prob, 25.0 score, 2.5 rank
    est0 = _run_case(0.0, (0, 0, 0, 0))
    assert est0["num_players"] == 4
    assert est0["win_prob"] == pytest.approx(0.25)
    assert est0["baseline_win_prob"] == pytest.approx(0.25)
    assert est0["expected_score"] == pytest.approx(25.0)
    assert est0["expected_rank"] == pytest.approx(2.5)

    # Strong positive critic (V=+1.0)
    est_pos = _run_case(1.0, (0, 0, 0, 0))
    assert est_pos["expected_score"] == pytest.approx(50.0)
    assert est_pos["win_prob"] > 0.70
    assert est_pos["expected_rank"] < 1.6

    # Strong negative critic (V=-1.0): clamped at own_pts=0
    est_neg = _run_case(-1.0, (0, 0, 0, 0))
    assert est_neg["expected_score"] == pytest.approx(0.0)
    assert est_neg["win_prob"] < 0.05
    assert est_neg["expected_rank"] > 3.4

    # Mathematically eliminated from 1st (own=10, rem=20, best_opp=40)
    est_elim = _run_case(1.0, (10, 40, 20, 10))
    assert est_elim["win_prob"] == 0.0
    assert est_elim["expected_rank"] >= 2.0
    assert est_elim["expected_score"] <= 30.0

    # Mathematically clinched sole 1st (own=55, rem=10, best_opp=15)
    est_clinched = _run_case(-1.0, (55, 15, 10, 10))
    assert est_clinched["win_prob"] == 1.0
    assert est_clinched["expected_rank"] == 1.0
    assert est_clinched["expected_score"] >= 55.0


def test_search_request_needs_a_search_launcher(tmp_path):
    table = _table(tmp_path)
    with pytest.raises(Exception) as excinfo:
        table.start(
            {
                "mode": "free",
                "opponent_id": "random",
                "seat": 0,
                "search": {"trunc_ply": 5},
            }
        )
    assert "未启用搜索包装" in str(excinfo.value)


def test_free_play_trace_records_the_search_config(tmp_path, monkeypatch):
    import seven523.web.table as table_module

    monkeypatch.setattr(table_module, "torch_available", lambda: True)
    table = _table(
        tmp_path,
        opponents=(
            Opponent("random", 0.0, anchor=True),
            Opponent("wrapped", 100.0, spec="ckpt:runs/w2m/agent.pt"),
        ),
        policy_factory=lambda spec, rules, seed, search: RandomBot(random.Random(seed)),
        search={
            "label": "t/K 可选",
            "options": {
                "trunc_ply": {"min": 0, "max": 40, "default": 5},
                "rollout_k": {"min": 1, "max": 64, "default": 16},
            },
        },
    )
    table.start(
        {
            "mode": "free",
            "opponent_id": "wrapped",
            "seat": 0,
            "seed": 7,
            "search": {"trunc_ply": 3, "rollout_k": 8},
        }
    )
    while table.phase == "human":
        _first_legal(table)
    trace = load_trace(table.snapshot()["result"]["trace_path"])
    assert trace["opponent_search"] == {"trunc_ply": 3, "rollout_k": 8}
    assert replay_trace(trace, print_fn=SILENT) is True


def _search_manifest(tmp_path: Path, *, search_mu: float = 260.0309697237381) -> Path:
    """The published-shaped manifest: the ``random`` anchor + one search rung."""
    path = tmp_path / "search-manifest.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "rules_id": rules_id(DEFAULT_RULES),
                "levels": {"random": 0.0, "search_leafq": search_mu},
                "anchors": [{"id": "random", "mu": 0.0}],
                "subjects": [
                    {"id": "random", "spec": "random", "mu": 0.0, "sigma": 0.0},
                    {
                        "id": "search_leafq",
                        "spec": RATED_SPEC,
                        "mu": search_mu,
                        "sigma": 3.855022421173465,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def _web_config(tmp_path: Path, manifest: Path, **overrides) -> WebConfig:
    fields: dict = {
        "manifest": manifest,
        "prior": None,
        "sessions_dir": tmp_path / "ranked",
        "free_traces_dir": tmp_path / "free",
        "seed": 0,
    }
    fields.update(overrides)
    return WebConfig(**fields)


def test_stock_web_skips_a_manifest_search_rung(tmp_path):
    """No plugin/factory: the rung is dropped with a warning, never crash."""
    table = TableSession.from_config(_web_config(tmp_path, _search_manifest(tmp_path)))
    assert {opponent.id for opponent in table.opponents} == {"random"}
    assert table.anchors == {"random": 0.0}
    assert any(
        "search_leafq" in warning and "cannot be built" in warning
        for warning in table.manifest_warnings
    )
    table.start({"mode": "ranking", "games": 2, "use_prior": False, "seed": 3})
    assert {opponent.id for opponent in table.ranking_session.opponents} == {"random"}


def test_config_exposes_each_opponents_pinned_search_identity(tmp_path):
    """The page defaults t/K/β from the rung's published ``search_config``."""
    manifest = _search_manifest(tmp_path)
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["subjects"][1]["search_config"] = {
        "trunc_ply": 5,
        "rollout_k": 32,
        "outcome_blend": 1,
    }
    manifest.write_text(json.dumps(document), encoding="utf-8")
    table = TableSession.from_config(
        _web_config(
            tmp_path,
            manifest,
            can_build_spec=lambda spec: spec in ("random", RATED_SPEC),
        )
    )
    entries = {entry["id"]: entry for entry in table.config_document()["opponents"]}
    assert entries["search_leafq"]["search_config"] == {
        "trunc_ply": 5,
        "rollout_k": 32,
        "outcome_blend": 1,
    }
    assert "search_config" not in entries["random"]


def test_free_play_uses_the_rungs_pinned_search_defaults(tmp_path, monkeypatch):
    """Omitting a knob plays the rung's published identity; explicit wins."""
    import seven523.web.table as table_module

    monkeypatch.setattr(table_module, "torch_available", lambda: True)
    manifest = _search_manifest(tmp_path)
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["subjects"][1]["search_config"] = {
        "trunc_ply": 5,
        "rollout_k": 32,
        "outcome_blend": 1,
    }
    manifest.write_text(json.dumps(document), encoding="utf-8")
    seen: list[dict] = []

    def factory(spec, rules, seed, search):
        seen.append(dict(search))
        return RandomBot(random.Random(seed))

    table = TableSession.from_config(
        _web_config(
            tmp_path,
            manifest,
            policy_factory=factory,
            can_build_spec=lambda spec: spec in ("random", RATED_SPEC),
            search={
                "label": "t/K/β",
                "options": {
                    "trunc_ply": {"min": 0, "max": 40, "default": 5},
                    "rollout_k": {"min": 1, "max": 512, "default": 16},
                    "outcome_blend": {
                        "min": 0.0,
                        "max": 8.0,
                        "default": 0.0,
                        "type": "float",
                    },
                },
            },
        )
    )
    base = {"mode": "free", "opponent_id": "search_leafq", "seat": 0, "seed": 3}
    table.start(base)
    assert seen[-1] == {"trunc_ply": 5, "rollout_k": 32, "outcome_blend": 1.0}
    table.start({**base, "search": {"rollout_k": 8, "outcome_blend": 0.0}})
    assert seen[-1] == {"trunc_ply": 5, "rollout_k": 8, "outcome_blend": 0.0}
    # The anchor has no pinned block: the global option defaults apply.
    table.start({**base, "opponent_id": "random"})
    assert seen[-1] == {"trunc_ply": 5, "rollout_k": 16, "outcome_blend": 0.0}


def test_manifest_search_rung_is_admitted_with_the_plugin_gate(
    tmp_path, monkeypatch
):
    """The manifest level is the pool entry: gate + factory admit it once.

    After publication the manifest is the single μ/σ source and the plugin
    factory owns the pinned ``search_config``; the id appears once in the
    merged pool (anchors + raw rungs + search rungs) with no artifact overlay.
    """
    raw_calls: list[str] = []
    _patch_no_torch_policy(monkeypatch, raw_calls)
    seen: list[tuple[str, dict, int]] = []

    def factory(spec, rules, seed, search):
        seen.append((spec, dict(search), seed))
        return RandomBot(random.Random(seed))

    config = _web_config(
        tmp_path,
        _search_manifest(tmp_path),
        policy_factory=factory,
        can_build_spec=lambda spec: spec in ("random", RATED_SPEC),
    )
    table = TableSession.from_config(config)
    assert {opponent.id for opponent in table.opponents} == {
        "random",
        "search_leafq",
    }
    table.start({"mode": "ranking", "games": 2, "use_prior": False, "seed": 3})
    pool = [opponent.id for opponent in table.ranking_session.opponents]
    assert sorted(pool) == ["random", "search_leafq"]
    # Deterministically check both branches of the merged-pool adapter: the
    # anchor through the shared grammar, the rung through the factory with an
    # empty request (the plugin's manifest-configured identity applies).
    anchor = next(opp for opp in table.ranking_session.opponents if opp.anchor)
    search = next(opp for opp in table.ranking_session.opponents if not opp.anchor)
    assert isinstance(table.ranking_session.policy_factory(anchor, 99), RandomBot)
    assert raw_calls[-1] == "random"
    seen.clear()
    assert isinstance(table.ranking_session.policy_factory(search, 7), RandomBot)
    assert seen == [(RATED_SPEC, {}, 7)]


def test_config_document_exposes_plugin_capabilities(tmp_path):
    table = _table(
        tmp_path,
        policy_factory=lambda spec, rules, seed, search: RandomBot(random.Random(seed)),
        search={"label": "t/K", "options": SEARCH_OPTIONS},
        plugin={
            "source": "runs/o4lite-search/web_plugin.py",
            "error": None,
            "warnings": ["fixture"],
        },
        can_build_spec=lambda spec: True,
    )
    config = table.config_document()
    assert config["proto_version"] == PROTO_VERSION == 9
    assert config["plugin"] == {
        "source": "runs/o4lite-search/web_plugin.py",
        "error": None,
        "warnings": ["fixture"],
    }
    # The deleted rated/unrated capabilities are absent from the payload.
    assert "rated_rungs" not in config
    assert "unrated" not in config
    assert config["search"] == {"label": "t/K", "options": SEARCH_OPTIONS}
    # The stock table reports no plugin capabilities at all.
    stock = _table(tmp_path).config_document()
    assert stock["plugin"] is None
    assert stock["search"] is None


# -- twin removed ------------------------------------------------------------


def test_twin_mode_is_rejected_as_unknown(tmp_path):
    table = _table(tmp_path)
    with pytest.raises(Exception) as excinfo:
        table.start({"mode": "twin", "pairs": 2})
    assert "unknown mode" in str(excinfo.value)
    assert table.phase == "idle"


# -- HTTP --------------------------------------------------------------------


def _serve(table: TableSession):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(table))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _post(base: str, route: str, payload: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        base + route,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def _get(base: str, route: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(base + route) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def test_http_routes_drive_a_free_game(tmp_path):
    table = _table(tmp_path)
    httpd, base = _serve(table)
    try:
        status, config = _get(base, "/api/config")
        assert status == 200
        assert config["proto_version"] == PROTO_VERSION
        assert [entry["id"] for entry in config["opponents"]] == ["random", "lvl1"]

        status, snap = _post(
            base,
            "/api/start",
            {"mode": "free", "opponent_id": "random", "seat": 0, "seed": 7},
        )
        assert status == 200
        assert snap["phase"] == "human"
        action_id = snap["legal"][0]["action_id"]

        status, snap = _post(base, "/api/action", {"action_id": action_id})
        assert status == 200
        assert snap["phase"] in ("human", "game_over")

        status, error = _post(base, "/api/action", {"action_id": 10_000})
        assert status == 400
        assert "非法出牌" in error["error"]

        status, state = _get(base, "/api/state")
        assert status == 200
        assert state["phase"] in ("human", "game_over")

        status, error = _get(base, "/api/nope")
        assert status == 404
    finally:
        httpd.shutdown()
        httpd.server_close()




def test_http_ranking_merged_pool_smoke(tmp_path, monkeypatch):
    """Headless HTTP: one merged pool, no rated/unrated payload fields."""
    import seven523.web.table as table_module

    monkeypatch.setattr(table_module, "torch_available", lambda: True)
    monkeypatch.setattr(
        table_module,
        "policy_from_spec",
        lambda spec, rules=DEFAULT_RULES, seed=None, device="cpu": RandomBot(
            random.Random(seed)
        ),
    )
    seen: list[tuple[str, dict]] = []

    def factory(spec, rules, seed, search):
        seen.append((spec, dict(search)))
        return RandomBot(random.Random(seed))

    table = _table(
        tmp_path,
        opponents=(
            Opponent("random", 0.0, spec="random", anchor=True),
            Opponent("search_leafq", 260.0309697237381, 3.855022421173465, RATED_SPEC),
        ),
        policy_factory=factory,
        search={"label": "t/K", "options": SEARCH_OPTIONS},
    )
    httpd, base = _serve(table)

    def finish_game(snap: dict) -> dict:
        while snap["phase"] == "human":
            status, snap = _post(
                base, "/api/action", {"action_id": snap["legal"][0]["action_id"]}
            )
            assert status == 200
        return snap

    try:
        status, config = _get(base, "/api/config")
        assert status == 200
        assert config["proto_version"] == PROTO_VERSION == 9
        assert "rated_rungs" not in config and "unrated" not in config
        assert [entry["id"] for entry in config["opponents"]] == [
            "random",
            "search_leafq",
        ]

        # Ranking over the merged pool: two games, ordinary report.
        status, snap = _post(
            base,
            "/api/start",
            {"mode": "ranking", "games": 2, "use_prior": False, "seed": 3},
        )
        assert status == 200
        snap = finish_game(snap)
        assert snap["phase"] == "round_over"
        status, snap = _post(base, "/api/continue", {})
        assert status == 200
        snap = finish_game(snap)
        assert snap["phase"] == "session_over"
        assert snap["ranking"]["report"]["human"]["n"] == 2
        assert "placement" not in snap
        assert "series" not in snap

        # The deleted request paths are explicit 400s, never silent replays.
        for payload, needle in (
            ({"mode": "unrated", "games": 2}, "unknown mode"),
            ({"mode": "placement", "games": 2}, "unknown mode"),
        ):
            status, error = _post(base, "/api/start", payload)
            assert status == 400
            assert needle in error["error"]
        # Whenever the rung was scheduled the factory saw the pinned request.
        assert all(params == {} for _spec, params in seen)
    finally:
        httpd.shutdown()
        httpd.server_close()




# -- CLI ---------------------------------------------------------------------


def test_cli_defaults():
    args = build_parser().parse_args([])
    assert args.manifest == "packaging/bundle/manifest.json"
    assert args.prior == "artifacts/human-elo/prior.json"
    assert args.sessions_dir == "traces/ranked"
    assert args.trace_dir == "traces/free"
    assert args.host == "127.0.0.1" and args.port == 8765
    assert args.plugin is None
    assert args.no_plugin is False
    assert build_parser().parse_args(["--no-trace-prior"]).no_trace_prior is True
    assert build_parser().parse_args(["--plugin", "x.py"]).plugin == "x.py"
    assert build_parser().parse_args(["--no-plugin"]).no_plugin is True


def test_pyproject_declares_the_web_entry_point():
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert '7g523-web = "seven523.web:main"' in pyproject


def test_http_checkpoints_and_custom_spec_free_play(tmp_path, monkeypatch):
    _patch_no_torch_policy(monkeypatch)
    fake_run = tmp_path / "runs" / "exp" / "demo_model__1__123"
    fake_run.mkdir(parents=True)
    ckpt = fake_run / "agent.pt"
    ckpt.write_bytes(b"placeholder")
    (fake_run / "args.json").write_text('{"nh_tables": "core"}', encoding="utf-8")
    # Non-universal legacy 2x7 research run (no nh_tables) must be retired from UI/API.
    legacy_run = tmp_path / "runs" / "exp" / "legacy_2x7__1__1"
    legacy_run.mkdir(parents=True)
    (legacy_run / "agent.pt").write_bytes(b"placeholder")
    monkeypatch.chdir(tmp_path)

    table = _table(tmp_path)
    httpd, base = _serve(table)
    try:
        status, payload = _get(base, "/api/checkpoints")
        assert status == 200
        assert len(payload["checkpoints"]) == 1
        entry = payload["checkpoints"][0]
        assert entry["id"] == "demo_model"
        assert entry["universal"] is True
        assert entry["spec"] == "ckpt:runs/exp/demo_model__1__123/agent.pt"

        status, snap = _post(
            base,
            "/api/start",
            {
                "mode": "free",
                "custom_spec": entry["spec"],
                "custom_label": entry["id"],
                "seat": 0,
                "seed": 7,
            },
        )
        assert status == 200
        assert snap["phase"] == "human"
        assert snap["opponent"]["id"] == "demo_model"
        assert snap["opponent"]["custom"] is True

        # Non-universal 2x7 research checkpoint must be rejected cleanly.
        status, err_legacy = _post(
            base,
            "/api/start",
            {"mode": "free", "custom_spec": "ckpt:runs/exp/legacy_2x7__1__1/agent.pt"},
        )
        assert status == 400
        assert "通用" in err_legacy["error"]

        # Path traversal outside cwd must be rejected.
        status, err = _post(
            base,
            "/api/start",
            {"mode": "free", "custom_spec": "ckpt:../outside.pt"},
        )
        assert status == 400
        assert "当前项目目录" in err["error"]
    finally:
        httpd.shutdown()
        httpd.server_close()




def test_free_play_use_search_false_bypasses_search_factory(tmp_path, monkeypatch):
    raw_calls: list[str] = []
    factory_calls: list[tuple[str, dict]] = []
    _patch_no_torch_policy(monkeypatch, raw_calls)

    def factory(spec, rules, seed, search):
        factory_calls.append((spec, dict(search)))
        return RandomBot(random.Random(seed))

    table = _table(
        tmp_path,
        opponents=(
            Opponent("random", 0.0, anchor=True),
            Opponent("m_search", 250.0, spec="rolloutt:runs/foo/agent.pt"),
        ),
        policy_factory=factory,
        search={"label": "t/K", "options": SEARCH_OPTIONS},
    )
    table.start({"mode": "free", "opponent_id": "m_search", "use_search": False, "seed": 7})
    assert table.snapshot()["search"] is None
    assert factory_calls == []
    assert raw_calls == ["ckpt:runs/foo/agent.pt"]

    # Reject conflicting use_search=False + explicit search parameters.
    with pytest.raises(Exception):
        table.start(
            {
                "mode": "free",
                "opponent_id": "m_search",
                "use_search": False,
                "search": {"trunc_ply": 5, "rollout_k": 16},
            }
        )


def test_web_universal_config_and_multitable_free_play(tmp_path: Path) -> None:
    table = _table(
        tmp_path,
        opponents=(
            Opponent("random", 0.0, spec="random", anchor=True),
            Opponent("classic_only", 200.0, spec="ckpt:runs/does_not_exist.pt"),
        ),
    )
    cfg = table.config_document()
    assert cfg["universal_domain"]["n_min"] == 2
    assert cfg["universal_domain"]["n_max"] == 4
    assert cfg["universal_domain"]["h_min"] == 5
    assert cfg["universal_domain"]["h_max"] == 9
    assert len(cfg["universal_domain"]["presets"]) == 3
    assert len(cfg["rank_tiers"]) == 7
    assert len(cfg["ranking_presets"]) == 4
    assert cfg["profile"]["schema"] == "seven523.profile.v1"

    # Reject out-of-range N / H tables (only 2..4 players, 5..9 cards allowed)
    for bad_n, bad_h in ((5, 7), (2, 12), (1, 7), (3, 4)):
        with pytest.raises(Exception):
            table.start({"mode": "free", "opponent_id": "random", "num_players": bad_n, "hand_size": bad_h})

    # Reject classic-only opponent on non-2x7 table
    with pytest.raises(Exception):
        table.start({"mode": "free", "opponent_id": "classic_only", "num_players": 3, "hand_size": 7})

    # Play full 3x7, 4x6, and 2x9 games with RandomBot (universal)
    for n, h in ((3, 7), (4, 6), (2, 9)):
        table.start(
            {
                "mode": "free",
                "opponent_id": "random",
                "num_players": n,
                "hand_size": h,
                "seat": -1,
                "seed": 100 + n * 10 + h,
            }
        )
        snap = table.snapshot()
        assert snap["num_players"] == n
        assert snap["hand_size"] == h
        assert snap["rules"]["num_players"] == n
        assert snap["rules"]["hand_size"] == h
        while table.phase == "human":
            aid = table.snapshot()["legal"][0]["action_id"]
            table.apply_action({"action_id": aid, "suit": None})
        assert table.phase == "game_over"
        assert sum(table.snapshot()["scores"]) == 100


def test_web_fast_ranking_extend_and_save_profile(tmp_path: Path) -> None:
    table = _table(
        tmp_path,
        opponents=(
            Opponent("lv0", 0.0, spec="random", anchor=True),
            Opponent("lv3", 122.0, spec="random"),
            Opponent("lv6", 265.0, spec="random"),
        ),
    )
    table.start({"mode": "ranking", "preset": "quick", "games": 2, "use_prior": False, "seed": 5})
    assert table.mode == "ranking"
    for g in range(2):
        while table.phase == "human":
            aid = table.snapshot()["legal"][0]["action_id"]
            table.apply_action({"action_id": aid, "suit": None})
        if g == 0:
            assert table.phase == "round_over"
            table.continue_round()
    assert table.phase == "session_over"
    assert table.snapshot()["ranking"]["report"] is not None

    # Extend by +2 games
    table.extend_ranking({"extra_games": 2})
    assert table.games_total == 4
    for g in range(2):
        while table.phase == "human":
            aid = table.snapshot()["legal"][0]["action_id"]
            table.apply_action({"action_id": aid, "suit": None})
        if g == 0:
            assert table.phase == "round_over"
            table.continue_round()
    assert table.phase == "session_over"
    assert table.snapshot()["ranking"]["games_played"] == 4

    # Save rank snapshot and nickname to profile.json
    prof = table.save_profile_action({"action": "save_rank", "label": "首战定级"})
    assert len(prof["saved_scores"]) == 1
    assert prof["saved_scores"][0]["label"] == "首战定级"
    prof2 = table.save_profile_action({"action": "set_name", "player_name": "测试牌手"})
    assert prof2["player_name"] == "测试牌手"


def test_npz_and_universal_bypass_non_fast_engine_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: .npz and universal models must never crash into a PyTorch search factory."""
    univ_npz = ROOT / "packaging" / "bundle" / "models" / "univ_core_final_150m.npz"
    if not univ_npz.is_file():
        pytest.skip("bundled universal .npz model not present")
    torch = pytest.importorskip("torch")
    from seven523.actions import nvec_for
    from seven523.env import observation_dim
    from seven523.networks import Agent, save_agent
    from seven523.npnet import export_checkpoint

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    legacy_pt = tmp_path / "legacy.pt"
    legacy_npz = models_dir / "legacy.npz"
    torch.manual_seed(0)
    save_agent(legacy_pt, Agent(observation_dim(2), nvec_for(DEFAULT_RULES), hidden=16, arch="shared"))
    export_checkpoint(legacy_pt, legacy_npz, fp16=False)
    monkeypatch.chdir(tmp_path)

    factory_calls: list[str] = []

    def torch_like_factory(spec, rules, seed, search):
        factory_calls.append(spec)
        raise AttributeError("'list' object has no attribute 'tolist'")

    univ_spec = f"ckpt:{univ_npz.as_posix()}"
    legacy_spec = f"ckpt:models/legacy.npz"
    table = _table(
        tmp_path,
        opponents=(
            Opponent("random", 0.0, spec="random", anchor=True),
            Opponent("univ", 274.6, spec=univ_spec),
            Opponent("legacy_npz", 120.0, spec=legacy_spec),
        ),
        policy_factory=torch_like_factory,
        search={"label": "torch search", "fast_engine": True, "options": SEARCH_OPTIONS},
    )

    cfg = table.config_document()
    by_id = {o["id"]: o for o in cfg["opponents"]}
    assert by_id["random"]["searchable"] is False
    assert by_id["univ"]["searchable"] is False
    assert by_id["legacy_npz"]["searchable"] is False

    # Under a supports_npz=True plugin (desktop C99), legacy .npz is searchable while universal is not.
    c_table = _table(
        tmp_path,
        opponents=(
            Opponent("univ", 274.6, spec=univ_spec),
            Opponent("legacy_npz", 120.0, spec=legacy_spec),
        ),
        policy_factory=torch_like_factory,
        search={
            "label": "c99 search",
            "fast_engine": True,
            "supports_npz": True,
            "options": SEARCH_OPTIONS,
        },
    )
    c_by_id = {o["id"]: o for o in c_table.config_document()["opponents"]}
    assert c_by_id["univ"]["searchable"] is False
    assert c_by_id["legacy_npz"]["searchable"] is True

    # Even with use_search=True and seat=1 (AI moves first), both .npz models run raw cleanly.
    for opp_id in ("univ", "legacy_npz"):
        table.start(
            {
                "mode": "free",
                "opponent_id": opp_id,
                "use_search": True,
                "seat": 1,
                "seed": 11,
            }
        )
        assert table.free_search_enabled is False
        assert table.snapshot()["search"] is None
        assert table.phase == "human"
        aid = table.snapshot()["legal"][0]["action_id"]
        table.apply_action({"action_id": aid, "suit": None})
        assert table.phase in ("human", "game_over")

    assert factory_calls == []


def test_account_manager_lifecycle_and_privacy(tmp_path: Path) -> None:
    from seven523.web.profile import AccountManager

    mgr = AccountManager(tmp_path / "profile.json")
    # Seed guest stats before importing into a new account
    guest = mgr.active_store()
    guest.record_game_outcome(
        won=True,
        draw=False,
        human_score=85,
        num_players=3,
        hand_size=7,
        opponent_id="lv6",
        opponent_label="Lv.6 万象宗师",
        opponent_mu=274.6,
        opponent_is_universal=True,
        mode="free",
        scores=[85, 10, 5],
        human_seat=0,
        steps=18,
        seed=42,
        trace_path="traces/web/sample.json",
    )

    # Register Unicode passwordless account importing guest progress
    st, s_a = mgr.register("小七", "", import_guest=True)
    assert st["active_account"] == "小七"
    assert s_a.to_dict()["stats"]["games_played"] == 1
    assert s_a.to_dict()["stats"]["total_steps"] == 18
    assert "3x7" in s_a.to_dict()["stats"]["by_table"]
    assert len(s_a.to_dict()["recent_traces"]) == 1
    assert "first_win" in s_a.to_dict()["achievements"]

    # Duplicate username rejected (case-insensitive)
    with pytest.raises(ValueError):
        mgr.register("小七", "")

    # Register password-protected account without importing guest
    st_b, s_b = mgr.register("Alice", "secret123", import_guest=False)
    assert st_b["active_account"] == "Alice"
    assert s_b.to_dict()["stats"]["games_played"] == 0
    assert s_b.to_dict()["achievements"] == {}

    # Public account list must never leak password hash or salt
    for row in mgr.list_accounts():
        assert "pw_hash" not in row
        assert "pw_salt" not in row

    # Login checks password properly
    mgr.logout()
    assert mgr.active_username is None
    with pytest.raises(ValueError):
        mgr.login("Alice", "")
    with pytest.raises(ValueError):
        mgr.login("Alice", "wrong")
    st_ok, _ = mgr.login("alice", "secret123")
    assert st_ok["active_account"] == "Alice"

    # Update password to empty (remove password protection)
    st_nopw = mgr.set_password("secret123", "")
    assert st_nopw["current"]["has_password"] is False
    mgr.logout()
    st_relogin, _ = mgr.login("Alice", "")
    assert st_relogin["active_account"] == "Alice"

    # Delete account returns to guest
    st_del, _ = mgr.delete_account("Alice", "")
    assert st_del["active_account"] is None
    assert [a["username"] for a in st_del["accounts"]] == ["小七"]


def test_http_account_isolation_rank_and_traces(tmp_path: Path) -> None:
    table = _table(
        tmp_path,
        opponents=(
            Opponent("lv1", 83.0, spec="random", anchor=True),
            Opponent("lv6", 274.6, spec="random"),
        ),
    )
    httpd, base = _serve(table)
    try:
        # Register Account A with optional password
        code, res = _post(
            base,
            "/api/account/register",
            {"username": "PlayerA", "password": "pwA", "import_guest": False},
        )
        assert code == 200
        assert res["account_state"]["active_account"] == "PlayerA"

        # Play 1 free 3x7 game and check mid-game account switch is blocked (409)
        code, snap = _post(
            base,
            "/api/start",
            {"mode": "free", "opponent_id": "lv1", "num_players": 3, "hand_size": 7, "seed": 1},
        )
        assert code == 200
        if snap["phase"] == "human":
            c_block, _ = _post(base, "/api/account/logout", {})
            assert c_block == 409
        while snap["phase"] == "human":
            code, snap = _post(
                base, "/api/action", {"action_id": snap["legal"][0]["action_id"]}
            )
            assert code == 200
        assert snap["phase"] == "game_over"
        assert snap["account"]["username"] == "PlayerA"

        # Play a 2-game fast ranking session for PlayerA
        code, snap = _post(
            base,
            "/api/start",
            {"mode": "ranking", "preset": "quick", "games": 2, "use_prior": False, "seed": 5},
        )
        assert code == 200
        for g in range(2):
            while snap["phase"] == "human":
                code, snap = _post(
                    base, "/api/action", {"action_id": snap["legal"][0]["action_id"]}
                )
                assert code == 200
            if g == 0:
                code, snap = _post(base, "/api/continue", {})
                assert code == 200
        assert snap["phase"] == "session_over"

        code, prof_a = _get(base, "/api/profile")
        assert code == 200
        assert prof_a["stats"]["games_played"] == 3
        assert "3x7" in prof_a["stats"]["by_table"]
        assert "2x7" in prof_a["stats"]["by_table"]
        assert len(prof_a["recent_traces"]) == 3
        assert prof_a["current_rank"] is not None

        # Register PlayerB: completely isolated stats and rank
        code, res_b = _post(
            base, "/api/account/register", {"username": "PlayerB", "password": ""}
        )
        assert code == 200
        assert res_b["profile"]["stats"]["games_played"] == 0
        assert res_b["profile"]["current_rank"] is None
        assert res_b["profile"]["recent_traces"] == []

        # Log back into PlayerA and verify full progress & rank continuation
        code, res_a2 = _post(
            base, "/api/account/login", {"username": "PlayerA", "password": "pwA"}
        )
        assert code == 200
        assert res_a2["profile"]["stats"]["games_played"] == 3
        assert len(res_a2["profile"]["recent_traces"]) == 3
        assert res_a2["profile"]["current_rank"]["mu"] == prof_a["current_rank"]["mu"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_web_single_game_ranking_persists_per_game_and_resumes(tmp_path: Path) -> None:
    table = _table(tmp_path)

    # Game 1: single-game ranking disables model_estimate even if previously enabled or requested,
    # and saves current_rank immediately on completion.
    table.show_estimate = True
    table.start(
        {
            "mode": "ranking",
            "preset": "single",
            "games": 1,
            "use_prior": False,
            "estimate": True,
            "seed": 11,
        }
    )
    assert table.show_estimate is False
    snap1 = table.snapshot()
    assert snap1["model_estimate"] is None
    assert snap1["counter"] is None
    assert table.seed != 11
    assert table.human_seat == 0
    while table.phase == "human":
        _first_legal(table)
    assert table.phase == "session_over"
    cr1 = table.profile_store.to_dict()["current_rank"]
    assert cr1 is not None
    assert cr1["games_played"] == 1
    assert cr1["last_opponent_id"] is not None
    assert cr1["last_soft_score"] is not None
    sigma1 = cr1["sigma"]

    # Game 2: resuming continues seamlessly on the opposite seat (seat 1).
    table.start(
        {
            "mode": "ranking",
            "preset": "single",
            "games": 1,
            "use_prior": False,
            "continue_career": True,
            "seed": 12,
        }
    )
    assert table.human_seat == 1
    while table.phase == "human":
        _first_legal(table)
    assert table.phase == "session_over"
    cr2 = table.profile_store.to_dict()["current_rank"]
    assert cr2["games_played"] == 2
    assert cr2["sigma"] < sigma1

    # Game 3 inside a 2-game session: progress saves right after round 1 (mid-series).
    table.start(
        {
            "mode": "ranking",
            "preset": "quick",
            "games": 2,
            "use_prior": False,
            "continue_career": True,
            "seed": 13,
        }
    )
    while table.phase == "human":
        _first_legal(table)
    assert table.phase == "round_over"
    cr3 = table.profile_store.to_dict()["current_rank"]
    assert cr3["games_played"] == 3
    table.quit_session()
    assert table.profile_store.to_dict()["current_rank"]["games_played"] == 3


def test_profile_by_players_merges_hand_sizes_and_separates_opponents(tmp_path: Path) -> None:
    from seven523.web.profile import PROFILE_SCHEMA, ProfileStore

    path = tmp_path / "profile.json"
    store = ProfileStore(path)
    # 2P games across different hand sizes (H=5 and H=7) and opponents
    store.record_game_outcome(
        won=True,
        draw=False,
        human_score=65,
        num_players=2,
        hand_size=7,
        opponent_id="lv6",
        opponent_label="Lv.6 万象宗师",
        opponent_mu=274.6,
    )
    store.record_game_outcome(
        won=False,
        draw=False,
        human_score=35,
        num_players=2,
        hand_size=5,
        opponent_id="lv6",
        opponent_label="Lv.6 万象宗师",
        opponent_mu=274.6,
    )
    store.record_game_outcome(
        won=True,
        draw=False,
        human_score=80,
        num_players=2,
        hand_size=9,
        opponent_id="lv1",
        opponent_label="Lv.1 入门新手",
        opponent_mu=100.0,
    )
    # 4P game vs same Lv.6 opponent must stay strictly separate from 2P
    store.record_game_outcome(
        won=False,
        draw=True,
        human_score=25,
        num_players=4,
        hand_size=9,
        opponent_id="lv6",
        opponent_label="Lv.6 万象宗师",
        opponent_mu=274.6,
    )

    reloaded = ProfileStore(path).to_dict()
    bp = reloaded["stats"]["by_players"]
    assert set(bp.keys()) == {"2", "4"}
    assert bp["2"]["games"] == 3
    assert bp["2"]["wins"] == 2
    assert bp["2"]["losses"] == 1
    assert bp["2"]["draws"] == 0
    assert bp["2"]["total_score"] == 180
    assert bp["2"]["by_opponent"]["lv6"] == {
        "label": "Lv.6 万象宗师",
        "games": 2,
        "wins": 1,
        "losses": 1,
        "draws": 0,
        "total_score": 100,
    }
    assert bp["2"]["by_opponent"]["lv1"] == {
        "label": "Lv.1 入门新手",
        "games": 1,
        "wins": 1,
        "losses": 0,
        "draws": 0,
        "total_score": 80,
    }
    assert bp["4"]["games"] == 1
    assert bp["4"]["draws"] == 1
    assert bp["4"]["total_score"] == 25
    assert bp["4"]["by_opponent"]["lv6"]["games"] == 1
    assert bp["4"]["by_opponent"]["lv6"]["draws"] == 1
    assert bp["4"]["by_opponent"]["lv6"]["total_score"] == 25

    # Legacy profile without by_players should backfill totals from by_table and details from recent_traces
    legacy_path = tmp_path / "legacy_profile.json"
    legacy_doc = {
        "schema": PROFILE_SCHEMA,
        "player_name": "老玩家",
        "updated_at": "2026-01-01T00:00:00",
        "stats": {
            "games_played": 3,
            "wins": 2,
            "losses": 1,
            "draws": 0,
            "total_score": 150,
            "by_table": {
                "3x7": {"games": 1, "wins": 1, "losses": 0, "draws": 0, "total_score": 60},
                "3x9": {"games": 2, "wins": 1, "losses": 1, "draws": 0, "total_score": 90},
            },
            "by_opponent": {
                "lv6": {"label": "Lv.6 万象宗师", "games": 3, "wins": 2, "losses": 1, "draws": 0},
            },
        },
        "recent_traces": [
            {
                "table": "3x9",
                "opponent_id": "lv6",
                "opponent_label": "Lv.6 万象宗师",
                "human_score": 55,
                "result": "win",
            }
        ],
    }
    legacy_path.write_text(json.dumps(legacy_doc, ensure_ascii=False), encoding="utf-8")
    migrated = ProfileStore(legacy_path).to_dict()["stats"]["by_players"]
    assert migrated["3"]["games"] == 3
    assert migrated["3"]["wins"] == 2
    assert migrated["3"]["losses"] == 1
    assert migrated["3"]["total_score"] == 150
    assert migrated["3"]["by_opponent"]["lv6"]["games"] == 1
    assert migrated["3"]["by_opponent"]["lv6"]["total_score"] == 55


def test_new_ingame_achievements_profile_and_tracker(tmp_path: Path) -> None:
    from seven523.cards import Card, Rank, Suit
    from seven523.game import Game, GameState, Phase
    from seven523.match import Match
    from seven523.web.profile import ProfileStore

    # 1. ProfileStore unlock rules:
    #    - decisive_blow requires >= Lv.4 (even on loss)
    #    - desperate_comeback requires win + 2P + >= Lv.4
    #    - bomb_barrage & missed_big_bomb unlock regardless of opponent level / outcome
    store = ProfileStore(tmp_path / "profile.json")
    on_loss_low = store.record_game_outcome(
        won=False,
        draw=False,
        human_score=40,
        num_players=2,
        hand_size=7,
        opponent_id="lv3",
        opponent_mu=200.0,
        game_feats={
            "decisive_blow": True,
            "bombs_played": 4,
            "desperate_comeback": True,
            "missed_big_bomb": True,
            "big_dig": True,
            "counter_bomb": True,
        },
    )
    assert {a["id"] for a in on_loss_low} == {
        "bomb_barrage",
        "missed_big_bomb",
    }

    # Free play loss vs lv4 unlocks big_dig & counter_bomb, but NOT decisive_blow (ranked-only).
    on_loss_lv4_free = store.record_game_outcome(
        won=False,
        draw=False,
        human_score=40,
        num_players=2,
        hand_size=7,
        opponent_id="lv4",
        opponent_mu=251.6,
        is_ranked=False,
        game_feats={
            "decisive_blow": True,
            "desperate_comeback": True,
            "big_dig": True,
            "counter_bomb": True,
        },
    )
    assert {a["id"] for a in on_loss_lv4_free} == {"big_dig", "counter_bomb"}

    # Ranked loss vs lv4 unlocks decisive_blow, not desperate_comeback (needs win).
    on_loss_lv4_ranked = store.record_game_outcome(
        won=False,
        draw=False,
        human_score=40,
        num_players=2,
        hand_size=7,
        opponent_id="lv4",
        opponent_mu=251.6,
        is_ranked=True,
        game_feats={
            "decisive_blow": True,
            "desperate_comeback": True,
        },
    )
    assert {a["id"] for a in on_loss_lv4_ranked} == {"decisive_blow"}

    # Winning free 2P vs lv4 or ranked 2P vs lv3 must NOT unlock desperate_comeback.
    on_win_free_lv4 = store.record_game_outcome(
        won=True,
        draw=False,
        human_score=60,
        num_players=2,
        hand_size=7,
        opponent_id="lv4",
        opponent_mu=251.6,
        is_ranked=False,
        game_feats={"desperate_comeback": True},
    )
    assert {a["id"] for a in on_win_free_lv4} == {"first_win"}

    on_win_ranked_lv3 = store.record_game_outcome(
        won=True,
        draw=False,
        human_score=60,
        num_players=2,
        hand_size=7,
        opponent_id="lv3",
        opponent_mu=218.0,
        is_ranked=True,
        game_feats={"desperate_comeback": True},
    )
    assert on_win_ranked_lv3 == []

    on_win_ranked_lv4 = store.record_game_outcome(
        won=True,
        draw=False,
        human_score=60,
        num_players=2,
        hand_size=7,
        opponent_id="lv4",
        opponent_mu=251.6,
        is_ranked=True,
        game_feats={"desperate_comeback": True},
    )
    assert {a["id"] for a in on_win_ranked_lv4} == {"desperate_comeback"}

    # 2. TableSession._make_on_turn live tracking for missed_big_bomb, bomb_barrage, decisive_blow, desperate_comeback.
    table = _table(tmp_path)
    game = Game(DEFAULT_RULES)
    c9_s = Card(Rank.R9, Suit.SPADE)
    c9_h = Card(Rank.R9, Suit.HEART)
    c9_d = Card(Rank.R9, Suit.DIAMOND)
    c9_c = Card(Rank.R9, Suit.CLUB)
    c4_s = Card(Rank.R4, Suit.SPADE)
    c6_s = Card(Rank.R6, Suit.SPADE)
    c8_s = Card(Rank.R8, Suit.SPADE)
    c4_h = Card(Rank.R4, Suit.HEART)
    c6_h = Card(Rank.R6, Suit.HEART)

    bomb_9_id = next(
        i
        for i, a in enumerate(game.catalog)
        if not a.is_pass and a.kind.value == "small_bomb" and a.ranks == (Rank.R9,)
    )
    pass_id = next(i for i, a in enumerate(game.catalog) if a.is_pass)

    # Seat 1 has a full 7-card hand so seat 0 draws c9_c on refill right after playing 3x9.
    opp_full = frozenset(
        {
            Card(Rank.R4, Suit.HEART),
            Card(Rank.R4, Suit.CLUB),
            Card(Rank.R4, Suit.DIAMOND),
            Card(Rank.R6, Suit.HEART),
            Card(Rank.R6, Suit.CLUB),
            Card(Rank.R6, Suit.DIAMOND),
            Card(Rank.R8, Suit.HEART),
        }
    )
    init_state2 = GameState(
        hands=(frozenset({c9_s, c9_h, c9_d, c4_s, c6_s}), opp_full),
        draw_pile=(c9_c,),
        scores=(0, 45),
        trick_points=55,
        trick_cards=(),
        revealed=(c4_s, Card(Rank.R4, Suit.HEART)),
        current=0,
        incumbent=None,
        last_player=None,
        collected=0,
        phase=Phase.PLAY,
    )
    match2 = Match(DEFAULT_RULES, [None, None], state=init_state2)
    table.human_seat = 0
    table.begin_match(match2)

    match2.step(bomb_9_id)
    assert table.game_feats["bombs_played"] == 1
    match2.step(pass_id)
    # Seat 0 was at 0 pts and took 55 > 50 pts -> decisive_blow!
    assert table.game_feats["decisive_blow"] is True
    # Seat 0 drew c9_c right after playing 3x9 -> missed_big_bomb!
    assert table.game_feats["missed_big_bomb"] is True

    # Test desperate_comeback trigger: seat 0 at 0 pts, opponent wins trick bringing opp to 45 (remaining = 55).
    init_state3 = GameState(
        hands=(frozenset({c4_s, c6_s}), frozenset({c4_h, c6_h})),
        draw_pile=(c8_s,),
        scores=(0, 35),
        trick_points=10,
        trick_cards=(),
        revealed=(c4_s, c4_h),
        current=1,
        incumbent=None,
        last_player=None,
        collected=0,
        phase=Phase.PLAY,
    )
    match3 = Match(DEFAULT_RULES, [None, None], state=init_state3)
    table.human_seat = 0
    table.begin_match(match3)
    single_4_id = next(
        i
        for i, a in enumerate(game.catalog)
        if not a.is_pass and a.kind.value == "single" and a.ranks == (Rank.R4,)
    )
    match3.step(single_4_id)
    match3.step(pass_id)
    assert match3.state.scores == (0, 45)
    assert table.game_feats["desperate_comeback"] is True

    # Test small-bomb counter does NOT trigger counter_bomb (谁是老大 requires BIG_BOMB over BIG_BOMB),
    # while going out with empty draw pile still triggers big_dig (30 pts from three Ks).
    bomb_4_id = next(
        i
        for i, a in enumerate(game.catalog)
        if not a.is_pass and a.kind.value == "small_bomb" and a.ranks == (Rank.R4,)
    )
    init_state4 = GameState(
        hands=(
            frozenset({c9_s, c9_h, c9_d}),
            frozenset(
                {
                    Card(Rank.R4, Suit.HEART),
                    Card(Rank.R4, Suit.CLUB),
                    Card(Rank.R4, Suit.DIAMOND),
                    Card(Rank.RK, Suit.SPADE),
                    Card(Rank.RK, Suit.HEART),
                    Card(Rank.RK, Suit.CLUB),
                }
            ),
        ),
        draw_pile=(),
        scores=(30, 40),
        trick_points=0,
        trick_cards=(),
        revealed=(c9_s, Card(Rank.R4, Suit.HEART)),
        current=1,
        incumbent=None,
        last_player=None,
        collected=0,
        phase=Phase.PLAY,
    )
    match4 = Match(DEFAULT_RULES, [None, None], state=init_state4)
    table.human_seat = 0
    table.begin_match(match4)
    match4.step(bomb_4_id)
    match4.step(bomb_9_id)
    assert match4.done
    assert table.game_feats["counter_bomb"] is False
    assert table.game_feats["big_dig"] is True

    # Test BIG_BOMB over BIG_BOMB triggers counter_bomb (谁是老大)!
    big_bomb_4_id = next(
        i
        for i, a in enumerate(game.catalog)
        if not a.is_pass and a.kind.value == "big_bomb" and a.ranks == (Rank.R4,)
    )
    big_bomb_9_id = next(
        i
        for i, a in enumerate(game.catalog)
        if not a.is_pass and a.kind.value == "big_bomb" and a.ranks == (Rank.R9,)
    )
    init_state5 = GameState(
        hands=(
            frozenset({c9_s, c9_h, c9_d, c9_c, c6_s}),
            frozenset(
                {
                    Card(Rank.R4, Suit.SPADE),
                    Card(Rank.R4, Suit.HEART),
                    Card(Rank.R4, Suit.CLUB),
                    Card(Rank.R4, Suit.DIAMOND),
                    Card(Rank.R6, Suit.HEART),
                }
            ),
        ),
        draw_pile=(c8_s,),
        scores=(0, 0),
        trick_points=0,
        trick_cards=(),
        revealed=(c6_s, Card(Rank.R4, Suit.DIAMOND)),
        current=1,
        incumbent=None,
        last_player=None,
        collected=0,
        phase=Phase.PLAY,
    )
    match5 = Match(DEFAULT_RULES, [None, None], state=init_state5)
    table.human_seat = 0
    table.begin_match(match5)
    match5.step(big_bomb_4_id)
    match5.step(big_bomb_9_id)
    assert table.game_feats["counter_bomb"] is True





def test_ranked_quit_mid_game_records_forfeit_loss(tmp_path: Path) -> None:
    table = _table(tmp_path)
    table.start(
        {"mode": "ranking", "preset": "single", "games": 1, "use_prior": False, "seed": 31}
    )
    assert table.phase == "human"
    assert table.profile_store.to_dict()["pending_ranked_game"] is not None
    mu_before = table.ranking_session.mu

    table.quit_session(reason="quit")
    prof = table.profile_store.to_dict()
    assert prof["pending_ranked_game"] is None
    assert prof["stats"]["ranked_games"] == 1
    assert prof["stats"]["losses"] == 1
    assert prof["stats"]["wins"] == 0
    assert prof["current_rank"]["games_played"] == 1
    assert prof["current_rank"]["mu"] < mu_before
    rec = table.ranking_session.records[0]
    assert rec.result == "loss"
    assert rec.forfeited is True
    assert rec.forfeit_reason == "quit"
    assert rec.scores[rec.seat] == 0
    assert rec.scores[1 - rec.seat] == 100


def test_ranked_quit_between_rounds_does_not_forfeit(tmp_path: Path) -> None:
    table = _table(tmp_path)
    table.start(
        {"mode": "ranking", "preset": "quick", "games": 2, "use_prior": False, "seed": 32}
    )
    while table.phase == "human":
        _first_legal(table)
    assert table.phase == "round_over"
    games_before = table.profile_store.to_dict()["stats"]["ranked_games"]
    losses_before = table.profile_store.to_dict()["stats"]["losses"]
    table.quit_session(reason="quit")
    prof = table.profile_store.to_dict()
    assert prof["stats"]["ranked_games"] == games_before
    assert prof["stats"]["losses"] == losses_before
    assert prof["pending_ranked_game"] is None


def test_ranked_start_new_game_forfeits_live_game(tmp_path: Path) -> None:
    table = _table(tmp_path)
    table.start(
        {"mode": "ranking", "preset": "single", "games": 1, "use_prior": False, "seed": 33}
    )
    assert table.phase == "human"
    table.start({"mode": "free", "opponent_id": "random", "seat": 0, "seed": 34})
    prof = table.profile_store.to_dict()
    assert prof["stats"]["ranked_games"] == 1
    assert prof["stats"]["losses"] == 1
    assert prof["current_rank"]["games_played"] == 1
    assert prof["pending_ranked_game"] is None
    assert table.mode == "free"


def test_ranked_close_exit_hook_is_idempotent(tmp_path: Path) -> None:
    table = _table(tmp_path)
    table.start(
        {"mode": "ranking", "preset": "single", "games": 1, "use_prior": False, "seed": 35}
    )
    assert table.close(reason="program_exit") is True
    assert table.close(reason="program_exit") is False
    prof = table.profile_store.to_dict()
    assert prof["stats"]["ranked_games"] == 1
    assert prof["stats"]["losses"] == 1
    assert prof["pending_ranked_game"] is None


def test_ranked_hard_crash_recovery_from_pending_journal(tmp_path: Path) -> None:
    table1 = _table(tmp_path)
    table1.start(
        {"mode": "ranking", "preset": "single", "games": 1, "use_prior": False, "seed": 36}
    )
    assert table1.phase == "human"
    # Simulate hard crash: profile.json has pending_ranked_game, never called quit/close.
    raw = json.loads(table1.web_config.profile_path.read_text(encoding="utf-8"))
    assert raw["pending_ranked_game"] is not None

    # Fresh TableSession on the same profile.json automatically settles the forfeit loss.
    table2 = _table(tmp_path)
    prof = table2.profile_store.to_dict()
    assert prof["pending_ranked_game"] is None
    assert prof["stats"]["ranked_games"] == 1
    assert prof["stats"]["losses"] == 1
    assert prof["current_rank"]["games_played"] == 1
    assert prof["current_rank"]["last_soft_score"] == 0.0
    # Prevent table1's atexit hook from running anything unexpected later.
    table1.ranking_driver.current = None


def test_http_quit_beacon_forfeits_live_ranked_game(tmp_path: Path) -> None:
    from http.server import ThreadingHTTPServer
    import threading
    import urllib.request
    from seven523.web.server import make_handler

    table = _table(tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(table))
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        req_start = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/start",
            data=json.dumps({"mode": "ranking", "preset": "single", "games": 1, "use_prior": False, "seed": 37}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_start, timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8"))["phase"] == "human"
        req_quit = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/quit",
            data=json.dumps({"reason": "page_exit"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_quit, timeout=5) as resp:
            snap = json.loads(resp.read().decode("utf-8"))
        assert snap["phase"] == "session_over"
        assert snap["profile"]["stats"]["ranked_games"] == 1
        assert snap["profile"]["stats"]["losses"] == 1
        assert snap["profile"]["pending_ranked_game"] is None
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_game_replay_reconstructs_frames_and_enforces_path_safety(tmp_path: Path) -> None:
    table = _table(tmp_path)

    # 1. Play a full 3-player 7-card free game and verify frame-by-frame replay via trace_id.
    table.start(
        {
            "mode": "free",
            "opponent_id": "random",
            "num_players": 3,
            "hand_size": 7,
            "seat": 1,
            "seed": 19,
        }
    )
    while table.phase == "human":
        _first_legal(table)
    assert table.phase == "game_over"
    final_scores = list(table.snapshot()["scores"])
    recent = table.profile_store.to_dict()["recent_traces"]
    assert len(recent) == 1
    tr_id = recent[0]["id"]
    tr_path = recent[0]["trace_path"]
    assert tr_path

    replay = table.load_replay({"trace_id": tr_id})
    assert replay["num_players"] == 3
    assert replay["hand_size"] == 7
    assert replay["human_seat"] == 1
    assert replay["names"][1] == "你"
    assert replay["final_scores"] == final_scores
    assert replay["total_steps"] > 0
    assert len(replay["frames"]) == replay["total_steps"] + 1
    assert replay["trick_starts"][0] == 0
    # Frame 0 carries all 3 seats' full opening hands (for open-hand replay toggle).
    assert len(replay["frames"][0]["hands"]) == 3
    assert all(len(h) == 7 for h in replay["frames"][0]["hands"])
    assert replay["frames"][0]["action"] is None
    # Final frame reconciles with final scores and marks done.
    assert replay["frames"][-1]["done"] is True
    assert replay["frames"][-1]["scores"] == final_scores
    assert replay["integrity_verified"] is True
    assert all(1 <= entry["step"] <= replay["total_steps"] for entry in replay["log"])

    # 2. HTTP POST /api/replay works for trace_path, uploaded trace JSON, and blocks tampering/outside files.
    outside_json = tmp_path / "secret.json"
    outside_json.write_text("{}", encoding="utf-8")
    valid_trace_doc = json.loads(Path(tr_path).read_text(encoding="utf-8"))
    assert "integrity" in valid_trace_doc

    tampered_score = json.loads(json.dumps(valid_trace_doc))
    tampered_score["final_scores"][0] += 5

    missing_integrity = json.loads(json.dumps(valid_trace_doc))
    missing_integrity.pop("integrity", None)

    httpd, base = _serve(table)
    try:
        code, body = _post(base, "/api/replay", {"trace_path": tr_path})
        assert code == 200
        assert body["total_steps"] == replay["total_steps"]
        assert body["final_scores"] == final_scores
        assert body["integrity_verified"] is True

        # Explorer-imported valid trace succeeds and reports integrity_verified=True.
        # In a random-only environment, with_advisor="auto" degrades gracefully (advisor=None),
        # while explicit with_advisor=True returns 503.
        code_up, body_up = _post(
            base,
            "/api/replay",
            {"trace": valid_trace_doc, "filename": "match.json", "with_advisor": "auto"},
        )
        assert code_up == 200
        assert body_up["integrity_verified"] is True
        assert body_up["final_scores"] == final_scores
        assert body_up["advisor"] is None

        code_req_adv, _ = _post(
            base,
            "/api/replay",
            {"trace": valid_trace_doc, "filename": "match.json", "with_advisor": True},
        )
        assert code_req_adv == 503

        # Tampered trace (checksum mismatch) is rejected.
        code_tamper, err_tamper = _post(
            base, "/api/replay", {"trace": tampered_score, "filename": "hacked.json"}
        )
        assert code_tamper == 400
        assert "校验失败" in err_tamper["error"]

        # Uploaded trace missing integrity block is rejected.
        code_no_sig, err_no_sig = _post(
            base, "/api/replay", {"trace": missing_integrity, "filename": "unsigned.json"}
        )
        assert code_no_sig == 400
        assert "校验失败" in err_no_sig["error"]

        # Even without integrity (legacy local trace), engine replay still catches altered scores.
        tampered_local_path = Path(tr_path).with_name("tampered_legacy.json")
        tampered_legacy = json.loads(json.dumps(missing_integrity))
        tampered_legacy["final_scores"][0] += 5
        tampered_local_path.write_text(
            json.dumps(tampered_legacy, ensure_ascii=False), encoding="utf-8"
        )
        code_eng, err_eng = _post(
            base, "/api/replay", {"trace_path": str(tampered_local_path)}
        )
        assert code_eng == 400
        assert "校验失败" in err_eng["error"]

        code_403, err_403 = _post(base, "/api/replay", {"trace_path": str(outside_json)})
        assert code_403 == 403
        assert "拒绝" in err_403["error"]

        code_404, _ = _post(base, "/api/replay", {"trace_id": "nonexistent-trace"})
        assert code_404 == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_career_records_shared_across_accounts(tmp_path: Path) -> None:
    table = _table(tmp_path)

    # Guest saves a career record
    table.save_profile_action({"action": "set_name", "player_name": "游客甲"})
    table.save_profile_action({"action": "save_rank", "mu": 195.0, "sigma": 28.0, "games_played": 3})

    # Register Account A (without importing guest) and record a career milestone
    table.account_register({"username": "Alice", "password": "", "import_guest": False})
    table.save_profile_action({"action": "set_name", "player_name": "爱丽丝"})
    table.save_profile_action({"action": "save_rank", "mu": 240.0, "sigma": 22.0, "games_played": 6})

    # Register Account B and record a career milestone
    table.account_register({"username": "Bob", "password": "", "import_guest": False})
    prof_b = table.save_profile_action(
        {"action": "save_rank", "mu": 278.0, "sigma": 20.0, "games_played": 10}
    )

    # Account B sees career_records from Bob, Alice, AND Guest!
    records = prof_b["career_records"]
    assert len(records) == 3
    by_acct = {r["account"]: r for r in records}
    assert set(by_acct.keys()) == {None, "Alice", "Bob"}
    assert by_acct[None]["player_name"] == "游客甲"
    assert by_acct["Alice"]["player_name"] == "爱丽丝"
    assert by_acct["Bob"]["mu"] == pytest.approx(278.0)

    # Switching back to Guest still sees all 3 accounts' career records
    out_guest = table.account_logout()
    assert len(out_guest["profile"]["career_records"]) == 3


def test_snapshot_refreshes_account_rank_and_save_poster(tmp_path: Path) -> None:
    import base64
    from seven523.web.table import WebError

    table = _table(tmp_path)
    table.account_register({"username": "PosterUser", "password": "", "import_guest": False})

    # Complete one ranked game and verify snapshot()["account_state"] updates immediately.
    table.start({"mode": "ranking", "preset": "single", "games": 1, "use_prior": False})
    while table.phase == "human":
        _first_legal(table)
    assert table.phase == "session_over"
    snap = table.snapshot()
    acct_state = snap["account_state"]
    assert acct_state["active_account"] == "PosterUser"
    me = next(a for a in acct_state["accounts"] if a["username"] == "PosterUser")
    assert me["current_rank"] is not None
    assert me["current_rank"]["mu"] == pytest.approx(snap["profile"]["current_rank"]["mu"])
    assert me["current_rank"]["tier"]["key"] == snap["profile"]["current_rank"]["tier"]["key"]
    assert me["games_played"] == 1

    # Valid PNG poster saves cleanly to <data_dir>/posters/ with sanitized filename.
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    res = table.save_poster({"data_url": data_url, "filename": "../my poster!.png"})
    assert res["saved"] is True
    saved_path = Path(res["path"])
    assert saved_path.is_file()
    assert saved_path.parent == tmp_path / "posters"
    assert saved_path.read_bytes() == png_bytes

    # Non-PNG payloads are rejected.
    with pytest.raises(WebError):
        table.save_poster({"data_url": "data:text/plain;base64,aGVsbG8=", "filename": "x.png"})
    with pytest.raises(WebError):
        table.save_poster(
            {"data_url": "data:image/png;base64," + base64.b64encode(b"not-a-png-file-payload").decode("ascii")}
        )



