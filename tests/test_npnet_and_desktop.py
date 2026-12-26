"""Tests for pure-NumPy inference (.npz), exporter, and desktop packaging."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from seven523.actions import nvec_for
from seven523.desktop import (
    main as desktop_main,
    resolve_bundle_dir,
    resolve_data_dir,
)
from seven523.env import encode_observation, observation_dim
from seven523.game import Game
from seven523.match import Match
from seven523.npnet import NumpyNeuralPolicy, export_checkpoint, load_np_agent
from seven523.policies import RandomBot, is_npz_spec, policy_from_spec
from seven523.rules import DEFAULT_RULES, rules_id
from seven523.web import TableSession, WebConfig

ROOT = Path(__file__).resolve().parents[1]
OBS_DIM = observation_dim(DEFAULT_RULES.num_players)
NVEC = nvec_for(DEFAULT_RULES)


def _sample_views(count: int = 8, seed: int = 123) -> list:
    rng = random.Random(seed)
    views = []
    game = Game(DEFAULT_RULES)
    while len(views) < count:
        state = game.new(random.Random(rng.randrange(1 << 32)))
        bot = RandomBot(random.Random(rng.randrange(1 << 32)))
        steps = 0
        while not state.done and len(views) < count and steps < 20:
            v = game.view(state, state.current)
            views.append(v)
            a0, a1 = bot.act(v)
            state, _ = game.step(state, a0, suit=a1)
            steps += 1
    return views


@pytest.mark.parametrize(
    ("arch", "activation", "extra_kwargs"),
    [
        ("shared", "relu", {}),
        ("towers", "tanh", {}),
        ("ln", "gelu", {}),
        ("deep_ln", "silu", {}),
        ("deep_lnres", "relu", {}),
        ("head32ln", "relu", {}),
        ("lnres21", "silu", {}),
        ("gnres21", "relu", {"gn_groups": 4}),
        ("bnres21", "relu", {}),
        ("res421", "relu", {}),
        ("bres221", "relu", {"res_expansion": 2.0, "vf_outcome": True}),
        ("actcond", "silu", {"vf_hl_gauss": True}),
        ("shared", "relu", {"vf_nll": True}),
        ("shared", "relu", {"seq_len": 8, "seq_emb": 8, "seq_hidden": 12}),
        ("shared", "relu", {"event_len": 6, "event_emb": 8, "event_hidden": 12}),
    ],
)
def test_npz_parity_across_architectures(
    tmp_path: Path, arch: str, activation: str, extra_kwargs: dict
) -> None:
    torch = pytest.importorskip("torch")
    from seven523.networks import Agent, NeuralPolicy, save_agent

    torch.manual_seed(7)
    agent = Agent(
        OBS_DIM,
        NVEC,
        hidden=16,
        activation=activation,
        arch=arch,
        **extra_kwargs,
    )
    # Run one dummy train-mode pass for BatchNorm so running stats are non-trivial.
    if arch.startswith("bnres"):
        agent.train()
        with torch.no_grad():
            agent.policy_logits(torch.randn(4, OBS_DIM))
    agent.eval()

    pt_path = tmp_path / f"{arch}.pt"
    npz_path = tmp_path / f"{arch}.npz"
    save_agent(pt_path, agent)
    export_checkpoint(pt_path, npz_path, fp16=False)

    np_agent, _ = load_np_agent(npz_path)
    pt_policy = NeuralPolicy(agent, DEFAULT_RULES, device="cpu")
    np_policy = NumpyNeuralPolicy(np_agent, DEFAULT_RULES)

    views = _sample_views(count=6, seed=42)
    for view in views:
        pt_act = pt_policy.act(view)
        np_act = np_policy.act(view)
        assert np_act == pt_act

        pt_val, pt_out = pt_policy.value_and_outcome(view)
        np_val, np_out = np_policy.value_and_outcome(view)
        assert abs(pt_val - np_val) < 1e-4
        if pt_out is None:
            assert np_out is None
        else:
            assert np_out is not None
            assert abs(pt_out - np_out) < 1e-4

        if agent.seq_len == 0 and agent.event_len == 0:
            obs = np.asarray(
                encode_observation(view, DEFAULT_RULES), dtype=np.float32
            )[None, :]
            with torch.inference_mode():
                pt_logits = agent.policy_logits(torch.from_numpy(obs)).numpy()
            np_logits = np_agent.policy_logits(obs)
            assert float(np.max(np.abs(pt_logits - np_logits))) < 1e-4


def test_npz_fp16_export_and_policy_from_spec_torch_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from seven523.networks import Agent, save_agent

    torch.manual_seed(9)
    agent = Agent(OBS_DIM, NVEC, hidden=32, activation="silu", arch="actcond")
    pt_path = tmp_path / "model.pt"
    npz_path = tmp_path / "model.npz"
    save_agent(pt_path, agent)
    export_checkpoint(pt_path, npz_path, fp16=True)

    spec = f"ckpt:{npz_path}"
    assert is_npz_spec(spec)
    policy = policy_from_spec(spec, DEFAULT_RULES, seed=1)
    assert isinstance(policy, NumpyNeuralPolicy)

    # Play a full match with zero errors.
    match = Match(
        DEFAULT_RULES,
        [policy, RandomBot(random.Random(2))],
        rng=random.Random(3),
    )
    final_state = match.run_to_end()
    assert final_state.done

    # Verify TableSession runs free play and placement with .npz even when torch=False.
    import seven523.web.table as table_mod

    monkeypatch.setattr(table_mod, "torch_available", lambda: False)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "rules_id": rules_id(DEFAULT_RULES),
                "num_players": 2,
                "anchors": [{"id": "random", "mu": 0.0}],
                "levels": {"random": 0.0, "npz_bot": 120.0},
                "subjects": [
                    {"id": "random", "spec": "random", "mu": 0.0, "sigma": 0.0},
                    {"id": "npz_bot", "spec": spec, "mu": 120.0, "sigma": 5.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    cfg = WebConfig(
        manifest=manifest_path,
        prior=None,
        sessions_dir=tmp_path / "sessions",
        free_traces_dir=tmp_path / "web",
        seed=0,
    )
    table = TableSession.from_config(cfg)
    doc = table.config_document()
    assert doc["torch"] is False
    assert doc["npnet"] is True

    # Free play with live estimate readout works without torch.
    table.start(
        {
            "mode": "free",
            "opponent_id": "npz_bot",
            "seat": 0,
            "seed": 5,
            "estimate": True,
        }
    )
    snap = table.snapshot()
    assert snap["phase"] in ("human", "round_over")
    assert snap["model_estimate"] is not None
    assert "margin" in snap["model_estimate"]
    table.quit_session()

    # Fast ranking over a pool containing random + .npz works without torch.
    table.start({"mode": "ranking", "games": 2, "use_prior": False, "seed": 7})
    assert table.phase in ("human", "round_over")
    table.quit_session()


def test_desktop_smoke_test_with_production_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import seven523.web.table as table_mod

    bundle_dir = ROOT / "packaging" / "bundle"
    assert (bundle_dir / "manifest.json").is_file()
    assert (bundle_dir / "prior.json").is_file()

    # Simulate a torch-free Windows installer environment.
    monkeypatch.setattr(table_mod, "torch_available", lambda: False)
    data_dir = tmp_path / "user_data"
    rc = desktop_main(
        [
            "--bundle-dir",
            str(bundle_dir),
            "--data-dir",
            str(data_dir),
            "--smoke-test",
        ]
    )
    assert rc == 0
    assert data_dir.is_dir()
    # Ensure bundle stays completely read-only / untouched.
    assert not (bundle_dir / "traces").exists()


def test_mcts_numpy_parity_with_torch(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from seven523.mcts import ISMCTSConfig, ISMCTSPolicy, load_mcts_lib
    from seven523.networks import Agent, save_agent

    if load_mcts_lib() is None:
        pytest.skip("_fastmcts native library not available")

    torch.manual_seed(17)
    agent = Agent(OBS_DIM, NVEC, hidden=32, activation="silu", arch="actcond")
    agent.eval()
    pt_path = tmp_path / "actcond.pt"
    npz_path = tmp_path / "actcond.npz"
    save_agent(pt_path, agent)
    export_checkpoint(pt_path, npz_path, fp16=False)
    np_agent, _ = load_np_agent(npz_path)

    views = _sample_views(count=4, seed=99)
    for mode in ("rollout", "mcts"):
        cfg = ISMCTSConfig(
            search_mode=mode,
            num_worlds=8,
            sims_per_world=6,
            max_candidates=4,
            trunc_ply=2,
            opp_branch_mode=2 if mode == "rollout" else 0,
            use_endgame=True,
        )
        pt_pol = ISMCTSPolicy(agent, DEFAULT_RULES, config=cfg, device="cpu", seed=7)
        np_pol = ISMCTSPolicy(np_agent, DEFAULT_RULES, config=cfg, seed=7)
        try:
            for view in views:
                assert np_pol.act(view) == pt_pol.act(view)
                pv, po = pt_pol.value_and_outcome(view)
                nv, no = np_pol.value_and_outcome(view)
                assert abs(pv - nv) < 1e-4
                assert po == no
        finally:
            pt_pol.close()
            np_pol.close()


def test_production_bundle_all_eight_opponents_and_placement_torch_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import seven523.web.table as table_mod

    bundle_dir = ROOT / "packaging" / "bundle"
    manifest = bundle_dir / "manifest.json"
    prior = bundle_dir / "prior.json"

    monkeypatch.setattr(table_mod, "torch_available", lambda: False)
    monkeypatch.chdir(bundle_dir)

    cfg = WebConfig(
        manifest=manifest,
        prior=prior,
        sessions_dir=tmp_path / "sessions",
        free_traces_dir=tmp_path / "web",
        profile_path=tmp_path / "profile.json",
        seed=0,
    )
    table = TableSession.from_config(cfg)
    assert table.config_document()["search"] is None
    assert table.config_document()["plugin"] is None
    ids = {o.id for o in table.opponents}
    expected = {"lv1", "lv2", "lv3", "lv4", "lv5", "lv6"}
    assert ids == expected

    opps = {e["id"]: e for e in table.config_document()["opponents"]}
    assert opps["lv1"]["label"] == "Lv.1 入门"
    assert opps["lv1"]["anchor"] is True
    assert opps["lv6"]["label"] == "Lv.6 万象宗师"
    assert all(e["universal"] is True for e in opps.values())
    assert all(e["spec"] != "random" for e in opps.values())

    # Live readout on lv5 (universal 98M) on 2x7.
    table.start(
        {
            "mode": "free",
            "opponent_id": "lv5",
            "seat": 1,
            "seed": 12,
            "use_search": False,
            "estimate": True,
        }
    )
    snap = table.snapshot()
    assert snap["phase"] in ("human", "round_over")
    assert snap["opponent"]["label"] == "Lv.5 大师"
    assert snap["names"][0] == "Lv.5 大师"
    assert snap["model_estimate"] is not None
    assert snap["model_estimate"]["win_prob"] is not None
    table.quit_session()

    # Fast ranking works across the 6-rung universal pool without torch.
    table.start({"mode": "ranking", "preset": "quick", "games": 2, "use_prior": False, "seed": 21})
    assert table.phase in ("human", "round_over")
    table.quit_session()
    table.start({"mode": "ranking", "preset": "quick", "games": 2, "use_prior": True, "seed": 21})
    assert table.phase in ("human", "round_over")
    table.quit_session()


def test_desktop_smoke_test_with_npz_bundle(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from seven523.networks import Agent, save_agent

    bundle_dir = tmp_path / "bundle"
    models_dir = bundle_dir / "models"
    models_dir.mkdir(parents=True)

    torch.manual_seed(11)
    agent = Agent(OBS_DIM, NVEC, hidden=16, activation="relu", arch="shared")
    pt_path = tmp_path / "tmp.pt"
    save_agent(pt_path, agent)
    export_checkpoint(pt_path, models_dir / "demo.npz")

    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "rules_id": rules_id(DEFAULT_RULES),
                "num_players": 2,
                "anchors": [{"id": "random", "mu": 0.0}],
                "levels": {"random": 0.0, "demo": 100.0},
                "subjects": [
                    {"id": "random", "spec": "random", "mu": 0.0, "sigma": 0.0},
                    {
                        "id": "demo",
                        "spec": "ckpt:models/demo.npz",
                        "mu": 100.0,
                        "sigma": 5.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    data_dir = tmp_path / "appdata"
    rc = desktop_main(
        [
            "--bundle-dir",
            str(bundle_dir),
            "--data-dir",
            str(data_dir),
            "--smoke-test",
        ]
    )
    assert rc == 0
    assert not (bundle_dir / "traces").exists()


def test_desktop_smoke_test_ignores_http_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import seven523.web.table as table_mod

    bundle_dir = ROOT / "packaging" / "bundle"
    monkeypatch.setattr(table_mod, "torch_available", lambda: False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)

    data_dir = tmp_path / "proxy_data"
    rc = desktop_main(
        [
            "--bundle-dir",
            str(bundle_dir),
            "--data-dir",
            str(data_dir),
            "--smoke-test",
        ]
    )
    assert rc == 0


def test_desktop_path_resolvers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    explicit_bundle = tmp_path / "b"
    explicit_data = tmp_path / "d"
    assert resolve_bundle_dir(explicit_bundle) == explicit_bundle.resolve()
    assert resolve_data_dir(explicit_data) == explicit_data.resolve()

    monkeypatch.setenv("SEVEN523_BUNDLE_DIR", str(explicit_bundle))
    monkeypatch.setenv("SEVEN523_DATA_DIR", str(explicit_data))
    assert resolve_bundle_dir() == explicit_bundle.resolve()
    assert resolve_data_dir() == explicit_data.resolve()


@pytest.mark.parametrize("fp16", [False, True])
def test_universal_npz_export_and_parity_across_nh(tmp_path: Path, fp16: bool) -> None:
    torch = pytest.importorskip("torch")
    from seven523.networks import NeuralPolicy
    from seven523.npnet import NumpyUniversalAgent, is_universal_npz
    from seven523.universal import rules_for_table
    from seven523.universal_net import UniversalAgent, save_universal_agent

    torch.manual_seed(17)
    u_agent = UniversalAgent(
        hidden=64,
        blocks=2,
        event_dim=32,
        opp_dim=64,
        act_dim=32,
        use_direct=True,
        allow_low_rank_direct=True,
    ).eval()
    pt_path = tmp_path / "univ.pt"
    npz_path = tmp_path / f"univ_{'fp16' if fp16 else 'fp32'}.npz"
    save_universal_agent(pt_path, u_agent)
    export_checkpoint(pt_path, npz_path, fp16=fp16)

    assert is_universal_npz(npz_path)
    np_agent, _ = load_np_agent(npz_path)
    assert isinstance(np_agent, NumpyUniversalAgent)

    tol = 5e-2 if fp16 else 1e-4
    for n, h in ((2, 7), (3, 7), (4, 7), (5, 7), (2, 12)):
        rules = rules_for_table(n, h)
        pt_pol = NeuralPolicy(u_agent, rules, device="cpu")
        np_pol = NumpyNeuralPolicy(np_agent, rules)
        game = Game(rules)
        state = game.new(random.Random(100 + n * 10 + h))
        for _ in range(8):
            if state.done:
                break
            view = game.view(state, state.current)
            pt_act = pt_pol.act(view)
            np_act = np_pol.act(view)
            assert np_act == pt_act
            pt_val, pt_out = pt_pol.value_and_outcome(view)
            np_val, np_out = np_pol.value_and_outcome(view)
            assert pt_out is None and np_out is None
            assert abs(pt_val - np_val) < tol
            state, _ = game.step(state, pt_act[0], suit=pt_act[1])


def test_bundle_lv6_universal_multitable_torch_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import seven523.web.table as table_mod

    bundle_dir = ROOT / "packaging" / "bundle"
    manifest = bundle_dir / "manifest.json"
    prior = bundle_dir / "prior.json"
    monkeypatch.setattr(table_mod, "torch_available", lambda: False)
    # Load from repo root (without chdir into bundle_dir) to verify spec path resolution.
    monkeypatch.chdir(ROOT)

    cfg = WebConfig(
        manifest=manifest,
        prior=prior,
        sessions_dir=tmp_path / "sessions",
        free_traces_dir=tmp_path / "web",
        profile_path=tmp_path / "profile.json",
        seed=0,
    )
    table = TableSession.from_config(cfg)
    assert table.config_document()["search"] is None
    assert table.config_document()["plugin"] is None
    opps = {o["id"]: o for o in table.config_document()["opponents"]}
    assert set(opps) == {"lv1", "lv2", "lv3", "lv4", "lv5", "lv6"}
    assert opps["lv6"]["label"] == "Lv.6 万象宗师"
    assert opps["lv6"]["universal"] is True

    # Play 3x7 and 4x9 games torch-free against bundled lv1 and lv6!
    for opp_id, n, h in (("lv1", 3, 7), ("lv6", 4, 9)):
        table.start(
            {
                "mode": "free",
                "opponent_id": opp_id,
                "num_players": n,
                "hand_size": h,
                "seat": 0,
                "seed": 42 + n,
            }
        )
        assert table.phase in ("human", "game_over")
        if table.phase == "human":
            aid = table.snapshot()["legal"][0]["action_id"]
            table.apply_action({"action_id": aid, "suit": None})
        table.quit_session()


def test_open_native_window_closing_never_vetoes_close(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    from seven523.desktop import _open_native_window

    calls: list[str] = []

    class _FakeClosing:
        def __init__(self) -> None:
            self.handlers: list = []

        def __iadd__(self, fn):
            self.handlers.append(fn)
            return self

    class _FakeWindow:
        def __init__(self) -> None:
            self.events = types.SimpleNamespace(closing=_FakeClosing())

    fake_win = _FakeWindow()
    fake_webview = types.SimpleNamespace(
        create_window=lambda *a, **kw: fake_win,
        start=lambda **kw: None,
    )
    monkeypatch.setitem(__import__("sys").modules, "webview", fake_webview)

    def _returns_false() -> bool:
        calls.append("closed")
        return False

    _open_native_window("http://127.0.0.1:1/", width=800, height=600, debug=False, on_closing=_returns_false)
    assert len(fake_win.events.closing.handlers) == 1
    assert fake_win.events.closing.handlers[0]() is True
    assert calls == ["closed"]


def test_ai_suggestion_replay_scores_all_legal_combos_with_strongest_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import seven523.web.table as table_mod

    bundle_dir = ROOT / "packaging" / "bundle"
    monkeypatch.setattr(table_mod, "torch_available", lambda: False)
    monkeypatch.chdir(bundle_dir)

    cfg = WebConfig(
        manifest=bundle_dir / "manifest.json",
        prior=bundle_dir / "prior.json",
        sessions_dir=tmp_path / "sessions",
        free_traces_dir=tmp_path / "web",
        profile_path=tmp_path / "profile.json",
        seed=0,
    )
    table = TableSession.from_config(cfg)
    table.start(
        {
            "mode": "free",
            "opponent_id": "lv3",
            "num_players": 2,
            "hand_size": 7,
            "seat": 0,
            "seed": 42,
        }
    )
    while table.phase == "human":
        aid = table.snapshot()["legal"][0]["action_id"]
        table.apply_action({"action_id": aid, "suit": None})
    assert table.phase == "game_over"
    tr_path = table.trace_path
    assert tr_path is not None

    trace_doc = json.loads(Path(tr_path).read_text(encoding="utf-8"))
    replay = table.load_replay(
        {"trace": trace_doc, "filename": "match.json", "with_advisor": "auto"}
    )
    adv = replay["advisor"]
    assert adv is not None
    assert adv["model_id"] == "lv6"
    assert adv["model_label"] == "Lv.6 万象宗师"
    assert adv["human_total_turns"] > 0
    assert 0.0 <= adv["human_avg_score"] <= 100.0
    assert len(adv["human_turns"]) == adv["human_total_turns"]

    saw_multi_candidate_spread = False
    for step_idx in range(replay["total_steps"]):
        advice = replay["frames"][step_idx]["advice"]
        assert advice is not None
        cands = advice["candidates"]
        assert len(cands) >= 1
        assert cands[0]["score"] == 100
        assert sum(c["prob"] for c in cands) == pytest.approx(1.0, abs=1e-2)
        assert sum(1 for c in cands if c["actual"]) == 1
        scores = [c["score"] for c in cands]
        assert scores == sorted(scores, reverse=True)
        if len(cands) >= 2 and len(set(scores)) >= 2:
            saw_multi_candidate_spread = True
    assert saw_multi_candidate_spread
    assert "advice" not in replay["frames"][-1]


def test_best_model_used_for_value_prediction_and_trajectory_scoring(
    tmp_path: Path,
) -> None:
    """Free-play value estimate and ranked trajectory scoring always use Lv.6."""
    from seven523.game import Game
    from seven523.placement import FastRankConfig, FastRankSession
    from seven523.policies import RandomBot, policy_from_spec
    from seven523.rules import DEFAULT_RULES
    from seven523.trace import build_trace, initial_snapshot, step_record
    from seven523.web import TableSession, WebConfig

    bundle_dir = ROOT / "packaging" / "bundle"
    if not (bundle_dir / "manifest.json").is_file():
        pytest.skip("packaging/bundle not present")

    cfg = WebConfig(
        manifest=bundle_dir / "manifest.json",
        prior=bundle_dir / "prior.json",
        sessions_dir=tmp_path / "sessions",
        free_traces_dir=tmp_path / "web",
        profile_path=tmp_path / "profile.json",
        seed=0,
    )
    table = TableSession.from_config(cfg)

    # 1. Value prediction against Lv.1 must match Lv.6's critic readout, not Lv.1's.
    table.start(
        {
            "mode": "free",
            "opponent_id": "lv1",
            "num_players": 2,
            "hand_size": 7,
            "seat": 0,
            "seed": 17,
            "estimate": True,
        }
    )
    est_vs_lv1 = table.free_play_estimate()
    assert est_vs_lv1 is not None
    assert table.view is not None
    best_entry = table._best_model_policy(DEFAULT_RULES, require_score_actions=False)
    assert best_entry is not None
    lv6_pol, best_id, _ = best_entry
    assert best_id == "lv6"
    lv6_raw, _ = lv6_pol.value_and_outcome(table.view)
    lv1_raw, _ = table.free_policy.value_and_outcome(table.view)  # type: ignore[union-attr]
    # Lv.6 and Lv.1 disagree on the opening hand; estimate must match Lv.6.
    assert abs(lv6_raw - lv1_raw) > 1e-4
    expected_margin = max(-100.0, min(100.0, (lv6_raw / 2.0) * 100.0))
    assert est_vs_lv1["margin"] == pytest.approx(expected_margin, abs=1e-4)

    # 2. Trajectory scoring uses Lv.6 regardless of opponent (here both play vs Lv.1):
    #    strong Lv.6-like decisions must score dramatically higher mu than random moves.
    lv1_spec = next(o.spec for o in table.opponents if o.id == "lv1")
    assert lv1_spec is not None

    def _play_trace(subject_pol) -> dict:
        opp_pol = policy_from_spec(lv1_spec, DEFAULT_RULES, seed=99)
        pols = [subject_pol, opp_pol]
        g = Game(DEFAULT_RULES)
        st = g.new(random.Random(123))
        rec = {"initial": initial_snapshot(st), "steps": []}
        while not st.done:
            seat = st.current
            v = g.view(st, seat)
            aid, suit = pols[seat].act(v)
            new_st, res = g.step(st, aid, suit=suit)
            rec["steps"].append(
                step_record(seat, aid, suit, text="", state=new_st, result=res)
            )
            st = new_st
        return build_trace(
            DEFAULT_RULES,
            seed=123,
            human_seat=0,
            players=["human", "ai:lv1"],
            created_at="2026-01-01T00:00:00",
            initial=rec["initial"],
            steps=rec["steps"],
            final_scores=list(st.scores),
        )

    good_trace = _play_trace(lv6_pol)
    bad_trace = _play_trace(RandomBot(random.Random(123)))
    good_mu = table._score_ranked_trace(good_trace)
    bad_mu = table._score_ranked_trace(bad_trace)
    assert good_mu is not None and bad_mu is not None
    assert good_mu >= 255.0
    assert bad_mu < 80.0
    assert good_mu - bad_mu > 180.0

    # 3. FastRankSession rewards the stronger trajectory even for identical final scores.
    def _commit_with_trace(name: str, tr: dict) -> float:
        sess = FastRankSession(
            opponents=table.opponents,
            anchors=table.anchors,
            directory=tmp_path / name,
            session_id=name,
            config=FastRankConfig.from_preset("single"),
            rng=random.Random(5),
            trajectory_scorer=table._score_ranked_trace,
        )
        sess.begin()
        sched = sess.next_game()
        assert sched is not None
        scores = (55, 45) if sched.seat == 0 else (45, 55)
        rec = sess.commit_game(
            sched,
            scores=scores,
            trace=tr,
            trace_path=tmp_path / name / "g0.json",
        )
        return rec.mu_after

    mu_good = _commit_with_trace("rank_good", good_trace)
    mu_bad = _commit_with_trace("rank_bad", bad_trace)
    assert mu_good > mu_bad + 20.0

    # 4. Duplicate-Bridge twin-deal control variate with real Lv.6 is strictly
    #    antisymmetric across seat 0 vs seat 1 (exact E[delta] = 0).
    l0 = table._twin_deal_luck(123, 0)
    l1 = table._twin_deal_luck(123, 1)
    assert l0 is not None and l1 is not None
    assert l0 + l1 == pytest.approx(0.0, abs=1e-9)


def test_manifest_and_config_expose_per_player_ratings(tmp_path: Path) -> None:
    """Bundled manifest exposes distinct monotonic N=2/3/4 ratings via /api/config."""
    from seven523.web import TableSession, WebConfig

    bundle_dir = ROOT / "packaging" / "bundle"
    if not (bundle_dir / "manifest.json").is_file():
        pytest.skip("packaging/bundle not present")

    cfg = WebConfig(
        manifest=bundle_dir / "manifest.json",
        prior=bundle_dir / "prior.json",
        sessions_dir=tmp_path / "ranked",
        free_traces_dir=tmp_path / "free",
        profile_path=tmp_path / "profile.json",
        seed=0,
    )
    table = TableSession.from_config(cfg)
    doc = table.config_document()
    by_id = {entry["id"]: entry for entry in doc["opponents"]}
    order = ("lv1", "lv2", "lv3", "lv4", "lv5", "lv6")

    for mid in order:
        assert mid in by_id
        by_p = by_id[mid].get("mu_by_players")
        assert isinstance(by_p, dict)
        assert set(by_p.keys()) >= {"2", "3", "4"}
        assert by_p["2"] == pytest.approx(by_id[mid]["mu"], abs=1e-6)
        assert by_p["2"] > by_p["3"] > by_p["4"] > 0.0

    for n_key in ("2", "3", "4"):
        mus = [by_id[mid]["mu_by_players"][n_key] for mid in order]
        assert mus == sorted(mus), f"ratings for N={n_key} not monotonic: {mus}"
        assert mus[-1] > mus[0]


def test_int8_per_row_quantization_export_repack_and_bundled_models(tmp_path: Path) -> None:
    """Verify Int8 per-row quantization format, round-trip repack, and bundled Int8 models."""
    import numpy as np

    from seven523.npnet import (
        NumpyUniversalAgent,
        _QSCALE_SUFFIX,
        _WEIGHT_PREFIX,
        is_universal_npz,
        quantize_npz,
    )

    bundle_models = ROOT / "packaging" / "bundle" / "models"
    if not bundle_models.is_dir():
        pytest.skip("packaging/bundle/models not present")

    npz_files = sorted(bundle_models.glob("*.npz"))
    assert len(npz_files) == 6

    # 1. All 6 bundled models are Int8 per-row quantized, load cleanly, and stay compact (< 2.5 MiB raw).
    for path in npz_files:
        assert path.stat().st_size < 2.5 * 1024 * 1024
        assert is_universal_npz(path)
        with np.load(path, allow_pickle=False) as archive:
            q_keys = [k for k in archive.files if k.endswith(_QSCALE_SUFFIX)]
            assert len(q_keys) >= 10
            for qk in q_keys:
                wkey = qk[: -len(_QSCALE_SUFFIX)]
                assert wkey in archive.files
                assert archive[wkey].dtype == np.int8
                assert archive[qk].dtype == np.float16
        agent, _ = load_np_agent(path)
        assert isinstance(agent, NumpyUniversalAgent)
        assert agent.meta.get("quant") == "int8_row"
        # Every dequantized weight tensor is float32 and finite.
        for arr in agent.weights.values():
            assert arr.dtype == np.float32
            assert np.all(np.isfinite(arr))

    # 2. Pure-NumPy quantize_npz round-trip preserves exact Int8 weights & supports in-place repack.
    src = bundle_models / "univ_core_final_150m.npz"
    dst = tmp_path / "repacked.npz"
    quantize_npz(src, dst, int8=True, compressed=True)
    assert dst.stat().st_size < 2.15 * 1024 * 1024
    # In-place repack back to uncompressed ZIP_STORED must succeed atomically.
    quantize_npz(dst, dst, int8=True, compressed=False)
    ref_agent, _ = load_np_agent(src)
    rep_agent, _ = load_np_agent(dst)
    for k, ref_w in ref_agent.weights.items():
        assert np.allclose(rep_agent.weights[k], ref_w, atol=1e-4)

    # 3. Direct PyTorch -> Int8 export parity (when torch is installed).
    try:
        import torch
        from seven523.networks import NeuralPolicy
        from seven523.universal import rules_for_table
        from seven523.universal_net import UniversalAgent, save_universal_agent
    except ImportError:
        return

    torch.manual_seed(29)
    u_agent = UniversalAgent(
        hidden=64,
        blocks=2,
        event_dim=32,
        opp_dim=64,
        act_dim=32,
        use_direct=True,
        allow_low_rank_direct=True,
    ).eval()
    pt_path = tmp_path / "u_int8.pt"
    npz_int8 = tmp_path / "u_int8.npz"
    save_universal_agent(pt_path, u_agent)
    export_checkpoint(pt_path, npz_int8, int8=True, compressed=False)

    np_agent, _ = load_np_agent(npz_int8)
    assert np_agent.meta.get("quant") == "int8_row"
    for n, h in ((2, 7), (3, 7), (4, 7)):
        rules = rules_for_table(n, h)
        pt_pol = NeuralPolicy(u_agent, rules, device="cpu")
        np_pol = NumpyNeuralPolicy(np_agent, rules)
        game = Game(rules)
        state = game.new(random.Random(300 + n))
        for _ in range(6):
            if state.done:
                break
            view = game.view(state, state.current)
            pt_val, _ = pt_pol.value_and_outcome(view)
            np_val, _ = np_pol.value_and_outcome(view)
            assert abs(pt_val - np_val) < 0.08
            act = pt_pol.act(view)
            state, _ = game.step(state, act[0], suit=act[1])






