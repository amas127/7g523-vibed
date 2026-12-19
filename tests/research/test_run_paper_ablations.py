"""Tests for the pre-registered E2 paper ablation runner."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")


def _load_runner():
    name = "run_paper_ablations"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[2] / "research" / "run_paper_ablations.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_a1_no_actcond_is_parameter_matched_to_f1() -> None:
    mod = _load_runner()
    f1_p = mod.arm_param_count(mod.E2_ARMS["F1_full"])
    a1_p = mod.arm_param_count(mod.E2_ARMS["A1_no_actcond"])
    rel = abs(a1_p - f1_p) / f1_p
    assert rel < 0.002  # within 0.2% of F1_full


def test_dry_run_writes_valid_manifest(tmp_path: Path) -> None:
    mod = _load_runner()
    out_dir = tmp_path / "e2"
    rc = mod.main(
        [
            "--arms",
            "all",
            "--seeds",
            "1,2,3",
            "--run-dir",
            str(tmp_path / "runs"),
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    manifest_path = out_dir / "manifest_e2.json"
    assert manifest_path.is_file()
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert doc["rules_revision"] == 3
    assert doc["obs_version"] == 5
    assert len(doc["arms"]) == 8
    by_id = {a["arm_id"]: a for a in doc["arms"]}
    assert by_id["A2_no_direct"]["actcond_no_direct"] is True
    assert by_id["A3_no_suitmask"]["mask_inert_suit"] is False
    assert by_id["B1_rnad"]["rnad_coef"] == 0.02
    assert by_id["B2_oracle_critic"]["oracle_critic"] is True


def test_flatten_h2h_adapts_multi_deal_seed_output_for_combine_duel_seeds() -> None:
    from seven523.duel import combine_duel_seeds

    mod = _load_runner()
    sample_deal_run = {
        "left_id": "A1_no_actcond",
        "right_id": "F1_full",
        "deals": 1200,
        "games": 2400,
        "bootstrap": 4000,
        "confidence": 0.95,
        "combined": {
            "elo_diff": {"mean": -50.0, "ci": [-62.0, -38.0]},
            "winrate": {"mean": 0.43, "ci": [0.41, 0.45]},
            "mean_score_diff": {"mean": -6.5, "ci": [-8.0, -5.0]},
            "deal_sign": {
                "left_net_wins": 400,
                "left_net_losses": 550,
                "ties": 250,
                "p_value": 1e-6,
            },
        },
    }
    sample_deal_run_2 = json.loads(json.dumps(sample_deal_run))
    sample_deal_run_2["combined"]["elo_diff"] = {"mean": -56.0, "ci": [-68.0, -44.0]}
    flat = [
        mod.flatten_h2h_for_train_seed_combine(sample_deal_run),
        mod.flatten_h2h_for_train_seed_combine(sample_deal_run_2),
    ]
    merged = combine_duel_seeds(flat, seeds=[1, 2])
    assert merged["k"] == 2
    assert merged["deals"] == 2400
    assert merged["combined"]["elo_diff"]["mean"] == pytest.approx(-53.0)


def test_ppo_update_logs_mechanism_telemetry_and_spurious_inert_clipfrac() -> None:
    import torch

    from seven523.actions import nvec_for
    from seven523.env import observation_dim
    from seven523.networks import Agent, BeliefAuxHead
    from seven523.ppo import PPOConfig, RolloutBatch, ppo_update
    from seven523.rules import DEFAULT_RULES

    torch.manual_seed(0)
    obs_dim = observation_dim(2)
    nvec = nvec_for(DEFAULT_RULES)
    bsz = 32
    obs = torch.zeros(bsz, obs_dim)
    # Give every sample a small legal hand so card counts are valid
    obs[:, :7] = 1.0
    obs[:, -55:-1] = 1.0
    masks = torch.ones(bsz, sum(nvec), dtype=torch.bool)
    oracle = torch.zeros(bsz, 110)

    for mask_inert in (True, False):
        agent = Agent(obs_dim, nvec, hidden=16, activation="silu", arch="actcond")
        belief_head = BeliefAuxHead(16)
        opt = torch.optim.Adam(
            list(agent.parameters()) + list(belief_head.parameters()), lr=5e-2
        )
        with torch.no_grad():
            actions, logprobs, _, values = agent.get_action_and_value(
                obs, masks, mask_inert_suit=mask_inert
            )
        batch = RolloutBatch(
            obs=obs,
            actions=actions,
            logprobs=logprobs,
            advantages=torch.randn(bsz),
            returns=torch.randn(bsz),
            values=values.view(-1),
            action_masks=masks,
            oracle_obs=oracle,
        )
        cfg = PPOConfig(
            num_minibatches=2,
            update_epochs=3,
            norm_adv=True,
            clip_coef=0.1,
            clip_vloss=True,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            target_kl=None,
            mask_inert_suit=mask_inert,
            belief_aux_coef=0.15,
        )
        losses = ppo_update(agent, opt, batch, cfg, belief_head=belief_head)
        for key in (
            "belief_loss",
            "suit_active_frac",
            "ent_tpl",
            "ent_suit",
            "spurious_inert_clipfrac",
        ):
            assert key in losses
        if mask_inert:
            assert losses["spurious_inert_clipfrac"] == 0.0
        else:
            assert 0.0 <= losses["spurious_inert_clipfrac"] <= 1.0


def test_dry_run_accepts_multi_gpu_flags(tmp_path: Path) -> None:
    mod = _load_runner()
    out_dir = tmp_path / "e2_mgpu"
    rc = mod.main(
        [
            "--arms",
            "all",
            "--seeds",
            "1,2,3",
            "--gpus",
            "0,1,2,3",
            "--slots-per-gpu",
            "2",
            "--run-dir",
            str(tmp_path / "runs"),
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    doc = json.loads((out_dir / "manifest_e2.json").read_text(encoding="utf-8"))
    assert doc["gpus"] == ["0", "1", "2", "3"]
    assert doc["slots_per_gpu"] == 2
