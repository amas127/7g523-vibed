"""Deterministic step-by-step replay builder for saved game traces.

Replays a saved ``trace.json`` through :class:`~seven523.game.Game` and emits
every frame (including all seats' hands so the UI can toggle open-hand review)
plus a clickable action log.  Pure stdlib + engine core (zero torch/numpy).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from ..actions import resolve
from ..cards import card_key
from ..game import Game, GameState, StepResult
from ..rules import RULES_REVISION, Rules
from ..trace import (
    parse_player_label,
    rules_from_json,
    state_from_snapshot,
    verify_trace_integrity,
)
from .view import card_json, combo_json, combo_label, hand_key

__all__ = ["build_replay_document"]


def _frame_from_state(
    state: GameState,
    *,
    step: int,
    trick_index: int,
    log_len: int,
    last_plays: list[dict[str, Any] | None],
    action_info: dict[str, Any] | None,
) -> dict[str, Any]:
    played_labels = sorted({str(c) for c in state.played} | {str(c) for c in state.trick_cards})
    return {
        "step": step,
        "trick_index": trick_index,
        "log_len": log_len,
        "scores": list(state.scores),
        "hands": [
            [card_json(card) for card in sorted(hand, key=hand_key)]
            for hand in state.hands
        ],
        "hand_counts": [len(hand) for hand in state.hands],
        "draw_count": len(state.draw_pile),
        "trick_points": int(state.trick_points),
        "trick_cards": [
            card_json(card) for card in sorted(state.trick_cards, key=card_key)
        ],
        "incumbent": (
            None
            if state.incumbent is None
            else {**combo_json(state.incumbent), "seat": state.last_player}
        ),
        "last_player": state.last_player,
        "current": state.current,
        "done": bool(state.done),
        "played_labels": played_labels,
        "last_plays": list(last_plays),
        "action": action_info,
    }


def _resolve_names_and_opponent(
    players: list[str],
    *,
    num_players: int,
    human_seat: int,
    label_for_opponent: Callable[[str], str] | None,
    fallback_opp_id: str = "",
    fallback_opp_label: str = "",
) -> tuple[list[str], str, str]:
    opp_id = fallback_opp_id
    opp_label = fallback_opp_label
    names: list[str] = []
    for seat in range(num_players):
        if seat == human_seat:
            names.append("你")
            continue
        raw = players[seat] if seat < len(players) else ""
        _role, pid, _parsed_seat = parse_player_label(raw) if raw else (None, "", None)
        eff_id = pid or fallback_opp_id or f"对手{seat}"
        if not opp_id and pid:
            opp_id = pid
        pretty = (
            fallback_opp_label
            if (fallback_opp_label and eff_id == fallback_opp_id)
            else (label_for_opponent(eff_id) if label_for_opponent else eff_id)
        )
        if not opp_label:
            opp_label = pretty
        names.append(pretty if num_players == 2 else f"{pretty}·{seat}")
    return names, opp_id, opp_label or opp_id


def _evaluate_frame_advice(
    game: Game,
    state: GameState,
    rules: Rules,
    advisor_policy: Any,
    actual_action_id: int | None,
) -> dict[str, Any] | None:
    if state.done:
        return None
    seat = state.current
    view = game.view(state, seat)
    action_scores, raw_val, pref_suit = advisor_policy.score_actions(view)
    if not action_scores:
        return None
    max_logit = max(logit for logit, _prob in action_scores.values())
    n_players = rules.num_players
    z = max(-10.0, min(10.0, float(raw_val) * 2.2))
    if n_players <= 2:
        win_prob = 1.0 / (1.0 + math.exp(-z))
    else:
        win_prob = 1.0 / (1.0 + (n_players - 1) * math.exp(-z))
    win_prob = max(0.01, min(0.99, win_prob))

    candidates: list[dict[str, Any]] = []
    for aid, (logit, prob) in action_scores.items():
        action = game.catalog[aid]
        if action.is_pass:
            label = "过"
            kind_key = "pass"
            is_bomb = False
        else:
            combo = resolve(action, view.hand, rules, suit=pref_suit)
            if combo is None:
                combo = resolve(action, view.hand, rules)
            label = combo_label(combo) if combo is not None else action.label
            kind_key = action.kind.name.lower() if action.kind is not None else "play"
            is_bomb = bool(combo.is_bomb) if combo is not None else False
        delta = float(logit - max_logit)
        score = int(round(100.0 * math.exp(delta / 2.5)))
        score = max(0, min(100, score))
        candidates.append(
            {
                "action_id": int(aid),
                "label": label,
                "kind_key": kind_key,
                "bomb": is_bomb,
                "score": score,
                "prob": round(float(prob), 4),
                "delta": round(delta, 2),
                "actual": (actual_action_id is not None and int(aid) == int(actual_action_id)),
            }
        )
    candidates.sort(key=lambda c: (-c["delta"], -c["prob"], c["action_id"]))
    actual_rating: int | None = None
    actual_rank: int | None = None
    for rank_idx, item in enumerate(candidates, start=1):
        if item["actual"]:
            actual_rating = item["score"]
            actual_rank = rank_idx
            break
    return {
        "seat": int(seat),
        "win_prob": round(win_prob, 3),
        "actual_action_id": int(actual_action_id) if actual_action_id is not None else None,
        "actual_rating": actual_rating,
        "actual_rank": actual_rank,
        "candidates": candidates,
    }


def build_replay_document(
    trace: Mapping[str, Any],
    *,
    trace_path: str | None = None,
    mode: str | None = None,
    opponent_id: str = "",
    opponent_label: str = "",
    label_for_opponent: Callable[[str], str] | None = None,
    require_integrity: bool = False,
    advisor_factory: Callable[[Rules], tuple[Any, str, str]] | None = None,
) -> dict[str, Any]:
    """Reconstruct every frame of a saved trace for the interactive replay viewer."""
    has_integrity = trace.get("integrity") is not None
    if has_integrity:
        if not verify_trace_integrity(trace):
            raise ValueError("回放校验失败：文件校验码不匹配，该对局记录可能已被篡改")
        integrity_verified = True
    else:
        if require_integrity:
            raise ValueError("回放校验失败：文件缺少完整性校验码，无法确认未被篡改")
        integrity_verified = False

    raw_rules = trace.get("rules")
    raw_initial = trace.get("initial")
    raw_steps = trace.get("steps")
    if (
        not isinstance(raw_rules, Mapping)
        or not isinstance(raw_initial, Mapping)
        or not isinstance(raw_steps, list)
    ):
        raise ValueError("回放文件缺少必要的 rules / initial / steps 字段")

    rev = raw_rules.get("revision")
    if rev is not None and int(rev) != RULES_REVISION:
        raise ValueError(
            f"回放规则版本不兼容（记录为 v{rev}，当前引擎为 v{RULES_REVISION}）"
        )

    rules = rules_from_json(dict(raw_rules))
    state = state_from_snapshot(dict(raw_initial), rules)
    game = Game(rules)

    n = rules.num_players
    human_seat = int(trace.get("human_seat", 0))
    if not 0 <= human_seat < n:
        human_seat = 0

    players = [str(p) for p in (trace.get("players") or [])]
    names, resolved_opp_id, resolved_opp_label = _resolve_names_and_opponent(
        players,
        num_players=n,
        human_seat=human_seat,
        label_for_opponent=label_for_opponent,
        fallback_opp_id=opponent_id,
        fallback_opp_label=opponent_label,
    )

    revealed = [
        {"seat": seat, "card": card_json(card)}
        for seat, card in enumerate(state.revealed)
    ]

    log: list[dict[str, Any]] = []
    last_plays: list[dict[str, Any] | None] = [None] * n
    trick_index = 0
    trick_starts: list[int] = [0]

    advisor_policy: Any = None
    advisor_id = ""
    advisor_label = ""
    if advisor_factory is not None:
        resolved_advisor = advisor_factory(rules)
        if resolved_advisor is not None:
            advisor_policy, advisor_id, advisor_label = resolved_advisor

    human_turns: list[int] = []
    human_scores_acc: list[int] = []
    human_optimal_count = 0
    human_mistake_steps: list[int] = []

    frames: list[dict[str, Any]] = [
        _frame_from_state(
            state,
            step=0,
            trick_index=0,
            log_len=0,
            last_plays=last_plays,
            action_info=None,
        )
    ]

    for idx, raw_step in enumerate(raw_steps, start=1):
        if state.done or not isinstance(raw_step, Mapping):
            break
        seat = int(raw_step["seat"])
        if seat != state.current:
            raise ValueError(
                f"回放第 {idx} 步座位不一致（文件为 {seat}，引擎期望 {state.current}）"
            )
        action_id = int(raw_step["action"])
        suit_raw = raw_step.get("suit")
        suit = None if suit_raw is None else int(suit_raw)

        # Evaluate advisor on the pre-move state (frames[idx - 1]) before stepping.
        if advisor_policy is not None:
            advice = _evaluate_frame_advice(game, state, rules, advisor_policy, action_id)
            frames[idx - 1]["advice"] = advice
            if advice is not None and seat == human_seat:
                human_turns.append(idx - 1)
                ar = advice.get("actual_rating")
                if ar is not None:
                    human_scores_acc.append(int(ar))
                    if int(ar) >= 90:
                        human_optimal_count += 1
                    if int(ar) < 55 and len(advice.get("candidates") or ()) > 1:
                        human_mistake_steps.append(idx)

        action = game.catalog[action_id]
        if action.is_pass:
            text = "过"
            kind_key = "pass"
            cards_out: list[dict[str, Any]] = []
            is_bomb = False
        else:
            combo = resolve(action, state.hands[seat], rules, suit=suit)
            if combo is None:
                combo = resolve(action, state.hands[seat], rules)
            text = combo_label(combo) if combo is not None else str(raw_step.get("text") or action.label)
            kind_key = action.kind.name.lower() if action.kind is not None else "play"
            cards_out = [card_json(c) for c in combo.cards] if combo is not None else []
            is_bomb = bool(combo.is_bomb) if combo is not None else False

        state, result = game.step(state, action_id, suit=suit)
        assert isinstance(result, StepResult)

        if "scores" in raw_step and [int(s) for s in raw_step["scores"]] != list(state.scores):
            raise ValueError(
                f"回放校验失败：第 {idx} 步分数与引擎推演不一致（记录 {raw_step['scores']}，实际 {list(state.scores)}）"
            )
        if "hand_sizes" in raw_step and [int(x) for x in raw_step["hand_sizes"]] != [
            len(h) for h in state.hands
        ]:
            raise ValueError(f"回放校验失败：第 {idx} 步手牌数与引擎推演不一致")
        if "draw_count" in raw_step and int(raw_step["draw_count"]) != len(state.draw_pile):
            raise ValueError(f"回放校验失败：第 {idx} 步底牌数与引擎推演不一致")

        last_plays[seat] = {
            "seat": seat,
            "pass": bool(action.is_pass),
            "label": text,
            "kind_key": kind_key,
            "bomb": is_bomb,
        }
        log.append(
            {
                "type": "play",
                "seat": seat,
                "text": text,
                "pass": bool(action.is_pass),
                "kind_key": kind_key,
                "bomb": is_bomb,
                "step": idx,
            }
        )
        if result.trick_over:
            trick_index += 1
            trick_starts.append(idx)
            log.append(
                {
                    "type": "trick",
                    "winner": result.winner,
                    "points": int(result.points_taken),
                    "refilled": list(result.refilled),
                    "dug": bool(result.dug),
                    "step": idx,
                }
            )

        action_info: dict[str, Any] = {
            "seat": seat,
            "text": text,
            "pass": bool(action.is_pass),
            "kind_key": kind_key,
            "cards": cards_out,
            "bomb": is_bomb,
            "trick_over": bool(result.trick_over),
            "winner": result.winner,
            "points": int(result.points_taken),
            "dug": bool(result.dug),
            "refilled": list(result.refilled),
        }
        frames.append(
            _frame_from_state(
                state,
                step=idx,
                trick_index=trick_index,
                log_len=len(log),
                last_plays=last_plays,
                action_info=action_info,
            )
        )

    forfeited = bool(trace.get("forfeited", False))
    if not forfeited and "final_scores" in trace:
        recorded_final = [int(s) for s in trace["final_scores"]]
        if recorded_final != list(state.scores):
            raise ValueError(
                f"回放校验失败：终局分数与引擎推演不一致（记录 {recorded_final}，实际 {list(state.scores)}）"
            )
    final_scores = [int(s) for s in (trace.get("final_scores") or state.scores)]
    advisor_block: dict[str, Any] | None = None
    if advisor_policy is not None:
        advisor_block = {
            "model_id": advisor_id,
            "model_label": advisor_label,
            "human_turns": human_turns,
            "human_avg_score": (
                round(sum(human_scores_acc) / len(human_scores_acc), 1)
                if human_scores_acc
                else None
            ),
            "human_optimal_count": human_optimal_count,
            "human_total_turns": len(human_scores_acc),
            "human_mistake_steps": human_mistake_steps,
        }
    return {
        "trace_path": trace_path,
        "integrity_verified": integrity_verified,
        "created_at": str(trace.get("created_at") or ""),
        "mode": str(
            mode
            or (
                "ranking"
                if any(k in str(trace_path or "") for k in ("ranked", "sessions"))
                else "free"
            )
        ),
        "seed": trace.get("seed"),
        "human_seat": human_seat,
        "num_players": n,
        "hand_size": rules.hand_size,
        "total_points": int(rules.total_points),
        "names": names,
        "opponent_id": resolved_opp_id,
        "opponent_label": resolved_opp_label,
        "revealed": revealed,
        "final_scores": final_scores,
        "forfeited": forfeited,
        "total_steps": len(frames) - 1,
        "trick_starts": trick_starts,
        "advisor": advisor_block,
        "log": log,
        "frames": frames,
    }
