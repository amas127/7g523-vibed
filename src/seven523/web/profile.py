"""Persistent player career profile, local accounts, trace stats & achievements.

Writes atomically to ``profile.json`` (guest profile), ``accounts.json``
(registry of local accounts with optional PBKDF2-SHA256 password hashes), and
``accounts/<slug>.json`` (one isolated profile per local account) so progress
survives ephemeral desktop localhost ports and browser restarts.

Pure stdlib (zero torch / numpy), matching the desktop torch-free contract.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from ..placement.fast_rank import (
    BRAVERY_PER_SHIELD,
    COLD_START_MU,
    COLD_START_SIGMA,
    DEFAULT_RANK_SCALE,
    MAX_SHIELD_CARDS,
    PROCESS_NOISE_SIGMA,
    RANK_TIERS,
    RANK_WINDOW_SIZE,
    SIGMA_FLOOR,
    bravery_gain_for_game,
    normalize_legend_trial,
    tier_for_mu,
    tier_index_for_mu,
    update_fast_rank,
)

__all__ = [
    "ACCOUNTS_SCHEMA",
    "ACHIEVEMENTS",
    "AccountManager",
    "PROFILE_SCHEMA",
    "ProfileStore",
]

PROFILE_SCHEMA = "seven523.profile.v1"
ACCOUNTS_SCHEMA = "seven523.accounts.v1"
_MAX_SAVED_SCORES = 30
_MAX_HISTORY = 24
_MAX_RECENT_TRACES = 50
_PBKDF2_ITERS = 120_000

ACHIEVEMENTS: tuple[dict[str, str], ...] = (
    {"id": "first_win", "title": "初露锋芒", "icon": "✨", "desc": "赢得一场对局"},
    {"id": "streak_10", "title": "势不可挡", "icon": "⚡", "desc": "在排位赛中达成 6 连胜"},
    {"id": "high_score_100", "title": "席卷分牌", "icon": "💰", "desc": "对阵 Lv.4 及以上对手单局得分 100 分"},
    {"id": "decisive_blow", "title": "一锤定音", "icon": "🔨", "desc": "在排位赛中对阵 Lv.4 及以上对手时，在自己 0 分的情况下单墩斩获超过 50 分"},
    {"id": "bomb_barrage", "title": "狂轰乱炸", "icon": "💣", "desc": "单局打出至少 4 次小/大炸弹"},
    {"id": "desperate_comeback", "title": "绝境翻盘", "icon": "⚔️", "desc": "在排位赛中对阵 Lv.4 及以上对手时，在自己 0 分且对手 45 分的情况下逆转取胜"},
    {"id": "missed_big_bomb", "title": "擦肩而过", "icon": "💨", "desc": "打出小炸弹后，补牌摸到第 4 张同点数牌"},
    {"id": "big_dig", "title": "满载撬底", "icon": "⛏️", "desc": "对阵 Lv.4 及以上对手，通过撬底单次收走 ≥ 30 分"},
    {"id": "counter_bomb", "title": "谁是老大", "icon": "💥", "desc": "对阵 Lv.4 及以上对手时，用更大的大炸弹反压对手的大炸弹"},
    {
        "id": "beat_universal_150m",
        "title": "弑神者",
        "icon": "🌟",
        "desc": "在排位赛中击败 Lv.6 万象宗师",
    },
    {"id": "multiplayer_win", "title": "多人称王", "icon": "🎲", "desc": "在 4 人牌桌击败 Lv.4 及以上对手夺冠"},
    {"id": "tier_legend", "title": "传说牌圣", "icon": "⚡", "desc": "排位等级达到传说牌圣"},
)

_ACH_BY_ID = {a["id"]: a for a in ACHIEVEMENTS}
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_SAFE_ASCII_RE = re.compile(r"[^a-z0-9_-]+")
_OPP_LEVEL_RE = re.compile(r"lv\.?\s*(\d+)", re.IGNORECASE)


def _opponent_level(opponent_id: str, opponent_label: str = "") -> int | None:
    for text in (opponent_id, opponent_label):
        m = _OPP_LEVEL_RE.search(str(text or ""))
        if m:
            return int(m.group(1))
    return None


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = salt_hex or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        _PBKDF2_ITERS,
    ).hex()
    return salt, digest


def _verify_password(password: str, salt_hex: str | None, expected_hex: str | None) -> bool:
    if not salt_hex or not expected_hex:
        return False
    try:
        _, actual = _hash_password(password, salt_hex)
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected_hex)


def _normalize_username(username: str) -> str:
    cleaned = str(username or "").strip()
    if _CTRL_RE.search(cleaned):
        raise ValueError("用户名不能包含控制字符")
    if not 2 <= len(cleaned) <= 24:
        raise ValueError("用户名长度需要为 2..24 个字符")
    return cleaned


def _account_slug(key: str) -> str:
    prefix = _SAFE_ASCII_RE.sub("-", key).strip("-")[:20] or "player"
    suffix = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}-{suffix}"


def _empty_doc() -> dict[str, Any]:
    return {
        "schema": PROFILE_SCHEMA,
        "player_name": "牌桌挑战者",
        "updated_at": _now_iso(),
        "current_rank": None,
        "peak_mu": None,
        "stats": {
            "games_played": 0,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "ranked_games": 0,
            "current_streak": 0,
            "best_streak": 0,
            "ranked_streak": 0,
            "best_ranked_streak": 0,
            "best_score": 0,
            "total_score": 0,
            "total_steps": 0,
            "best_opponent_mu": 0.0,
            "best_opponent_id": None,
            "tables_won": [],
            "by_table": {},
            "by_opponent": {},
            "by_players": {},
            "ranked_stats": {
                "games": 0,
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "total_score": 0,
                "by_players": {},
            },
        },
        "achievements": {},
        "saved_scores": [],
        "recent_traces": [],
        "pending_ranked_game": None,
        "preferences": {},
        "shields": {
            "cards": 0,
            "bravery": 0,
            "highest_tier_idx": 0,
            "total_earned": 0,
            "total_used": 0,
        },
        "legend_trial": normalize_legend_trial(None),
    }


def _parse_players_key(table_key: Any) -> str | None:
    text = str(table_key or "").strip().lower()
    if not text:
        return None
    head = text.split("x", 1)[0]
    if head.isdigit():
        n = int(head)
        if n > 0:
            return str(n)
    return None


def _backfill_by_players(
    stats: dict[str, Any],
    recent_traces: Sequence[Mapping[str, Any]],
) -> None:
    """Populate ``stats['by_players']`` from legacy ``by_table`` + ``recent_traces``."""
    if stats.get("by_players"):
        return
    by_table = stats.get("by_table")
    if not isinstance(by_table, Mapping) or not by_table:
        return
    out: dict[str, dict[str, Any]] = {}
    for tk, row in by_table.items():
        if not isinstance(row, Mapping):
            continue
        n_key = _parse_players_key(tk)
        if n_key is None:
            continue
        bucket = out.setdefault(
            n_key,
            {
                "games": 0,
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "total_score": 0,
                "by_opponent": {},
            },
        )
        bucket["games"] += int(row.get("games") or 0)
        bucket["wins"] += int(row.get("wins") or 0)
        bucket["losses"] += int(row.get("losses") or 0)
        bucket["draws"] += int(row.get("draws") or 0)
        bucket["total_score"] += int(row.get("total_score") or 0)

    for tr in recent_traces:
        if not isinstance(tr, Mapping):
            continue
        n_key = _parse_players_key(tr.get("table"))
        opp_id = str(tr.get("opponent_id") or "").strip()
        if not n_key or not opp_id or n_key not in out:
            continue
        by_opp = out[n_key]["by_opponent"]
        o_row = by_opp.setdefault(
            opp_id,
            {
                "label": str(tr.get("opponent_label") or opp_id),
                "games": 0,
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "total_score": 0,
            },
        )
        if tr.get("opponent_label"):
            o_row["label"] = str(tr["opponent_label"])
        o_row["games"] += 1
        o_row["total_score"] += int(tr.get("human_score") or 0)
        res = str(tr.get("result") or "")
        if res == "win":
            o_row["wins"] += 1
        elif res == "draw":
            o_row["draws"] += 1
        else:
            o_row["losses"] += 1

    stats["by_players"] = out


def _backfill_ranked_stats(
    stats: dict[str, Any],
    recent_traces: Sequence[Mapping[str, Any]],
) -> None:
    """Backfill ranked-only stats from ``recent_traces`` for legacy profiles."""
    rs = stats.get("ranked_stats")
    if isinstance(rs, Mapping) and int(rs.get("games") or 0) > 0:
        return
    ranked_traces = [
        tr
        for tr in recent_traces
        if isinstance(tr, Mapping)
        and str(tr.get("mode") or "") in ("ranking", "placement")
    ]
    if not ranked_traces:
        return
    out_rs: dict[str, Any] = {
        "games": 0,
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "total_score": 0,
        "by_players": {},
    }
    for tr in ranked_traces:
        n_key = _parse_players_key(tr.get("table")) or "2"
        opp_id = str(tr.get("opponent_id") or "").strip() or "unknown"
        opp_lbl = str(tr.get("opponent_label") or opp_id)
        sc = int(tr.get("human_score") or 0)
        res = str(tr.get("result") or "")
        out_rs["games"] += 1
        out_rs["total_score"] += sc
        p_row = out_rs["by_players"].setdefault(
            n_key,
            {"games": 0, "wins": 0, "losses": 0, "draws": 0, "total_score": 0, "by_opponent": {}},
        )
        p_row["games"] += 1
        p_row["total_score"] += sc
        o_row = p_row["by_opponent"].setdefault(
            opp_id,
            {"label": opp_lbl, "games": 0, "wins": 0, "losses": 0, "draws": 0, "total_score": 0},
        )
        o_row["games"] += 1
        o_row["total_score"] += sc
        if res == "win":
            out_rs["wins"] += 1
            p_row["wins"] += 1
            o_row["wins"] += 1
        elif res == "draw":
            out_rs["draws"] += 1
            p_row["draws"] += 1
            o_row["draws"] += 1
        else:
            out_rs["losses"] += 1
            p_row["losses"] += 1
            o_row["losses"] += 1
    stats["ranked_stats"] = out_rs


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


class ProfileStore:
    """Thread-safe atomic JSON store for player rank, trace stats, history, and badges."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._doc = self._load()

    def _hydrate_stats(self, target: dict[str, Any], raw_stats: Mapping[str, Any]) -> None:
        for k in (
            "games_played",
            "wins",
            "losses",
            "draws",
            "ranked_games",
            "current_streak",
            "best_streak",
            "ranked_streak",
            "best_ranked_streak",
            "best_score",
            "total_score",
            "total_steps",
        ):
            target[k] = int(raw_stats.get(k) or 0)
        target["best_opponent_mu"] = float(raw_stats.get("best_opponent_mu") or 0.0)
        bo = raw_stats.get("best_opponent_id")
        target["best_opponent_id"] = str(bo) if bo else None
        tw = raw_stats.get("tables_won")
        target["tables_won"] = sorted({str(t) for t in tw}) if isinstance(tw, list) else []
        bt = raw_stats.get("by_table")
        if isinstance(bt, Mapping):
            target["by_table"] = {
                str(k): {
                    "games": int(v.get("games") or 0),
                    "wins": int(v.get("wins") or 0),
                    "losses": int(v.get("losses") or 0),
                    "draws": int(v.get("draws") or 0),
                    "total_score": int(v.get("total_score") or 0),
                }
                for k, v in bt.items()
                if isinstance(v, Mapping)
            }
        bo_map = raw_stats.get("by_opponent")
        if isinstance(bo_map, Mapping):
            target["by_opponent"] = {
                str(k): {
                    "label": str(v.get("label") or k),
                    "games": int(v.get("games") or 0),
                    "wins": int(v.get("wins") or 0),
                    "losses": int(v.get("losses") or 0),
                    "draws": int(v.get("draws") or 0),
                }
                for k, v in bo_map.items()
                if isinstance(v, Mapping)
            }
        bp_map = raw_stats.get("by_players")
        if isinstance(bp_map, Mapping):
            hydrated_bp: dict[str, dict[str, Any]] = {}
            for nk, pv in bp_map.items():
                if not isinstance(pv, Mapping):
                    continue
                n_key = _parse_players_key(nk) or str(nk)
                sub_raw = pv.get("by_opponent")
                sub_opp: dict[str, dict[str, Any]] = {}
                if isinstance(sub_raw, Mapping):
                    for ok, ov in sub_raw.items():
                        if not isinstance(ov, Mapping):
                            continue
                        sub_opp[str(ok)] = {
                            "label": str(ov.get("label") or ok),
                            "games": int(ov.get("games") or 0),
                            "wins": int(ov.get("wins") or 0),
                            "losses": int(ov.get("losses") or 0),
                            "draws": int(ov.get("draws") or 0),
                            "total_score": int(ov.get("total_score") or 0),
                        }
                hydrated_bp[n_key] = {
                    "games": int(pv.get("games") or 0),
                    "wins": int(pv.get("wins") or 0),
                    "losses": int(pv.get("losses") or 0),
                    "draws": int(pv.get("draws") or 0),
                    "total_score": int(pv.get("total_score") or 0),
                    "by_opponent": sub_opp,
                }
            target["by_players"] = hydrated_bp
        rs_raw = raw_stats.get("ranked_stats")
        if isinstance(rs_raw, Mapping):
            rs_bp_raw = rs_raw.get("by_players")
            rs_bp: dict[str, dict[str, Any]] = {}
            if isinstance(rs_bp_raw, Mapping):
                for nk, pv in rs_bp_raw.items():
                    if not isinstance(pv, Mapping):
                        continue
                    n_key = _parse_players_key(nk) or str(nk)
                    sub_raw = pv.get("by_opponent")
                    sub_opp = {}
                    if isinstance(sub_raw, Mapping):
                        for ok, ov in sub_raw.items():
                            if not isinstance(ov, Mapping):
                                continue
                            sub_opp[str(ok)] = {
                                "label": str(ov.get("label") or ok),
                                "games": int(ov.get("games") or 0),
                                "wins": int(ov.get("wins") or 0),
                                "losses": int(ov.get("losses") or 0),
                                "draws": int(ov.get("draws") or 0),
                                "total_score": int(ov.get("total_score") or 0),
                            }
                    rs_bp[n_key] = {
                        "games": int(pv.get("games") or 0),
                        "wins": int(pv.get("wins") or 0),
                        "losses": int(pv.get("losses") or 0),
                        "draws": int(pv.get("draws") or 0),
                        "total_score": int(pv.get("total_score") or 0),
                        "by_opponent": sub_opp,
                    }
            target["ranked_stats"] = {
                "games": int(rs_raw.get("games") or 0),
                "wins": int(rs_raw.get("wins") or 0),
                "losses": int(rs_raw.get("losses") or 0),
                "draws": int(rs_raw.get("draws") or 0),
                "total_score": int(rs_raw.get("total_score") or 0),
                "by_players": rs_bp,
            }

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return _empty_doc()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, Mapping) or raw.get("schema") != PROFILE_SCHEMA:
                return _empty_doc()
            base = _empty_doc()
            base["player_name"] = str(raw.get("player_name") or base["player_name"])[:24]
            base["updated_at"] = str(raw.get("updated_at") or base["updated_at"])
            cr_raw = raw.get("current_rank")
            if isinstance(cr_raw, Mapping):
                cr_copy = dict(cr_raw)
                if isinstance(cr_copy.get("mu"), (int, float)):
                    cr_copy["tier"] = tier_for_mu(float(cr_copy["mu"]))
                base["current_rank"] = cr_copy
            else:
                base["current_rank"] = None
            peak = raw.get("peak_mu")
            base["peak_mu"] = float(peak) if isinstance(peak, (int, float)) else None
            if isinstance(raw.get("stats"), Mapping):
                self._hydrate_stats(base["stats"], raw["stats"])
            if isinstance(raw.get("achievements"), Mapping):
                base["achievements"] = {
                    str(k): dict(v)
                    for k, v in raw["achievements"].items()
                    if str(k) in _ACH_BY_ID and isinstance(v, Mapping)
                }
            if isinstance(raw.get("saved_scores"), list):
                base["saved_scores"] = [
                    dict(x) for x in raw["saved_scores"][:_MAX_SAVED_SCORES] if isinstance(x, Mapping)
                ]
            if isinstance(raw.get("recent_traces"), list):
                base["recent_traces"] = [
                    dict(x) for x in raw["recent_traces"][:_MAX_RECENT_TRACES] if isinstance(x, Mapping)
                ]
            base["pending_ranked_game"] = (
                dict(raw["pending_ranked_game"])
                if isinstance(raw.get("pending_ranked_game"), Mapping)
                else None
            )
            if isinstance(raw.get("preferences"), Mapping):
                prefs: dict[str, Any] = {}
                if isinstance(raw["preferences"].get("use_prior"), bool):
                    prefs["use_prior"] = bool(raw["preferences"]["use_prior"])
                base["preferences"] = prefs
            raw_sh = raw.get("shields")
            if isinstance(raw_sh, Mapping):
                cards_v = max(0, min(MAX_SHIELD_CARDS, int(raw_sh.get("cards") or 0)))
                brav_v = (
                    0
                    if cards_v >= MAX_SHIELD_CARDS
                    else max(0, min(BRAVERY_PER_SHIELD - 1, int(raw_sh.get("bravery") or 0)))
                )
                hi_t = max(0, min(len(RANK_TIERS) - 1, int(raw_sh.get("highest_tier_idx") or 0)))
                base["shields"] = {
                    "cards": cards_v,
                    "bravery": brav_v,
                    "highest_tier_idx": hi_t,
                    "total_earned": max(0, int(raw_sh.get("total_earned") or 0)),
                    "total_used": max(0, int(raw_sh.get("total_used") or 0)),
                }
            base["legend_trial"] = normalize_legend_trial(raw.get("legend_trial"))
            if isinstance(base.get("current_rank"), Mapping) and isinstance(
                base["current_rank"].get("mu"), (int, float)
            ):
                cur_t = tier_index_for_mu(float(base["current_rank"]["mu"]))
                if cur_t > int(base["shields"]["highest_tier_idx"]):
                    base["shields"]["highest_tier_idx"] = cur_t
            _backfill_by_players(base["stats"], base["recent_traces"])
            _backfill_ranked_stats(base["stats"], base["recent_traces"])
            return base
        except Exception:
            return _empty_doc()

    def _save(self) -> None:
        self._doc["updated_at"] = _now_iso()
        _atomic_write_json(self.path, self._doc)

    def _unlock(self, ach_id: str, newly: list[dict[str, Any]]) -> None:
        if ach_id in self._doc["achievements"] or ach_id not in _ACH_BY_ID:
            return
        entry = {"unlocked_at": _now_iso()}
        self._doc["achievements"][ach_id] = entry
        newly.append({**_ACH_BY_ID[ach_id], **entry})

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            out = json.loads(json.dumps(self._doc, ensure_ascii=False))
            out["achievements"] = {
                k: v for k, v in (out.get("achievements") or {}).items() if k in _ACH_BY_ID
            }
            out["achievement_catalog"] = list(ACHIEVEMENTS)
            sh = dict(out.get("shields") or {})
            sh["cards"] = max(0, min(MAX_SHIELD_CARDS, int(sh.get("cards") or 0)))
            if sh["cards"] >= MAX_SHIELD_CARDS:
                sh["bravery"] = 0
            sh["max_cards"] = MAX_SHIELD_CARDS
            sh["bravery_target"] = BRAVERY_PER_SHIELD
            sh["mode"] = "demotion"
            out["shields"] = sh
            out["legend_trial"] = normalize_legend_trial(out.get("legend_trial"))
            out["rank_window_size"] = RANK_WINDOW_SIZE
            return out

    def export_raw(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._doc, ensure_ascii=False))

    def import_from(self, other_doc: Mapping[str, Any], *, player_name: str | None = None) -> None:
        with self._lock:
            base = _empty_doc()
            if other_doc.get("schema") == PROFILE_SCHEMA:
                cr = other_doc.get("current_rank")
                if isinstance(cr, Mapping) and isinstance(cr.get("mu"), (int, float)):
                    cr_copy = dict(cr)
                    cr_copy["tier"] = tier_for_mu(float(cr_copy["mu"]))
                    base["current_rank"] = cr_copy
                peak = other_doc.get("peak_mu")
                if isinstance(peak, (int, float)):
                    base["peak_mu"] = float(peak)
                if isinstance(other_doc.get("stats"), Mapping):
                    self._hydrate_stats(base["stats"], other_doc["stats"])
                if isinstance(other_doc.get("achievements"), Mapping):
                    base["achievements"] = {
                        str(k): dict(v)
                        for k, v in other_doc["achievements"].items()
                        if str(k) in _ACH_BY_ID and isinstance(v, Mapping)
                    }
                if isinstance(other_doc.get("saved_scores"), list):
                    base["saved_scores"] = [
                        dict(x)
                        for x in other_doc["saved_scores"][:_MAX_SAVED_SCORES]
                        if isinstance(x, Mapping)
                    ]
                if isinstance(other_doc.get("recent_traces"), list):
                    base["recent_traces"] = [
                        dict(x)
                        for x in other_doc["recent_traces"][:_MAX_RECENT_TRACES]
                        if isinstance(x, Mapping)
                    ]
                if isinstance(other_doc.get("preferences"), Mapping):
                    prefs = {}
                    if isinstance(other_doc["preferences"].get("use_prior"), bool):
                        prefs["use_prior"] = bool(other_doc["preferences"]["use_prior"])
                    base["preferences"] = prefs
                if isinstance(other_doc.get("shields"), Mapping):
                    raw_sh = other_doc["shields"]
                    imp_cards = max(0, min(MAX_SHIELD_CARDS, int(raw_sh.get("cards") or 0)))
                    imp_brav = (
                        0
                        if imp_cards >= MAX_SHIELD_CARDS
                        else max(0, min(BRAVERY_PER_SHIELD - 1, int(raw_sh.get("bravery") or 0)))
                    )
                    base["shields"] = {
                        "cards": imp_cards,
                        "bravery": imp_brav,
                        "highest_tier_idx": max(
                            0, min(len(RANK_TIERS) - 1, int(raw_sh.get("highest_tier_idx") or 0))
                        ),
                        "total_earned": max(0, int(raw_sh.get("total_earned") or 0)),
                        "total_used": max(0, int(raw_sh.get("total_used") or 0)),
                    }
                base["legend_trial"] = normalize_legend_trial(other_doc.get("legend_trial"))
                if isinstance(base.get("current_rank"), Mapping) and isinstance(
                    base["current_rank"].get("mu"), (int, float)
                ):
                    cur_t = tier_index_for_mu(float(base["current_rank"]["mu"]))
                    if cur_t > int(base["shields"]["highest_tier_idx"]):
                        base["shields"]["highest_tier_idx"] = cur_t
                _backfill_by_players(base["stats"], base["recent_traces"])
                _backfill_ranked_stats(base["stats"], base["recent_traces"])
            if player_name:
                base["player_name"] = str(player_name).strip()[:24] or base["player_name"]
            elif isinstance(other_doc.get("player_name"), str) and other_doc["player_name"].strip():
                base["player_name"] = other_doc["player_name"].strip()[:24]
            self._doc = base
            self._save()

    def set_player_name(self, name: str) -> dict[str, Any]:
        cleaned = str(name or "").strip()[:24]
        if not cleaned:
            cleaned = "牌桌挑战者"
        with self._lock:
            self._doc["player_name"] = cleaned
            self._save()
            return self.to_dict()

    def set_preferences(
        self,
        *,
        use_prior: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            prefs = dict(self._doc.get("preferences") or {})
            prefs.pop("shield_mode", None)
            if use_prior is not None:
                prefs["use_prior"] = bool(use_prior)
            self._doc["preferences"] = prefs
            self._save()
            return self.to_dict()

    def set_legend_trial(
        self,
        state: Mapping[str, Any] | None,
        *,
        event: str | None = None,
    ) -> dict[str, Any]:
        """Persist Bo5 Legend Promotion Trial progress and lifetime attempt/pass counts."""
        with self._lock:
            prev = normalize_legend_trial(self._doc.get("legend_trial"))
            nxt = normalize_legend_trial(state)
            nxt["attempts"] = prev["attempts"] + (1 if event == "entered" else 0)
            nxt["passed_count"] = prev["passed_count"] + (1 if event == "passed" else 0)
            self._doc["legend_trial"] = nxt
            self._save()
            return dict(nxt)

    def settle_ranked_shields(
        self,
        *,
        result: str,
        margin: int,
        opp_mu: float,
        mu_before: float,
        mu_after: float,
        shield_used: bool = False,
        forfeited: bool = False,
        in_trial: bool = False,
    ) -> dict[str, Any]:
        """Consume a triggered 保护卡 and award bravery points / promotion cards."""
        with self._lock:
            sh = dict(
                self._doc.get("shields")
                or {
                    "cards": 0,
                    "bravery": 0,
                    "highest_tier_idx": 0,
                    "total_earned": 0,
                    "total_used": 0,
                }
            )
            cards = max(0, min(MAX_SHIELD_CARDS, int(sh.get("cards") or 0)))
            bravery = 0 if cards >= MAX_SHIELD_CARDS else max(0, int(sh.get("bravery") or 0))
            highest_tier = max(0, int(sh.get("highest_tier_idx") or 0))
            total_earned = max(0, int(sh.get("total_earned") or 0))
            total_used = max(0, int(sh.get("total_used") or 0))

            if shield_used and cards > 0:
                cards -= 1
                total_used += 1

            bravery_gained = 0
            shields_earned = 0
            reasons: list[str] = []
            if not forfeited:
                # Freeze bravery accumulation while already at MAX_SHIELD_CARDS or inside a Bo5 trial.
                if cards < MAX_SHIELD_CARDS and not in_trial:
                    ranked_streak = int((self._doc.get("stats") or {}).get("ranked_streak") or 0)
                    bravery_gained, reasons = bravery_gain_for_game(
                        result=result,
                        margin=margin,
                        opp_mu=opp_mu,
                        mu_before=mu_before,
                        ranked_streak_after=ranked_streak,
                        forfeited=False,
                    )
                    bravery += bravery_gained
                    while bravery >= BRAVERY_PER_SHIELD and cards < MAX_SHIELD_CARDS:
                        bravery -= BRAVERY_PER_SHIELD
                        cards += 1
                        shields_earned += 1
                        total_earned += 1
                if cards >= MAX_SHIELD_CARDS:
                    bravery = 0

                # One-time career tier promotion gift (Silver or higher, on non-loss games only).
                cur_tier_idx = tier_index_for_mu(float(mu_after))
                if result != "loss" and cur_tier_idx > highest_tier and cur_tier_idx >= 1:
                    highest_tier = cur_tier_idx
                    tier_lbl = str(RANK_TIERS[cur_tier_idx]["label"])
                    if cards < MAX_SHIELD_CARDS:
                        cards += 1
                        shields_earned += 1
                        total_earned += 1
                        bravery = 0
                        reasons.append(f"首次晋升{tier_lbl} +1保护卡")

            self._doc["shields"] = {
                "cards": cards,
                "bravery": bravery,
                "highest_tier_idx": highest_tier,
                "total_earned": total_earned,
                "total_used": total_used,
            }
            self._save()
            return {
                "cards": cards,
                "max_cards": MAX_SHIELD_CARDS,
                "bravery": bravery,
                "bravery_target": BRAVERY_PER_SHIELD,
                "bravery_gained": bravery_gained,
                "shields_earned": shields_earned,
                "shield_used": bool(shield_used),
                "mode": "demotion",
                "reasons": reasons,
            }

    def record_game_outcome(
        self,
        *,
        won: bool,
        draw: bool,
        human_score: int,
        num_players: int,
        hand_size: int,
        opponent_id: str,
        opponent_mu: float,
        opponent_is_universal: bool = False,
        is_ranked: bool = False,
        opponent_label: str = "",
        mode: str = "free",
        opp_score: int | None = None,
        scores: Sequence[int] | None = None,
        human_seat: int = 0,
        steps: int = 0,
        seed: int | None = None,
        trace_path: str | None = None,
        game_feats: Mapping[str, Any] | None = None,
        mu_before: float | None = None,
        mu_after: float | None = None,
        delta_mu: float | None = None,
        shield_used: bool = False,
        trial_event: str | None = None,
        trial_wins: int = 0,
        trial_losses: int = 0,
        forfeited: bool = False,
    ) -> list[dict[str, Any]]:
        newly: list[dict[str, Any]] = []
        with self._lock:
            st = self._doc["stats"]
            st["games_played"] = int(st["games_played"]) + 1
            if is_ranked:
                st["ranked_games"] = int(st["ranked_games"]) + 1
            score_val = int(human_score)
            steps_val = max(0, int(steps or 0))
            st["total_score"] = int(st.get("total_score") or 0) + score_val
            st["total_steps"] = int(st.get("total_steps") or 0) + steps_val
            if score_val > int(st["best_score"]):
                st["best_score"] = score_val

            table_key = f"{int(num_players)}x{int(hand_size)}"
            by_table = dict(st.get("by_table") or {})
            t_row = dict(
                by_table.get(table_key)
                or {"games": 0, "wins": 0, "losses": 0, "draws": 0, "total_score": 0}
            )
            t_row["games"] = int(t_row["games"]) + 1
            t_row["total_score"] = int(t_row["total_score"]) + score_val

            opp_key = str(opponent_id)
            by_opp = dict(st.get("by_opponent") or {})
            o_row = dict(
                by_opp.get(opp_key)
                or {"label": opponent_label or opp_key, "games": 0, "wins": 0, "losses": 0, "draws": 0}
            )
            if opponent_label:
                o_row["label"] = str(opponent_label)
            o_row["games"] = int(o_row["games"]) + 1

            n_key = str(int(num_players))
            by_players = dict(st.get("by_players") or {})
            raw_p = by_players.get(n_key) or {}
            p_row = {
                "games": int(raw_p.get("games") or 0) + 1,
                "wins": int(raw_p.get("wins") or 0),
                "losses": int(raw_p.get("losses") or 0),
                "draws": int(raw_p.get("draws") or 0),
                "total_score": int(raw_p.get("total_score") or 0) + score_val,
                "by_opponent": dict(raw_p.get("by_opponent") or {}),
            }
            po_row = dict(
                p_row["by_opponent"].get(opp_key)
                or {
                    "label": opponent_label or opp_key,
                    "games": 0,
                    "wins": 0,
                    "losses": 0,
                    "draws": 0,
                    "total_score": 0,
                }
            )
            if opponent_label:
                po_row["label"] = str(opponent_label)
            po_row["games"] = int(po_row["games"]) + 1
            po_row["total_score"] = int(po_row["total_score"]) + score_val

            result_str = "win" if won else ("draw" if draw else "loss")
            opp_level = _opponent_level(opponent_id, opponent_label)
            if won:
                st["wins"] = int(st["wins"]) + 1
                t_row["wins"] = int(t_row["wins"]) + 1
                o_row["wins"] = int(o_row["wins"]) + 1
                p_row["wins"] = int(p_row["wins"]) + 1
                po_row["wins"] = int(po_row["wins"]) + 1
                st["current_streak"] = int(st["current_streak"]) + 1
                st["best_streak"] = max(int(st["best_streak"]), int(st["current_streak"]))
                if is_ranked:
                    st["ranked_streak"] = int(st.get("ranked_streak") or 0) + 1
                    st["best_ranked_streak"] = max(
                        int(st.get("best_ranked_streak") or 0),
                        int(st["ranked_streak"]),
                    )
                tw = set(st["tables_won"])
                tw.add(table_key)
                st["tables_won"] = sorted(tw)
                if float(opponent_mu) >= float(st["best_opponent_mu"]):
                    st["best_opponent_mu"] = round(float(opponent_mu), 2)
                    st["best_opponent_id"] = str(opponent_id)
                self._unlock("first_win", newly)
                if is_ranked and int(st.get("ranked_streak") or 0) >= 6:
                    self._unlock("streak_10", newly)
                if score_val >= 100 and opp_level is not None and opp_level >= 4:
                    self._unlock("high_score_100", newly)
                if is_ranked and opp_level == 6:
                    self._unlock("beat_universal_150m", newly)
                if int(num_players) == 4 and opp_level is not None and opp_level >= 4:
                    self._unlock("multiplayer_win", newly)
                if (
                    is_ranked
                    and game_feats
                    and game_feats.get("desperate_comeback")
                    and int(num_players) == 2
                    and opp_level is not None
                    and opp_level >= 4
                ):
                    self._unlock("desperate_comeback", newly)
            elif draw:
                st["draws"] = int(st["draws"]) + 1
                t_row["draws"] = int(t_row["draws"]) + 1
                o_row["draws"] = int(o_row["draws"]) + 1
                p_row["draws"] = int(p_row["draws"]) + 1
                po_row["draws"] = int(po_row["draws"]) + 1
            else:
                st["losses"] = int(st["losses"]) + 1
                t_row["losses"] = int(t_row["losses"]) + 1
                o_row["losses"] = int(o_row["losses"]) + 1
                p_row["losses"] = int(p_row["losses"]) + 1
                po_row["losses"] = int(po_row["losses"]) + 1
                st["current_streak"] = 0
                if is_ranked:
                    st["ranked_streak"] = 0

            if game_feats:
                if (
                    is_ranked
                    and game_feats.get("decisive_blow")
                    and opp_level is not None
                    and opp_level >= 4
                ):
                    self._unlock("decisive_blow", newly)
                if int(game_feats.get("bombs_played") or 0) >= 4:
                    self._unlock("bomb_barrage", newly)
                if game_feats.get("missed_big_bomb"):
                    self._unlock("missed_big_bomb", newly)
                if (
                    game_feats.get("big_dig")
                    and opp_level is not None
                    and opp_level >= 4
                ):
                    self._unlock("big_dig", newly)
                if (
                    game_feats.get("counter_bomb")
                    and opp_level is not None
                    and opp_level >= 4
                ):
                    self._unlock("counter_bomb", newly)

            p_row["by_opponent"][opp_key] = po_row
            by_players[n_key] = p_row
            by_table[table_key] = t_row
            by_opp[opp_key] = o_row
            st["by_table"] = by_table
            st["by_opponent"] = by_opp
            st["by_players"] = by_players

            # Ranked-only statistics (never polluted by free-play matches).
            if is_ranked:
                rs = dict(
                    st.get("ranked_stats")
                    or {
                        "games": 0,
                        "wins": 0,
                        "losses": 0,
                        "draws": 0,
                        "total_score": 0,
                        "by_players": {},
                    }
                )
                rs["games"] = int(rs.get("games") or 0) + 1
                rs["total_score"] = int(rs.get("total_score") or 0) + score_val
                rs_bp = dict(rs.get("by_players") or {})
                raw_rp = rs_bp.get(n_key) or {}
                rp_row = {
                    "games": int(raw_rp.get("games") or 0) + 1,
                    "wins": int(raw_rp.get("wins") or 0),
                    "losses": int(raw_rp.get("losses") or 0),
                    "draws": int(raw_rp.get("draws") or 0),
                    "total_score": int(raw_rp.get("total_score") or 0) + score_val,
                    "by_opponent": dict(raw_rp.get("by_opponent") or {}),
                }
                rpo_row = dict(
                    rp_row["by_opponent"].get(opp_key)
                    or {
                        "label": opponent_label or opp_key,
                        "games": 0,
                        "wins": 0,
                        "losses": 0,
                        "draws": 0,
                        "total_score": 0,
                    }
                )
                if opponent_label:
                    rpo_row["label"] = str(opponent_label)
                rpo_row["games"] = int(rpo_row["games"]) + 1
                rpo_row["total_score"] = int(rpo_row["total_score"]) + score_val
                if won:
                    rs["wins"] = int(rs.get("wins") or 0) + 1
                    rp_row["wins"] += 1
                    rpo_row["wins"] += 1
                elif draw:
                    rs["draws"] = int(rs.get("draws") or 0) + 1
                    rp_row["draws"] += 1
                    rpo_row["draws"] += 1
                else:
                    rs["losses"] = int(rs.get("losses") or 0) + 1
                    rp_row["losses"] += 1
                    rpo_row["losses"] += 1
                rp_row["by_opponent"][opp_key] = rpo_row
                rs_bp[n_key] = rp_row
                rs["by_players"] = rs_bp
                st["ranked_stats"] = rs

            if trace_path or scores is not None:
                recent = list(self._doc.get("recent_traces") or [])
                sc_list = [int(s) for s in scores] if scores is not None else None
                eff_opp_score = opp_score
                if eff_opp_score is None and sc_list is not None and len(sc_list) == 2:
                    eff_opp_score = sc_list[1 - int(human_seat)]
                tr_entry: dict[str, Any] = {
                    "id": f"tr-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{st['games_played']}",
                    "played_at": _now_iso(),
                    "mode": str(mode or ("ranking" if is_ranked else "free")),
                    "table": table_key,
                    "opponent_id": opp_key,
                    "opponent_label": str(opponent_label or opp_key),
                    "opponent_mu": round(float(opponent_mu), 1),
                    "human_seat": int(human_seat),
                    "human_score": score_val,
                    "opp_score": int(eff_opp_score) if eff_opp_score is not None else None,
                    "scores": sc_list,
                    "result": result_str,
                    "steps": steps_val,
                    "seed": int(seed) if seed is not None else None,
                    "trace_path": str(trace_path) if trace_path else None,
                }
                if is_ranked and mu_after is not None:
                    tr_entry["mu_before"] = round(float(mu_before), 2) if mu_before is not None else None
                    tr_entry["mu_after"] = round(float(mu_after), 2)
                    tr_entry["delta_mu"] = round(float(delta_mu), 2) if delta_mu is not None else None
                    tr_entry["shield_used"] = bool(shield_used)
                    tr_entry["trial_event"] = trial_event
                    tr_entry["trial_wins"] = int(trial_wins)
                    tr_entry["trial_losses"] = int(trial_losses)
                    tr_entry["forfeited"] = bool(forfeited)
                recent.insert(0, tr_entry)
                self._doc["recent_traces"] = recent[:_MAX_RECENT_TRACES]

            self._save()
            return newly

    def update_career_rank(
        self,
        *,
        mu: float,
        sigma: float,
        ci_half_width: float,
        games_played: int,
        preset: str = "quick",
        last_opponent_id: str | None = None,
        last_soft_score: float | None = None,
        latest_obs: tuple[float, float] | None = None,
        latest_traj_mu: float | None = None,
        reset_obs: bool = False,
        delta_mu: float | None = None,
        result: str | None = None,
        opponent_label: str | None = None,
        score_text: str | None = None,
        shield_used: bool = False,
        trial_event: str | None = None,
        record_history: bool = True,
    ) -> list[dict[str, Any]]:
        newly: list[dict[str, Any]] = []
        with self._lock:
            mu_f = round(float(mu), 2)
            sd_f = round(float(sigma), 2)
            hw_f = round(float(ci_half_width), 2)
            tier = tier_for_mu(mu_f)
            prev = self._doc.get("current_rank") or {}
            hist = list(prev.get("history") or [])
            if reset_obs:
                hist = []
            if record_history:
                h_entry: dict[str, Any] = {"mu": mu_f, "sigma": sd_f, "at": _now_iso()}
                if delta_mu is not None:
                    h_entry["delta_mu"] = round(float(delta_mu), 2)
                if result is not None:
                    h_entry["result"] = str(result)
                if opponent_label is not None:
                    h_entry["opponent_label"] = str(opponent_label)
                if score_text is not None:
                    h_entry["score_text"] = str(score_text)
                if shield_used:
                    h_entry["shield_used"] = True
                if trial_event is not None:
                    h_entry["trial_event"] = str(trial_event)
                hist.append(h_entry)
                hist = hist[-_MAX_HISTORY:]
            eff_last_opp = (
                str(last_opponent_id)
                if last_opponent_id is not None
                else prev.get("last_opponent_id")
            )
            eff_last_y = (
                round(float(last_soft_score), 4)
                if last_soft_score is not None
                else prev.get("last_soft_score")
            )
            if reset_obs:
                recent_obs: list[dict[str, float]] = []
                recent_traj_mus: list[float] = []
            else:
                recent_obs = [
                    {
                        "opp_mu": round(float(x["opp_mu"]), 2),
                        "y": round(float(x["y"]), 4),
                    }
                    for x in (prev.get("recent_obs") or [])
                    if isinstance(x, Mapping)
                    and isinstance(x.get("opp_mu"), (int, float))
                    and isinstance(x.get("y"), (int, float))
                ]
                recent_traj_mus = [
                    round(float(v), 2)
                    for v in (prev.get("recent_traj_mus") or [])
                    if isinstance(v, (int, float))
                ]
            if latest_obs is not None:
                obs_entry: dict[str, Any] = {
                    "opp_mu": round(float(latest_obs[0]), 2),
                    "y": round(float(latest_obs[1]), 4),
                }
                if latest_traj_mu is not None:
                    obs_entry["traj_mu"] = round(float(latest_traj_mu), 2)
                recent_obs.append(obs_entry)
            if latest_traj_mu is not None:
                recent_traj_mus.append(round(float(latest_traj_mu), 2))
            recent_obs = recent_obs[-RANK_WINDOW_SIZE:]
            recent_traj_mus = recent_traj_mus[-RANK_WINDOW_SIZE:]
            self._doc["current_rank"] = {
                "mu": mu_f,
                "sigma": sd_f,
                "ci_half_width": hw_f,
                "ci95": [round(mu_f - hw_f, 2), round(mu_f + hw_f, 2)],
                "tier": tier,
                "games_played": int(games_played),
                "preset": str(preset),
                "last_opponent_id": eff_last_opp,
                "last_soft_score": eff_last_y,
                "recent_obs": recent_obs,
                "recent_traj_mus": recent_traj_mus,
                "updated_at": _now_iso(),
                "history": hist,
            }
            if self._doc["peak_mu"] is None or mu_f > float(self._doc["peak_mu"]):
                self._doc["peak_mu"] = mu_f
            if tier["key"] == "legend":
                self._unlock("tier_legend", newly)
            self._save()
            return newly

    def save_rank_snapshot(
        self,
        *,
        mu: float,
        sigma: float,
        ci_half_width: float,
        games_played: int,
        label: str = "",
        preset: str = "quick",
        wins: int = 0,
        losses: int = 0,
        draws: int = 0,
        account: str | None = None,
        player_name: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.update_career_rank(
                mu=mu,
                sigma=sigma,
                ci_half_width=ci_half_width,
                games_played=games_played,
                preset=preset,
                record_history=False,
            )
            mu_f = round(float(mu), 2)
            hw_f = round(float(ci_half_width), 2)
            tier = tier_for_mu(mu_f)
            eff_name = str(player_name or self._doc.get("player_name") or "牌桌挑战者").strip()[:24]
            entry = {
                "id": f"rk-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}",
                "saved_at": _now_iso(),
                "account": str(account).strip() if account else None,
                "player_name": eff_name,
                "label": str(label or f"{tier['label']} · {mu_f:.0f}").strip()[:48],
                "mu": mu_f,
                "sigma": round(float(sigma), 2),
                "ci_half_width": hw_f,
                "ci95": [round(mu_f - hw_f, 2), round(mu_f + hw_f, 2)],
                "tier": tier,
                "games_played": int(games_played),
                "preset": str(preset),
                "wins": int(wins),
                "losses": int(losses),
                "draws": int(draws),
            }
            saved = list(self._doc["saved_scores"])
            saved.insert(0, entry)
            self._doc["saved_scores"] = saved[:_MAX_SAVED_SCORES]
            self._save()
            return self.to_dict()

    def merge_client_profile(self, doc: Mapping[str, Any]) -> dict[str, Any]:
        """Safely hydrate an empty server profile from browser ``localStorage``."""
        with self._lock:
            server_games = int(self._doc["stats"]["games_played"])
            server_saved = len(self._doc["saved_scores"])
            if server_games > 0 or server_saved > 0 or self._doc["current_rank"] is not None:
                return self.to_dict()
            if doc.get("schema") != PROFILE_SCHEMA:
                return self.to_dict()
            name = doc.get("player_name")
            if isinstance(name, str) and name.strip():
                self._doc["player_name"] = name.strip()[:24]
            cr = doc.get("current_rank")
            if isinstance(cr, Mapping) and isinstance(cr.get("mu"), (int, float)):
                cr_copy = dict(cr)
                cr_copy["tier"] = tier_for_mu(float(cr_copy["mu"]))
                self._doc["current_rank"] = cr_copy
            peak = doc.get("peak_mu")
            if isinstance(peak, (int, float)):
                self._doc["peak_mu"] = float(peak)
            if isinstance(doc.get("saved_scores"), list):
                self._doc["saved_scores"] = [
                    dict(x) for x in doc["saved_scores"][:_MAX_SAVED_SCORES] if isinstance(x, Mapping)
                ]
            if isinstance(doc.get("recent_traces"), list):
                self._doc["recent_traces"] = [
                    dict(x) for x in doc["recent_traces"][:_MAX_RECENT_TRACES] if isinstance(x, Mapping)
                ]
            if isinstance(doc.get("achievements"), Mapping):
                self._doc["achievements"] = {
                    str(k): dict(v)
                    for k, v in doc["achievements"].items()
                    if str(k) in _ACH_BY_ID and isinstance(v, Mapping)
                }
            if isinstance(doc.get("stats"), Mapping):
                self._hydrate_stats(self._doc["stats"], doc["stats"])
            self._save()
            return self.to_dict()

    def set_pending_ranked_game(self, entry: Mapping[str, Any]) -> None:
        """Persist an in-flight ranked game journal entry for crash recovery."""
        with self._lock:
            self._doc["pending_ranked_game"] = dict(entry)
            self._save()

    def clear_pending_ranked_game(self) -> None:
        """Clear any in-flight ranked game journal entry after settlement."""
        with self._lock:
            if self._doc.get("pending_ranked_game") is not None:
                self._doc["pending_ranked_game"] = None
                self._save()

    def resolve_pending_ranked_game(
        self, *, reason: str = "crash_recovery"
    ) -> dict[str, Any] | None:
        """Settle a crashed/interrupted ranked game as a forfeit loss."""
        with self._lock:
            raw = self._doc.get("pending_ranked_game")
            if not isinstance(raw, Mapping):
                return None
            pending = dict(raw)
            # Clear first so repeated calls are strictly idempotent.
            self._doc["pending_ranked_game"] = None
            opp_id = str(pending.get("opponent_id") or "unknown")
            opp_label = str(pending.get("opponent_label") or opp_id)
            opp_mu = float(pending.get("opponent_mu") or 0.0)
            opp_univ = bool(pending.get("opponent_is_universal", False))
            seat = int(pending.get("seat") or 0)
            seed = int(pending.get("seed") or 0)
            num_players = max(2, int(pending.get("num_players") or 2))
            hand_size = max(1, int(pending.get("hand_size") or 7))
            total_points = int(pending.get("total_points") or 100)
            preset = str(pending.get("preset") or "single")
            prior_mu = float(pending.get("prior_mu") or COLD_START_MU)
            prior_sigma = float(pending.get("prior_sigma") or COLD_START_SIGMA)
            prior_games = int(pending.get("prior_games") or 0)
            scale = float(pending.get("scale") or DEFAULT_RANK_SCALE)
            process_noise = float(
                pending.get("process_noise")
                if pending.get("process_noise") is not None
                else PROCESS_NOISE_SIGMA
            )
            sigma_floor = float(pending.get("sigma_floor") or SIGMA_FLOOR)
            raw_teacher = pending.get("teacher_mu")
            teacher_mu = (
                float(raw_teacher) if isinstance(raw_teacher, (int, float)) else 256.73
            )
            z = float(pending.get("z") or 1.96)

            forfeit_scores = [0, total_points] if seat == 0 else [total_points, 0]
            mu_after, sigma_after = update_fast_rank(
                prior_mu,
                prior_sigma,
                opp_mu,
                0,
                total_points,
                career_games=prior_games,
                scale=scale,
                process_noise=process_noise,
                sigma_floor=sigma_floor,
                teacher_mu=teacher_mu,
                forfeited=True,
            )
            self.record_game_outcome(
                won=False,
                draw=False,
                human_score=0,
                num_players=num_players,
                hand_size=hand_size,
                opponent_id=opp_id,
                opponent_label=opp_label,
                opponent_mu=opp_mu,
                opponent_is_universal=opp_univ,
                is_ranked=True,
                mode="ranking",
                scores=forfeit_scores,
                human_seat=seat,
                steps=0,
                seed=seed,
                trace_path="",
            )
            self.update_career_rank(
                mu=mu_after,
                sigma=sigma_after,
                ci_half_width=z * sigma_after,
                games_played=prior_games + 1,
                preset=preset,
                last_opponent_id=opp_id,
                last_soft_score=0.0,
                latest_obs=(opp_mu, 0.0),
            )
            return {
                "opponent_id": opp_id,
                "opponent_mu": opp_mu,
                "mu_before": round(prior_mu, 2),
                "mu_after": round(mu_after, 2),
                "sigma_after": round(sigma_after, 2),
                "reason": reason,
                "scores": forfeit_scores,
            }

    def reset(self) -> dict[str, Any]:
        with self._lock:
            prev_name = self._doc.get("player_name") or "牌桌挑战者"
            self._doc = _empty_doc()
            self._doc["player_name"] = prev_name
            self._save()
            return self.to_dict()


class AccountManager:
    """Local account registry with optional PBKDF2-SHA256 passwords."""

    def __init__(self, guest_profile_path: str | Path) -> None:
        self.guest_profile_path = Path(guest_profile_path)
        self.registry_path = self.guest_profile_path.parent / "accounts.json"
        self.accounts_dir = self.guest_profile_path.parent / "accounts"
        self._lock = threading.RLock()
        self._guest_store = ProfileStore(self.guest_profile_path)
        self._stores: dict[str, ProfileStore] = {}
        self._registry = self._load_registry()

    def _empty_registry(self) -> dict[str, Any]:
        return {
            "schema": ACCOUNTS_SCHEMA,
            "active_account": None,
            "accounts": {},
        }

    def _load_registry(self) -> dict[str, Any]:
        if not self.registry_path.is_file():
            return self._empty_registry()
        try:
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
            if not isinstance(raw, Mapping) or raw.get("schema") != ACCOUNTS_SCHEMA:
                return self._empty_registry()
            accts = raw.get("accounts")
            clean_accts: dict[str, dict[str, Any]] = {}
            if isinstance(accts, Mapping):
                for key, entry in accts.items():
                    if not isinstance(entry, Mapping):
                        continue
                    uname = str(entry.get("username") or "").strip()
                    slug = str(entry.get("slug") or "").strip()
                    if not uname or not slug:
                        continue
                    clean_accts[str(key)] = {
                        "username": uname,
                        "slug": slug,
                        "has_password": bool(entry.get("has_password")),
                        "pw_salt": entry.get("pw_salt"),
                        "pw_hash": entry.get("pw_hash"),
                        "created_at": str(entry.get("created_at") or _now_iso()),
                        "last_login_at": str(entry.get("last_login_at") or _now_iso()),
                    }
            active = raw.get("active_account")
            active_key = str(active).casefold() if isinstance(active, str) and active.strip() else None
            if active_key not in clean_accts:
                active_username = None
            else:
                active_username = clean_accts[active_key]["username"]
            return {
                "schema": ACCOUNTS_SCHEMA,
                "active_account": active_username,
                "accounts": clean_accts,
            }
        except Exception:
            return self._empty_registry()

    def _save_registry(self) -> None:
        _atomic_write_json(self.registry_path, self._registry)

    def _store_for_slug(self, slug: str) -> ProfileStore:
        store = self._stores.get(slug)
        if store is None:
            store = ProfileStore(self.accounts_dir / f"{slug}.json")
            self._stores[slug] = store
        return store

    def list_career_records(self, limit: int = 60) -> list[dict[str, Any]]:
        """Aggregate career rank records across guest and all local accounts."""
        with self._lock:
            by_id: dict[str, dict[str, Any]] = {}
            extra: list[dict[str, Any]] = []

            def _collect(store: ProfileStore, account_name: str | None) -> None:
                doc = store.to_dict()
                fallback_name = str(doc.get("player_name") or account_name or "牌桌挑战者")
                for raw in doc.get("saved_scores") or []:
                    if not isinstance(raw, Mapping):
                        continue
                    item = dict(raw)
                    item["account"] = item.get("account") or account_name
                    item["player_name"] = str(item.get("player_name") or fallback_name)
                    rid = str(item.get("id") or "")
                    dedup_key = (
                        rid,
                        str(item.get("saved_at") or ""),
                        item.get("mu"),
                        int(item.get("games_played") or 0),
                    )
                    if rid:
                        # Prefer registered account entry over imported guest duplicate.
                        if dedup_key not in by_id or (
                            account_name is not None and not by_id[dedup_key].get("account")
                        ):
                            by_id[dedup_key] = item
                    else:
                        extra.append(item)

            _collect(self._guest_store, None)
            for meta in (self._registry.get("accounts") or {}).values():
                slug = str(meta.get("slug") or "")
                uname = str(meta.get("username") or "")
                if slug and uname:
                    _collect(self._store_for_slug(slug), uname)

            merged = list(by_id.values()) + extra
            merged.sort(key=lambda r: str(r.get("saved_at") or ""), reverse=True)
            return merged[: max(1, int(limit))]

    @property
    def active_username(self) -> str | None:
        with self._lock:
            return self._registry.get("active_account")

    def active_store(self) -> ProfileStore:
        with self._lock:
            active = self._registry.get("active_account")
            if not active:
                return self._guest_store
            entry = self._registry["accounts"].get(active.casefold())
            if not entry:
                return self._guest_store
            return self._store_for_slug(entry["slug"])

    def _public_entry(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        store = self._store_for_slug(str(entry["slug"]))
        doc = store.to_dict()
        stats = doc.get("stats") or {}
        cr = doc.get("current_rank")
        return {
            "username": str(entry["username"]),
            "has_password": bool(entry.get("has_password")),
            "created_at": str(entry.get("created_at") or ""),
            "last_login_at": str(entry.get("last_login_at") or ""),
            "active": self._registry.get("active_account") == entry["username"],
            "games_played": int(stats.get("games_played") or 0),
            "wins": int(stats.get("wins") or 0),
            "losses": int(stats.get("losses") or 0),
            "best_streak": int(stats.get("best_streak") or 0),
            "peak_mu": doc.get("peak_mu"),
            "current_rank": cr,
            "achievements_count": sum(
                1 for k in (doc.get("achievements") or {}) if k in _ACH_BY_ID
            ),
            "traces_count": len(doc.get("recent_traces") or []),
        }

    def list_accounts(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = [self._public_entry(e) for e in self._registry["accounts"].values()]
            rows.sort(key=lambda r: (1 if r["active"] else 0, r["last_login_at"]), reverse=True)
            return rows

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            rows = self.list_accounts()
            current = next((r for r in rows if r["active"]), None)
            return {
                "active_account": self._registry.get("active_account"),
                "current": current,
                "accounts": rows,
            }

    def register(
        self, username: str, password: str = "", *, import_guest: bool = False
    ) -> tuple[dict[str, Any], ProfileStore]:
        uname = _normalize_username(username)
        key = uname.casefold()
        pw = str(password or "")
        if pw and len(pw) > 128:
            raise ValueError("密码长度不能超过 128 个字符")
        with self._lock:
            if key in self._registry["accounts"]:
                raise ValueError(f"用户名「{uname}」已存在，请直接登录或换一个名字")
            slug = _account_slug(key)
            now = _now_iso()
            if pw:
                salt, digest = _hash_password(pw)
                has_pw = True
            else:
                salt = None
                digest = None
                has_pw = False
            self._registry["accounts"][key] = {
                "username": uname,
                "slug": slug,
                "has_password": has_pw,
                "pw_salt": salt,
                "pw_hash": digest,
                "created_at": now,
                "last_login_at": now,
            }
            store = self._store_for_slug(slug)
            if import_guest:
                store.import_from(self._guest_store.export_raw(), player_name=uname)
            else:
                store.set_player_name(uname)
            self._registry["active_account"] = uname
            self._save_registry()
            return self.state_dict(), store

    def login(self, username: str, password: str = "") -> tuple[dict[str, Any], ProfileStore]:
        uname = str(username or "").strip()
        key = uname.casefold()
        pw = str(password or "")
        with self._lock:
            entry = self._registry["accounts"].get(key)
            if entry is None:
                raise ValueError(f"找不到账号「{uname}」")
            if entry.get("has_password"):
                if not pw:
                    raise ValueError("该账号已设置密码，请输入密码")
                if not _verify_password(pw, entry.get("pw_salt"), entry.get("pw_hash")):
                    raise ValueError("密码错误")
            entry["last_login_at"] = _now_iso()
            self._registry["active_account"] = entry["username"]
            self._save_registry()
            store = self._store_for_slug(entry["slug"])
            return self.state_dict(), store

    def logout(self) -> tuple[dict[str, Any], ProfileStore]:
        with self._lock:
            self._registry["active_account"] = None
            self._save_registry()
            return self.state_dict(), self._guest_store

    def set_password(self, current_password: str, new_password: str) -> dict[str, Any]:
        new_pw = str(new_password or "")
        if new_pw and len(new_pw) > 128:
            raise ValueError("密码长度不能超过 128 个字符")
        with self._lock:
            active = self._registry.get("active_account")
            if not active:
                raise ValueError("当前处于游客模式，请先登录或创建本地账号")
            entry = self._registry["accounts"].get(active.casefold())
            if entry is None:
                raise ValueError("当前账号不存在")
            if entry.get("has_password"):
                if not _verify_password(
                    str(current_password or ""), entry.get("pw_salt"), entry.get("pw_hash")
                ):
                    raise ValueError("当前密码错误")
            if new_pw:
                salt, digest = _hash_password(new_pw)
                entry["has_password"] = True
                entry["pw_salt"] = salt
                entry["pw_hash"] = digest
            else:
                entry["has_password"] = False
                entry["pw_salt"] = None
                entry["pw_hash"] = None
            self._save_registry()
            return self.state_dict()

    def delete_account(self, username: str, password: str = "") -> tuple[dict[str, Any], ProfileStore]:
        uname = str(username or "").strip()
        key = uname.casefold()
        with self._lock:
            entry = self._registry["accounts"].get(key)
            if entry is None:
                raise ValueError(f"找不到账号「{uname}」")
            if entry.get("has_password"):
                if not _verify_password(
                    str(password or ""), entry.get("pw_salt"), entry.get("pw_hash")
                ):
                    raise ValueError("密码错误，无法删除账号")
            slug = str(entry["slug"])
            del self._registry["accounts"][key]
            self._stores.pop(slug, None)
            profile_file = self.accounts_dir / f"{slug}.json"
            if profile_file.is_file():
                try:
                    profile_file.unlink()
                except OSError:
                    pass
            if self._registry.get("active_account") == entry["username"]:
                self._registry["active_account"] = None
            self._save_registry()
            return self.state_dict(), self.active_store()
