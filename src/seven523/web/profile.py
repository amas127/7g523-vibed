"""Persistent player career profile, saved scores, and achievements store.

Writes atomically to ``profile.json`` (``<data_dir>/profile.json`` in the
desktop app, ``traces/profile.json`` in ``7g523-web``) so progress survives
ephemeral desktop localhost ports and browser restarts.  The frontend mirrors
the same document into ``localStorage`` (``seven523.profile.v1``).
"""
from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from ..placement.fast_rank import tier_for_mu

__all__ = ["ACHIEVEMENTS", "PROFILE_SCHEMA", "ProfileStore"]

PROFILE_SCHEMA = "seven523.profile.v1"
_MAX_SAVED_SCORES = 30
_MAX_HISTORY = 24

ACHIEVEMENTS: tuple[dict[str, str], ...] = (
    {"id": "first_win", "title": "初露锋芒", "icon": "✨", "desc": "赢得第 1 场对局"},
    {"id": "ranked_placed", "title": "金榜题名", "icon": "🏅", "desc": "完成首次排位定级"},
    {"id": "streak_3", "title": "三连胜", "icon": "🔥", "desc": "达成 3 连胜"},
    {"id": "streak_5", "title": "势不可挡", "icon": "⚡", "desc": "达成 5 连胜"},
    {"id": "high_score_80", "title": "席卷分牌", "icon": "💰", "desc": "单局得分 ≥ 80 分"},
    {"id": "beat_master", "title": "力克大师", "icon": "👑", "desc": "击败 μ ≥ 250 的大师级 AI"},
    {
        "id": "beat_universal_150m",
        "title": "弑神者",
        "icon": "🌟",
        "desc": "击败 Lv.8 万象宗师 / Universal 150M",
    },
    {"id": "multiplayer_win", "title": "多人称王", "icon": "🎲", "desc": "在 3 人及以上牌桌夺冠"},
    {
        "id": "ood_explorer",
        "title": "万象行者",
        "icon": "🧭",
        "desc": "在零样本 OOD 牌桌（N ≥ 5 或 H ≥ 10）获胜",
    },
    {"id": "tier_diamond", "title": "高段牌手", "icon": "💎", "desc": "排位分突破 μ ≥ 215（钻石及以上）"},
)

_ACH_BY_ID = {a["id"]: a for a in ACHIEVEMENTS}


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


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
            "best_score": 0,
            "best_opponent_mu": 0.0,
            "best_opponent_id": None,
            "tables_won": [],
        },
        "achievements": {},
        "saved_scores": [],
    }


class ProfileStore:
    """Thread-safe atomic JSON store for player rank, history, and badges."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._doc = self._load()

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
            base["current_rank"] = (
                dict(raw["current_rank"]) if isinstance(raw.get("current_rank"), Mapping) else None
            )
            peak = raw.get("peak_mu")
            base["peak_mu"] = float(peak) if isinstance(peak, (int, float)) else None
            if isinstance(raw.get("stats"), Mapping):
                st = base["stats"]
                for k in (
                    "games_played",
                    "wins",
                    "losses",
                    "draws",
                    "ranked_games",
                    "current_streak",
                    "best_streak",
                    "best_score",
                ):
                    st[k] = int(raw["stats"].get(k) or 0)
                st["best_opponent_mu"] = float(raw["stats"].get("best_opponent_mu") or 0.0)
                bo = raw["stats"].get("best_opponent_id")
                st["best_opponent_id"] = str(bo) if bo else None
                tw = raw["stats"].get("tables_won")
                st["tables_won"] = sorted({str(t) for t in tw}) if isinstance(tw, list) else []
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
            return base
        except Exception:
            return _empty_doc()

    def _save(self) -> None:
        self._doc["updated_at"] = _now_iso()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(self._doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def _unlock(self, ach_id: str, newly: list[dict[str, Any]]) -> None:
        if ach_id in self._doc["achievements"] or ach_id not in _ACH_BY_ID:
            return
        entry = {"unlocked_at": _now_iso()}
        self._doc["achievements"][ach_id] = entry
        newly.append({**_ACH_BY_ID[ach_id], **entry})

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            out = json.loads(json.dumps(self._doc, ensure_ascii=False))
            out["achievement_catalog"] = list(ACHIEVEMENTS)
            return out

    def set_player_name(self, name: str) -> dict[str, Any]:
        cleaned = str(name or "").strip()[:24]
        if not cleaned:
            cleaned = "牌桌挑战者"
        with self._lock:
            self._doc["player_name"] = cleaned
            self._save()
            return self.to_dict()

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
    ) -> list[dict[str, Any]]:
        newly: list[dict[str, Any]] = []
        with self._lock:
            st = self._doc["stats"]
            st["games_played"] = int(st["games_played"]) + 1
            if is_ranked:
                st["ranked_games"] = int(st["ranked_games"]) + 1
            score_val = int(human_score)
            if score_val > int(st["best_score"]):
                st["best_score"] = score_val

            if won:
                st["wins"] = int(st["wins"]) + 1
                st["current_streak"] = int(st["current_streak"]) + 1
                st["best_streak"] = max(int(st["best_streak"]), int(st["current_streak"]))
                table_key = f"{int(num_players)}x{int(hand_size)}"
                tw = set(st["tables_won"])
                tw.add(table_key)
                st["tables_won"] = sorted(tw)
                if float(opponent_mu) >= float(st["best_opponent_mu"]):
                    st["best_opponent_mu"] = round(float(opponent_mu), 2)
                    st["best_opponent_id"] = str(opponent_id)
                self._unlock("first_win", newly)
                if int(st["current_streak"]) >= 3:
                    self._unlock("streak_3", newly)
                if int(st["current_streak"]) >= 5:
                    self._unlock("streak_5", newly)
                if score_val >= 80:
                    self._unlock("high_score_80", newly)
                if float(opponent_mu) >= 250.0:
                    self._unlock("beat_master", newly)
                opp_l = str(opponent_id).lower()
                if (
                    opp_l == "lv8"
                    or "150m" in opp_l
                    or (opponent_is_universal and float(opponent_mu) >= 265.0)
                ):
                    self._unlock("beat_universal_150m", newly)
                if int(num_players) >= 3:
                    self._unlock("multiplayer_win", newly)
                if int(num_players) >= 5 or int(hand_size) >= 10:
                    self._unlock("ood_explorer", newly)
            elif draw:
                st["draws"] = int(st["draws"]) + 1
            else:
                st["losses"] = int(st["losses"]) + 1
                st["current_streak"] = 0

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
    ) -> list[dict[str, Any]]:
        newly: list[dict[str, Any]] = []
        with self._lock:
            mu_f = round(float(mu), 2)
            sd_f = round(float(sigma), 2)
            hw_f = round(float(ci_half_width), 2)
            tier = tier_for_mu(mu_f)
            prev = self._doc.get("current_rank") or {}
            hist = list(prev.get("history") or [])
            hist.append({"mu": mu_f, "sigma": sd_f, "at": _now_iso()})
            hist = hist[-_MAX_HISTORY:]
            self._doc["current_rank"] = {
                "mu": mu_f,
                "sigma": sd_f,
                "ci_half_width": hw_f,
                "ci95": [round(mu_f - hw_f, 2), round(mu_f + hw_f, 2)],
                "tier": tier,
                "games_played": int(games_played),
                "preset": str(preset),
                "updated_at": _now_iso(),
                "history": hist,
            }
            if self._doc["peak_mu"] is None or mu_f > float(self._doc["peak_mu"]):
                self._doc["peak_mu"] = mu_f
            self._unlock("ranked_placed", newly)
            if mu_f >= 215.0:
                self._unlock("tier_diamond", newly)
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
    ) -> dict[str, Any]:
        with self._lock:
            self.update_career_rank(
                mu=mu,
                sigma=sigma,
                ci_half_width=ci_half_width,
                games_played=games_played,
                preset=preset,
            )
            mu_f = round(float(mu), 2)
            hw_f = round(float(ci_half_width), 2)
            tier = tier_for_mu(mu_f)
            entry = {
                "id": f"rk-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{len(self._doc['saved_scores']) + 1}",
                "saved_at": _now_iso(),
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
                self._doc["current_rank"] = dict(cr)
            peak = doc.get("peak_mu")
            if isinstance(peak, (int, float)):
                self._doc["peak_mu"] = float(peak)
            if isinstance(doc.get("saved_scores"), list):
                self._doc["saved_scores"] = [
                    dict(x) for x in doc["saved_scores"][:_MAX_SAVED_SCORES] if isinstance(x, Mapping)
                ]
            if isinstance(doc.get("achievements"), Mapping):
                self._doc["achievements"] = {
                    str(k): dict(v)
                    for k, v in doc["achievements"].items()
                    if str(k) in _ACH_BY_ID and isinstance(v, Mapping)
                }
            if isinstance(doc.get("stats"), Mapping):
                for k in (
                    "games_played",
                    "wins",
                    "losses",
                    "draws",
                    "ranked_games",
                    "current_streak",
                    "best_streak",
                    "best_score",
                ):
                    self._doc["stats"][k] = int(doc["stats"].get(k) or 0)
                self._doc["stats"]["best_opponent_mu"] = float(
                    doc["stats"].get("best_opponent_mu") or 0.0
                )
                bo = doc["stats"].get("best_opponent_id")
                self._doc["stats"]["best_opponent_id"] = str(bo) if bo else None
                tw = doc["stats"].get("tables_won")
                if isinstance(tw, list):
                    self._doc["stats"]["tables_won"] = sorted({str(t) for t in tw})
            self._save()
            return self.to_dict()

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._doc = _empty_doc()
            self._save()
            return self.to_dict()
