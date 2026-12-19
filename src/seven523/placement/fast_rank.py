"""Fast adaptive ranking engine: continuous-margin Newton-MAP + Laplace CI.

Designed for interactive web/desktop ranking where players want an accurate
sense of their skill tier in **3–6 games** rather than 10–20, with seamless
career continuation (``prior_mu`` / ``prior_sigma``) and one-click session
extension (``extend(extra_games=2)``).

Pure stdlib (zero torch / numpy), matching the desktop torch-free contract.
"""
from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..policies import Policy, buildable_by_grammar, policy_from_spec
from ..prior import TracePrior, session_mean
from ..record import policy_seed
from ..rules import DEFAULT_RULES, Rules
from .estimator import nearest_level
from .opponents import Opponent, session_player_labels
from .session import ScheduledGame

__all__ = [
    "FAST_RANK_PRESETS",
    "FAST_RANK_REPORT_SCHEMA",
    "FAST_RANK_SCHEMA",
    "RANK_TIERS",
    "RANK_WINDOW_SIZE",
    "FastRankConfig",
    "FastRankRecord",
    "FastRankSession",
    "fit_fast_rank",
    "select_fast_opponent",
    "soft_outcome",
    "tier_for_mu",
]

FAST_RANK_SCHEMA = "seven523.fast-rank-session"
FAST_RANK_REPORT_SCHEMA = "seven523.fast-rank-report"
VERSION = 1

#: Fixed sliding-window size (in ranked games) for rating estimation so old
#: history ages out and never holds back an improving player.
RANK_WINDOW_SIZE = 20

#: Seven display tiers spanning the RandomBot=0 .. Lv.8 (273.2+) scale.
RANK_TIERS: tuple[dict[str, Any], ...] = (
    {"key": "bronze", "label": "青铜新秀", "icon": "🥉", "color": "#cd7f32", "min_mu": -9999.0, "max_mu": 80.0},
    {"key": "silver", "label": "白银牌手", "icon": "🥈", "color": "#c0c8d4", "min_mu": 80.0, "max_mu": 120.0},
    {"key": "gold", "label": "黄金棋士", "icon": "🥇", "color": "#f4c553", "min_mu": 120.0, "max_mu": 170.0},
    {"key": "platinum", "label": "铂金高手", "icon": "💎", "color": "#67e8f9", "min_mu": 170.0, "max_mu": 215.0},
    {"key": "diamond", "label": "钻石大师", "icon": "👑", "color": "#a78bfa", "min_mu": 215.0, "max_mu": 255.0},
    {"key": "master", "label": "宗师段位", "icon": "🔥", "color": "#fb923c", "min_mu": 255.0, "max_mu": 275.0},
    {"key": "legend", "label": "传说牌圣", "icon": "⚡", "color": "#fde047", "min_mu": 275.0, "max_mu": 9999.0},
)

FAST_RANK_PRESETS: dict[str, dict[str, Any]] = {
    "single": {
        "id": "single",
        "label": "单局排位 (1局)",
        "games": 1,
        "min_games": 1,
        "target_sigma": 18.0,
        "desc": "随打随停，每局结束立即自动保存段位与排位分。",
    },
    "quick": {
        "id": "quick",
        "label": "极速定级 (4局)",
        "games": 4,
        "min_games": 3,
        "target_sigma": 27.0,
        "desc": "分差软似然 + 区间二分选档，最快 3–4 局锁定段位。",
    },
    "standard": {
        "id": "standard",
        "label": "标准排位 (6局)",
        "games": 6,
        "min_games": 4,
        "target_sigma": 24.0,
        "desc": "兼顾速度与精度，适合日常排位冲分。",
    },
    "deep": {
        "id": "deep",
        "label": "深度校准 (10局)",
        "games": 10,
        "min_games": 4,
        "target_sigma": 21.0,
        "desc": "更高置信度，更窄 95% 区间。",
    },
}


def tier_for_mu(mu: float) -> dict[str, Any]:
    """Return display tier metadata and within-tier progress for ``mu``."""
    val = float(mu)
    for idx, tier in enumerate(RANK_TIERS):
        if val < float(tier["max_mu"]) or idx == len(RANK_TIERS) - 1:
            lo = 0.0 if idx == 0 else float(tier["min_mu"])
            hi = 300.0 if idx == len(RANK_TIERS) - 1 else float(tier["max_mu"])
            span = max(1.0, hi - lo)
            pct = max(0, min(100, round(100.0 * (val - lo) / span)))
            return {
                "key": tier["key"],
                "label": tier["label"],
                "icon": tier["icon"],
                "color": tier["color"],
                "min_mu": lo,
                "next_mu": None if idx == len(RANK_TIERS) - 1 else hi,
                "progress_pct": pct,
            }
    return {
        "key": "gold",
        "label": "黄金棋士",
        "icon": "🥇",
        "color": "#f4c553",
        "min_mu": 120.0,
        "next_mu": 170.0,
        "progress_pct": 50,
    }


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        if x > 40.0:
            return 1.0
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    if x < -40.0:
        return 0.0
    z = math.exp(x)
    return z / (1.0 + z)


def soft_outcome(
    own_score: int, opp_score: int, margin_weight: float = 0.35
) -> float:
    """Blend binary win/loss/draw with continuous normalized point margin."""
    win_bit = 1.0 if own_score > opp_score else (0.0 if own_score < opp_score else 0.5)
    margin_norm = max(-1.0, min(1.0, float(own_score - opp_score) / 100.0))
    w = max(0.0, min(1.0, float(margin_weight)))
    y = (1.0 - w) * win_bit + w * (0.5 + 0.5 * margin_norm)
    return max(0.02, min(0.98, y))


def fit_fast_rank(
    obs: Sequence[tuple[float, float]],
    *,
    prior_mu: float = 145.0,
    prior_sigma: float = 85.0,
    scale: float = 42.0,
    trace_mu: float | None = None,
    trace_sigma: float | None = None,
) -> tuple[float, float]:
    """Concave Newton-Raphson MAP + Laplace posterior SD over soft outcomes.

    ``obs`` is a sequence of ``(opponent_mu, soft_score_y)`` pairs.
    """
    p_mu = float(prior_mu)
    p_var = max(16.0, float(prior_sigma) ** 2)
    inv_p_var = 1.0 / p_var

    use_trace = trace_mu is not None and trace_sigma is not None and float(trace_sigma) > 0.0
    if use_trace:
        assert trace_mu is not None and trace_sigma is not None
        # Cap trace influence so actual match scores always dominate.
        eff_t_sd = max(float(trace_sigma), 55.0)
        t_mu = float(trace_mu)
        inv_t_var = 1.0 / (eff_t_sd * eff_t_sd)
    else:
        t_mu = 0.0
        inv_t_var = 0.0

    s = max(10.0, float(scale))
    inv_s = 1.0 / s
    inv_s2 = inv_s * inv_s

    mu = p_mu
    neg_h = inv_p_var + inv_t_var
    for _ in range(24):
        grad = -(mu - p_mu) * inv_p_var
        neg_h = inv_p_var
        if use_trace:
            grad -= (mu - t_mu) * inv_t_var
            neg_h += inv_t_var
        for opp_mu, y in obs:
            p = _sigmoid((mu - float(opp_mu)) * inv_s)
            grad += (float(y) - p) * inv_s
            neg_h += p * (1.0 - p) * inv_s2
        step = grad / max(neg_h, 1e-9)
        # Damped step for rock-solid convergence across extreme win/loss streaks.
        step = max(-60.0, min(60.0, step))
        mu_next = max(-60.0, min(360.0, mu + step))
        if abs(mu_next - mu) < 1e-5:
            mu = mu_next
            break
        mu = mu_next

    # Recompute exact Hessian at converged MAP point.
    neg_h = inv_p_var + inv_t_var
    for opp_mu, _y in obs:
        p = _sigmoid((mu - float(opp_mu)) * inv_s)
        neg_h += p * (1.0 - p) * inv_s2
    sigma = 1.0 / math.sqrt(max(neg_h, 1e-9))
    return float(mu), float(sigma)


def select_fast_opponent(
    mu_hat: float,
    sigma_hat: float,
    opponents: Sequence[Opponent],
    played_ids: Sequence[str],
    *,
    last_soft_score: float | None = None,
    scale: float = 42.0,
    match_temperature: float = 16.0,
    rng: random.Random | None = None,
) -> Opponent:
    """Proximity-weighted probabilistic opponent picker with gentle anti-repeat.

    Uses a tight exponential distance kernel ``exp(-|opp.mu - target_mu| / tau)``
    so closer opponents are strongly favored while nearby misaligned opponents
    remain possible, and distant rungs drop to near-zero probability.
    """
    del scale  # kept in signature for backward compatibility
    ordered = sorted(opponents, key=lambda o: (o.mu, o.id))
    if not ordered:
        raise ValueError("no opponents available for fast ranking")
    if len(ordered) == 1:
        return ordered[0]

    if not played_ids:
        # Game 0: start cleanly in the middle near mu_hat (e.g. Lv.3/Lv.4).
        return min(ordered, key=lambda o: (abs(o.mu - mu_hat), o.mu, o.id))

    # Directional probe after decisive outcomes speeds up reaching the true bracket.
    target_mu = float(mu_hat)
    if last_soft_score is not None:
        if last_soft_score >= 0.80:
            target_mu += 0.15 * float(sigma_hat)
        elif last_soft_score <= 0.20:
            target_mu -= 0.15 * float(sigma_hat)

    counts: dict[str, int] = {}
    for pid in played_ids:
        counts[pid] = counts.get(pid, 0) + 1
    last_id = played_ids[-1]
    tau = max(6.0, float(match_temperature))

    weights: list[float] = []
    for opp in ordered:
        w = math.exp(-abs(opp.mu - target_mu) / tau)
        if opp.id == last_id:
            w *= 0.65
        elif counts.get(opp.id, 0) >= 2:
            w *= 0.85
        weights.append(w)

    if rng is None or sum(weights) <= 0.0:
        best_idx = max(range(len(ordered)), key=lambda i: weights[i])
        return ordered[best_idx]
    return rng.choices(ordered, weights=weights, k=1)[0]


@dataclass(frozen=True, slots=True)
class FastRankConfig:
    """Configuration for a :class:`FastRankSession`."""

    preset: str = "quick"
    games: int = 4
    min_games: int = 3
    target_sigma: float = 27.0
    z: float = 1.96
    scale: float = 42.0
    margin_weight: float = 0.35
    prior_mu: float = 145.0
    prior_sigma: float = 85.0
    prior_games: int = 0
    seat_start: int = 0
    human_id: str = "human"
    continued_from_career: bool = False
    last_opponent_id: str | None = None
    last_soft_score: float | None = None
    window_size: int = RANK_WINDOW_SIZE
    initial_obs: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        if self.games < 1 or self.games > 50:
            raise ValueError("games must be between 1 and 50")
        if not 1 <= self.min_games <= self.games:
            raise ValueError("min_games must be in 1..games")
        if self.target_sigma <= 0.0:
            raise ValueError("target_sigma must be positive")
        if self.scale <= 0.0:
            raise ValueError("scale must be positive")
        if not 0.0 <= self.margin_weight <= 1.0:
            raise ValueError("margin_weight must be in [0, 1]")
        if self.prior_sigma <= 0.0:
            raise ValueError("prior_sigma must be positive")
        if self.seat_start not in (0, 1):
            raise ValueError("seat_start must be 0 or 1")
        if self.window_size < 1:
            raise ValueError("window_size must be positive")

    @classmethod
    def from_preset(
        cls,
        preset: str = "quick",
        *,
        games: int | None = None,
        prior_mu: float = 145.0,
        prior_sigma: float = 85.0,
        prior_games: int = 0,
        seat_start: int = 0,
        continued_from_career: bool = False,
        last_opponent_id: str | None = None,
        last_soft_score: float | None = None,
        window_size: int = RANK_WINDOW_SIZE,
        initial_obs: Sequence[tuple[float, float]] = (),
    ) -> "FastRankConfig":
        meta = FAST_RANK_PRESETS.get(preset) or FAST_RANK_PRESETS["single"]
        g = int(games) if games is not None else int(meta["games"])
        g = max(1, min(50, g))
        mg = min(int(meta["min_games"]), g)
        return cls(
            preset=meta["id"],
            games=g,
            min_games=mg,
            target_sigma=float(meta["target_sigma"]),
            prior_mu=float(prior_mu),
            prior_sigma=float(prior_sigma),
            prior_games=int(prior_games),
            seat_start=seat_start,
            continued_from_career=continued_from_career,
            last_opponent_id=last_opponent_id,
            last_soft_score=last_soft_score,
            window_size=max(1, int(window_size)),
            initial_obs=tuple((float(m), float(y)) for m, y in initial_obs),
        )


@dataclass(frozen=True, slots=True)
class FastRankRecord:
    """One completed fast-ranking game with live rank delta."""

    index: int
    seed: int
    seat: int
    opponent_id: str
    opponent_mu: float
    scores: tuple[int, ...]
    result: str
    margin: int
    soft_score: float
    mu_before: float
    mu_after: float
    delta_mu: float
    sigma_after: float
    tier_after: dict[str, Any]
    trace: str
    prior_off_reason: str | None = None
    forfeited: bool = False
    forfeit_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "seed": self.seed,
            "seat": self.seat,
            "opponent_id": self.opponent_id,
            "opponent_mu": round(self.opponent_mu, 2),
            "scores": list(self.scores),
            "result": self.result,
            "margin": self.margin,
            "soft_score": round(self.soft_score, 4),
            "mu_before": round(self.mu_before, 2),
            "mu_after": round(self.mu_after, 2),
            "delta_mu": round(self.delta_mu, 2),
            "sigma_after": round(self.sigma_after, 2),
            "tier_after": dict(self.tier_after),
            "trace": self.trace,
            "prior_off_reason": self.prior_off_reason,
            "forfeited": bool(self.forfeited),
            "forfeit_reason": self.forfeit_reason,
        }


class FastRankSession:
    """Fast adaptive ranking session with continuous margins, live deltas, and extend()."""

    def __init__(
        self,
        *,
        opponents: Sequence[Opponent],
        anchors: Mapping[str, float],
        directory: str | Path,
        session_id: str,
        config: FastRankConfig | None = None,
        rules: Rules = DEFAULT_RULES,
        rng: random.Random | None = None,
        trace_prior: TracePrior | None = None,
        policy_factory: Callable[[Opponent, int], Policy] | None = None,
        device: str = "cpu",
        created_at: str | None = None,
    ) -> None:
        self.opponents = tuple(opponents)
        if not self.opponents:
            raise ValueError("fast ranking needs at least one opponent")
        self.anchors = {str(k): float(v) for k, v in anchors.items()}
        self.config = config or FastRankConfig()
        self.rules = rules
        self.directory = Path(directory)
        self.session_id = session_id
        self.rng = rng or random.Random()
        self.trace_prior = trace_prior
        self.policy_factory = policy_factory
        self.device = device
        self.created_at = created_at or datetime.now().isoformat(timespec="seconds")

        self.target_games = int(self.config.games)
        self._allow_early_stop = True
        self._seats: list[int] = [
            (self.config.seat_start + i) % 2 for i in range(self.target_games)
        ]
        self._seeds: list[int] = self._draw_seeds(self.target_games)
        win_n = int(self.config.window_size)
        self._obs: list[tuple[float, float]] = [
            (float(m), float(y)) for m, y in self.config.initial_obs
        ][-win_n:]
        self._records: list[FastRankRecord] = []
        self._rows: list[tuple[dict[str, Any], float]] = []
        self._trace_mu: float | None = None
        self._trace_sigma: float | None = None
        if self._obs:
            self._mu_hat, self._sigma_hat = fit_fast_rank(
                self._obs,
                prior_mu=self.config.prior_mu,
                prior_sigma=self.config.prior_sigma,
                scale=self.config.scale,
            )
        else:
            self._mu_hat = float(self.config.prior_mu)
            self._sigma_hat = float(self.config.prior_sigma)
        self._stopped_reason: str | None = None
        self.prior_off_reason: str | None = None

    def _draw_seeds(self, count: int, existing: set[int] | None = None) -> list[int]:
        seen = set(existing or ())
        out: list[int] = []
        while len(out) < count:
            s = self.rng.randrange(1 << 32)
            if s in seen:
                continue
            seen.add(s)
            out.append(s)
        return out

    @property
    def levels(self) -> dict[str, float]:
        return {opp.id: opp.mu for opp in self.opponents}

    @property
    def records(self) -> tuple[FastRankRecord, ...]:
        return tuple(self._records)

    @property
    def mu(self) -> float:
        return self._mu_hat

    @property
    def sigma(self) -> float:
        return self._sigma_hat

    @property
    def ci_half_width(self) -> float:
        return self.config.z * self._sigma_hat

    @property
    def stopped_reason(self) -> str | None:
        return self._stopped_reason

    def begin(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._persist()

    def _stop_check(self) -> str | None:
        n = len(self._records)
        if n >= self.target_games:
            return "max_games"
        if (
            self._allow_early_stop
            and n >= self.config.min_games
            and self._sigma_hat <= self.config.target_sigma
        ):
            return "converged"
        return None

    def next_game(self) -> ScheduledGame | None:
        reason = self._stop_check()
        if reason is not None:
            self._stopped_reason = reason
            return None
        index = len(self._records)
        if self._records:
            played_ids = [r.opponent_id for r in self._records]
            last_y = self._records[-1].soft_score
        elif self.config.continued_from_career and self.config.last_opponent_id:
            played_ids = [self.config.last_opponent_id]
            last_y = self.config.last_soft_score
        else:
            played_ids = []
            last_y = None
        opp = select_fast_opponent(
            self._mu_hat,
            self._sigma_hat,
            self.opponents,
            played_ids,
            last_soft_score=last_y,
            scale=self.config.scale,
            rng=self.rng,
        )
        return ScheduledGame(
            index=index,
            opponent=opp,
            seat=self._seats[index],
            seed=self._seeds[index],
        )

    def extend(self, extra_games: int = 2) -> None:
        """Append more games to the live session so the user can keep climbing."""
        k = max(1, min(20, int(extra_games)))
        start_idx = len(self._seats)
        for i in range(k):
            self._seats.append((self.config.seat_start + start_idx + i) % 2)
        self._seeds.extend(self._draw_seeds(k, existing=set(self._seeds)))
        self.target_games = len(self._seats)
        self._allow_early_stop = False
        self._stopped_reason = None
        self._persist()

    def opponent_policy(self, scheduled: ScheduledGame) -> Policy:
        seed = policy_seed(scheduled.seed, scheduled.seat)
        if self.policy_factory is not None:
            return self.policy_factory(scheduled.opponent, seed)
        if scheduled.opponent.spec is None:
            raise ValueError(f"opponent {scheduled.opponent.id!r} has no policy spec")
        return policy_from_spec(
            scheduled.opponent.spec, self.rules, seed=seed, device=self.device
        )

    def player_labels(self, scheduled: ScheduledGame) -> list[str]:
        return session_player_labels(
            human_id=self.config.human_id,
            human_seat=scheduled.seat,
            num_players=self.rules.num_players,
            opponent=scheduled.opponent,
        )

    @staticmethod
    def _is_search_rung(opponent: Opponent) -> bool:
        return opponent.spec is not None and not buildable_by_grammar(opponent.spec)

    def commit_game(
        self,
        scheduled: ScheduledGame,
        *,
        scores: Sequence[int],
        trace: Mapping[str, Any],
        trace_path: Path,
        forfeited: bool = False,
        forfeit_reason: str | None = None,
    ) -> FastRankRecord:
        if scheduled.index != len(self._records):
            raise ValueError(
                f"scheduled game {scheduled.index} is not next ({len(self._records)} played)"
            )
        own = int(scores[scheduled.seat])
        theirs = int(scores[1 - scheduled.seat])
        margin = own - theirs
        result = "win" if margin > 0 else ("loss" if margin < 0 else "draw")
        y = soft_outcome(own, theirs, margin_weight=self.config.margin_weight)
        mu_before = self._mu_hat

        prior_off_reason: str | None = None
        if forfeited:
            if self.trace_prior is not None:
                prior_off_reason = "中途退出/断线判负，不计入轨迹先验，按负局计入排位分。"
                if self.prior_off_reason is None:
                    self.prior_off_reason = prior_off_reason
        elif self.trace_prior is not None and self._is_search_rung(scheduled.opponent):
            prior_off_reason = (
                f"第 {scheduled.index + 1} 局对手 {scheduled.opponent.id!r} 为搜索档位，"
                "该局不计入轨迹先验通道，仍完整计入得分与胜负估计。"
            )
            if self.prior_off_reason is None:
                self.prior_off_reason = prior_off_reason
        elif self.trace_prior is not None:
            try:
                row = self.trace_prior.features(dict(trace), verify=False)
                self._rows.append((row, scheduled.opponent.mu))
                self._rows = self._rows[-int(self.config.window_size) :]
                self._trace_mu = session_mean(
                    self.trace_prior.doc,
                    [r for r, _ in self._rows],
                    opponent_elos=[m for _, m in self._rows],
                )
                tp = self.trace_prior.prior_for_session(self._trace_mu, len(self._rows))
                self._trace_sigma = float(tp.sigma)
            except Exception:
                # Never break ranking if a trace prior misses a feature on a new model.
                self._trace_mu = None
                self._trace_sigma = None

        self._obs.append((float(scheduled.opponent.mu), y))
        self._obs = self._obs[-int(self.config.window_size) :]
        mu_after, sigma_after = fit_fast_rank(
            self._obs,
            prior_mu=self.config.prior_mu,
            prior_sigma=self.config.prior_sigma,
            scale=self.config.scale,
            trace_mu=self._trace_mu,
            trace_sigma=self._trace_sigma,
        )
        self._mu_hat = mu_after
        self._sigma_hat = sigma_after
        tier = tier_for_mu(mu_after)

        rec = FastRankRecord(
            index=scheduled.index,
            seed=scheduled.seed,
            seat=scheduled.seat,
            opponent_id=scheduled.opponent.id,
            opponent_mu=scheduled.opponent.mu,
            scores=tuple(int(s) for s in scores),
            result=result,
            margin=margin,
            soft_score=y,
            mu_before=mu_before,
            mu_after=mu_after,
            delta_mu=mu_after - mu_before,
            sigma_after=sigma_after,
            tier_after=tier,
            trace=trace_path.name,
            prior_off_reason=prior_off_reason,
            forfeited=bool(forfeited),
            forfeit_reason=forfeit_reason,
        )
        self._records.append(rec)
        self._stopped_reason = self._stop_check()
        self._persist()
        return rec

    def report(self) -> dict[str, Any]:
        tier = tier_for_mu(self._mu_hat)
        nearest = nearest_level(self._mu_hat, self.levels)
        ci_hw = self.ci_half_width
        wins = sum(1 for r in self._records if r.result == "win")
        losses = sum(1 for r in self._records if r.result == "loss")
        draws = sum(1 for r in self._records if r.result == "draw")
        best_opp = max(
            (r for r in self._records if r.result == "win"),
            key=lambda r: r.opponent_mu,
            default=None,
        )
        net_delta = self._mu_hat - self.config.prior_mu
        return {
            "schema": FAST_RANK_REPORT_SCHEMA,
            "version": VERSION,
            "session": {
                "id": self.session_id,
                "directory": str(self.directory),
                "report": str(self.directory / "report.json"),
                "created_at": self.created_at,
            },
            "preset": self.config.preset,
            "continued_from_career": bool(self.config.continued_from_career),
            "human": {
                "mu": round(self._mu_hat, 2),
                "sigma": round(self._sigma_hat, 2),
                "ci_half_width": round(ci_hw, 2),
                "ci95": [round(self._mu_hat - ci_hw, 2), round(self._mu_hat + ci_hw, 2)],
                "n": len(self._records),
                "total_career_games": self.config.prior_games + len(self._records),
                "net_delta": round(net_delta, 2),
                "wins": wins,
                "losses": losses,
                "draws": draws,
            },
            "tier": tier,
            "nearest_level": nearest,
            "best_win": (
                {
                    "opponent_id": best_opp.opponent_id,
                    "opponent_mu": round(best_opp.opponent_mu, 2),
                    "margin": best_opp.margin,
                }
                if best_opp is not None
                else None
            ),
            "stop": {
                "reason": self._stopped_reason or "max_games",
                "games_played": len(self._records),
                "games_target": self.target_games,
                "converged": self._sigma_hat <= self.config.target_sigma,
            },
            "prior_off_reason": self.prior_off_reason,
            "records": [r.to_dict() for r in self._records],
        }

    def progress_dict(self) -> dict[str, Any]:
        tier = tier_for_mu(self._mu_hat)
        nearest = nearest_level(self._mu_hat, self.levels)
        return {
            "session_id": self.session_id,
            "session_dir": str(self.directory),
            "preset": self.config.preset,
            "continued_from_career": bool(self.config.continued_from_career),
            "games_played": len(self._records),
            "games_total": self.target_games,
            "use_prior": self.trace_prior is not None,
            "prior_off_reason": self.prior_off_reason,
            "stopped_reason": self._stopped_reason,
            "estimate": {
                "mu": round(self._mu_hat, 2),
                "sigma": round(self._sigma_hat, 2),
                "ci_half_width": round(self.ci_half_width, 2),
                "tier": tier,
                "nearest_level": nearest,
                "converged": self._sigma_hat <= self.config.target_sigma,
                "net_delta": round(self._mu_hat - self.config.prior_mu, 2),
            },
            "records": [r.to_dict() for r in self._records],
        }

    def finish(self, reason: str | None = None) -> dict[str, Any] | None:
        self._stopped_reason = reason or self._stopped_reason or "max_games"
        if not self._records:
            self._persist()
            return None
        rep = self.report()
        self._write_json("report.json", rep)
        self._persist()
        return rep

    def _session_document(self) -> dict[str, Any]:
        return {
            "schema": FAST_RANK_SCHEMA,
            "version": VERSION,
            "id": self.session_id,
            "created_at": self.created_at,
            "directory": str(self.directory),
            "config": asdict(self.config),
            "target_games": self.target_games,
            "allow_early_stop": self._allow_early_stop,
            "mu_hat": round(self._mu_hat, 4),
            "sigma_hat": round(self._sigma_hat, 4),
            "stopped_reason": self._stopped_reason,
            "games": [r.to_dict() for r in self._records],
        }

    def _write_json(self, name: str, doc: Mapping[str, Any]) -> Path:
        path = self.directory / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)
        return path

    def _persist(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._write_json("session.json", self._session_document())
