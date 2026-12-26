"""The web table session: one human, free play or a fast ranking session.

:class:`TableSession` is the stateful core behind ``7g523-web``.  It wraps the
*real* engine and the *real* fast-ranking pipeline:

* **free play** — one game against a chosen pool rung; the human seat is driven
  externally through :meth:`TableSession.apply_action`, the opponent seats by
  their :class:`~seven523.policies.Policy`.  The base model is the chosen
  opponent and the optional plugin's search wrapper still takes per-game t/K.
* **ranking** — a :class:`~seven523.placement.FastRankSession` driven one game
  at a time, using continuous margin soft-likelihood updates and persistent
  per-account career profiles.

Free play builds its opponent through :meth:`TableSession.free_play_policy`,
whose optional :attr:`WebConfig.policy_factory` seam lets a run-local plugin
wrap ``ckpt:`` specs (e.g. the O4-lite search deployment) without this module
importing it.

The browser never sees the engine: every read goes through :meth:`snapshot`,
which projects the human's :class:`~seven523.game.View` (ADR-0002) into the
JSON shape :mod:`seven523.web.view` owns.  All mutations are serialised by an
internal lock because the HTTP layer is threaded; games are short and the
human is the only driver.
"""
from __future__ import annotations

import atexit
import json
import math
import random
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..actions import resolve
from ..cards import NUM_CARDS, card_key, point_value
from ..combos import ComboKind
from ..game import Game, GameState, StepResult, View
from ..match import Match, TurnHook
from ..placement import (
    COLD_START_MU,
    COLD_START_SIGMA,
    FAST_RANK_PRESETS,
    RANK_TIERS,
    RANK_WINDOW_SIZE,
    SIGMA_FLOOR,
    SIGMA_MAX,
    FastRankConfig,
    FastRankSession,
    Opponent,
    ScheduledGame,
    load_opponents,
    new_session_id,
    session_player_labels,
)
from ..placement.fast_rank import score_trace_with_policy, twin_deal_luck
from ..policies import (
    SCRIPTED_SPECS,
    Policy,
    buildable_by_grammar,
    is_npz_spec,
    policy_from_spec,
)
from ..prior import TracePrior
from ..record import policy_seed
from ..rules import DEFAULT_RULES, RULES_REVISION, Rules
from ..study import load_manifest
from ..trace import (
    build_trace,
    initial_snapshot,
    load_trace,
    rules_from_json,
    save_trace,
    step_record,
    trace_filename,
)
from ..universal import rules_for_table
from .profile import AccountManager, ProfileStore
from .replay import build_replay_document
from .view import (
    card_json,
    combo_json,
    combo_label,
    counter_json,
    hand_key,
    legal_actions,
    play_json,
    seat_names,
)

__all__ = [
    "PROTO_VERSION",
    "TableSession",
    "WebConfig",
    "WebError",
    "npnet_available",
    "torch_available",
]

#: Bumped whenever the JSON API gains a field the page depends on.  The page
#: warns when it talks to an older server process (static files hot-reload,
#: the Python process does not), so a stale server cannot silently change
#: behaviour.  v3: ``/api/config`` gained ``search``.  v4: ``/api/config``
#: gained ``twin`` and ``/api/continue`` became ``continue_round``.  v5:
#: ``/api/config`` gained ``plugin`` / ``rated_rungs`` / ``unrated`` and the
#: snapshot gained ``series``.  v6: the rated/unrated paths were deleted and
#: placement uses the one merged manifest pool.  v7: the free-play search
#: wrapper is single-model and its ``options`` may declare float knobs
#: (``outcome_blend`` / beta).  v8: free play gained the opt-in live
#: ``estimate`` readout (snapshot field + start flag).  v9: universal (N, H)
#: table settings in free play, fast adaptive ``ranking`` mode with session
#: extension, and persistent career ``profile`` / achievements endpoints.
PROTO_VERSION = 9

WEB_N_MIN = 2
WEB_N_MAX = 4
WEB_H_MIN = 5
WEB_H_MAX = 9

UNIVERSAL_TABLE_PRESETS: tuple[dict[str, Any], ...] = (
    {"id": "2x7", "label": "经典 2×7", "num_players": 2, "hand_size": 7, "ood": False},
    {"id": "3x7", "label": "三人 3×7", "num_players": 3, "hand_size": 7, "ood": False},
    {"id": "4x7", "label": "四人 4×7", "num_players": 4, "hand_size": 7, "ood": False},
)


class WebError(Exception):
    """A client-visible HTTP error; the server maps ``status`` onto the reply."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def torch_available() -> bool:
    """Whether PyTorch ``.pt`` opponents can be loaded in this interpreter."""
    import importlib.util

    return importlib.util.find_spec("torch") is not None


def npnet_available() -> bool:
    """Whether pure-NumPy ``.npz`` opponents can be loaded in this interpreter."""
    import importlib.util

    return importlib.util.find_spec("numpy") is not None


def spec_requires_torch(spec: str | None) -> bool:
    """Whether ``spec`` requires PyTorch (``.pt`` or non-grammar search spec)."""
    if not spec or spec in SCRIPTED_SPECS or is_npz_spec(spec):
        return False
    return spec.startswith("ckpt:") or not buildable_by_grammar(spec)


def require_torch(spec: str | None, label: str) -> None:
    """Refuse an opponent early when its required neural runtime is missing.

    ``.npz`` checkpoints use pure NumPy (no PyTorch needed); ``.pt`` rungs and
    admitted ``rolloutt:`` search rungs need PyTorch.
    """
    if not spec:
        return
    if is_npz_spec(spec):
        if not npnet_available():
            raise WebError(f"对手 {label} 需要 numpy 推理运行时")
        return
    if torch_available():
        return
    if spec.startswith("ckpt:") or not buildable_by_grammar(spec):
        raise WebError(
            f"对手 {label} 需要 torch（本解释器找不到 torch；"
            f"用 uv run --group train … 启动）"
        )


@dataclass(frozen=True, slots=True)
class WebConfig:
    """Where the web table reads its pool/prior from and writes artifacts to."""

    manifest: Path
    prior: Path | None = None
    device: str = "cpu"
    #: Placement sessions land here, one ``session-<stamp>/`` directory each.
    sessions_dir: Path = Path("traces/ranked")
    #: Free-play traces land under ``free_traces_dir/<run-id>/``.
    free_traces_dir: Path = Path("traces/free")
    #: Persistent career profile, saved rank scores, and achievements JSON.
    profile_path: Path = Path("traces/profile.json")
    #: Server RNG seed for dealing; ``None`` is random.
    seed: int | None = None
    #: Free-play policy seam: ``(spec, rules, policy_seed, search) -> Policy``.
    #: ``None`` means the shared :func:`~seven523.policies.policy_from_spec`
    #: grammar on ``device``; a run-local search launcher injects its wrapper
    #: factory here and receives the validated per-game search parameters.
    policy_factory: Callable[[str, Rules, int, Mapping[str, Any]], Policy] | None = None
    #: Metadata for the injected search wrapper (``None`` = raw pool).  The page
    #: renders ``label`` / ``note`` / ``presets`` and validates against
    #: ``options`` (``key -> {min, max, default, type?}``; ``type="float"``
    #: admits fractional values such as the outcome blend); the server treats
    #: only ``options`` structurally, the rest is opaque JSON.
    search: Mapping[str, Any] | None = None
    #: Optional capability predicate for manifest specs (``None`` = no gate);
    #: passed through to :func:`~seven523.placement.load_opponents`.
    can_build_spec: Callable[[str | None], bool] | None = None
    #: Opaque plugin provenance block for ``/api/config`` (source/error/…).
    plugin: Mapping[str, Any] | None = None


@dataclass
class _CurrentGame:
    """One step-driven ranking game in flight."""

    scheduled: ScheduledGame
    match: Match
    record: dict[str, Any]


class TableSession:
    """One live human table: at most one free game or ranking session."""

    def __init__(
        self,
        web_config: WebConfig,
        *,
        opponents: Sequence[Opponent],
        anchors: Mapping[str, float],
        prior: TracePrior | None,
        search_configs: Mapping[str, Mapping[str, Any]] | None = None,
        opponent_labels: Mapping[str, str] | None = None,
        opponent_mu_by_players: Mapping[str, Mapping[str, float]] | None = None,
        rules: Rules = DEFAULT_RULES,
        rng: random.Random | None = None,
        run_id: str | None = None,
    ) -> None:
        if not opponents:
            raise ValueError("the web table needs at least one opponent")
        self.web_config = web_config
        self.rules = rules
        self.opponents = tuple(opponents)
        #: Measured search identities per opponent id (free-play defaults).
        self.search_configs = {
            str(id_): dict(config)
            for id_, config in (search_configs or {}).items()
        }
        #: Optional human-friendly display labels per opponent id.
        self.opponent_labels = {
            str(id_): str(label).strip()
            for id_, label in (opponent_labels or {}).items()
            if str(label).strip()
        }
        #: Optional per-player-count (N=2/3/4) calibrated ratings per opponent id.
        self.opponent_mu_by_players: dict[str, dict[str, float]] = {}
        for id_, by_n in (opponent_mu_by_players or {}).items():
            parsed = {
                str(n_key): float(mu_val)
                for n_key, mu_val in by_n.items()
                if mu_val is not None
            }
            if parsed:
                self.opponent_mu_by_players[str(id_)] = parsed
        self.anchors = {str(key): float(value) for key, value in anchors.items()}
        self.prior = prior
        self.rng = rng or random.Random(web_config.seed)
        self.run_id = run_id or datetime.now().strftime("run-%Y%m%d-%H%M%S")
        self.opponent_by_id = {opponent.id: opponent for opponent in self.opponents}
        self.account_manager = AccountManager(web_config.profile_path)
        self._universal_spec_cache: dict[str, bool] = {}
        self._best_model_cache: dict[
            tuple[int, int, bool], tuple[Any, str, str] | None
        ] = {}
        self.lock = threading.RLock()
        self.manifest_warnings: list[str] = []
        # Crash recovery: settle any ranked game left in-flight by a hard exit.
        self.profile_store.resolve_pending_ranked_game(reason="crash_recovery")
        self.reset()
        self._register_exit_hook()

    def _register_exit_hook(self) -> None:
        ref = weakref.ref(self)

        def _on_exit() -> None:
            tbl = ref()
            if tbl is not None:
                try:
                    tbl.close(reason="program_exit")
                except Exception:
                    pass

        atexit.register(_on_exit)

    @property
    def profile_store(self) -> ProfileStore:
        """Active account's profile store (or guest profile when signed out)."""
        return self.account_manager.active_store()

    @classmethod
    def from_config(cls, web_config: WebConfig) -> "TableSession":
        """Load the opponent manifest (and prior, when configured) from disk."""
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # A server without an injected capability gate can build exactly
            # the stock ``random``/``ckpt:`` grammar: anything else (a
            # manifest ``rolloutt:`` search rung) is skipped with a warning by
            # ``load_opponents`` instead of crashing mid-session.
            manifest = load_manifest(web_config.manifest)
            # Resolve relative ckpt:/rolloutt: paths against manifest.parent when
            # running from outside the bundle directory (e.g. repo root).
            base_dir = web_config.manifest.resolve().parent
            cwd_dir = Path.cwd().resolve()

            def _resolve_spec(spec: Any) -> Any:
                if not isinstance(spec, str):
                    return spec
                for prefix in ("ckpt:", "rolloutt:"):
                    if spec.startswith(prefix):
                        raw = spec[len(prefix) :].strip()
                        if not raw or Path(raw).is_absolute() or Path(raw).is_file():
                            return spec
                        candidate = (base_dir / raw).resolve()
                        if candidate.is_file():
                            try:
                                rel = candidate.relative_to(cwd_dir).as_posix()
                            except ValueError:
                                rel = candidate.as_posix()
                            return f"{prefix}{rel}"
                return spec

            raw_subjects = manifest.get("subjects")
            if isinstance(raw_subjects, list):
                resolved_subjects = []
                for entry in raw_subjects:
                    if isinstance(entry, Mapping):
                        copied = dict(entry)
                        if "spec" in copied:
                            copied["spec"] = _resolve_spec(copied["spec"])
                        sc = copied.get("search_config")
                        if isinstance(sc, Mapping) and "rollout_opponent" in sc:
                            sc_copy = dict(sc)
                            sc_copy["rollout_opponent"] = _resolve_spec(
                                sc_copy["rollout_opponent"]
                            )
                            copied["search_config"] = sc_copy
                        resolved_subjects.append(copied)
                    else:
                        resolved_subjects.append(entry)
                manifest = {**manifest, "subjects": resolved_subjects}

            opponents, anchors = load_opponents(
                manifest,
                rules=DEFAULT_RULES,
                can_build=web_config.can_build_spec or buildable_by_grammar,
            )
        search_configs = {
            str(entry["id"]): entry["search_config"]
            for entry in manifest.get("subjects") or []
            if isinstance(entry, Mapping)
            and entry.get("id") is not None
            and "search_config" in entry
        }
        opponent_labels = {
            str(entry["id"]): str(entry["label"]).strip()
            for entry in manifest.get("subjects") or []
            if isinstance(entry, Mapping)
            and entry.get("id") is not None
            and isinstance(entry.get("label"), str)
            and entry["label"].strip()
        }
        opponent_mu_by_players: dict[str, dict[str, float]] = {}
        top_levels_by_players = manifest.get("levels_by_players")
        if isinstance(top_levels_by_players, Mapping):
            for n_key, lvl_map in top_levels_by_players.items():
                if not isinstance(lvl_map, Mapping):
                    continue
                for opp_id, mu_val in lvl_map.items():
                    if isinstance(mu_val, (int, float)):
                        opponent_mu_by_players.setdefault(str(opp_id), {})[
                            str(n_key)
                        ] = float(mu_val)
        for entry in manifest.get("subjects") or []:
            if not isinstance(entry, Mapping) or entry.get("id") is None:
                continue
            by_p = entry.get("mu_by_players")
            if isinstance(by_p, Mapping):
                parsed = {
                    str(n_key): float(mu_val)
                    for n_key, mu_val in by_p.items()
                    if isinstance(mu_val, (int, float))
                }
                if parsed:
                    opponent_mu_by_players.setdefault(str(entry["id"]), {}).update(
                        parsed
                    )
        prior = None
        if web_config.prior is not None:
            prior = TracePrior.load(web_config.prior)
        session = cls(
            web_config,
            opponents=opponents,
            anchors=anchors,
            prior=prior,
            search_configs=search_configs,
            opponent_labels=opponent_labels,
            opponent_mu_by_players=opponent_mu_by_players,
        )
        session.manifest_warnings = [str(warning.message) for warning in caught]
        return session

    # -- lifecycle ---------------------------------------------------------

    def reset(self) -> None:
        """Drop the live game; keep the loaded pool/prior/profile."""
        self.mode: str | None = None
        self.phase = "idle"
        self.error: str | None = None
        self.active_rules: Rules = self.rules
        self.match: Match | None = None
        self.game: Game | None = None
        self.view: View | None = None
        self.state: GameState | None = None
        self.human_seat = 0
        self.opponent: Opponent | None = None
        self.opponent_is_custom = False
        self.seed: int | None = None
        self.names: list[str] = ["你", "对手"]
        self.log: list[dict[str, Any]] = []
        self.record: dict[str, Any] | None = None
        self.trace_path: str | None = None
        self.result: dict[str, Any] | None = None
        self.newly_unlocked: list[dict[str, Any]] = []
        self.turn = 0
        self.tricks_completed = 0
        self.game_feats: dict[str, Any] = self._empty_game_feats()
        self.highlights: list[dict[str, Any]] = []
        self.highlight_seq = 0
        self.game_index = 0
        self.games_total = 0
        self.ranking_driver: _FastRankDriver | None = None
        self.ranking_session: FastRankSession | None = None
        self.report: dict[str, Any] | None = None
        self.stopped_reason: str | None = None
        #: Effective free-play search parameters for the live game.
        self.search: dict[str, float] = {}
        self.free_search_enabled = False
        #: The built opponent policy of the live free game.
        self.free_policy: Policy | None = None
        #: Whether the live free game opted into the model estimate panel.
        self.show_estimate = False
        #: Whether the live free game opted into the card counter panel.
        self.show_counter = True

    # -- config ------------------------------------------------------------

    def opponent_label(self, opponent_id: str) -> str:
        """Display label for ``opponent_id`` (falls back to the raw id)."""
        return self.opponent_labels.get(opponent_id, opponent_id)

    def _is_universal_spec(self, spec: str | None) -> bool:
        """Torch-free cached check for whether ``spec`` plays arbitrary ``(N, H)`` tables."""
        if not spec or spec in SCRIPTED_SPECS:
            return True
        if spec in self._universal_spec_cache:
            return self._universal_spec_cache[spec]
        result = False
        if spec.startswith("rolloutt:"):
            result = False
        elif is_npz_spec(spec):
            from ..npnet import is_universal_npz

            raw = spec[len("ckpt:") :].strip()
            candidates = (Path(raw), self.web_config.manifest.parent / raw)
            result = any(is_universal_npz(c) for c in candidates)
        elif spec.startswith("ckpt:"):
            raw = spec[len("ckpt:") :].strip()
            p = Path(raw)
            if not p.is_file():
                p = self.web_config.manifest.parent / raw
            args_file = p.parent / "args.json"
            if args_file.is_file():
                try:
                    doc = json.loads(args_file.read_text(encoding="utf-8"))
                    if isinstance(doc, Mapping) and "nh_tables" in doc:
                        result = True
                except Exception:
                    pass
            if not result and p.is_file() and torch_available():
                try:
                    from ..universal_net import is_universal_checkpoint

                    result = bool(is_universal_checkpoint(p))
                except Exception:
                    result = False
        self._universal_spec_cache[spec] = result
        return result

    def _supports_search(self, spec: str | None) -> bool:
        """Whether the active search plugin can wrap ``spec`` on classic 2x7."""
        if self.web_config.search is None or self.web_config.policy_factory is None:
            return False
        if not spec or spec in SCRIPTED_SPECS:
            return False
        if self._is_universal_spec(spec):
            return False
        # Only plugins that explicitly support NumPy .npz models (e.g. builtin
        # C99 expectimax) can wrap .npz; PyTorch search plugins like
        # o4lite-search (even when fast_engine=True) cannot.
        supports_npz = bool((self.web_config.search or {}).get("supports_npz")) or (
            (self.web_config.plugin or {}).get("source") == "builtin:c_expectimax"
        )
        if not supports_npz:
            if is_npz_spec(spec):
                return False
            if spec.startswith("rolloutt:") and spec.lower().endswith(".npz"):
                return False
        return True

    def _can_call_policy_factory(self, spec: str | None) -> bool:
        """Whether ``free_play_policy`` should route ``spec`` through ``policy_factory``."""
        if self.web_config.policy_factory is None:
            return False
        if not spec or spec in SCRIPTED_SPECS:
            return True
        if self._is_universal_spec(spec):
            return False
        supports_npz = bool((self.web_config.search or {}).get("supports_npz")) or (
            (self.web_config.plugin or {}).get("source") == "builtin:c_expectimax"
        )
        if not supports_npz:
            if is_npz_spec(spec):
                return False
            if spec.startswith("rolloutt:") and spec.lower().endswith(".npz"):
                return False
        return True

    def config_document(self) -> dict[str, Any]:
        """The ``GET /api/config`` payload: the pool, prior and capabilities."""
        with self.lock:
            opponents = [
                {
                    "id": opponent.id,
                    **(
                        {"label": self.opponent_labels[opponent.id]}
                        if opponent.id in self.opponent_labels
                        else {}
                    ),
                    "mu": opponent.mu,
                    **(
                        {"mu_by_players": dict(self.opponent_mu_by_players[opponent.id])}
                        if opponent.id in self.opponent_mu_by_players
                        else {}
                    ),
                    "sigma": opponent.sigma,
                    "anchor": bool(opponent.anchor),
                    "spec": opponent.spec,
                    "universal": self._is_universal_spec(opponent.spec),
                    "searchable": self._supports_search(opponent.spec),
                    **(
                        {"search_config": dict(self.search_configs[opponent.id])}
                        if opponent.id in self.search_configs
                        else {}
                    ),
                }
                for opponent in self.opponents
            ]
            return {
                "proto_version": PROTO_VERSION,
                "manifest": str(self.web_config.manifest),
                "rules_revision": RULES_REVISION,
                "num_players": self.rules.num_players,
                "hand_size": self.rules.hand_size,
                "universal_domain": {
                    "n_min": WEB_N_MIN,
                    "n_max": WEB_N_MAX,
                    "h_min": WEB_H_MIN,
                    "h_max": WEB_H_MAX,
                    "deck_size": NUM_CARDS,
                    "presets": list(UNIVERSAL_TABLE_PRESETS),
                },
                "rank_tiers": list(RANK_TIERS),
                "ranking_presets": list(FAST_RANK_PRESETS.values()),
                "profile": self._profile_with_career_records(),
                "account_state": self.accounts_document(),
                "opponents": opponents,
                "anchors": dict(self.anchors),
                "games_options": [2, 4, 6, 10],
                "prior": (
                    None
                    if self.prior is None
                    else {"path": str(self.web_config.prior), **self.prior.meta()}
                ),
                "torch": torch_available(),
                "npnet": npnet_available(),
                "search": (
                    None
                    if self.web_config.search is None
                    else dict(self.web_config.search)
                ),
                "plugin": (
                    None
                    if self.web_config.plugin is None
                    else dict(self.web_config.plugin)
                ),
                "warnings": list(self.manifest_warnings),
            }

    # -- starting sessions ---------------------------------------------------

    def start(self, request: Mapping[str, Any]) -> None:
        """Start a free game or fast ranking session."""
        with self.lock:
            # Never allow starting a new game to dodge an in-flight ranked loss.
            if (
                self.mode == "ranking"
                and self.ranking_driver is not None
                and self.ranking_driver.current is not None
            ):
                self.ranking_driver.forfeit_current(reason="abandoned_restart")
                if not self.ranking_driver.finished:
                    self.ranking_driver.finish("abandoned_restart")
            mode = str(request.get("mode") or "")
            if mode == "free":
                self._start_free(request)
            elif mode == "ranking":
                self._start_ranking(request)
            else:
                raise WebError(f"unknown mode {mode!r}")

    def _seed_from(self, request: Mapping[str, Any]) -> int:
        raw = request.get("seed")
        if raw in (None, ""):
            return self.rng.randrange(1 << 32)
        try:
            return int(raw)
        except (TypeError, ValueError) as exc:
            raise WebError(f"seed 需要是整数：{raw!r}") from exc

    def normalize_search(
        self,
        raw: Any,
        *,
        pinned: Mapping[str, Any] | None = None,
    ) -> dict[str, float]:
        """Validate a free-play ``search`` request against the launcher options.

        ``WebConfig.search["options"]`` declares ``key -> {min, max, default}``
        (plus ``type: "float"`` for fractional knobs); every declared key is
        returned with the request value or a default, so the factory always
        sees one complete parameter document.  ``pinned`` (the selected
        subject's published ``search_config``) supplies the default for a
        measured search rung, so omitting a knob plays the rung's measured
        identity while an explicit request value still overrides it.  A
        request with an unknown key or an out-of-range / wrongly-typed value
        is refused before any game state changes.
        """
        meta = self.web_config.search
        if meta is None:
            if raw:
                raise WebError(
                    "服务端未启用搜索包装：用 runs/o4lite-search/web_search.py 启动"
                )
            return {}
        options = meta.get("options") or {}
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise WebError(f"search 需要是对象：{raw!r}")
        unknown = set(raw) - set(options)
        if unknown:
            raise WebError(f"未知搜索参数：{sorted(unknown)}")
        pinned = pinned or {}
        effective: dict[str, float] = {}
        for key, spec in options.items():
            value = raw.get(key, pinned.get(key, spec.get("default")))
            if isinstance(value, bool):
                raise WebError(f"搜索参数 {key} 需要是数字：{value!r}")
            if str(spec.get("type") or "int") == "float":
                try:
                    number = float(value)
                except (TypeError, ValueError) as exc:
                    raise WebError(
                        f"搜索参数 {key} 需要是数字：{value!r}"
                    ) from exc
                low, high = float(spec["min"]), float(spec["max"])
                if not math.isfinite(number) or not low <= number <= high:
                    raise WebError(
                        f"搜索参数 {key} 越界：{number:g}（允许 {low:g}..{high:g}）"
                    )
                effective[key] = number
                continue
            try:
                number = int(value)
            except (TypeError, ValueError) as exc:
                raise WebError(f"搜索参数 {key} 需要是整数：{value!r}") from exc
            low, high = int(spec["min"]), int(spec["max"])
            if not low <= number <= high:
                raise WebError(f"搜索参数 {key} 越界：{number}（允许 {low}..{high}）")
            effective[key] = number
        return effective

    def free_play_policy(
        self,
        spec: str,
        seed: int,
        search: Mapping[str, Any] | None = None,
    ) -> Policy:
        """Build one free-play opponent policy from its spec.

        The single seam the search launcher injects through: the default is
        the shared ``random`` / ``ckpt:<path>`` grammar, an injected factory
        may wrap ``ckpt:`` specs with the per-game search parameters (see
        :attr:`WebConfig.policy_factory`).
        """
        factory = self.web_config.policy_factory
        if factory is not None:
            return factory(spec, self.active_rules, seed, dict(search or {}))
        return policy_from_spec(
            spec, self.active_rules, seed=seed, device=self.web_config.device
        )

    def _manifest_policy_factory(
        self,
    ) -> Callable[[Opponent, int], Policy] | None:
        """Per-opponent factory for the shared placement pool.

        Only specs outside the stock grammar (search rungs admitted through
        :attr:`WebConfig.can_build_spec`) go through the injected factory with
        its pinned deployment defaults; raw rungs and the anchor keep
        :func:`~seven523.policies.policy_from_spec` so a rated raw opponent is
        never silently wrapped in search.  ``None`` when no factory is
        injected (the pool then contains only grammar-buildable specs).
        """
        factory = self.web_config.policy_factory
        if factory is None:
            return None
        rules = self.rules
        device = self.web_config.device

        def build(opponent: Opponent, seed: int) -> Policy:
            spec = opponent.spec
            if spec is None:
                raise ValueError(
                    f"opponent {opponent.id!r} has no policy spec in the manifest"
                )
            if buildable_by_grammar(spec):
                return policy_from_spec(spec, rules, seed=seed, device=device)
            # Search rungs carry no per-game overrides here: the injected
            # factory owns the manifest's pinned ``search_config`` and builds
            # the exact measured identity (the ``search`` mapping is empty).
            return factory(spec, rules, seed, {})

        return build

    def local_checkpoints(self) -> list[dict[str, Any]]:
        """Discover local ``runs/**/agent.pt`` and ``models/**/*.npz`` models."""
        root = Path.cwd().resolve()
        found: list[tuple[float, dict[str, Any]]] = []
        manifest_specs = {
            opponent.spec for opponent in self.opponents if opponent.spec
        }
        for sc in self.search_configs.values():
            ro = sc.get("rollout_opponent")
            if isinstance(ro, str) and ro:
                manifest_specs.add(ro)
        runs_dir = root / "runs"
        if runs_dir.is_dir():
            for path in runs_dir.rglob("agent.pt"):
                if not path.is_file():
                    continue
                try:
                    rel = path.relative_to(root).as_posix()
                except ValueError:
                    continue
                run_name = path.parent.name
                if run_name.startswith(("smoke_", "bench_")):
                    continue
                spec = f"ckpt:{rel}"
                if spec in manifest_specs:
                    continue
                if not self._is_universal_spec(spec):
                    continue
                clean_id = run_name.split("__", 1)[0]
                group = (
                    path.parent.parent.name
                    if path.parent.parent != runs_dir
                    else "runs"
                )
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    mtime = 0.0
                found.append(
                    (
                        mtime,
                        {
                            "id": clean_id,
                            "run": run_name,
                            "group": group,
                            "path": rel,
                            "spec": spec,
                            "mtime": int(mtime),
                            "universal": self._is_universal_spec(spec),
                            "searchable": self._supports_search(spec),
                        },
                    )
                )
        for models_dir, grp in (
            (root / "models", "models"),
            (root / "packaging" / "bundle" / "models", "bundle"),
        ):
            if not models_dir.is_dir():
                continue
            for path in models_dir.rglob("*.npz"):
                if not path.is_file():
                    continue
                try:
                    rel = path.relative_to(root).as_posix()
                except ValueError:
                    continue
                spec = f"ckpt:{rel}"
                if spec in manifest_specs:
                    continue
                if not self._is_universal_spec(spec):
                    continue
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    mtime = 0.0
                found.append(
                    (
                        mtime,
                        {
                            "id": path.stem,
                            "run": path.stem,
                            "group": grp,
                            "path": rel,
                            "spec": spec,
                            "mtime": int(mtime),
                            "universal": self._is_universal_spec(spec),
                            "searchable": self._supports_search(spec),
                        },
                    )
                )
        found.sort(
            key=lambda item: (1 if item[1].get("universal") else 0, item[0]),
            reverse=True,
        )
        return [entry for _, entry in found[:40]]

    def _resolve_custom_opponent(
        self, custom_spec: str, custom_label: str | None = None
    ) -> Opponent:
        """Validate a user-chosen ``ckpt:<path>`` spec inside the workspace."""
        spec = custom_spec.strip()
        if not spec.startswith("ckpt:"):
            raise WebError("自定义对手必须以 ckpt: 开头（例如 ckpt:runs/.../agent.pt）")
        raw_path = spec[5:].strip()
        if not raw_path:
            raise WebError("自定义 ckpt 路径不能为空")
        root = Path.cwd().resolve()
        candidate = (root / raw_path).resolve()
        try:
            rel = candidate.relative_to(root)
        except ValueError as exc:
            raise WebError("自定义 ckpt 必须位于当前项目目录内") from exc
        if candidate.suffix not in (".pt", ".npz") or not candidate.is_file():
            raise WebError(f"找不到 checkpoint 文件：{raw_path}")
        resolved_spec = f"ckpt:{rel.as_posix()}"
        if not self._is_universal_spec(resolved_spec):
            raise WebError("仅支持通用 (N, H) 模型；旧版 2×7 单规则模型仅作研究用途")
        label = (custom_label or "").strip()
        if not label:
            parent_name = candidate.parent.name
            label = (
                parent_name.split("__", 1)[0]
                if candidate.name == "agent.pt" and parent_name
                else candidate.stem
            )
        return Opponent(id=label[:48], mu=0.0, spec=resolved_spec)

    def _start_free(self, request: Mapping[str, Any]) -> None:
        self.reset()
        # Universal (N, H) table configuration
        raw_n = request.get("num_players", self.rules.num_players)
        raw_h = request.get("hand_size", self.rules.hand_size)
        try:
            n_players = int(raw_n)
            hand_size = int(raw_h)
        except (TypeError, ValueError) as exc:
            raise WebError(f"num_players / hand_size 需要是整数：{raw_n!r}, {raw_h!r}") from exc
        if not (WEB_N_MIN <= n_players <= WEB_N_MAX) or not (WEB_H_MIN <= hand_size <= WEB_H_MAX):
            raise WebError(
                f"牌桌规格仅支持 {WEB_N_MIN}..{WEB_N_MAX} 人、{WEB_H_MIN}..{WEB_H_MAX} 张手牌"
                f"（当前 {n_players}×{hand_size}）"
            )
        if n_players == DEFAULT_RULES.num_players and hand_size == DEFAULT_RULES.hand_size:
            active_rules = DEFAULT_RULES
        else:
            try:
                active_rules = rules_for_table(n_players, hand_size)
            except ValueError as exc:
                raise WebError(str(exc)) from exc
        is_classic = active_rules == DEFAULT_RULES

        custom_spec = request.get("custom_spec")
        is_custom = False
        if custom_spec not in (None, ""):
            if not isinstance(custom_spec, str):
                raise WebError("custom_spec 需要是字符串")
            custom_label = request.get("custom_label")
            opponent = self._resolve_custom_opponent(
                custom_spec,
                custom_label if isinstance(custom_label, str) else None,
            )
            is_custom = True
        else:
            opponent_id = str(request.get("opponent_id") or "random")
            found_opp = self.opponent_by_id.get(opponent_id)
            if found_opp is None:
                raise WebError(f"未知对手 {opponent_id!r}")
            opponent = found_opp
        require_torch(opponent.spec, opponent.id)
        if not is_classic and not self._is_universal_spec(opponent.spec):
            raise WebError(
                f"对手 {self.opponent_label(opponent.id)} 仅支持经典 2×7；"
                f"{n_players}×{hand_size} 牌桌请选择通用模型（如 Lv.8 万象宗师）或 RandomBot"
            )

        raw_seat = request.get("seat", 0)
        if raw_seat == "random" or raw_seat == -1 or raw_seat == "-1":
            seat = self.rng.randrange(active_rules.num_players)
        else:
            try:
                seat = int(raw_seat)
            except (TypeError, ValueError) as exc:
                raise WebError(f"seat 需要是 0..{active_rules.num_players - 1} 或 -1（随机）") from exc
            if not 0 <= seat < active_rules.num_players:
                raise WebError(f"seat 越界：{seat}（允许 0..{active_rules.num_players - 1}）")
        seed = self._seed_from(request)
        raw_use_search = request.get("use_search")
        if raw_use_search is not None and not isinstance(raw_use_search, bool):
            raise WebError(f"use_search 需要是布尔值：{raw_use_search!r}")
        if self.web_config.search is None and request.get("search"):
            raise WebError(
                "服务端未启用搜索包装：用 runs/o4lite-search/web_search.py 启动"
            )
        if not is_classic and (raw_use_search is True or request.get("search")):
            raise WebError("搜索包装仅支持经典 2×7，通用多人数/手牌局请关闭搜索使用 Raw 神经推理")
        if raw_use_search is False and request.get("search"):
            raise WebError("已关闭搜索（use_search=false），不能同时传 search 参数")
        show_estimate = request.get("estimate", False)
        if not isinstance(show_estimate, bool):
            raise WebError(f"estimate 需要是布尔值：{show_estimate!r}")
        show_counter = request.get("counter", True)
        if not isinstance(show_counter, bool):
            raise WebError(f"counter 需要是布尔值：{show_counter!r}")

        self.active_rules = active_rules
        raw_spec = opponent.spec or "random"
        factory_ok = self._can_call_policy_factory(raw_spec)
        disable_search = (raw_use_search is False) or (not is_classic) or (
            self.web_config.policy_factory is not None and not factory_ok
        )
        if disable_search:
            search = {}
            if raw_spec.startswith("rolloutt:"):
                raw_spec = "ckpt:" + raw_spec[len("rolloutt:") :]
            policies: list[Policy | None] = [
                None
                if index == seat
                else policy_from_spec(
                    raw_spec,
                    active_rules,
                    seed=policy_seed(seed, index),
                    device=self.web_config.device,
                )
                for index in range(active_rules.num_players)
            ]
            primary_policy = next((p for p in policies if p is not None), None)
            self.free_search_enabled = False
        else:
            search = self.normalize_search(
                request.get("search"), pinned=self.search_configs.get(opponent.id)
            )
            policies = [
                None
                if index == seat
                else self.free_play_policy(
                    raw_spec, policy_seed(seed, index), search
                )
                for index in range(active_rules.num_players)
            ]
            primary_policy = next((p for p in policies if p is not None), None)
            self.free_search_enabled = self.web_config.search is not None

        self.mode = "free"
        self.human_seat = seat
        self.opponent = opponent
        self.opponent_is_custom = is_custom
        self.seed = seed
        self.search = search
        self.free_policy = primary_policy
        self.show_estimate = show_estimate
        self.show_counter = show_counter
        self.names = seat_names(
            seat,
            active_rules.num_players,
            opponent.id if is_custom else self.opponent_label(opponent.id),
        )
        self.game_index = 1
        self.games_total = 1
        self.begin_match(Match(active_rules, policies, rng=random.Random(seed)))
        self.advance()

    def _start_ranking(self, request: Mapping[str, Any]) -> None:
        """Start a fast adaptive ranking session (supports 1-game & career continuation)."""
        self.reset()
        raw_games = request.get("games")
        games: int | None = None
        if raw_games not in (None, ""):
            try:
                games = int(raw_games)
            except (TypeError, ValueError) as exc:
                raise WebError("games 需要是整数") from exc
            if not 1 <= games <= 50:
                raise WebError("games 需要位于 1..50 之间")

        raw_preset = str(request.get("preset") or "").strip().lower()
        if raw_preset in FAST_RANK_PRESETS:
            preset = raw_preset
        else:
            preset = "single" if games in (None, 1) else "quick"

        raw_use_prior = request.get("use_prior")
        if raw_use_prior is not None:
            use_prior = bool(raw_use_prior)
            self.profile_store.set_preferences(use_prior=use_prior)
        else:
            saved_pref = (self.profile_store.to_dict().get("preferences") or {}).get(
                "use_prior"
            )
            use_prior = (
                bool(saved_pref)
                if isinstance(saved_pref, bool)
                else (self.prior is not None)
            )
        if use_prior and self.prior is None:
            use_prior = False

        if not torch_available():
            for opponent in self.opponents:
                if spec_requires_torch(opponent.spec):
                    raise WebError(
                        "排位池含 ckpt/搜索对手，需要 torch；"
                        "用 uv run --group train … 启动"
                    )
        if not npnet_available():
            for opponent in self.opponents:
                if is_npz_spec(opponent.spec):
                    raise WebError("排位池含 .npz 对手，需要 numpy 推理运行时")

        prof = self.profile_store.to_dict()
        shields_doc = prof.get("shields") or {}
        shield_cards = int(shields_doc.get("cards") or 0)
        bravery_points = int(shields_doc.get("bravery") or 0)

        prior_mu = COLD_START_MU
        prior_sigma = COLD_START_SIGMA
        prior_games = 0
        seat_start = 0
        continued = False
        last_opponent_id: str | None = None
        last_soft_score: float | None = None
        if bool(request.get("continue_career", False)):
            cr = prof.get("current_rank")
            if isinstance(request.get("continue_mu"), (int, float)):
                prior_mu = float(request["continue_mu"])
                raw_sd = request.get("continue_sigma")
                base_sd = float(raw_sd) if isinstance(raw_sd, (int, float)) else 36.0
                prior_sigma = max(SIGMA_FLOOR, min(SIGMA_MAX, base_sd))
                prior_games = int(cr.get("games_played") or 0) if isinstance(cr, Mapping) else 0
                seat_start = prior_games % 2
                continued = True
            elif isinstance(cr, Mapping) and isinstance(cr.get("mu"), (int, float)):
                prior_mu = float(cr["mu"])
                base_sd = float(cr.get("sigma") or 36.0)
                prior_sigma = max(SIGMA_FLOOR, min(SIGMA_MAX, base_sd))
                prior_games = int(cr.get("games_played") or 0)
                seat_start = prior_games % 2
                last_opp = cr.get("last_opponent_id")
                last_opponent_id = str(last_opp) if last_opp else None
                raw_y = cr.get("last_soft_score")
                last_soft_score = float(raw_y) if isinstance(raw_y, (int, float)) else None
                continued = True

        legend_trial_doc = prof.get("legend_trial") if continued else None
        # Rank mode always draws a fresh random seed; user-supplied seeds are ignored.
        seed = self.rng.randrange(1 << 32)
        config = FastRankConfig.from_preset(
            preset,
            games=games,
            prior_mu=prior_mu,
            prior_sigma=prior_sigma,
            prior_games=prior_games,
            seat_start=seat_start,
            continued_from_career=continued,
            last_opponent_id=last_opponent_id,
            last_soft_score=last_soft_score,
            window_size=RANK_WINDOW_SIZE,
            shield_cards=shield_cards,
            shield_mode="demotion",
            legend_trial=legend_trial_doc,
        )
        self.mode = "ranking"
        self.show_estimate = False
        self.show_counter = False
        self.free_policy = None
        self.active_rules = self.rules
        self.games_total = config.games
        self.ranking_driver = _FastRankDriver(
            table=self,
            config=config,
            use_prior=use_prior,
            seed=seed,
            bravery_points=bravery_points,
            policy_factory=self._manifest_policy_factory(),
        )
        self.ranking_session = self.ranking_driver.session
        self.ranking_driver.start_next()
        if self.phase == "idle":
            self.phase = "session_over"

    # -- per-game plumbing ---------------------------------------------------

    @staticmethod
    def _empty_game_feats() -> dict[str, Any]:
        return {
            "bombs_played": 0,
            "decisive_blow": False,
            "desperate_comeback": False,
            "missed_big_bomb": False,
            "big_dig": False,
            "counter_bomb": False,
        }

    def begin_match(self, match: Match, record: dict[str, Any] | None = None) -> None:
        """Attach a new match and start recording it as a trace."""
        self.match = match
        self.game = match.game
        if record is None:
            record = {
                "initial": initial_snapshot(match.state),
                "steps": [],
            }
        self.record = record
        self.game_feats = self._empty_game_feats()
        self.highlights = []
        match.on_turn = self._make_on_turn(match, record)
        self.tricks_completed = 0
        self.capture(match)
        self.turn += 1

    def _make_on_turn(self, match: Match, record: dict[str, Any]) -> TurnHook:
        prev_human_hand: set[Any] = set(match.state.hands[self.human_seat])
        trick_small_bomb_ranks: set[Any] = set()

        def on_turn(
            seat: int, action_id: int, suit: int | None, view: View, result: StepResult
        ) -> None:
            nonlocal prev_human_hand
            action = match.game.catalog[action_id]
            combo = None
            if action.is_pass:
                text = "过"
            else:
                combo = resolve(action, view.hand, match.game.rules, suit=suit)
                text = combo_label(combo) if combo is not None else action.label
            record["steps"].append(
                step_record(
                    seat,
                    action_id,
                    suit,
                    text=text,
                    state=match.state,
                    result=result,
                )
            )
            with self.lock:
                who_name = (
                    self.names[seat]
                    if 0 <= seat < len(self.names)
                    else f"座位{seat}"
                )
                if combo is not None and combo.is_bomb:
                    is_counter = (
                        view.incumbent is not None
                        and view.incumbent.is_bomb
                        and view.last_player != seat
                    )
                    if is_counter:
                        self.highlight_seq += 1
                        self.highlights.append(
                            {
                                "seq": self.highlight_seq,
                                "kind": "counter_bomb",
                                "seat": seat,
                                "is_human": seat == self.human_seat,
                                "title": "💥 反压炸弹！",
                                "detail": f"{who_name} 打出 {text} 强势反压！",
                            }
                        )
                    elif combo.kind == ComboKind.BIG_BOMB:
                        self.highlight_seq += 1
                        self.highlights.append(
                            {
                                "seq": self.highlight_seq,
                                "kind": "big_bomb",
                                "seat": seat,
                                "is_human": seat == self.human_seat,
                                "title": "💣 大炸弹！",
                                "detail": f"{who_name} 轰出 {text}！",
                            }
                        )
                if seat == self.human_seat and combo is not None and combo.is_bomb:
                    self.game_feats["bombs_played"] = int(self.game_feats["bombs_played"]) + 1
                    if combo.kind == ComboKind.SMALL_BOMB and len(combo.cards) == 3:
                        trick_small_bomb_ranks.add(combo.cards[0].rank)
                    if (
                        combo.kind == ComboKind.BIG_BOMB
                        and view.incumbent is not None
                        and view.incumbent.kind == ComboKind.BIG_BOMB
                        and view.last_player != self.human_seat
                    ):
                        self.game_feats["counter_bomb"] = True
                kind_key = (
                    "pass" if action.is_pass else action.kind.name.lower()  # type: ignore[union-attr]
                )
                self.log.append(
                    {
                        "type": "play",
                        "seat": seat,
                        "text": text,
                        "pass": action.is_pass,
                        "kind_key": kind_key,
                        "step": len(record["steps"]),
                    }
                )
                if result.trick_over:
                    if (
                        result.winner == self.human_seat
                        and view.scores[self.human_seat] == 0
                        and result.points_taken > 50
                    ):
                        self.game_feats["decisive_blow"] = True
                    if result.dug:
                        trick_pts = sum(point_value(c) for c in view.trick_cards) + (
                            sum(point_value(c) for c in combo.cards)
                            if combo is not None
                            else 0
                        )
                        dig_pts = int(result.points_taken) - int(trick_pts)
                        if dig_pts >= 30:
                            if result.winner == self.human_seat:
                                self.game_feats["big_dig"] = True
                            win_name = (
                                self.names[result.winner]
                                if result.winner is not None and 0 <= result.winner < len(self.names)
                                else f"座位{result.winner}"
                            )
                            self.highlight_seq += 1
                            self.highlights.append(
                                {
                                    "seq": self.highlight_seq,
                                    "kind": "big_dig",
                                    "seat": result.winner,
                                    "is_human": result.winner == self.human_seat,
                                    "title": f"⛏️ 满载撬底 +{result.points_taken} 分！",
                                    "detail": f"{win_name} 撬底斩获 {dig_pts} 分底牌！",
                                }
                            )
                    self.highlights = self.highlights[-8:]
                    scores_after = match.state.scores
                    remaining_points = match.game.rules.total_points - sum(scores_after)
                    if (
                        not match.state.done
                        and scores_after[self.human_seat] == 0
                        and remaining_points <= 55
                    ):
                        self.game_feats["desperate_comeback"] = True
                    if trick_small_bomb_ranks and self.human_seat in result.refilled:
                        drawn = set(match.state.hands[self.human_seat]) - prev_human_hand
                        if any(card.rank in trick_small_bomb_ranks for card in drawn):
                            self.game_feats["missed_big_bomb"] = True
                    trick_small_bomb_ranks.clear()
                    self.tricks_completed += 1
                    self.log.append(
                        {
                            "type": "trick",
                            "winner": result.winner,
                            "points": result.points_taken,
                            "refilled": list(result.refilled),
                            "dug": bool(result.dug),
                        }
                    )
                prev_human_hand = set(match.state.hands[self.human_seat])
                self.log = self.log[-80:]

        return on_turn

    def capture(self, match: Match) -> None:
        """Remember the human's projection of the live state."""
        self.game = match.game
        self.state = match.state
        self.view = match.game.view(match.state, self.human_seat)

    def advance(self) -> None:
        """Run policy seats until the human is to move (or the game is over)."""
        if self.match is None:
            raise WebError("没有进行中的对局", status=409)
        self.match.advance(stop=self.human_seat)
        self.capture(self.match)
        self.turn += 1
        if self.match.done:
            self._finish_game()
        else:
            self.phase = "human"

    # -- human actions -------------------------------------------------------

    def apply_action(self, request: Mapping[str, Any]) -> None:
        """Apply the human's action, then run the opponents to the next turn."""
        with self.lock:
            if self.phase != "human" or self.match is None:
                raise WebError("现在不是你的回合", status=409)
            raw = request.get("action_id")
            try:
                action_id = int(raw)  # type: ignore[arg-type]
            except (TypeError, ValueError) as exc:
                raise WebError(f"action_id 需要是整数：{raw!r}") from exc
            suit = request.get("suit")
            suit_value: int | None
            if suit is None:
                suit_value = None
            else:
                try:
                    suit_value = int(suit)
                except (TypeError, ValueError) as exc:
                    raise WebError(f"suit 需要是整数：{suit!r}") from exc
                if not 0 <= suit_value <= 3:
                    raise WebError(f"suit 越界：{suit_value}")
            try:
                self.match.step(action_id, suit_value)
            except (ValueError, RuntimeError) as exc:
                raise WebError(f"非法出牌：{exc}") from exc
            self.advance()

    def continue_round(self) -> None:
        """Start the next game of a ranking session."""
        with self.lock:
            if self.mode == "ranking":
                self.continue_ranking()
            else:
                raise WebError("当前没有待继续的会话")

    def continue_ranking(self) -> None:
        """Start the next fast-ranking game after a round-over screen."""
        with self.lock:
            if self.mode != "ranking" or self.ranking_driver is None:
                raise WebError("没有进行中的排位会话")
            if self.phase != "round_over":
                raise WebError("当前没有待继续的排位牌局")
            self.ranking_driver.start_next()
            if self.phase == "idle":
                self.phase = "session_over"

    def extend_ranking(self, request: Mapping[str, Any]) -> None:
        """Extend the active or just-finished ranking session by ``extra_games``."""
        with self.lock:
            if self.mode != "ranking" or self.ranking_driver is None:
                raise WebError("当前没有可继续的排位会话")
            raw = request.get("extra_games", 2)
            try:
                extra = int(raw)
            except (TypeError, ValueError) as exc:
                raise WebError(f"extra_games 需要是整数：{raw!r}") from exc
            if not 1 <= extra <= 20:
                raise WebError("extra_games 需要位于 1..20 之间")
            self.ranking_driver.extend(extra)
            self.games_total = self.ranking_driver.session.target_games
            self.ranking_driver.start_next()
            if self.phase == "idle":
                self.phase = "session_over"

    def quit_session(self, reason: str = "quit") -> None:
        """Abandon the live game (forfeiting a live ranked game) and close the session."""
        with self.lock:
            if self.mode == "ranking" and self.ranking_driver is not None:
                self.ranking_driver.forfeit_current(reason=reason)
                if not self.ranking_driver.finished:
                    self.ranking_driver.finish(reason)
                elif self.phase != "session_over":
                    self.phase = "session_over"
            else:
                self.phase = "aborted"
                self.result = {
                    "aborted": True,
                    "scores": list(self.state.scores) if self.state else [],
                }

    def close(self, reason: str = "program_exit") -> bool:
        """Exit hook: forfeit and save any in-flight ranked game idempotently."""
        with self.lock:
            if (
                self.mode == "ranking"
                and self.ranking_driver is not None
                and self.ranking_driver.current is not None
            ):
                self.ranking_driver.forfeit_current(reason=reason)
                if not self.ranking_driver.finished:
                    self.ranking_driver.finish(reason)
                return True
            return False

    # -- finishing -----------------------------------------------------------

    def _finish_game(self) -> None:
        if self.mode == "ranking":
            if self.ranking_driver is None:
                raise WebError("排位会话状态不一致", status=500)
            self.ranking_driver.finish_game()
        else:
            self._finish_free()

    def _finish_free(self) -> None:
        if self.match is None or self.record is None or self.opponent is None:
            raise WebError("对局状态不一致", status=500)
        match = self.match
        record = self.record
        rules = self.active_rules
        record["final_scores"] = list(match.state.scores)
        if self.search:
            # Free-play annotation: which (t, K, beta) this game faced.  Batch
            # traces never carry it; replays ignore unknown top-level keys.
            record["opponent_search"] = dict(self.search)
        trace = build_trace(
            rules,
            seed=self.seed,
            human_seat=self.human_seat,
            players=session_player_labels(
                human_id="human",
                human_seat=self.human_seat,
                num_players=rules.num_players,
                opponent=self.opponent,
            ),
            created_at=datetime.now().isoformat(timespec="seconds"),
            **record,
        )
        if self.account_manager.active_username:
            trace["account"] = self.account_manager.active_username
        directory = self.web_config.free_traces_dir / self.run_id
        path = save_trace(
            directory
            / trace_filename(0, self.seed or 0, self.human_seat, self.opponent.id),
            trace,
        )
        self.trace_path = str(path)
        scores = list(match.state.scores)
        best = max(scores)
        winners = [seat for seat, score in enumerate(scores) if score == best]
        human_won = len(winners) == 1 and winners[0] == self.human_seat
        is_draw = len(winners) > 1 and self.human_seat in winners
        if len(winners) > 1:
            outcome = "平局"
        elif human_won:
            outcome = "你赢了！"
        else:
            outcome = f"{self.names[winners[0]]}赢了"
        newly = self.profile_store.record_game_outcome(
            won=human_won,
            draw=is_draw,
            human_score=scores[self.human_seat],
            num_players=rules.num_players,
            hand_size=rules.hand_size,
            opponent_id=self.opponent.id,
            opponent_label=self.opponent_label(self.opponent.id),
            opponent_mu=self.opponent.mu,
            opponent_is_universal=self._is_universal_spec(self.opponent.spec),
            is_ranked=False,
            mode="free",
            scores=scores,
            human_seat=self.human_seat,
            steps=len(record["steps"]),
            seed=self.seed,
            trace_path=self.trace_path,
            game_feats=self.game_feats,
        )
        self.newly_unlocked = newly
        self.result = {
            "scores": scores,
            "winner": winners[0] if len(winners) == 1 else None,
            "outcome": outcome,
            "trace_path": self.trace_path,
            "steps": len(record["steps"]),
            "newly_unlocked": newly,
        }
        self.phase = "game_over"
        self.view = match.game.view(match.state, self.human_seat)

    # -- snapshot ------------------------------------------------------------

    @staticmethod
    def _unwrap_agent(policy: Any) -> Any:
        """Follow wrapper chains (EndgamePolicy / O4LiteWrapper / ISMCTSPolicy) to the Agent."""
        seen: set[int] = set()
        cur = policy
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            agent = getattr(cur, "agent", None)
            if agent is not None:
                return agent
            nxt = getattr(cur, "base_policy", None)
            if nxt is None:
                nxt = getattr(cur, "base", None)
            cur = nxt
        return None

    def free_play_estimate(self) -> dict[str, Any] | None:
        """Best available neural model's live one-pass readout for the human's seat.

        Always prefers the strongest compatible model in ``self.opponents``
        (e.g. ``Lv.6 万象宗师``) rather than the opponent the player happens to
        be fighting against; falls back to ``self.free_policy`` only when no
        playable neural model is configured in the roster.  Unified jump-shaped
        critics (e.g. ``arcsin`` with ``win_jump=1.0`` whose raw target range
        is ``[-(1+win_jump), +(1+win_jump)]``) are rescaled back to point
        margin units and bounded to the mathematically reachable final margin
        given the current scores.  ``win_prob`` maps the outcome head with
        ``(1 + outcome) / 2``, or uses a calibrated sigmoid of the jump-shaped
        critic when no separate outcome head exists.
        """
        if not self.show_estimate or self.mode != "free" or self.view is None:
            return None
        best = self._best_model_policy(
            self.active_rules, require_score_actions=False, optional=True
        )
        eval_policy = best[0] if best is not None else self.free_policy
        reader = getattr(eval_policy, "value_and_outcome", None)
        if reader is None:
            return None
        try:
            value, outcome = reader(self.view)
        except Exception:  # noqa: BLE001 - a readout never breaks the table
            return None
        raw_val = float(value)
        agent = self._unwrap_agent(eval_policy)
        vf_outcome = bool(getattr(agent, "vf_outcome", False))
        rew_mode = str(getattr(agent, "reward_shaping", "terminal") or "terminal")
        win_jump = float(getattr(agent, "win_jump", 0.0) or 0.0)
        unified_jump = (
            not vf_outcome
            and win_jump > 0.0
            and rew_mode in ("arcsin", "terminal_win", "trick_diff_win", "terminal_win_nzs", "arcsin_nzs")
        )
        scale = (1.0 + win_jump) if unified_jump else 1.0
        total = float(self.active_rules.total_points)
        own_seat = int(self.view.seat)
        scores = self.view.scores
        n_players = len(scores)

        if n_players == 2:
            margin = (raw_val / scale) * total
            # Bound to mathematically reachable final margin given already-scored points
            own_pts = float(scores[own_seat])
            opp_pts = float(scores[1 - own_seat])
            min_margin = 2.0 * own_pts - total
            max_margin = total - 2.0 * opp_pts
            margin = min(max(margin, min_margin), max_margin)

            if outcome is not None:
                win_prob: float | None = min(max((1.0 + float(outcome)) / 2.0, 0.0), 1.0)
            elif unified_jump:
                # Calibrated logistic mapping for unified jump-shaped critics
                z = max(-20.0, min(20.0, 2.2 * raw_val))
                win_prob = 1.0 / (1.0 + math.exp(-z))
            else:
                win_prob = None
            return {"margin": margin, "win_prob": win_prob}

        # Multi-player (N > 2): universal critic V is centered at 0 for an average seat
        # (score = total/N, rank = (N+1)/2, P(1st) = 1/N).
        own_pts = float(scores[own_seat])
        rem = max(0.0, total - float(sum(scores)))
        avg_score = total / float(n_players)
        expected_score = min(
            max(avg_score + (total / (2.0 * scale)) * raw_val, own_pts),
            own_pts + rem,
        )

        best_opp = max(float(s) for i, s in enumerate(scores) if i != own_seat)
        min_rank = 1 + sum(
            1 for i, s in enumerate(scores) if i != own_seat and float(s) > own_pts + rem
        )
        max_rank = n_players - sum(
            1 for i, s in enumerate(scores) if i != own_seat and own_pts > float(s) + rem
        )

        if outcome is not None:
            first_prob: float | None = min(max((1.0 + float(outcome)) / 2.0, 0.0), 1.0)
            beat_rate: float | None = first_prob
            expected_rank: float | None = None
        elif unified_jump:
            raw_rank = (n_players + 1.0) / 2.0 - 0.34 * (n_players - 1.0) * raw_val
            expected_rank = min(
                max(raw_rank, float(min_rank), 1.0),
                float(max_rank),
                float(n_players),
            )
            if own_pts + rem < best_opp:
                first_prob = 0.0
            elif own_pts > best_opp + rem:
                first_prob = 1.0
            else:
                z_first = max(
                    -20.0,
                    min(20.0, math.log(1.0 / float(n_players - 1)) + 2.3 * raw_val),
                )
                first_prob = 1.0 / (1.0 + math.exp(-z_first))
            z_beat = max(-20.0, min(20.0, 2.2 * raw_val))
            beat_rate = 1.0 / (1.0 + math.exp(-z_beat))
        else:
            first_prob = None
            beat_rate = None
            expected_rank = None

        return {
            "num_players": n_players,
            "expected_score": expected_score,
            "avg_score": avg_score,
            "expected_rank": expected_rank,
            "win_prob": first_prob,
            "baseline_win_prob": 1.0 / float(n_players),
            "beat_rate": beat_rate,
            "margin": expected_score - avg_score,
        }

    def _profile_with_career_records(
        self, doc: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        out = dict(doc) if doc is not None else self.profile_store.to_dict()
        out["career_records"] = self.account_manager.list_career_records()
        return out

    def profile_document(self) -> dict[str, Any]:
        with self.lock:
            return self._profile_with_career_records()

    def accounts_document(self) -> dict[str, Any]:
        with self.lock:
            return self.account_manager.state_dict()

    def _guard_account_switch(self) -> None:
        if self.phase == "human":
            raise WebError("请先结束当前牌局再切换或修改账号", status=409)

    def account_register(self, request: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            self._guard_account_switch()
            username = str(request.get("username") or "")
            password = str(request.get("password") or "")
            import_guest = bool(request.get("import_guest", False))
            try:
                state, store = self.account_manager.register(
                    username, password, import_guest=import_guest
                )
            except ValueError as exc:
                raise WebError(str(exc), status=400) from exc
            store.resolve_pending_ranked_game(reason="crash_recovery")
            return {
                "account_state": state,
                "profile": self._profile_with_career_records(store.to_dict()),
            }

    def account_login(self, request: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            self._guard_account_switch()
            username = str(request.get("username") or "")
            password = str(request.get("password") or "")
            try:
                state, store = self.account_manager.login(username, password)
            except ValueError as exc:
                raise WebError(str(exc), status=400) from exc
            store.resolve_pending_ranked_game(reason="crash_recovery")
            return {
                "account_state": state,
                "profile": self._profile_with_career_records(store.to_dict()),
            }

    def account_logout(self) -> dict[str, Any]:
        with self.lock:
            self._guard_account_switch()
            state, store = self.account_manager.logout()
            store.resolve_pending_ranked_game(reason="crash_recovery")
            return {
                "account_state": state,
                "profile": self._profile_with_career_records(store.to_dict()),
            }

    def account_password(self, request: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            cur_pw = str(request.get("current_password") or "")
            new_pw = str(request.get("new_password") or "")
            try:
                state = self.account_manager.set_password(cur_pw, new_pw)
            except ValueError as exc:
                raise WebError(str(exc), status=400) from exc
            return {
                "account_state": state,
                "profile": self._profile_with_career_records(),
            }

    def account_delete(self, request: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            self._guard_account_switch()
            username = str(request.get("username") or "")
            password = str(request.get("password") or "")
            try:
                state, store = self.account_manager.delete_account(username, password)
            except ValueError as exc:
                raise WebError(str(exc), status=400) from exc
            return {
                "account_state": state,
                "profile": self._profile_with_career_records(store.to_dict()),
            }

    def save_profile_action(self, request: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            action = str(request.get("action") or "save_rank")
            if action == "set_name":
                doc = self.profile_store.set_player_name(str(request.get("player_name") or ""))
                return self._profile_with_career_records(doc)
            if action == "set_prefs":
                raw_up = request.get("use_prior")
                doc = self.profile_store.set_preferences(
                    use_prior=bool(raw_up) if isinstance(raw_up, bool) else None,
                )
                return self._profile_with_career_records(doc)
            if action == "sync":
                client_doc = request.get("profile")
                if isinstance(client_doc, Mapping):
                    doc = self.profile_store.merge_client_profile(client_doc)
                    return self._profile_with_career_records(doc)
                return self._profile_with_career_records()
            if action == "save_rank":
                active_acct = self.account_manager.active_username
                cur_name = self.profile_store.to_dict().get("player_name")
                if self.mode == "ranking" and self.ranking_session is not None and self.ranking_session.records:
                    rep = self.ranking_session.report()
                    h = rep["human"]
                    doc = self.profile_store.save_rank_snapshot(
                        mu=float(h["mu"]),
                        sigma=float(h["sigma"]),
                        ci_half_width=float(h["ci_half_width"]),
                        games_played=int(h.get("total_career_games") or h["n"]),
                        label=str(request.get("label") or ""),
                        preset=str(rep.get("preset") or "quick"),
                        wins=int(h["wins"]),
                        losses=int(h["losses"]),
                        draws=int(h["draws"]),
                        account=active_acct,
                        player_name=cur_name,
                    )
                    return self._profile_with_career_records(doc)
                raw_mu = request.get("mu")
                if isinstance(raw_mu, (int, float)):
                    raw_sd = request.get("sigma", 30.0)
                    raw_hw = request.get("ci_half_width", float(raw_sd) * 1.96)
                    doc = self.profile_store.save_rank_snapshot(
                        mu=float(raw_mu),
                        sigma=float(raw_sd),
                        ci_half_width=float(raw_hw),
                        games_played=int(request.get("games_played") or 0),
                        label=str(request.get("label") or ""),
                        preset=str(request.get("preset") or "quick"),
                        account=active_acct,
                        player_name=cur_name,
                    )
                    return self._profile_with_career_records(doc)
                raise WebError("没有可保存的排位成绩")
            raise WebError(f"未知档案操作：{action!r}")

    def reset_profile(self) -> dict[str, Any]:
        with self.lock:
            return self._profile_with_career_records(self.profile_store.reset())

    def _resolve_replay_path(self, raw_path: str) -> Path:
        raw = str(raw_path or "").strip()
        if not raw:
            raise WebError("未指定回放文件", status=400)
        candidates = [Path(raw)]
        if not Path(raw).is_absolute():
            candidates.append(self.web_config.free_traces_dir.parent / raw)
        resolved: Path | None = None
        for cand in candidates:
            try:
                r = cand.resolve()
            except OSError:
                continue
            if r.is_file():
                resolved = r
                break
        if resolved is None:
            raise WebError("找不到该对局的回放文件（可能已被移动或清理）", status=404)
        if resolved.suffix.lower() != ".json":
            raise WebError("仅支持读取 .json 对局回放文件", status=400)
        allowed_roots = (
            self.web_config.free_traces_dir.resolve(),
            self.web_config.sessions_dir.resolve(),
            (self.web_config.free_traces_dir.parent / "web").resolve(),
            (self.web_config.sessions_dir.parent / "sessions").resolve(),
        )
        in_allowed = any(
            resolved == root or root in resolved.parents for root in allowed_roots
        )
        if not in_allowed and self.trace_path:
            try:
                if resolved == Path(self.trace_path).resolve():
                    in_allowed = True
            except OSError:
                pass
        if not in_allowed:
            raise WebError("拒绝访问回放目录之外的文件", status=403)
        return resolved

    def _best_model_policy(
        self,
        rules: Rules,
        *,
        require_score_actions: bool = False,
        optional: bool = False,
    ) -> tuple[Any, str, str] | None:
        """Build (and cache) the highest-rated playable neural model for ``rules``."""
        cache_key = (
            int(rules.num_players),
            int(rules.hand_size),
            bool(require_score_actions),
        )
        if cache_key in self._best_model_cache:
            cached = self._best_model_cache[cache_key]
            if cached is not None or optional:
                return cached
            raise WebError("当前环境缺少可用的神经模型，无法生成 AI 出牌建议", status=503)

        is_classic = rules.num_players == 2 and rules.hand_size == 7
        ranked_opps = sorted(self.opponents, key=lambda o: float(o.mu), reverse=True)
        required_attr = "score_actions" if require_score_actions else "value_and_outcome"
        found: tuple[Any, str, str] | None = None
        for opp in ranked_opps:
            spec = opp.spec or ""
            if not spec or spec in SCRIPTED_SPECS:
                continue
            if not is_classic and not self._is_universal_spec(spec):
                continue
            raw_spec = (
                "ckpt:" + spec[len("rolloutt:") :]
                if spec.startswith("rolloutt:")
                else spec
            )
            if is_npz_spec(raw_spec):
                if not npnet_available():
                    continue
            elif not torch_available():
                continue
            try:
                if self.web_config.policy_factory is not None:
                    pol = self.web_config.policy_factory(raw_spec, rules, 0, {})
                else:
                    pol = policy_from_spec(
                        raw_spec, rules, seed=0, device=self.web_config.device
                    )
            except Exception:
                continue
            if hasattr(pol, required_attr):
                found = (pol, opp.id, self.opponent_label(opp.id))
                break
        self._best_model_cache[cache_key] = found
        if found is not None or optional:
            return found
        raise WebError("当前环境缺少可用的神经模型，无法生成 AI 出牌建议", status=503)

    def _strongest_advisor_policy(
        self, rules: Rules, *, optional: bool = False
    ) -> tuple[Any, str, str] | None:
        """Build the highest-rated playable neural policy compatible with ``rules``."""
        return self._best_model_policy(
            rules, require_score_actions=True, optional=optional
        )

    def _score_ranked_trace(self, trace: Mapping[str, Any]) -> float | None:
        """Score a ranked game trajectory using our strongest available model."""
        raw_rules = trace.get("rules")
        rules = rules_from_json(raw_rules) if isinstance(raw_rules, Mapping) else self.rules
        best = self._best_model_policy(rules, require_score_actions=True, optional=True)
        if best is None:
            return None
        return score_trace_with_policy(trace, best[0])

    def _twin_deal_luck(self, seed: int, seat: int) -> float | None:
        """Run a Duplicate-Bridge mirror deal (best model vs itself) on ``(seed, seat)``."""
        best = self._best_model_policy(
            self.rules, require_score_actions=False, optional=True
        )
        if best is None:
            return None
        return twin_deal_luck(seed, seat, best[0], self.rules)

    def _best_teacher_mu(self) -> float | None:
        best = self._best_model_policy(
            self.rules, require_score_actions=True, optional=True
        )
        if best is not None:
            opp = self.opponent_by_id.get(best[1])
            if opp is not None:
                return float(opp.mu)
        return max((float(o.mu) for o in self.opponents), default=None)

    def load_replay(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Load and reconstruct a saved trace JSON for interactive replay."""
        with self.lock:
            raw_advisor = request.get("with_advisor", False)
            if raw_advisor == "auto":
                advisor_factory = lambda r: self._strongest_advisor_policy(r, optional=True)
            elif bool(raw_advisor):
                advisor_factory = self._strongest_advisor_policy
            else:
                advisor_factory = None
            uploaded_trace = request.get("trace")
            if uploaded_trace is not None:
                if not isinstance(uploaded_trace, Mapping):
                    raise WebError("回放文件格式无效：需要 JSON 对象", status=400)
                filename = str(request.get("filename") or "").strip() or None
                try:
                    return build_replay_document(
                        uploaded_trace,
                        trace_path=filename,
                        label_for_opponent=self.opponent_label,
                        require_integrity=True,
                        advisor_factory=advisor_factory,
                    )
                except WebError:
                    raise
                except (ValueError, KeyError, TypeError) as exc:
                    raise WebError(str(exc), status=400) from exc

            trace_id = str(request.get("trace_id") or "").strip()
            raw_path = str(request.get("trace_path") or "").strip()
            meta_mode: str | None = None
            meta_opp_id = ""
            meta_opp_label = ""
            recent = self.profile_store.to_dict().get("recent_traces") or []
            matched: Mapping[str, Any] | None = None
            if trace_id:
                for entry in recent:
                    if isinstance(entry, Mapping) and str(entry.get("id") or "") == trace_id:
                        matched = entry
                        break
                if matched is None:
                    raise WebError("未在当前档案中找到该对局记录", status=404)
                if not raw_path:
                    raw_path = str(matched.get("trace_path") or "").strip()
            elif raw_path:
                for entry in recent:
                    if (
                        isinstance(entry, Mapping)
                        and str(entry.get("trace_path") or "").strip() == raw_path
                    ):
                        matched = entry
                        break
            elif self.trace_path:
                raw_path = str(self.trace_path)

            if matched is not None:
                meta_mode = str(matched.get("mode") or "") or None
                meta_opp_id = str(matched.get("opponent_id") or "")
                meta_opp_label = str(matched.get("opponent_label") or "")

            path = self._resolve_replay_path(raw_path)
            try:
                trace_doc = load_trace(path)
                return build_replay_document(
                    trace_doc,
                    trace_path=str(path),
                    mode=meta_mode,
                    opponent_id=meta_opp_id,
                    opponent_label=meta_opp_label,
                    label_for_opponent=self.opponent_label,
                    advisor_factory=advisor_factory,
                )
            except WebError:
                raise
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                raise WebError(f"回放文件解析失败：{exc}", status=400) from exc

    def ranking_progress(self) -> dict[str, Any] | None:
        session = self.ranking_session
        if self.mode != "ranking" or session is None:
            return None
        progress = session.progress_dict()
        if self.report is not None:
            progress["report"] = self.report
        return progress

    def save_poster(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Save a client-rendered PNG battle poster into ``<data_dir>/posters/``."""
        import base64
        import re

        data_url = str(request.get("data_url") or "")
        prefix = "data:image/png;base64,"
        if not data_url.startswith(prefix):
            raise WebError("无效的海报图片数据（需要 PNG data URL）")
        try:
            raw = base64.b64decode(data_url[len(prefix) :], validate=True)
        except Exception as exc:
            raise WebError(f"海报图片解码失败：{exc}") from exc
        if len(raw) < 16 or len(raw) > 8 * 1024 * 1024 or not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise WebError("无效的 PNG 海报内容")
        raw_name = Path(str(request.get("filename") or "7g523-poster.png")).name
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", raw_name).strip(".-") or "7g523-poster"
        if not safe_name.lower().endswith(".png"):
            safe_name += ".png"
        posters_dir = self.web_config.profile_path.parent / "posters"
        posters_dir.mkdir(parents=True, exist_ok=True)
        out_path = posters_dir / safe_name
        tmp = out_path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(out_path)
        return {"saved": True, "filename": safe_name, "path": str(out_path)}

    def snapshot(self) -> dict[str, Any]:
        """Everything the page needs to render the current state."""
        with self.lock:
            ar = self.active_rules
            out: dict[str, Any] = {
                "mode": self.mode,
                "phase": self.phase,
                "error": self.error,
                "human_seat": self.human_seat,
                "num_players": ar.num_players,
                "hand_size": ar.hand_size,
                "rules": {
                    "num_players": ar.num_players,
                    "hand_size": ar.hand_size,
                    "straight_max": ar.straight_max,
                    "consecutive_pairs_max": ar.consecutive_pairs_max,
                    "total_points": ar.total_points,
                },
                "names": list(self.names),
                "opponent": (
                    None
                    if self.opponent is None
                    else {
                        "id": self.opponent.id,
                        **(
                            {"label": self.opponent_labels[self.opponent.id]}
                            if not self.opponent_is_custom
                            and self.opponent.id in self.opponent_labels
                            else {}
                        ),
                        "mu": self.opponent.mu,
                        "sigma": self.opponent.sigma,
                        "anchor": bool(self.opponent.anchor),
                        "spec": self.opponent.spec,
                        "universal": self._is_universal_spec(self.opponent.spec),
                        **({"custom": True} if self.opponent_is_custom else {}),
                    }
                ),
                "seed": self.seed,
                "search": (
                    dict(self.search)
                    if self.mode == "free"
                    and self.web_config.search is not None
                    and self.free_search_enabled
                    else None
                ),
                "model_estimate": self.free_play_estimate(),
                "game_index": self.game_index,
                "games_total": self.games_total,
                "turn": self.turn,
                "tricks_completed": self.tricks_completed,
                "log": list(self.log),
                "highlights": list(self.highlights),
                "game_feats": dict(self.game_feats),
                "ranking": self.ranking_progress(),
                "profile": self._profile_with_career_records(),
                **(
                    lambda st: {"account": st["current"], "account_state": st}
                )(self.account_manager.state_dict()),
                "newly_unlocked": list(self.newly_unlocked),
                "result": self.result,
                "trace_path": self.trace_path,
                "rules_revision": RULES_REVISION,
            }
            if self.view is not None and self.game is not None:
                view = self.view
                out.update(
                    {
                        "scores": list(view.scores),
                        "hand_counts": list(view.counts),
                        "draw_count": view.draw_count,
                        "trick_points": self.state.trick_points if self.state else 0,
                        "trick_cards": [
                            card_json(card)
                            for card in sorted(view.trick_cards, key=card_key)
                        ],
                        "incumbent": (
                            None
                            if view.incumbent is None
                            else {**combo_json(view.incumbent), "seat": view.last_player}
                        ),
                        "last_player": view.last_player,
                        "current": view.current,
                        "revealed": [
                            {"seat": seat, "card": card_json(card)}
                            for seat, card in enumerate(view.revealed)
                        ],
                        "your_hand": [
                            card_json(card)
                            for card in sorted(view.hand, key=hand_key)
                        ],
                        "plays": [
                            play_json(play, ar) for play in view.plays
                        ],
                        "counter": (
                            counter_json(view)
                            if (self.mode == "free" and self.show_counter)
                            else None
                        ),
                        "legal": (
                            legal_actions(self.game, view)
                            if self.phase == "human"
                            else []
                        ),
                    }
                )
            return out


class _FastRankDriver:
    """Step-driven front end to :class:`FastRankSession` with live profile updates."""

    def __init__(
        self,
        *,
        table: TableSession,
        config: FastRankConfig,
        use_prior: bool,
        seed: int,
        bravery_points: int = 0,
        policy_factory: Callable[[Opponent, int], Policy] | None = None,
    ) -> None:
        sessions_dir = table.web_config.sessions_dir
        directory = sessions_dir / new_session_id(sessions_dir)
        self.table = table
        self.session = FastRankSession(
            opponents=table.opponents,
            anchors=table.anchors,
            directory=directory,
            session_id=directory.name,
            config=config,
            rules=table.rules,
            rng=random.Random(seed),
            trace_prior=table.prior if use_prior else None,
            trajectory_scorer=table._score_ranked_trace if use_prior else None,
            twin_luck_fn=table._twin_deal_luck if use_prior else None,
            teacher_mu=table._best_teacher_mu(),
            device=table.web_config.device,
            policy_factory=policy_factory,
        )
        self.session._bravery_points = max(0, int(bravery_points))
        self.session.begin()
        self.current: _CurrentGame | None = None
        self.finished = False
        self._persisted_games = 0

    def extend(self, extra_games: int) -> None:
        with self.table.lock:
            self.session.extend(extra_games)
            self.finished = False

    def start_next(self) -> None:
        with self.table.lock:
            if self.finished or self.current is not None:
                return
            session = self.session
            scheduled = session.next_game()
            if scheduled is None:
                self.finish(session.stopped_reason or "max_games")
                return
            policy = session.opponent_policy(scheduled)
            policies: list[Policy | None] = [
                None if seat == scheduled.seat else policy
                for seat in range(session.rules.num_players)
            ]
            match = Match(session.rules, policies, rng=random.Random(scheduled.seed))
            self.current = _CurrentGame(
                scheduled=scheduled,
                match=match,
                record={"initial": initial_snapshot(match.state), "steps": []},
            )
            table = self.table
            table.game_index = scheduled.index + 1
            table.games_total = session.target_games
            table.opponent = scheduled.opponent
            table.seed = scheduled.seed
            table.human_seat = scheduled.seat
            table.names = seat_names(
                scheduled.seat,
                session.rules.num_players,
                table.opponent_label(scheduled.opponent.id),
            )
            table.begin_match(match, self.current.record)
            # Persist in-flight ranked game journal for hard-crash recovery.
            table.profile_store.set_pending_ranked_game(
                {
                    "session_id": session.session_id,
                    "game_index": scheduled.index,
                    "opponent_id": scheduled.opponent.id,
                    "opponent_label": table.opponent_label(scheduled.opponent.id),
                    "opponent_mu": float(scheduled.opponent.mu),
                    "opponent_is_universal": table._is_universal_spec(scheduled.opponent.spec),
                    "seat": int(scheduled.seat),
                    "seed": int(scheduled.seed),
                    "num_players": int(session.rules.num_players),
                    "hand_size": int(session.rules.hand_size),
                    "total_points": int(session.rules.total_points),
                    "preset": str(session.config.preset),
                    "prior_mu": float(session.mu),
                    "prior_sigma": float(session.sigma),
                    "prior_games": int(session.config.prior_games + len(session.records)),
                    "scale": float(session.config.scale),
                    "process_noise": float(session.config.process_noise),
                    "sigma_floor": float(session.config.sigma_floor),
                    "teacher_mu": session._teacher_mu,
                    "z": float(session.config.z),
                    "started_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
            table.advance()

    def finish_game(self) -> None:
        current = self.current
        if current is None:
            raise WebError("没有进行中的排位牌局", status=409)
        session = self.session
        table = self.table
        match = current.match
        scheduled = current.scheduled
        current.record["final_scores"] = list(match.state.scores)
        trace = build_trace(
            session.rules,
            seed=scheduled.seed,
            human_seat=scheduled.seat,
            players=session.player_labels(scheduled),
            created_at=session.created_at,
            **current.record,
        )
        if table.account_manager.active_username:
            trace["account"] = table.account_manager.active_username
        path = save_trace(
            session.directory
            / trace_filename(
                scheduled.index, scheduled.seed, scheduled.seat, scheduled.opponent.id
            ),
            trace,
        )
        rec = session.commit_game(
            scheduled,
            scores=trace["final_scores"],
            trace=trace,
            trace_path=path,
        )
        self.current = None
        table.trace_path = str(path)

        opp_lbl = table.opponent_label(scheduled.opponent.id)
        score_txt = f"{int(rec.scores[rec.seat])}:{int(rec.scores[1 - rec.seat])}"
        newly = table.profile_store.record_game_outcome(
            won=(rec.result == "win"),
            draw=(rec.result == "draw"),
            human_score=int(rec.scores[rec.seat]),
            num_players=session.rules.num_players,
            hand_size=session.rules.hand_size,
            opponent_id=scheduled.opponent.id,
            opponent_label=opp_lbl,
            opponent_mu=scheduled.opponent.mu,
            opponent_is_universal=table._is_universal_spec(scheduled.opponent.spec),
            is_ranked=True,
            mode="ranking",
            scores=list(rec.scores),
            human_seat=rec.seat,
            steps=len(current.record["steps"]),
            seed=scheduled.seed,
            trace_path=str(path),
            game_feats=table.game_feats,
            mu_before=float(rec.mu_before),
            mu_after=float(rec.mu_after),
            delta_mu=float(rec.delta_mu),
            shield_used=bool(rec.shield_used),
            trial_event=rec.trial_event,
            trial_wins=int(rec.trial_wins),
            trial_losses=int(rec.trial_losses),
            forfeited=False,
        )
        rank_newly = table.profile_store.update_career_rank(
            mu=float(rec.mu_after),
            sigma=float(rec.sigma_after),
            ci_half_width=float(session.ci_half_width),
            games_played=int(session.config.prior_games + len(session.records)),
            preset=str(session.config.preset),
            last_opponent_id=rec.opponent_id,
            last_soft_score=rec.soft_score,
            latest_obs=(float(scheduled.opponent.mu), float(rec.soft_score)),
            latest_traj_mu=rec.traj_mu,
            reset_obs=(not session.config.continued_from_career and len(session.records) == 1),
            delta_mu=float(rec.delta_mu),
            result=rec.result,
            opponent_label=opp_lbl,
            score_text=score_txt,
            shield_used=bool(rec.shield_used),
            trial_event=rec.trial_event,
        )
        table.profile_store.set_legend_trial(
            session.legend_trial_state(),
            event=rec.trial_event,
        )
        shield_settlement = table.profile_store.settle_ranked_shields(
            result=rec.result,
            margin=rec.margin,
            opp_mu=float(scheduled.opponent.mu),
            mu_before=float(rec.mu_before),
            mu_after=float(rec.mu_after),
            shield_used=bool(rec.shield_used),
            forfeited=False,
            in_trial=(rec.trial_event in ("progress", "failed")),
        )
        session.sync_shields(
            shield_cards=int(shield_settlement["cards"]),
            bravery_points=int(shield_settlement["bravery"]),
            bravery_gained=int(shield_settlement["bravery_gained"]),
            shields_earned=int(shield_settlement["shields_earned"]),
            reasons=shield_settlement["reasons"],
        )
        seen_ids = {a["id"] for a in newly}
        for a in rank_newly:
            if a["id"] not in seen_ids:
                newly.append(a)
                seen_ids.add(a["id"])
        self._persisted_games = len(session.records)
        table.profile_store.clear_pending_ranked_game()
        table.newly_unlocked = newly
        if session.stopped_reason is not None:
            self.finish(session.stopped_reason)
        else:
            table.phase = "round_over"

    def forfeit_current(self, reason: str = "quit") -> Any:
        """Commit any in-flight ranked game as a forfeit loss and persist immediately."""
        with self.table.lock:
            current = self.current
            if current is None:
                self.table.profile_store.clear_pending_ranked_game()
                return None
            session = self.session
            table = self.table
            scheduled = current.scheduled
            total_pts = int(session.rules.total_points)
            forfeit_scores = [0, total_pts] if scheduled.seat == 0 else [total_pts, 0]
            current.record["final_scores"] = forfeit_scores
            trace = build_trace(
                session.rules,
                seed=scheduled.seed,
                human_seat=scheduled.seat,
                players=session.player_labels(scheduled),
                created_at=session.created_at,
                **current.record,
            )
            trace["forfeited"] = True
            trace["forfeit_reason"] = reason
            if table.account_manager.active_username:
                trace["account"] = table.account_manager.active_username
            path = save_trace(
                session.directory
                / trace_filename(
                    scheduled.index, scheduled.seed, scheduled.seat, scheduled.opponent.id
                ),
                trace,
            )
            rec = session.commit_game(
                scheduled,
                scores=forfeit_scores,
                trace=trace,
                trace_path=path,
                forfeited=True,
                forfeit_reason=reason,
            )
            self.current = None
            table.trace_path = str(path)
            table.profile_store.clear_pending_ranked_game()
            opp_lbl = table.opponent_label(scheduled.opponent.id)
            score_txt = f"{int(rec.scores[rec.seat])}:{int(rec.scores[1 - rec.seat])}"
            newly = table.profile_store.record_game_outcome(
                won=False,
                draw=False,
                human_score=0,
                num_players=session.rules.num_players,
                hand_size=session.rules.hand_size,
                opponent_id=scheduled.opponent.id,
                opponent_label=opp_lbl,
                opponent_mu=scheduled.opponent.mu,
                opponent_is_universal=table._is_universal_spec(scheduled.opponent.spec),
                is_ranked=True,
                mode="ranking",
                scores=list(rec.scores),
                human_seat=rec.seat,
                steps=len(current.record["steps"]),
                seed=scheduled.seed,
                trace_path=str(path),
                mu_before=float(rec.mu_before),
                mu_after=float(rec.mu_after),
                delta_mu=float(rec.delta_mu),
                shield_used=bool(rec.shield_used),
                trial_event=rec.trial_event,
                trial_wins=int(rec.trial_wins),
                trial_losses=int(rec.trial_losses),
                forfeited=True,
            )
            rank_newly = table.profile_store.update_career_rank(
                mu=float(rec.mu_after),
                sigma=float(rec.sigma_after),
                ci_half_width=float(session.ci_half_width),
                games_played=int(session.config.prior_games + len(session.records)),
                preset=str(session.config.preset),
                last_opponent_id=rec.opponent_id,
                last_soft_score=rec.soft_score,
                latest_obs=(float(scheduled.opponent.mu), float(rec.soft_score)),
                reset_obs=(not session.config.continued_from_career and len(session.records) == 1),
                delta_mu=float(rec.delta_mu),
                result="loss",
                opponent_label=opp_lbl,
                score_text=score_txt,
                shield_used=False,
                trial_event=rec.trial_event,
            )
            table.profile_store.set_legend_trial(
                session.legend_trial_state(),
                event=rec.trial_event,
            )
            seen_ids = {a["id"] for a in newly}
            for a in rank_newly:
                if a["id"] not in seen_ids:
                    newly.append(a)
                    seen_ids.add(a["id"])
            self._persisted_games = len(session.records)
            table.newly_unlocked = newly
            return rec

    def finish(self, reason: str) -> None:
        with self.table.lock:
            report = self.session.finish(reason)
            self.table.report = report
            self.table.stopped_reason = reason
            self.finished = True
            if report is not None and len(self.session.records) > self._persisted_games:
                h = report["human"]
                last_rec = self.session.records[-1]
                more = self.table.profile_store.update_career_rank(
                    mu=float(h["mu"]),
                    sigma=float(h["sigma"]),
                    ci_half_width=float(h["ci_half_width"]),
                    games_played=int(h["total_career_games"]),
                    preset=str(report.get("preset") or "single"),
                    last_opponent_id=last_rec.opponent_id,
                    last_soft_score=last_rec.soft_score,
                )
                seen_ids = {a["id"] for a in self.table.newly_unlocked}
                for a in more:
                    if a["id"] not in seen_ids:
                        self.table.newly_unlocked.append(a)
                self._persisted_games = len(self.session.records)
            self.table.phase = "session_over"
