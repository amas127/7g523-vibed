"""Universal (N, H)-invariant catalog, stateless encoder, oracle, and PFSP helpers.

Lifts ``obs_v5`` + ``ActCond`` from fixed ``(N=2, H=7)`` to the full ``54 x 1``
free-for-all ``7-Gui-5-2-3`` table family:

    {(N, H) in Z^2 : N >= 2, H >= 5, N * H <= 54}   (65 tables; N_max=10, H_max=27)

See ``docs/intent/universal-nh-spec.md`` for the complete tensor contract.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from functools import cache, lru_cache
from typing import Any

import numpy as np

from .actions import SUIT_N, Action, catalog_for
from .cards import (
    CARD_INDEX,
    CARD_POINT_TABLE,
    NATURAL_ORDER,
    NUM_CARDS,
    POINT_VALUE,
    RANK_INDEX,
    Card,
    Rank,
)
from .combos import ComboKind, classify
from .game import GameState, View
from .rules import DEFAULT_RULES, Rules

__all__ = [
    "EGO_DIM",
    "H_MAX",
    "KIND_TO_ID",
    "K_MAX",
    "MASTER_RULES",
    "NUM_UNIV_TEMPLATES",
    "N_MAX",
    "OPP_FEAT_DIM",
    "STOCK_LOC",
    "T_MAX",
    "UNIVERSAL_CATALOG",
    "UNIVERSAL_SCHEMA",
    "UNIV_NVEC",
    "UNIV_PASS_ID",
    "UniversalPfspTracker",
    "all_valid_nh_tables",
    "arcsin_nzs_reward",
    "core_nh_tables",
    "encode_universal_oracle",
    "encode_universal_view",
    "encode_universal_views",
    "is_exact_int",
    "local_to_univ",
    "parse_nh_tables",
    "project_mask_to_univ",
    "rank_centered_outcome",
    "rules_for_table",
    "stratified_nh_weights",
    "terminal_win_nzs_reward",
    "univ_to_local",
    "validate_universal_view",
]

UNIVERSAL_SCHEMA: str = "universal_nh_v1"
N_MAX: int = 10
H_MAX: int = 27
K_MAX: int = N_MAX - 1  # 9 opponent slots
T_MAX: int = NUM_CARDS * N_MAX  # 540 max public events
EGO_DIM: int = 165
OPP_FEAT_DIM: int = 54
STOCK_LOC: int = K_MAX  # 9

KIND_TO_ID: dict[ComboKind | None, int] = {
    ComboKind.SINGLE: 0,
    ComboKind.PAIR: 1,
    ComboKind.STRAIGHT: 2,
    ComboKind.CONSECUTIVE_PAIRS: 3,
    ComboKind.SMALL_BOMB: 4,
    ComboKind.BIG_BOMB: 5,
    None: 6,
}

MASTER_RULES: Rules = Rules(
    num_players=2,
    hand_size=27,
    straight_max=13,
    consecutive_pairs_max=13,
)


def _canonical_key(action: Action) -> tuple[ComboKind | None, tuple[tuple[int, int], ...]]:
    """Order-invariant rank-multiset key for an action template."""
    return (action.kind, tuple(sorted((int(r), c) for r, c in action.need)))


def _build_universal_catalog() -> tuple[Action, ...]:
    """Build the 318-template canonical catalog from ``MASTER_RULES``."""
    raw = catalog_for(MASTER_RULES)
    filtered: list[Action] = []
    seen: set[tuple[ComboKind | None, tuple[tuple[int, int], ...]]] = set()
    canon_start = NATURAL_ORDER[0]
    for action in raw:
        if (
            action.kind in (ComboKind.STRAIGHT, ComboKind.CONSECUTIVE_PAIRS)
            and len(action.ranks) == len(NATURAL_ORDER)
            and action.ranks[0] != canon_start
        ):
            continue
        key = _canonical_key(action)
        if key in seen:
            continue
        seen.add(key)
        filtered.append(action)
    return tuple(filtered)


UNIVERSAL_CATALOG: tuple[Action, ...] = _build_universal_catalog()
NUM_UNIV_TEMPLATES: int = len(UNIVERSAL_CATALOG)  # 318
UNIV_PASS_ID: int = NUM_UNIV_TEMPLATES - 1  # 317
UNIV_NVEC: tuple[int, int] = (NUM_UNIV_TEMPLATES, SUIT_N)  # (318, 4)

assert NUM_UNIV_TEMPLATES == 318, f"expected 318 universal templates, got {NUM_UNIV_TEMPLATES}"
assert UNIVERSAL_CATALOG[UNIV_PASS_ID].is_pass

_UNIV_KEY_TO_ID: dict[tuple[ComboKind | None, tuple[tuple[int, int], ...]], int] = {
    _canonical_key(action): idx for idx, action in enumerate(UNIVERSAL_CATALOG)
}


def is_exact_int(value: Any) -> bool:
    """True for Python/NumPy integers, excluding ``bool`` and floats."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def rules_for_table(num_players: int, hand_size: int) -> Rules:
    """Validate ``(N, H)`` in the 65-table domain and build its ``Rules``."""
    if not is_exact_int(num_players) or not is_exact_int(hand_size):
        raise ValueError(
            f"num_players and hand_size must be exact integers, got "
            f"{num_players!r}, {hand_size!r}"
        )
    n = int(num_players)
    h = int(hand_size)
    if n < 2 or n > N_MAX:
        raise ValueError(f"num_players must be in [2, {N_MAX}], got {n}")
    if h < 5 or h > H_MAX:
        raise ValueError(f"hand_size must be in [5, {H_MAX}], got {h}")
    if n * h > NUM_CARDS:
        raise ValueError(f"deal {n} * {h} = {n * h} exceeds {NUM_CARDS} cards")
    return Rules(
        num_players=n,
        hand_size=h,
        straight_max=min(h, 13),
        consecutive_pairs_max=max(3, min(h // 2, 13)),
    )


@cache
def all_valid_nh_tables() -> tuple[tuple[int, int], ...]:
    """All 65 valid free-for-all ``(N, H)`` tables with ``N >= 2, H >= 5, N*H <= 54``."""
    tables: list[tuple[int, int]] = []
    for n in range(2, N_MAX + 1):
        for h in range(5, (NUM_CARDS // n) + 1):
            tables.append((n, h))
    return tuple(tables)


@cache
def core_nh_tables() -> tuple[tuple[int, int], ...]:
    """Core 15-table grid: ``N in {2, 3, 4}``, ``H in {5, 6, 7, 8, 9}``."""
    return tuple((n, h) for n in range(2, 5) for h in range(5, 10))


def _parse_int_span(part: str) -> range:
    p = part.strip()
    if ".." in p:
        lo_s, hi_s = p.split("..", 1)
    elif "-" in p[1:]:
        idx = p.index("-", 1)
        lo_s, hi_s = p[:idx], p[idx + 1 :]
    else:
        val = int(p)
        return range(val, val + 1)
    lo, hi = int(lo_s), int(hi_s)
    if lo > hi:
        raise ValueError(f"invalid descending range {part!r}")
    return range(lo, hi + 1)


def stratified_nh_weights(
    tables: Sequence[tuple[int, int]], mode: str = "sqrt_n"
) -> np.ndarray:
    """Table sampling weights over ``tables``: ``'sqrt_n'``, ``'linear_n'``, or ``'uniform'``."""
    if not tables:
        raise ValueError("tables must be non-empty")
    if mode == "uniform":
        weights = np.ones(len(tables), dtype=np.float64)
        weights /= weights.sum()
        return weights
    counts_by_n: dict[int, int] = defaultdict(int)
    for n, _h in tables:
        counts_by_n[int(n)] += 1
    if mode == "sqrt_n":
        weights = np.array(
            [math.sqrt(float(n)) / float(counts_by_n[int(n)]) for n, _h in tables],
            dtype=np.float64,
        )
    elif mode == "linear_n":
        weights = np.array(
            [float(n) / float(counts_by_n[int(n)]) for n, _h in tables],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"unsupported table weight mode {mode!r}")
    weights /= weights.sum()
    return weights


def parse_nh_tables(spec: str) -> tuple[tuple[int, int], ...]:
    """Parse ``'all'``, ``'core'``, or comma-separated ``'3x7'`` / ``'2..4x5..9'`` specs."""
    cleaned = spec.strip().lower()
    if cleaned == "all":
        return all_valid_nh_tables()
    if cleaned == "core":
        return core_nh_tables()
    tables: list[tuple[int, int]] = []
    for token in cleaned.split(","):
        tok = token.strip()
        if not tok:
            continue
        sep = "x" if "x" in tok else ("*" if "*" in tok else None)
        if sep is None:
            raise ValueError(f"invalid table token {tok!r}; expected NxH (e.g. 3x7)")
        n_str, h_str = tok.split(sep, 1)
        for n in _parse_int_span(n_str):
            for h in _parse_int_span(h_str):
                rules_for_table(n, h)  # validate bounds
                tables.append((n, h))
    if not tables:
        raise ValueError(f"no tables parsed from {spec!r}")
    return tuple(dict.fromkeys(tables))


@cache
def local_to_univ(rules: Rules) -> tuple[int, ...]:
    """Map local ``catalog_for(rules)`` indices to universal ``0..317`` indices."""
    return tuple(_UNIV_KEY_TO_ID[_canonical_key(a)] for a in catalog_for(rules))


@cache
def univ_to_local(rules: Rules) -> tuple[int, ...]:
    """Map universal ``0..317`` indices to local ``catalog_for(rules)`` indices (``-1`` if absent)."""
    local_cat = catalog_for(rules)
    local_by_key: dict[tuple[ComboKind | None, tuple[tuple[int, int], ...]], int] = {}
    for idx, action in enumerate(local_cat):
        key = _canonical_key(action)
        # For 13-rank full cycles, retain the lowest index (canonical start=0).
        if key not in local_by_key:
            local_by_key[key] = idx
    return tuple(local_by_key.get(_canonical_key(a), -1) for a in UNIVERSAL_CATALOG)


def project_mask_to_univ(mask: int, rules: Rules) -> np.ndarray:
    """Project local ``view.mask`` bitmask into the ``322``-d universal joint mask."""
    l2u = local_to_univ(rules)
    out = np.zeros(NUM_UNIV_TEMPLATES + SUIT_N, dtype=bool)
    m = int(mask) & ((1 << len(l2u)) - 1)
    while m:
        lsb = m & -m
        loc_id = lsb.bit_length() - 1
        out[l2u[loc_id]] = True
        m ^= lsb
    out[NUM_UNIV_TEMPLATES:] = True
    return out


_RING_GEOM: tuple[tuple[tuple[float, float, float, float, float, float], ...], ...] = tuple(
    tuple(
        (
            1.0 if k == 1 else 0.0,
            1.0 if k == n - 1 else 0.0,
            float(k) / float(n),
            float(n - k) / float(n),
            math.sin(2.0 * math.pi * float(k) / float(n)),
            math.cos(2.0 * math.pi * float(k) / float(n)),
        )
        if (n >= 2 and 1 <= k < n)
        else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for k in range(N_MAX)
    )
    for n in range(N_MAX + 1)
)


@lru_cache(maxsize=65536)
def _card_tuple_info(cards: tuple[Card, ...]) -> tuple[int, int, int, int, tuple[int, ...]]:
    """Cached ``(54-bit mask, kind_id, n_cards, pts_sum, rank_ints)`` for a played card tuple."""
    if not cards:
        return (0, KIND_TO_ID[None], 0, 0, ())
    bitmask = 0
    pts_sum = 0
    ranks: list[int] = []
    c_idx = CARD_INDEX
    p_tab = CARD_POINT_TABLE
    for c in cards:
        bitmask |= 1 << c_idx[c]
        pts_sum += p_tab[c]
        ranks.append(int(c.rank))
    combo = classify(cards, MASTER_RULES)
    kind_id = KIND_TO_ID[combo.kind] if combo is not None else KIND_TO_ID[None]
    return (bitmask, kind_id, len(cards), pts_sum, tuple(ranks))


def validate_universal_view(view: View, fallback_rules: Rules) -> Rules:
    """Resolve and validate ``view.rules`` (or ``fallback_rules``) against ``view``."""
    r = view.rules if view.rules is not None else fallback_rules
    if r.num_players < 2 or r.num_players > N_MAX:
        raise ValueError(f"num_players must be in [2, {N_MAX}], got {r.num_players}")
    if r.hand_size < 1 or r.hand_size > H_MAX:
        raise ValueError(f"hand_size must be in [1, {H_MAX}], got {r.hand_size}")
    if r.num_players * r.hand_size > NUM_CARDS:
        raise ValueError(
            f"deal {r.num_players} * {r.hand_size} exceeds {NUM_CARDS} cards"
        )
    if r.total_points <= 0:
        raise ValueError(f"total_points must be > 0, got {r.total_points}")
    if (
        len(view.scores) != r.num_players
        or len(view.counts) != r.num_players
        or len(view.revealed) != r.num_players
    ):
        raise ValueError(
            f"view tuple lengths ({len(view.scores)}, {len(view.counts)}, {len(view.revealed)}) "
            f"do not match num_players={r.num_players}"
        )
    if not (0 <= view.seat < r.num_players):
        raise ValueError(f"view.seat={view.seat} out of range for num_players={r.num_players}")
    if int(view.mask) < 0:
        raise ValueError(f"view.mask must be non-negative, got {view.mask}")
    return r


def _encode_single_view_into(
    view: View,
    rules: Rules,
    ego_out: np.ndarray,
    opp_out: np.ndarray,
    opp_mask_out: np.ndarray,
    ev_out: np.ndarray | None = None,
    *,
    already_zeroed: bool = False,
) -> tuple[np.ndarray, int]:
    """Encode one validated ``View`` into pre-allocated ego/opp/event rows."""
    n = rules.num_players
    h = rules.hand_size
    total_pts = float(rules.total_points)
    inv_total_pts = 1.0 / total_pts
    inv_h = 1.0 / float(h)
    seat = view.seat
    card_idx = CARD_INDEX
    pts_table = CARD_POINT_TABLE

    if not already_zeroed:
        ego_out.fill(0.0)
        opp_out.fill(0.0)
        opp_mask_out.fill(False)

    # 1. Ego vector (165-d)
    ego_out[85:139] = 1.0
    point_hold = 0
    for card in view.hand:
        ci = card_idx[card]
        ego_out[ci] = 1.0
        ego_out[85 + ci] = 0.0
        point_hold += pts_table[card]

    inc = view.incumbent
    if inc is not None:
        top = inc.top_card
        ego_out[54 + int(top.rank)] = 1.0
        if top.suit is not None:
            ego_out[69 + int(top.suit)] = 1.0
        ego_out[73 + KIND_TO_ID[inc.kind]] = 1.0
        ego_out[79] = inc.size * inv_h
        ego_out[143] = inc.size / float(H_MAX)

    ego_out[80] = view.draw_count / float(NUM_CARDS)
    scores_sum = sum(view.scores)
    trick_points = 0
    for card in view.trick_cards:
        ego_out[85 + card_idx[card]] = 0.0
        trick_points += pts_table[card]

    ego_out[81] = view.scores[seat] * inv_total_pts
    ego_out[82] = trick_points * inv_total_pts
    ego_out[83] = (total_pts - scores_sum - trick_points) * inv_total_pts
    ego_out[84] = point_hold * inv_total_pts

    for card in view.revealed:
        ego_out[85 + card_idx[card]] = 0.0
    for card in view.played:
        ego_out[85 + card_idx[card]] = 0.0

    ego_out[139] = 1.0 / float(n)
    ego_out[140] = (n - 2) / 8.0
    ego_out[141] = h / float(H_MAX)
    ego_out[142] = len(view.hand) * inv_h
    ego_out[144] = 1.0 if view.last_player == seat else 0.0

    ego_rev = view.revealed[seat]
    ego_out[145 + RANK_INDEX[ego_rev.rank]] = 1.0
    if ego_rev.suit is not None:
        ego_out[160 + int(ego_rev.suit)] = 1.0
    ego_out[164] = 1.0 if ego_rev in view.hand else 0.0

    # 2. Public plays -> event records + per-seat public tallies
    plays = view.plays
    if len(plays) > T_MAX:
        plays = plays[-T_MAX:]
    t_len = len(plays)

    # Tallies indexed by relative offset k in 1..n-1 (row k-1 in opp_out)
    played_ranks = [[0] * 15 for _ in range(n)]
    pts_played = [0] * n
    cards_played = [0] * n
    non_pass = [0] * n
    passes = [0] * n
    tricks_opened = [0] * n
    went_out = [0] * n
    n_shifted = (n & 0xF) << 4
    cti = _card_tuple_info

    w0_list: list[int] = [0] * t_len
    w1_list: list[int] = [0] * t_len
    for idx, play in enumerate(plays):
        rel = (play.seat - seat) % n
        cbits, kind_id, n_cards, p_pts, p_ranks = cti(play.cards)
        is_pass = 1 if n_cards == 0 else 0
        opens = 1 if play.opens_trick else 0
        wout = 1 if play.went_out else 0
        w0_list[idx] = cbits
        w1_list[idx] = (
            (rel & 0xF)
            | n_shifted
            | ((kind_id & 0x7) << 8)
            | ((n_cards if n_cards <= NUM_CARDS else NUM_CARDS) << 11)
            | (is_pass << 17)
            | (opens << 18)
            | (wout << 19)
        )
        if rel != 0:
            if is_pass:
                passes[rel] += 1
            else:
                non_pass[rel] += 1
                cards_played[rel] += n_cards
                pts_played[rel] += p_pts
                pr_row = played_ranks[rel]
                for rk in p_ranks:
                    pr_row[rk] += 1
            if opens:
                tricks_opened[rel] += 1
            if wout:
                went_out[rel] += 1

    if ev_out is not None:
        if t_len > 0:
            ev_out[:t_len, 0] = w0_list
            ev_out[:t_len, 1] = w1_list
        ev_arr = ev_out
    else:
        ev_arr = np.zeros((max(1, t_len), 2), dtype=np.int64)
        if t_len > 0:
            ev_arr[:t_len, 0] = w0_list
            ev_arr[:t_len, 1] = w1_list

    # Current-trick pass flags (strictly 0.0 when no incumbent is on the table)
    passed_in_trick = [0.0] * n
    passed_vs_inc = [0.0] * n
    if inc is not None and plays:
        trick_start = 0
        for j in range(t_len - 1, -1, -1):
            if plays[j].opens_trick:
                trick_start = j
                break
        last_non_pass = trick_start - 1
        for j in range(trick_start, t_len):
            p = plays[j]
            rel = (p.seat - seat) % n
            if not p.cards:
                if rel != 0:
                    passed_in_trick[rel] = 1.0
            else:
                last_non_pass = j
        for j in range(last_non_pass + 1, t_len):
            p = plays[j]
            rel = (p.seat - seat) % n
            if not p.cards and rel != 0:
                passed_vs_inc[rel] = 1.0

    # 3. Opponent ring features (54-d per active opponent k=1..n-1)
    counts = view.counts
    scores = view.scores
    revealed = view.revealed
    last_player = view.last_player
    active_opps = sum(1 for m in range(1, n) if counts[(seat + m) % n] > 0)
    inv_active_opps = 1.0 / float(max(active_opps, 1))
    active_ahead = 0
    ring_n = _RING_GEOM[n]
    inv_hmax = 1.0 / float(H_MAX)
    inv_ncards = 1.0 / float(NUM_CARDS)

    for k in range(1, n):
        s_k = (seat + k) % n
        opp_mask_out[k - 1] = True
        cnt_k = counts[s_k]
        rev = revealed[s_k]
        g0, g1, g2, g3, g4, g5 = ring_n[k]
        pr_row = played_ranks[k]
        r_list = [0.0] * OPP_FEAT_DIM
        r_list[0] = scores[s_k] * inv_total_pts
        r_list[1] = cnt_k * inv_h
        r_list[2 + RANK_INDEX[rev.rank]] = 1.0
        if rev.suit is not None:
            r_list[17 + int(rev.suit)] = 1.0
        r_list[21] = cnt_k * inv_hmax
        r_list[22] = 1.0 if cnt_k == 0 else 0.0
        r_list[23] = 1.0 if last_player == s_k else 0.0
        r_list[24] = active_ahead * inv_active_opps
        if cnt_k > 0:
            active_ahead += 1
        r_list[25] = g0
        r_list[26] = g1
        r_list[27] = g2
        r_list[28] = g3
        r_list[29] = g4
        r_list[30] = g5
        r_list[31:46] = [c * 0.25 for c in pr_row]
        r_list[46] = pts_played[k] * 0.01
        r_list[47] = cards_played[k] * inv_ncards
        r_list[48] = non_pass[k] * inv_hmax
        r_list[49] = passes[k] * inv_hmax
        r_list[50] = tricks_opened[k] * inv_hmax
        r_list[51] = went_out[k] * 0.2
        r_list[52] = passed_in_trick[k]
        r_list[53] = passed_vs_inc[k]
        opp_out[k - 1] = r_list

    return ev_arr, t_len


def encode_universal_view(
    view: View, fallback_rules: Rules = DEFAULT_RULES
) -> dict[str, np.ndarray]:
    """Encode a single ``View`` into batch-size-1 universal numpy arrays."""
    return encode_universal_views((view,), fallback_rules=fallback_rules)


def encode_universal_views(
    views: Sequence[View], fallback_rules: Rules = DEFAULT_RULES
) -> dict[str, np.ndarray]:
    """Encode a batch of heterogeneous ``View``s into padded universal numpy arrays."""
    bsz = len(views)
    ego = np.zeros((bsz, EGO_DIM), dtype=np.float32)
    opp_feats = np.zeros((bsz, K_MAX, OPP_FEAT_DIM), dtype=np.float32)
    opp_mask = np.zeros((bsz, K_MAX), dtype=bool)
    event_lengths = np.zeros((bsz,), dtype=np.int64)
    max_t = 1
    for view in views:
        tl = len(view.plays)
        if tl > T_MAX:
            tl = T_MAX
        if tl > max_t:
            max_t = tl
    event_records = np.zeros((bsz, max_t, 2), dtype=np.int64)
    for i, view in enumerate(views):
        r = validate_universal_view(view, fallback_rules)
        _, t_len = _encode_single_view_into(
            view,
            r,
            ego[i],
            opp_feats[i],
            opp_mask[i],
            event_records[i],
            already_zeroed=True,
        )
        event_lengths[i] = t_len

    return {
        "ego": ego,
        "opp_feats": opp_feats,
        "opp_mask": opp_mask,
        "event_records": event_records,
        "event_lengths": event_lengths,
    }


def encode_universal_oracle(
    state: GameState, seat: int, rules: Rules
) -> tuple[np.ndarray, np.ndarray, float]:
    """Encode training-only belief targets for a live non-terminal state.

    Returns ``(card_loc[54], opp_hidden_pts[9], stock_pts)``.
    """
    if state.done:
        raise ValueError("encode_universal_oracle requires a live non-terminal state")
    n = rules.num_players
    total_pts = float(rules.total_points)
    card_idx = CARD_INDEX
    pts_table = CARD_POINT_TABLE

    visible: set[Card] = set(state.hands[seat])
    visible.update(state.revealed)
    visible.update(state.played)
    visible.update(state.trick_cards)

    card_loc = np.full((NUM_CARDS,), -1, dtype=np.int8)
    opp_hidden_pts = np.zeros((K_MAX,), dtype=np.float32)

    for k in range(1, n):
        s_k = (seat + k) % n
        pts = 0
        for c in state.hands[s_k]:
            if c not in visible:
                card_loc[card_idx[c]] = k - 1
                pts += pts_table[c]
        opp_hidden_pts[k - 1] = float(pts) / total_pts

    stock_pts_int = 0
    for c in state.draw_pile:
        if c not in visible:
            card_loc[card_idx[c]] = STOCK_LOC
        stock_pts_int += pts_table[c]

    return card_loc, opp_hidden_pts, float(stock_pts_int) / total_pts


def rank_centered_outcome(scores: Sequence[int], seat: int) -> float:
    """Zero-sum pairwise rank outcome in ``[-1, +1]`` (identical to ``seat_outcome`` at ``N=2``)."""
    n = len(scores)
    if n < 2:
        raise ValueError(f"need at least 2 players, got {n}")
    own = scores[seat]
    total = 0
    for j, s in enumerate(scores):
        if j != seat:
            total += int(own > s) - int(own < s)
    return float(total) / float(n - 1)


def terminal_win_nzs_reward(
    scores: Sequence[int],
    seat: int,
    total_points: int = 100,
    win_jump: float = 1.0,
) -> float:
    """Zero-sum N-symmetric terminal reward (bit-identical to ``terminal_win`` at ``N=2``)."""
    n = len(scores)
    total = sum(scores)
    own = scores[seat]
    margin = (own / float(total_points)) - (total - own) / float((n - 1) * total_points)
    return margin + float(win_jump) * rank_centered_outcome(scores, seat)


def arcsin_nzs_reward(
    scores: Sequence[int],
    seat: int,
    total_points: int = 100,
    win_jump: float = 1.0,
    arcsin_mix: float = 0.5,
) -> float:
    """Zero-sum N-symmetric arcsin-shaped reward (matches ``env.py`` ``arcsin`` at ``N=2``)."""
    alpha = float(arcsin_mix)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"arcsin_mix must lie in [0, 1], got {arcsin_mix!r}")
    if alpha == 0.0:
        return terminal_win_nzs_reward(
            scores, seat, total_points=total_points, win_jump=win_jump
        )
    n = len(scores)
    own = scores[seat]
    tp = float(total_points)
    shaped_sum = 0.0
    for j, s in enumerate(scores):
        if j != seat:
            d = max(-1.0, min(1.0, (own - s) / tp))
            shaped_sum += (1.0 - alpha) * d + alpha * (2.0 / math.pi) * math.asin(d)
    return (shaped_sum / float(n - 1)) + float(win_jump) * rank_centered_outcome(scores, seat)


class UniversalPfspTracker:
    """Float-weighted PFSP tracker for multi-player pairwise opponent attribution."""

    def __init__(self) -> None:
        self.records: dict[str, list[float]] = {}

    def record_pairwise(
        self,
        member_id: str,
        learner_score: int,
        opp_score: int,
        *,
        weight: float = 1.0,
    ) -> None:
        if weight <= 0.0:
            return
        rec = self.records.setdefault(member_id, [0.0, 0.0, 0.0])
        if learner_score > opp_score:
            rec[0] += float(weight)
        elif learner_score == opp_score:
            rec[1] += float(weight)
        else:
            rec[2] += float(weight)

    def total_games(self, member_id: str) -> float:
        rec = self.records.get(member_id)
        return float(rec[0] + rec[1] + rec[2]) if rec else 0.0

    def win_rate(self, member_id: str) -> float:
        rec = self.records.get(member_id)
        if not rec:
            return 0.5
        tot = rec[0] + rec[1] + rec[2]
        if tot <= 1e-9:
            return 0.5
        return (rec[0] + 0.5 * rec[1]) / tot

    def smoothed_win_rate(self, member_id: str, prior_games: float = 10.0) -> float:
        rec = self.records.get(member_id)
        if not rec:
            return 0.5
        tot = rec[0] + rec[1] + rec[2]
        return (rec[0] + 0.5 * rec[1] + 0.5 * prior_games) / (tot + prior_games)

    def weights(self, member_ids: Sequence[str], *, p: float = 2.0) -> list[float]:
        raw: list[float] = []
        for mid in member_ids:
            wr = self.win_rate(mid)
            # Focus on opponents where learner win rate is lower (or evenly matched)
            raw.append(max(1e-3, (1.0 - wr) ** p))
        return raw

    def weights_smoothed(
        self,
        member_ids: Sequence[str],
        *,
        p: float = 2.0,
        floor: float = 0.05,
        prior_games: float = 10.0,
    ) -> list[float]:
        return [
            (1.0 - self.smoothed_win_rate(mid, prior_games)) ** p + floor
            for mid in member_ids
        ]

    def decay(self, factor: float = 0.85) -> None:
        for rec in self.records.values():
            rec[0] *= factor
            rec[1] *= factor
            rec[2] *= factor

    def reset_member(self, member_id: str) -> None:
        self.records.pop(member_id, None)
