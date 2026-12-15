"""The fixed, game-wide action catalog (ADR-0001).

Actions are abstract rank templates; :func:`resolve` turns one into concrete
cards.  Since ADR-0004 a second *suit head* lets the policy pick the top
card's suit: :func:`resolve` takes an optional ``suit`` and :func:`top_rank` /
:func:`suit_options` describe where that choice applies.  :func:`action_mask`
is the single legality authority shared by the environment and every bot.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache

from .cards import (
    CARD_KEY_TABLE,
    CARD_RANK_SUIT_BIT,
    NATURAL_ORDER,
    RANK_LABELS,
    STANDARD_RANKS,
    Card,
    Rank,
    Suit,
    card_key,
)
from .combos import Combo, ComboKind, beats, classify
from .rules import DEFAULT_RULES, Rules

#: Size of the suit head: ``♦ ♣ ♥ ♠`` (ADR-0004).
SUIT_N: int = len(Suit)

#: Precomputed 8-bit boolean expansions for fast :func:`joint_mask_bits`.
_BYTE_BOOLS: tuple[tuple[bool, ...], ...] = tuple(
    tuple(bool((byte >> bit) & 1) for bit in range(8)) for byte in range(256)
)

#: 15-bit mask containing both joker ranks (for 王炸 feasibility).
_JOKER_BITS: int = (1 << int(Rank.SMALL_JOKER)) | (1 << int(Rank.BIG_JOKER))


@dataclass(frozen=True, slots=True)
class Action:
    kind: ComboKind | None
    ranks: tuple[Rank, ...] = ()
    label: str = ""

    @property
    def is_pass(self) -> bool:
        return self.kind is None

    @property
    def need(self) -> tuple[tuple[Rank, int], ...]:
        """How many cards of each rank the template requires."""
        if self.kind is ComboKind.PAIR:
            return ((self.ranks[0], 2),)
        if self.kind is ComboKind.SMALL_BOMB:
            if len(self.ranks) == 1:
                return ((self.ranks[0], 3),)
            return tuple((rank, 1) for rank in self.ranks)
        if self.kind is ComboKind.BIG_BOMB:
            return ((self.ranks[0], 4),)
        if self.kind is ComboKind.CONSECUTIVE_PAIRS:
            return tuple((rank, 2) for rank in self.ranks)
        return tuple((rank, 1) for rank in self.ranks)  # SINGLE / STRAIGHT

    def __str__(self) -> str:
        if self.is_pass:
            return "PASS"
        return self.label or "".join(RANK_LABELS[rank] for rank in self.ranks)


def build_catalog(rules: Rules = DEFAULT_RULES) -> tuple[Action, ...]:
    """Enumerate every template the game can ever offer, ending with PASS."""
    catalog: list[Action] = []

    for rank in Rank:
        catalog.append(Action(ComboKind.SINGLE, (rank,)))
    for rank in STANDARD_RANKS:
        catalog.append(Action(ComboKind.PAIR, (rank,)))

    cycle = len(NATURAL_ORDER)
    max_straight = min(rules.straight_max, cycle)
    for length in range(rules.straight_min, max_straight + 1):
        for start in range(cycle):
            ranks = tuple(NATURAL_ORDER[(start + k) % cycle] for k in range(length))
            catalog.append(Action(ComboKind.STRAIGHT, ranks))

    max_pairs = min(rules.consecutive_pairs_max, cycle // 2)
    for pairs in range(rules.consecutive_pairs_min, max_pairs + 1):
        for start in range(cycle):
            ranks = tuple(NATURAL_ORDER[(start + k) % cycle] for k in range(pairs))
            catalog.append(Action(ComboKind.CONSECUTIVE_PAIRS, ranks))

    for rank in STANDARD_RANKS:
        catalog.append(Action(ComboKind.SMALL_BOMB, (rank,)))
    catalog.append(
        Action(ComboKind.SMALL_BOMB, (Rank.SMALL_JOKER, Rank.BIG_JOKER), "王炸")
    )
    for rank in STANDARD_RANKS:
        catalog.append(Action(ComboKind.BIG_BOMB, (rank,)))

    catalog.append(Action(None, ()))
    return tuple(catalog)


@cache
def catalog_for(rules: Rules) -> tuple[Action, ...]:
    return build_catalog(rules)


CATALOG: tuple[Action, ...] = catalog_for(DEFAULT_RULES)
PASS_ID: int = len(CATALOG) - 1


def nvec_for(rules: Rules = DEFAULT_RULES) -> tuple[int, ...]:
    """Head sizes of the ``MultiDiscrete`` action space (ADR-0004).

    One template head plus the preference heads (today just the top-card suit
    head).  Owning the shape here keeps ``env`` and ``networks`` from each
    knowing how the action space is laid out.
    """
    return (len(catalog_for(rules)), SUIT_N)


def joint_mask_bits(template_mask: int, nvec: Sequence[int]) -> list[bool]:
    """Flat per-head mask: template legality, then preference heads all open.

    Heads after the template (the suit head today, ADR-0004) are preferences:
    every value is executable — an unavailable or weaker choice falls back to
    the strongest realisation — so they stay open and per-head sampling remains
    valid.  Taking ``nvec`` rather than ``rules`` lets the old single-head
    checkpoints reuse this too.
    """
    n0 = int(nvec[0])
    bits: list[bool] = []
    full_bytes = n0 >> 3
    m = template_mask
    byte_table = _BYTE_BOOLS
    for _ in range(full_bytes):
        bits.extend(byte_table[m & 0xFF])
        m >>= 8
    rem = n0 & 7
    if rem:
        bits.extend(byte_table[m & 0xFF][:rem])
    for size in nvec[1:]:
        bits.extend([True] * int(size))
    return bits


def index_hand(hand: Iterable[Card]) -> dict[Rank, list[Card]]:
    """Group a hand by rank, strongest suits first, ready for repeated lookups."""
    by_rank: dict[Rank, list[Card]] = {}
    for card in hand:
        pool = by_rank.get(card.rank)
        if pool is None:
            by_rank[card.rank] = [card]
        else:
            pool.append(card)
    key_get = CARD_KEY_TABLE.__getitem__
    for pool in by_rank.values():
        if len(pool) > 1:
            pool.sort(key=key_get, reverse=True)
    return by_rank


def _resolve_indexed(
    action: Action,
    by_rank: dict[Rank, list[Card]],
    rules: Rules,
    target: Rank | None = None,
    suit: Suit | None = None,
    *,
    trusted: bool = False,
) -> Combo | None:
    chosen: list[Card] = []
    for rank, count in action.need:
        pool = by_rank.get(rank)
        if pool is None or len(pool) < count:
            return None
        if rank == target:
            # The top rank is the only rank whose suit can decide the trick:
            # play the requested card (or the strongest) plus the weakest extras.
            preferred = pool[0]
            if suit is not None:
                held = next((card for card in pool if card.suit is suit), None)
                if held is not None:
                    preferred = held
            chosen.append(preferred)
            if count > 1:
                rest = [card for card in pool if card is not preferred]
                chosen.extend(rest[::-1][: count - 1])
            continue
        # Anywhere else suits are comparison-free, and keeping stronger cards of
        # the same rank weakly dominates: spend the weakest ones first.
        chosen.extend(pool[-count:])
    if trusted:
        if len(chosen) > 1:
            chosen.sort(key=CARD_KEY_TABLE.__getitem__)
        return Combo(action.kind, tuple(chosen))  # type: ignore[arg-type]
    combo = classify(chosen, rules)
    if combo is None or combo.kind != action.kind:
        return None
    return combo


def top_rank(action: Action) -> Rank | None:
    """The rank whose suit decides the combo's tie-break.

    ``None`` for PASS and bombs: their comparison ignores suits entirely, so
    the suit head is inert there.
    """
    if action.kind in (None, ComboKind.SMALL_BOMB, ComboKind.BIG_BOMB):
        return None
    if action.kind in (ComboKind.SINGLE, ComboKind.PAIR):
        return action.ranks[0]
    # STRAIGHT / CONSECUTIVE_PAIRS: the top card is the max rank in point order.
    return max(action.ranks, key=int)


def suit_options(
    action: Action, hand: Iterable[Card], rules: Rules = DEFAULT_RULES
) -> tuple[Suit, ...]:
    """Top-card suits available for ``action``, strongest first (empty if inert)."""
    target = top_rank(action)
    if target is None:
        return ()
    pool = index_hand(hand).get(target, [])
    held = {card.suit for card in pool}
    return tuple(suit for suit in reversed(Suit) if suit in held)


def resolve(
    action: Action,
    hand: Iterable[Card],
    rules: Rules = DEFAULT_RULES,
    suit: Suit | int | None = None,
) -> Combo | None:
    """Select concrete cards for ``action`` from ``hand``.

    The rank structure comes from the template; suits fill it by dominance:

    * the *top rank* (the only rank that can decide the trick) plays the
      requested suit when held, else the strongest, plus the **weakest** extras;
    * every other card plays the **weakest** suit available.

    Spending weak cards first keeps stronger cards of the same rank for future
    same-rank ties, which weakly dominates every other realisation: changing a
    non-top suit never changes legality or the trick outcome, and a stronger
    card of a rank can mimic any move a weaker one could make.

    An unavailable suit falls back to the strongest realisation.  Returns
    ``None`` when the hand cannot realise the template (PASS included).
    """
    return resolve_indexed(action, index_hand(hand), rules, suit)


def resolve_indexed(
    action: Action,
    by_rank: dict[Rank, list[Card]],
    rules: Rules = DEFAULT_RULES,
    suit: Suit | int | None = None,
) -> Combo | None:
    """Like :func:`resolve`, but reuses an index from :func:`index_hand`.

    Bots that scan many templates against one hand build the index once instead
    of rebuilding it per lookup.
    """
    if action.kind is None:
        return None
    target = top_rank(action)
    if suit is None or target is None:
        return _resolve_indexed(action, by_rank, rules, target, None)
    return _resolve_indexed(action, by_rank, rules, target, Suit(int(suit)))


def resolve_catalog_action(
    action: Action,
    hand: Iterable[Card],
    rules: Rules = DEFAULT_RULES,
    suit: Suit | int | None = None,
) -> Combo | None:
    """Fast :func:`resolve` for actions known to come from :func:`catalog_for`."""
    if action.kind is None:
        return None
    target = top_rank(action)
    by_rank = index_hand(hand)
    if suit is None or target is None:
        return _resolve_indexed(action, by_rank, rules, target, None, trusted=True)
    return _resolve_indexed(
        action, by_rank, rules, target, Suit(int(suit)), trusted=True
    )


class _MaskPlan:
    """Precomputed bitmask tables for O(hand) exact :func:`action_mask`."""

    __slots__ = (
        "pass_bit",
        "singles",
        "pairs",
        "straights_by_size",
        "cpairs_by_size",
        "small_triple_bombs",
        "joker_bomb_bit",
        "joker_bomb_rank",
        "big_bombs",
    )

    def __init__(self, rules: Rules) -> None:
        catalog = catalog_for(rules)
        pass_bit = 0
        singles: list[tuple[int, int, int]] = []
        pairs: list[tuple[int, int, int]] = []
        straights: dict[int, list[tuple[int, int, int]]] = {}
        cpairs: dict[int, list[tuple[int, int, int]]] = {}
        small_triples: list[tuple[int, int, int]] = []
        joker_bomb_bit = 0
        joker_bomb_rank = int(Rank.BIG_JOKER)
        big_bombs: list[tuple[int, int, int]] = []

        for index, action in enumerate(catalog):
            abit = 1 << index
            kind = action.kind
            if kind is None:
                pass_bit = abit
            elif kind is ComboKind.SINGLE:
                r = int(action.ranks[0])
                singles.append((abit, 1 << r, r))
            elif kind is ComboKind.PAIR:
                r = int(action.ranks[0])
                pairs.append((abit, 1 << r, r))
            elif kind is ComboKind.STRAIGHT:
                req = 0
                top_r = -1
                for rank in action.ranks:
                    r = int(rank)
                    req |= 1 << r
                    if r > top_r:
                        top_r = r
                straights.setdefault(len(action.ranks), []).append((abit, req, top_r))
            elif kind is ComboKind.CONSECUTIVE_PAIRS:
                req = 0
                top_r = -1
                for rank in action.ranks:
                    r = int(rank)
                    req |= 1 << r
                    if r > top_r:
                        top_r = r
                cpairs.setdefault(len(action.ranks) * 2, []).append((abit, req, top_r))
            elif kind is ComboKind.SMALL_BOMB:
                if len(action.ranks) == 1:
                    r = int(action.ranks[0])
                    small_triples.append((abit, 1 << r, r))
                else:
                    joker_bomb_bit = abit
            elif kind is ComboKind.BIG_BOMB:
                r = int(action.ranks[0])
                big_bombs.append((abit, 1 << r, r))

        self.pass_bit = pass_bit
        self.singles = tuple(singles)
        self.pairs = tuple(pairs)
        self.straights_by_size = tuple(
            (size, tuple(entries)) for size, entries in sorted(straights.items())
        )
        self.cpairs_by_size = tuple(
            (size, tuple(entries)) for size, entries in sorted(cpairs.items())
        )
        self.small_triple_bombs = tuple(small_triples)
        self.joker_bomb_bit = joker_bomb_bit
        self.joker_bomb_rank = joker_bomb_rank
        self.big_bombs = tuple(big_bombs)

    def compute(self, hand: frozenset[Card], incumbent: Combo | None) -> int:
        n_hand = len(hand)
        if n_hand == 0:
            return self.pass_bit if incumbent is not None else 0

        counts = [0] * 15
        max_suit = [-2] * 15
        m1 = m2 = m3 = m4 = 0
        card_info = CARD_RANK_SUIT_BIT
        for card in hand:
            r, s, rbit = card_info[card]
            c = counts[r] + 1
            counts[r] = c
            if s > max_suit[r]:
                max_suit[r] = s
            if c == 1:
                m1 |= rbit
            elif c == 2:
                m2 |= rbit
            elif c == 3:
                m3 |= rbit
            elif c == 4:
                m4 |= rbit

        if incumbent is None:
            mask = 0
            for abit, rbit, _ in self.singles:
                if m1 & rbit:
                    mask |= abit
            if m2:
                for abit, rbit, _ in self.pairs:
                    if m2 & rbit:
                        mask |= abit
            for size, entries in self.straights_by_size:
                if size > n_hand:
                    break
                for abit, req, _ in entries:
                    if (m1 & req) == req:
                        mask |= abit
            if m2:
                for size, entries in self.cpairs_by_size:
                    if size > n_hand:
                        break
                    for abit, req, _ in entries:
                        if (m2 & req) == req:
                            mask |= abit
            if m3:
                for abit, rbit, _ in self.small_triple_bombs:
                    if m3 & rbit:
                        mask |= abit
            if (m1 & _JOKER_BITS) == _JOKER_BITS:
                mask |= self.joker_bomb_bit
            if m4:
                for abit, rbit, _ in self.big_bombs:
                    if m4 & rbit:
                        mask |= abit
            return mask

        mask = self.pass_bit
        if incumbent.is_bomb:
            inc_top_rank = incumbent.top_rank
            if incumbent.tier == 3:
                if m3:
                    for abit, rbit, top_r in self.small_triple_bombs:
                        if (m3 & rbit) and top_r > inc_top_rank:
                            mask |= abit
                if (
                    (m1 & _JOKER_BITS) == _JOKER_BITS
                    and self.joker_bomb_rank > inc_top_rank
                ):
                    mask |= self.joker_bomb_bit
                if m4:
                    for abit, rbit, _ in self.big_bombs:
                        if m4 & rbit:
                            mask |= abit
            else:
                if m4:
                    for abit, rbit, top_r in self.big_bombs:
                        if (m4 & rbit) and top_r > inc_top_rank:
                            mask |= abit
            return mask

        # Non-bomb incumbent: every held bomb beats it.
        if m3:
            for abit, rbit, _ in self.small_triple_bombs:
                if m3 & rbit:
                    mask |= abit
        if (m1 & _JOKER_BITS) == _JOKER_BITS:
            mask |= self.joker_bomb_bit
        if m4:
            for abit, rbit, _ in self.big_bombs:
                if m4 & rbit:
                    mask |= abit

        inc_family = incumbent.family
        inc_size = incumbent.size
        inc_top_rank, inc_top_suit = incumbent.top_key

        if inc_family == 0:
            if inc_size == 1:
                for abit, rbit, r in self.singles:
                    if (m1 & rbit) and (
                        r > inc_top_rank
                        or (r == inc_top_rank and max_suit[r] > inc_top_suit)
                    ):
                        mask |= abit
                for size, entries in self.straights_by_size:
                    if size > n_hand:
                        break
                    for abit, req, _ in entries:
                        if (m1 & req) == req:
                            mask |= abit
            else:
                for size, entries in self.straights_by_size:
                    if size > n_hand:
                        break
                    if size < inc_size:
                        continue
                    if size == inc_size:
                        for abit, req, top_r in entries:
                            if (m1 & req) == req and (
                                top_r > inc_top_rank
                                or (
                                    top_r == inc_top_rank
                                    and max_suit[top_r] > inc_top_suit
                                )
                            ):
                                mask |= abit
                    else:
                        for abit, req, _ in entries:
                            if (m1 & req) == req:
                                mask |= abit
        elif m2:
            if inc_size == 2:
                for abit, rbit, r in self.pairs:
                    if (m2 & rbit) and (
                        r > inc_top_rank
                        or (r == inc_top_rank and max_suit[r] > inc_top_suit)
                    ):
                        mask |= abit
                for size, entries in self.cpairs_by_size:
                    if size > n_hand:
                        break
                    for abit, req, _ in entries:
                        if (m2 & req) == req:
                            mask |= abit
            else:
                for size, entries in self.cpairs_by_size:
                    if size > n_hand:
                        break
                    if size < inc_size:
                        continue
                    if size == inc_size:
                        for abit, req, top_r in entries:
                            if (m2 & req) == req and (
                                top_r > inc_top_rank
                                or (
                                    top_r == inc_top_rank
                                    and max_suit[top_r] > inc_top_suit
                                )
                            ):
                                mask |= abit
                    else:
                        for abit, req, _ in entries:
                            if (m2 & req) == req:
                                mask |= abit
        return mask


@cache
def _mask_plan_for(rules: Rules) -> _MaskPlan:
    return _MaskPlan(rules)


def action_mask(
    hand: Iterable[Card],
    incumbent: Combo | None,
    rules: Rules = DEFAULT_RULES,
) -> int:
    """134-bit mask of every legal action for this hand against ``incumbent``.

    Legality is checked on the strongest-suit realisation: a suit choice only
    moves the top card's ``(rank, suit)``, and within a family ``beats`` is
    monotone in that key, so if any suit arrangement beats the incumbent, the
    strongest one does too.  Bombs ignore suits entirely.

    Memoised on the immutable inputs: a seat's mask is rebuilt by both the
    projection and the engine's validation, and a bounded cache collapses that
    duplicate to one computation.
    """
    hand_fs = hand if type(hand) is frozenset else frozenset(hand)
    return _action_mask_cached(hand_fs, incumbent, rules)


@lru_cache(maxsize=8192)
def _action_mask_cached(
    hand: frozenset[Card], incumbent: Combo | None, rules: Rules
) -> int:
    return _mask_plan_for(rules).compute(hand, incumbent)


def legal_ids(mask: int) -> list[int]:
    """Ascending action ids set in ``mask``."""
    ids: list[int] = []
    while mask:
        low = mask & -mask
        ids.append(low.bit_length() - 1)
        mask ^= low
    return ids


def split_action(action: object) -> tuple[int, int | None]:
    """Normalise an action from any boundary to ``(template_id, suit | None)``.

    Accepts an ``int`` (template only, strongest suits), a 1-element sequence
    (old single-head checkpoints) or a 2-element sequence / array produced by
    the ``MultiDiscrete([134, 4])`` action space.
    """
    if hasattr(action, "__len__"):
        values = list(action)  # type: ignore[arg-type]
        if len(values) == 1:
            return int(values[0]), None
        if len(values) >= 2:
            suit = values[1]
            return int(values[0]), None if suit is None else int(suit)
        raise ValueError(f"empty action: {action!r}")
    return int(action), None  # type: ignore[arg-type]
