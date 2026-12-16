/* Fast bitboard 2-player 7g523 vectorized engine (RULES_REVISION=3, obs v5).
 *
 * Designed for 100% bit-exact parity with seven523.game.Game / Seven523Env
 * under DEFAULT_RULES (2 players, hand_size=7, 134 templates, 161-d obs v5),
 * eliminating Python object allocation and per-env dispatch overhead in RL.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
  #define SEVEN523_API __declspec(dllexport)
#else
  #define SEVEN523_API
#endif

#ifdef _MSC_VER
  #include <intrin.h>
  static inline int __builtin_ctz(unsigned int x) {
      unsigned long idx = 0;
      _BitScanForward(&idx, x);
      return (int)idx;
  }
  static inline int __builtin_ctzll(unsigned long long x) {
      unsigned long idx = 0;
      _BitScanForward64(&idx, x);
      return (int)idx;
  }
  static inline int __builtin_clz(unsigned int x) {
      unsigned long idx = 0;
      _BitScanReverse(&idx, x);
      return (int)(31 - idx);
  }
  static inline int __builtin_popcount(unsigned int x) {
      return (int)__popcnt(x);
  }
  static inline int __builtin_popcountll(unsigned long long x) {
      return (int)__popcnt64(x);
  }
#endif

#define NUM_CARDS 54
#define NUM_RANKS 15
#define NUM_ACTIONS 134
#define OBS_DIM 161
#define MASK_DIM 138
#define HAND_SIZE 7
#define TOTAL_POINTS 100
#define MASK54 ((UINT64_C(1) << 54) - 1)

/* ComboKind indices matching Python _KIND_INDEX */
#define KIND_SINGLE 0
#define KIND_PAIR 1
#define KIND_STRAIGHT 2
#define KIND_CPAIR 3
#define KIND_SMALL_BOMB 4
#define KIND_BIG_BOMB 5
#define KIND_PASS 6

/* Reward shaping mode codes */
#define REW_TERMINAL 0
#define REW_TRICK_DIFF 1
#define REW_WIN 2
#define REW_TRICK_DIFF_WIN 3
#define REW_TERMINAL_WIN 4
#define REW_SATURATE 5
#define REW_ARCSIN 6

/* Card metadata tables initialized once */
static int8_t CARD_RANK[NUM_CARDS];
static int8_t CARD_SUIT[NUM_CARDS]; /* 0..3, or -1 for jokers */
static uint8_t CARD_PTS[NUM_CARDS];
static uint8_t CARD_KEY[NUM_CARDS]; /* rank * 5 + (suit + 1) */
static uint64_t POINT_CARD_MASK = 0;
/* For rank r in 0..14: base card_id for standard ranks, or 52/53 for jokers */
static uint8_t RANK_TO_CID_BASE[NUM_RANKS];

/* Catalog metadata supplied from Python CATALOG */
typedef struct {
    uint8_t kind;
    int8_t family; /* 0, 1, or -1 */
    uint8_t tier;
    uint8_t size;
    int8_t top_rank; /* 0..14 or -1 for pass */
    uint8_t n_req;
    uint8_t req_ranks[7];
    uint8_t req_counts[7];
    uint16_t req_mask; /* 15-bit rank mask */
    uint8_t need_level; /* 1, 2, 3, or 4 */
} ActionInfo;

static ActionInfo CATALOG[NUM_ACTIONS];
static int CATALOG_READY = 0;

/* Pre-grouped action index lists for ultra-fast mask generation */
static uint8_t SINGLE_IDS[15];
static int N_SINGLES = 0;
static uint8_t PAIR_IDS[13];
static int N_PAIRS = 0;
static uint8_t STRAIGHT_IDS[80];
static int N_STRAIGHTS = 0;
static uint8_t CPAIR_IDS[26];
static int N_CPAIRS = 0;
static uint8_t SMALL_TRIPLE_IDS[13];
static int N_SMALL_TRIPLES = 0;
static uint8_t JOKER_BOMB_ID = 0;
static uint8_t BIG_BOMB_IDS[13];
static int N_BIG_BOMBS = 0;
static uint8_t PASS_ID = 133;

#define JOKER_RANK_BITS ((1u << 12) | (1u << 13))

static inline int popcount64(uint64_t x) {
    return __builtin_popcountll(x);
}

/* SplitMix64 / Xoshiro256** PRNG for fast deterministic per-env deals & random bots */
typedef struct {
    uint64_t s[4];
} RngState;

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static void rng_seed(RngState *r, uint64_t seed) {
    uint64_t x = seed;
    r->s[0] = splitmix64(&x);
    r->s[1] = splitmix64(&x);
    r->s[2] = splitmix64(&x);
    r->s[3] = splitmix64(&x);
}

static inline uint64_t rng_next(RngState *r) {
    const uint64_t result = rotl64(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return result;
}

static inline uint32_t rng_bounded(RngState *r, uint32_t bound) {
    return (uint32_t)(rng_next(r) % bound);
}

SEVEN523_API void init_tables(
    const uint8_t *kind,
    const int8_t *family,
    const uint8_t *tier,
    const uint8_t *size,
    const int8_t *top_rank,
    const uint8_t *n_req,
    const uint8_t *req_ranks,
    const uint8_t *req_counts
) {
    /* Card tables */
    POINT_CARD_MASK = 0;
    for (int cid = 0; cid < 52; ++cid) {
        int std_idx = cid >> 2;
        int suit = cid & 3;
        int rank = (std_idx == 12) ? 14 : std_idx;
        CARD_RANK[cid] = (int8_t)rank;
        CARD_SUIT[cid] = (int8_t)suit;
        CARD_KEY[cid] = (uint8_t)(rank * 5 + suit + 1);
        uint8_t pts = 0;
        if (rank == 11) pts = 5;       /* R5 */
        else if (rank == 4) pts = 10;  /* R10 */
        else if (rank == 7) pts = 10;  /* RK */
        CARD_PTS[cid] = pts;
        if (pts > 0) POINT_CARD_MASK |= (UINT64_C(1) << cid);
    }
    CARD_RANK[52] = 12; CARD_SUIT[52] = -1; CARD_PTS[52] = 0; CARD_KEY[52] = 12 * 5;
    CARD_RANK[53] = 13; CARD_SUIT[53] = -1; CARD_PTS[53] = 0; CARD_KEY[53] = 13 * 5;

    for (int r = 0; r < 12; ++r) RANK_TO_CID_BASE[r] = (uint8_t)(r * 4);
    RANK_TO_CID_BASE[12] = 52;
    RANK_TO_CID_BASE[13] = 53;
    RANK_TO_CID_BASE[14] = 48; /* std_idx 12 * 4 */

    /* Catalog tables */
    N_SINGLES = N_PAIRS = N_STRAIGHTS = N_CPAIRS = N_SMALL_TRIPLES = N_BIG_BOMBS = 0;
    for (int i = 0; i < NUM_ACTIONS; ++i) {
        ActionInfo *a = &CATALOG[i];
        a->kind = kind[i];
        a->family = family[i];
        a->tier = tier[i];
        a->size = size[i];
        a->top_rank = top_rank[i];
        a->n_req = n_req[i];
        uint16_t rmask = 0;
        uint8_t max_c = 0;
        for (int k = 0; k < a->n_req; ++k) {
            uint8_t r = req_ranks[i * 7 + k];
            uint8_t c = req_counts[i * 7 + k];
            a->req_ranks[k] = r;
            a->req_counts[k] = c;
            rmask |= (uint16_t)(1u << r);
            if (c > max_c) max_c = c;
        }
        a->req_mask = rmask;
        a->need_level = max_c;

        if (a->kind == KIND_PASS) PASS_ID = (uint8_t)i;
        else if (a->kind == KIND_SINGLE) SINGLE_IDS[N_SINGLES++] = (uint8_t)i;
        else if (a->kind == KIND_PAIR) PAIR_IDS[N_PAIRS++] = (uint8_t)i;
        else if (a->kind == KIND_STRAIGHT) STRAIGHT_IDS[N_STRAIGHTS++] = (uint8_t)i;
        else if (a->kind == KIND_CPAIR) CPAIR_IDS[N_CPAIRS++] = (uint8_t)i;
        else if (a->kind == KIND_SMALL_BOMB) {
            if (a->n_req == 1) SMALL_TRIPLE_IDS[N_SMALL_TRIPLES++] = (uint8_t)i;
            else JOKER_BOMB_ID = (uint8_t)i;
        } else if (a->kind == KIND_BIG_BOMB) {
            BIG_BOMB_IDS[N_BIG_BOMBS++] = (uint8_t)i;
        }
    }
    CATALOG_READY = 1;
}

typedef struct {
    uint64_t hands[2];
    uint8_t draw_pile[NUM_CARDS];
    uint8_t draw_pos; /* next index to draw; 54 means empty */
    uint8_t scores[2];
    uint8_t trick_points;
    uint64_t trick_bits;
    uint64_t played_bits;
    uint8_t revealed[2]; /* card_id 0..53 */
    uint64_t revealed_bits;
    int8_t current;      /* 0 or 1 */
    int8_t last_player;  /* -1 if None, else 0 or 1 */
    /* Incumbent combo summary (inc_kind == -1 means None) */
    int8_t inc_kind;
    int8_t inc_family;
    uint8_t inc_tier;
    uint8_t inc_size;
    int8_t inc_top_rank;
    int8_t inc_top_suit;
    uint8_t inc_top_key;
    uint8_t empty_order[2];
    uint8_t empty_len;
    uint8_t done;
    double ep_return;
    int64_t ep_length;
    double prev_potential;
    RngState rng;
    RngState bot_rng;
} EnvState;

static inline uint8_t rank_suit_mask(uint64_t hand, int rank) {
    if (rank == 12) return (uint8_t)((hand >> 52) & 1u);
    if (rank == 13) return (uint8_t)((hand >> 53) & 1u);
    return (uint8_t)((hand >> RANK_TO_CID_BASE[rank]) & 0xFu);
}

static inline int hand_points(uint64_t hand) {
    uint64_t p = hand & POINT_CARD_MASK;
    int pts = 0;
    while (p) {
        int cid = __builtin_ctzll(p);
        pts += CARD_PTS[cid];
        p &= p - 1;
    }
    return pts;
}

/* Compute exact 134-bit action mask as (lo64, hi64, top6) or uint8_t[134] */
static void compute_mask_bits(const EnvState *e, int seat, uint8_t out_bits[NUM_ACTIONS]) {
    memset(out_bits, 0, NUM_ACTIONS);
    uint64_t hand = e->hands[seat];
    int n_hand = popcount64(hand);
    if (n_hand == 0) {
        if (e->inc_kind >= 0) out_bits[PASS_ID] = 1;
        return;
    }

    uint16_t m1 = 0, m2 = 0, m3 = 0, m4 = 0;
    int8_t max_suit[NUM_RANKS];
    for (int r = 0; r < 12; ++r) {
        uint8_t sm = (uint8_t)((hand >> (r * 4)) & 0xFu);
        if (sm) {
            int c = __builtin_popcount(sm);
            uint16_t bit = (uint16_t)(1u << r);
            m1 |= bit;
            if (c >= 2) m2 |= bit;
            if (c >= 3) m3 |= bit;
            if (c == 4) m4 |= bit;
            max_suit[r] = (int8_t)(31 - __builtin_clz(sm));
        } else {
            max_suit[r] = -2;
        }
    }
    /* Jokers */
    if ((hand >> 52) & 1u) { m1 |= (1u << 12); max_suit[12] = -1; } else max_suit[12] = -2;
    if ((hand >> 53) & 1u) { m1 |= (1u << 13); max_suit[13] = -1; } else max_suit[13] = -2;
    /* Rank 14 (R7) at bits 48..51 */
    {
        uint8_t sm = (uint8_t)((hand >> 48) & 0xFu);
        if (sm) {
            int c = __builtin_popcount(sm);
            uint16_t bit = (uint16_t)(1u << 14);
            m1 |= bit;
            if (c >= 2) m2 |= bit;
            if (c >= 3) m3 |= bit;
            if (c == 4) m4 |= bit;
            max_suit[14] = (int8_t)(31 - __builtin_clz(sm));
        } else {
            max_suit[14] = -2;
        }
    }

    if (e->inc_kind < 0) {
        for (int i = 0; i < N_SINGLES; ++i) {
            uint8_t id = SINGLE_IDS[i];
            if (m1 & CATALOG[id].req_mask) out_bits[id] = 1;
        }
        if (m2) {
            for (int i = 0; i < N_PAIRS; ++i) {
                uint8_t id = PAIR_IDS[i];
                if (m2 & CATALOG[id].req_mask) out_bits[id] = 1;
            }
        }
        if (n_hand >= 3) {
            for (int i = 0; i < N_STRAIGHTS; ++i) {
                uint8_t id = STRAIGHT_IDS[i];
                const ActionInfo *a = &CATALOG[id];
                if (a->size <= n_hand && (m1 & a->req_mask) == a->req_mask) out_bits[id] = 1;
            }
        }
        if (m2 && n_hand >= 6) {
            for (int i = 0; i < N_CPAIRS; ++i) {
                uint8_t id = CPAIR_IDS[i];
                const ActionInfo *a = &CATALOG[id];
                if (a->size <= n_hand && (m2 & a->req_mask) == a->req_mask) out_bits[id] = 1;
            }
        }
        if (m3) {
            for (int i = 0; i < N_SMALL_TRIPLES; ++i) {
                uint8_t id = SMALL_TRIPLE_IDS[i];
                if (m3 & CATALOG[id].req_mask) out_bits[id] = 1;
            }
        }
        if ((m1 & JOKER_RANK_BITS) == JOKER_RANK_BITS) out_bits[JOKER_BOMB_ID] = 1;
        if (m4) {
            for (int i = 0; i < N_BIG_BOMBS; ++i) {
                uint8_t id = BIG_BOMB_IDS[i];
                if (m4 & CATALOG[id].req_mask) out_bits[id] = 1;
            }
        }
        return;
    }

    out_bits[PASS_ID] = 1;
    if (e->inc_kind == KIND_SMALL_BOMB || e->inc_kind == KIND_BIG_BOMB) {
        int inc_r = e->inc_top_rank;
        if (e->inc_tier == 3) {
            if (m3) {
                for (int i = 0; i < N_SMALL_TRIPLES; ++i) {
                    uint8_t id = SMALL_TRIPLE_IDS[i];
                    const ActionInfo *a = &CATALOG[id];
                    if ((m3 & a->req_mask) && a->top_rank > inc_r) out_bits[id] = 1;
                }
            }
            if ((m1 & JOKER_RANK_BITS) == JOKER_RANK_BITS && 13 > inc_r) {
                out_bits[JOKER_BOMB_ID] = 1;
            }
            if (m4) {
                for (int i = 0; i < N_BIG_BOMBS; ++i) {
                    uint8_t id = BIG_BOMB_IDS[i];
                    if (m4 & CATALOG[id].req_mask) out_bits[id] = 1;
                }
            }
        } else {
            if (m4) {
                for (int i = 0; i < N_BIG_BOMBS; ++i) {
                    uint8_t id = BIG_BOMB_IDS[i];
                    const ActionInfo *a = &CATALOG[id];
                    if ((m4 & a->req_mask) && a->top_rank > inc_r) out_bits[id] = 1;
                }
            }
        }
        return;
    }

    /* Non-bomb incumbent: every bomb beats it */
    if (m3) {
        for (int i = 0; i < N_SMALL_TRIPLES; ++i) {
            uint8_t id = SMALL_TRIPLE_IDS[i];
            if (m3 & CATALOG[id].req_mask) out_bits[id] = 1;
        }
    }
    if ((m1 & JOKER_RANK_BITS) == JOKER_RANK_BITS) out_bits[JOKER_BOMB_ID] = 1;
    if (m4) {
        for (int i = 0; i < N_BIG_BOMBS; ++i) {
            uint8_t id = BIG_BOMB_IDS[i];
            if (m4 & CATALOG[id].req_mask) out_bits[id] = 1;
        }
    }

    int inc_size = e->inc_size;
    int inc_r = e->inc_top_rank;
    int inc_s = e->inc_top_suit;

    if (e->inc_family == 0) {
        if (inc_size == 1) {
            for (int i = 0; i < N_SINGLES; ++i) {
                uint8_t id = SINGLE_IDS[i];
                const ActionInfo *a = &CATALOG[id];
                int r = a->top_rank;
                if ((m1 & a->req_mask) && (r > inc_r || (r == inc_r && max_suit[r] > inc_s))) {
                    out_bits[id] = 1;
                }
            }
            if (n_hand >= 3) {
                for (int i = 0; i < N_STRAIGHTS; ++i) {
                    uint8_t id = STRAIGHT_IDS[i];
                    const ActionInfo *a = &CATALOG[id];
                    if (a->size <= n_hand && (m1 & a->req_mask) == a->req_mask) out_bits[id] = 1;
                }
            }
        } else if (n_hand >= inc_size) {
            for (int i = 0; i < N_STRAIGHTS; ++i) {
                uint8_t id = STRAIGHT_IDS[i];
                const ActionInfo *a = &CATALOG[id];
                if (a->size < inc_size || a->size > n_hand) continue;
                if ((m1 & a->req_mask) != a->req_mask) continue;
                if (a->size > inc_size) {
                    out_bits[id] = 1;
                } else {
                    int r = a->top_rank;
                    if (r > inc_r || (r == inc_r && max_suit[r] > inc_s)) out_bits[id] = 1;
                }
            }
        }
    } else if (m2) {
        if (inc_size == 2) {
            for (int i = 0; i < N_PAIRS; ++i) {
                uint8_t id = PAIR_IDS[i];
                const ActionInfo *a = &CATALOG[id];
                int r = a->top_rank;
                if ((m2 & a->req_mask) && (r > inc_r || (r == inc_r && max_suit[r] > inc_s))) {
                    out_bits[id] = 1;
                }
            }
            if (n_hand >= 6) {
                for (int i = 0; i < N_CPAIRS; ++i) {
                    uint8_t id = CPAIR_IDS[i];
                    const ActionInfo *a = &CATALOG[id];
                    if (a->size <= n_hand && (m2 & a->req_mask) == a->req_mask) out_bits[id] = 1;
                }
            }
        } else if (n_hand >= inc_size) {
            for (int i = 0; i < N_CPAIRS; ++i) {
                uint8_t id = CPAIR_IDS[i];
                const ActionInfo *a = &CATALOG[id];
                if (a->size < inc_size || a->size > n_hand) continue;
                if ((m2 & a->req_mask) != a->req_mask) continue;
                if (a->size > inc_size) {
                    out_bits[id] = 1;
                } else {
                    int r = a->top_rank;
                    if (r > inc_r || (r == inc_r && max_suit[r] > inc_s)) out_bits[id] = 1;
                }
            }
        }
    }
}

/* Resolve action_id + suit (-1 = strongest) into card bitmask + top_suit */
static int resolve_action(
    uint64_t hand,
    int action_id,
    int req_suit,
    uint64_t *out_bits,
    int8_t *out_top_suit
) {
    const ActionInfo *a = &CATALOG[action_id];
    int is_bomb = (a->kind == KIND_SMALL_BOMB || a->kind == KIND_BIG_BOMB);
    int target = is_bomb ? -1 : a->top_rank;
    uint64_t bits = 0;
    int8_t chosen_top_suit = -1;

    for (int k = 0; k < a->n_req; ++k) {
        int r = a->req_ranks[k];
        int need = a->req_counts[k];
        if (r == 12 || r == 13) {
            int cid = (r == 12) ? 52 : 53;
            if (!((hand >> cid) & 1u)) return 0;
            bits |= (UINT64_C(1) << cid);
            if (r == target) chosen_top_suit = -1;
            continue;
        }
        int base = RANK_TO_CID_BASE[r];
        uint8_t sm = (uint8_t)((hand >> base) & 0xFu);
        if (__builtin_popcount(sm) < need) return 0;

        if (r == target) {
            int pref;
            if (req_suit >= 0 && ((sm >> req_suit) & 1u)) {
                pref = req_suit;
            } else {
                pref = 31 - __builtin_clz(sm);
            }
            chosen_top_suit = (int8_t)pref;
            bits |= (UINT64_C(1) << (base + pref));
            sm &= (uint8_t)~(1u << pref);
            /* Pick lowest (need - 1) remaining suits */
            for (int c = 1; c < need; ++c) {
                int low = __builtin_ctz(sm);
                bits |= (UINT64_C(1) << (base + low));
                if (low > chosen_top_suit) chosen_top_suit = (int8_t)low;
                sm &= (uint8_t)(sm - 1);
            }
        } else {
            /* Pick lowest `need` suits */
            int last_suit = -1;
            for (int c = 0; c < need; ++c) {
                int low = __builtin_ctz(sm);
                bits |= (UINT64_C(1) << (base + low));
                last_suit = low;
                sm &= (uint8_t)(sm - 1);
            }
            if (is_bomb && r == a->top_rank) {
                chosen_top_suit = (int8_t)last_suit;
            }
        }
    }
    *out_bits = bits;
    *out_top_suit = chosen_top_suit;
    return 1;
}

static int combo_beats_inc(const EnvState *e, const ActionInfo *a, int8_t top_suit) {
    if (e->inc_kind < 0) return 1;
    int cand_bomb = (a->kind == KIND_SMALL_BOMB || a->kind == KIND_BIG_BOMB);
    int inc_bomb = (e->inc_kind == KIND_SMALL_BOMB || e->inc_kind == KIND_BIG_BOMB);
    if (cand_bomb || inc_bomb) {
        if (a->tier != e->inc_tier) return a->tier > e->inc_tier;
        return a->top_rank > e->inc_top_rank;
    }
    if (a->family != e->inc_family) return 0;
    if (a->size != e->inc_size) return a->size > e->inc_size;
    if (a->top_rank != e->inc_top_rank) return a->top_rank > e->inc_top_rank;
    return top_suit > e->inc_top_suit;
}

static void end_trick(EnvState *e, int immediate_digger) {
    int trick_winner = e->last_player;
    e->played_bits |= e->trick_bits;

    int refilled_mask = 0;
    if (e->draw_pos < NUM_CARDS) {
        for (int off = 1; off <= 2; ++off) {
            int seat = (trick_winner + off) & 1;
            int need = HAND_SIZE - popcount64(e->hands[seat]);
            int avail = NUM_CARDS - e->draw_pos;
            int take = need < avail ? need : avail;
            if (take > 0) {
                for (int t = 0; t < take; ++t) {
                    uint8_t cid = e->draw_pile[e->draw_pos++];
                    e->hands[seat] |= (UINT64_C(1) << cid);
                }
                refilled_mask |= (1 << seat);
            }
        }
    }

    /* Filter refilled seats out of empty_order */
    int new_elen = 0;
    for (int i = 0; i < e->empty_len; ++i) {
        uint8_t s = e->empty_order[i];
        if (!(refilled_mask & (1 << s))) {
            e->empty_order[new_elen++] = s;
        }
    }
    e->empty_len = (uint8_t)new_elen;

    int digger = immediate_digger;
    if (digger < 0 && e->draw_pos == NUM_CARDS && e->empty_len > 0) {
        digger = e->empty_order[0];
    }

    if (digger >= 0) {
        int other = 1 - digger;
        int gained = hand_points(e->hands[other]);
        e->hands[other] &= ~POINT_CARD_MASK;
        e->scores[digger] = (uint8_t)(e->scores[digger] + e->trick_points + gained);
        e->current = (int8_t)digger;
        e->done = 1;
    } else {
        e->scores[trick_winner] = (uint8_t)(e->scores[trick_winner] + e->trick_points);
        e->current = (int8_t)trick_winner;
    }

    e->trick_points = 0;
    e->trick_bits = 0;
    e->inc_kind = -1;
    e->inc_family = -1;
    e->inc_tier = 0;
    e->inc_size = 0;
    e->inc_top_rank = -1;
    e->inc_top_suit = -1;
    e->inc_top_key = 0;
    e->last_player = -1;
}

static void advance_turn(EnvState *e) {
    int nxt = 1 - e->current;
    if (nxt != e->last_player && e->hands[nxt] == 0) {
        nxt = 1 - nxt;
    }
    if (nxt == e->last_player) {
        end_trick(e, -1);
    } else {
        e->current = (int8_t)nxt;
    }
}

static void env_apply_action(EnvState *e, int action_id, int req_suit) {
    int seat = e->current;
    const ActionInfo *a = &CATALOG[action_id];
    if (a->kind == KIND_PASS) {
        advance_turn(e);
        return;
    }
    uint64_t cbits = 0;
    int8_t top_suit = -1;
    int ok = resolve_action(e->hands[seat], action_id, req_suit, &cbits, &top_suit);
    if (!ok || !combo_beats_inc(e, a, top_suit)) {
        ok = resolve_action(e->hands[seat], action_id, -1, &cbits, &top_suit);
    }
    (void)ok;
    e->hands[seat] &= ~cbits;
    if (e->hands[seat] == 0) {
        int found = 0;
        for (int i = 0; i < e->empty_len; ++i) {
            if (e->empty_order[i] == seat) found = 1;
        }
        if (!found) e->empty_order[e->empty_len++] = (uint8_t)seat;
    }
    int pts = hand_points(cbits);
    e->trick_points = (uint8_t)(e->trick_points + pts);
    e->trick_bits |= cbits;
    e->inc_kind = (int8_t)a->kind;
    e->inc_family = a->family;
    e->inc_tier = a->tier;
    e->inc_size = a->size;
    e->inc_top_rank = a->top_rank;
    e->inc_top_suit = top_suit;
    e->inc_top_key = (uint8_t)(a->top_rank * 5 + top_suit + 1);
    e->last_player = (int8_t)seat;

    if (e->hands[seat] == 0 && e->draw_pos == NUM_CARDS) {
        end_trick(e, seat);
    } else {
        advance_turn(e);
    }
}

static void env_deal_new(EnvState *e) {
    uint8_t deck[NUM_CARDS];
    for (int i = 0; i < NUM_CARDS; ++i) deck[i] = (uint8_t)i;
    /* Fisher-Yates shuffle */
    for (int i = NUM_CARDS - 1; i > 0; --i) {
        uint32_t j = rng_bounded(&e->rng, (uint32_t)(i + 1));
        uint8_t tmp = deck[i];
        deck[i] = deck[j];
        deck[j] = tmp;
    }
    e->hands[0] = 0;
    e->hands[1] = 0;
    uint8_t min_c0 = 255, min_k0 = 255;
    uint8_t min_c1 = 255, min_k1 = 255;
    for (int i = 0; i < HAND_SIZE; ++i) {
        uint8_t c0 = deck[i];
        e->hands[0] |= (UINT64_C(1) << c0);
        if (CARD_KEY[c0] < min_k0) { min_k0 = CARD_KEY[c0]; min_c0 = c0; }
        uint8_t c1 = deck[HAND_SIZE + i];
        e->hands[1] |= (UINT64_C(1) << c1);
        if (CARD_KEY[c1] < min_k1) { min_k1 = CARD_KEY[c1]; min_c1 = c1; }
    }
    memcpy(e->draw_pile, deck, NUM_CARDS);
    e->draw_pos = 2 * HAND_SIZE;
    e->revealed[0] = min_c0;
    e->revealed[1] = min_c1;
    e->revealed_bits = (UINT64_C(1) << min_c0) | (UINT64_C(1) << min_c1);
    e->current = (min_k0 <= min_k1) ? 0 : 1;
    e->scores[0] = 0;
    e->scores[1] = 0;
    e->trick_points = 0;
    e->trick_bits = 0;
    e->played_bits = 0;
    e->last_player = -1;
    e->inc_kind = -1;
    e->inc_family = -1;
    e->inc_tier = 0;
    e->inc_size = 0;
    e->inc_top_rank = -1;
    e->inc_top_suit = -1;
    e->inc_top_key = 0;
    e->empty_len = 0;
    e->done = 0;
    e->ep_return = 0.0;
    e->ep_length = 0;
    e->prev_potential = 0.0;
}

/* Load an explicit deck (for exact bit-parity unit tests against Python Game) */
static void env_load_deck(EnvState *e, const uint8_t deck[NUM_CARDS]) {
    e->hands[0] = 0;
    e->hands[1] = 0;
    uint8_t min_c0 = 255, min_k0 = 255;
    uint8_t min_c1 = 255, min_k1 = 255;
    for (int i = 0; i < HAND_SIZE; ++i) {
        uint8_t c0 = deck[i];
        e->hands[0] |= (UINT64_C(1) << c0);
        if (CARD_KEY[c0] < min_k0) { min_k0 = CARD_KEY[c0]; min_c0 = c0; }
        uint8_t c1 = deck[HAND_SIZE + i];
        e->hands[1] |= (UINT64_C(1) << c1);
        if (CARD_KEY[c1] < min_k1) { min_k1 = CARD_KEY[c1]; min_c1 = c1; }
    }
    memcpy(e->draw_pile, deck, NUM_CARDS);
    e->draw_pos = 2 * HAND_SIZE;
    e->revealed[0] = min_c0;
    e->revealed[1] = min_c1;
    e->revealed_bits = (UINT64_C(1) << min_c0) | (UINT64_C(1) << min_c1);
    e->current = (min_k0 <= min_k1) ? 0 : 1;
    e->scores[0] = 0;
    e->scores[1] = 0;
    e->trick_points = 0;
    e->trick_bits = 0;
    e->played_bits = 0;
    e->last_player = -1;
    e->inc_kind = -1;
    e->inc_family = -1;
    e->inc_tier = 0;
    e->inc_size = 0;
    e->inc_top_rank = -1;
    e->inc_top_suit = -1;
    e->inc_top_key = 0;
    e->empty_len = 0;
    e->done = 0;
    e->ep_return = 0.0;
    e->ep_length = 0;
    e->prev_potential = 0.0;
}

static void encode_obs_v5(const EnvState *e, int seat, float out[OBS_DIM]) {
    memset(out, 0, OBS_DIM * sizeof(float));
    uint64_t hand = e->hands[seat];
    uint64_t h = hand;
    while (h) {
        int cid = __builtin_ctzll(h);
        out[cid] = 1.0f;
        h &= h - 1;
    }
    if (e->inc_kind >= 0) {
        out[54 + e->inc_top_rank] = 1.0f;
        if (e->inc_top_suit >= 0) out[69 + e->inc_top_suit] = 1.0f;
        out[73 + e->inc_kind] = 1.0f;
        out[79] = (float)((double)e->inc_size / (double)HAND_SIZE);
    }
    out[80] = (float)((double)(NUM_CARDS - e->draw_pos) / (double)NUM_CARDS);
    int other = 1 - seat;
    out[81] = (float)((double)e->scores[seat] / (double)TOTAL_POINTS);
    out[82] = (float)((double)e->scores[other] / (double)TOTAL_POINTS);
    out[83] = (float)((double)popcount64(e->hands[other]) / (double)HAND_SIZE);

    uint8_t opp_rev = e->revealed[other];
    out[84 + CARD_RANK[opp_rev]] = 1.0f;
    if (CARD_SUIT[opp_rev] >= 0) out[84 + 15 + CARD_SUIT[opp_rev]] = 1.0f;

    out[103] = (float)((double)e->trick_points / (double)TOTAL_POINTS);
    out[104] = (float)((double)(TOTAL_POINTS - e->scores[0] - e->scores[1] - e->trick_points) / (double)TOTAL_POINTS);
    out[105] = (float)((double)hand_points(hand) / (double)TOTAL_POINTS);

    uint64_t unseen = (~(hand | e->revealed_bits | e->played_bits | e->trick_bits)) & MASK54;
    while (unseen) {
        int cid = __builtin_ctzll(unseen);
        out[106 + cid] = 1.0f;
        unseen &= unseen - 1;
    }
    if (e->last_player >= 0) {
        out[160] = (float)((double)(e->last_player + 1) / 2.0);
    }
}

static double compute_reward(
    const EnvState *e,
    int learner,
    double before,
    double after,
    int rew_mode,
    double win_jump,
    double arcsin_mix,
    double reward_cap
) {
    int own = e->scores[learner];
    int opp = e->scores[1 - learner];
    int outcome = (own > opp) - (own < opp);
    double margin = (double)(own - opp) / (double)TOTAL_POINTS;

    switch (rew_mode) {
        case REW_TERMINAL:
            return e->done ? margin : 0.0;
        case REW_TRICK_DIFF:
            return after - before;
        case REW_WIN:
            return e->done ? (double)outcome : 0.0;
        case REW_TRICK_DIFF_WIN:
            return (after - before) + (e->done ? (double)outcome : 0.0);
        case REW_TERMINAL_WIN:
            return e->done ? (margin + win_jump * (double)outcome) : 0.0;
        case REW_SATURATE:
            if (!e->done) return 0.0;
            if (outcome > 0) return margin < reward_cap ? margin : reward_cap;
            return (outcome == 0) ? 0.0 : margin;
        case REW_ARCSIN: {
            if (!e->done) return 0.0;
            double m = margin > 1.0 ? 1.0 : (margin < -1.0 ? -1.0 : margin);
            double shaped = (1.0 - arcsin_mix) * m + arcsin_mix * (2.0 / 3.14159265358979323846) * asin(m);
            return shaped + win_jump * (double)outcome;
        }
        default:
            return 0.0;
    }
}

/* Vectorized environment container */
typedef struct {
    int num_envs;
    int learner;
    int rew_mode;
    double win_jump;
    double arcsin_mix;
    double reward_cap;
    double jump_scale;
    EnvState *envs;
} VecEnv;

SEVEN523_API VecEnv *vec_create(
    int num_envs,
    int learner,
    uint64_t seed,
    int rew_mode,
    double win_jump,
    double arcsin_mix,
    double reward_cap,
    double jump_scale
) {
    VecEnv *v = (VecEnv *)calloc(1, sizeof(VecEnv));
    v->num_envs = num_envs;
    v->learner = learner;
    v->rew_mode = rew_mode;
    v->win_jump = win_jump;
    v->arcsin_mix = arcsin_mix;
    v->reward_cap = reward_cap;
    v->jump_scale = jump_scale;
    v->envs = (EnvState *)calloc((size_t)num_envs, sizeof(EnvState));
    for (int i = 0; i < num_envs; ++i) {
        rng_seed(&v->envs[i].rng, seed + (uint64_t)i + 1u);
        rng_seed(&v->envs[i].bot_rng, (seed + (uint64_t)i + 1u) * UINT64_C(0x9e3779b97f4a7c15) + 17u);
    }
    return v;
}

SEVEN523_API void vec_free(VecEnv *v) {
    if (!v) return;
    free(v->envs);
    free(v);
}

SEVEN523_API void vec_reset_all(VecEnv *v, uint64_t seed) {
    for (int i = 0; i < v->num_envs; ++i) {
        rng_seed(&v->envs[i].rng, seed + (uint64_t)i + 1u);
        env_deal_new(&v->envs[i]);
    }
}

SEVEN523_API void vec_load_deck(VecEnv *v, int idx, const uint8_t deck[NUM_CARDS]) {
    env_load_deck(&v->envs[idx], deck);
}

/* Step learner actions across all envs */
SEVEN523_API void vec_step_learner(VecEnv *v, const int32_t *tpl_actions, const int32_t *suit_actions) {
    int learner = v->learner;
    for (int i = 0; i < v->num_envs; ++i) {
        EnvState *e = &v->envs[i];
        e->prev_potential = (double)(e->scores[learner] - e->scores[1 - learner]) / (double)TOTAL_POINTS;
        env_apply_action(e, tpl_actions[i], suit_actions[i]);
    }
}

/* Advance all envs whose current turn is opponent AND opp_is_random[i] == 1.
 * Then gather all remaining envs waiting on a non-random opponent into
 * out_env_ids / out_obs / out_mask_bool, returning the count gathered.
 */
SEVEN523_API int vec_advance_and_gather_opponents(
    VecEnv *v,
    const uint8_t *opp_is_random,
    int32_t *out_env_ids,
    float *out_obs,
    uint8_t *out_mask_bool
) {
    int learner = v->learner;
    int pending = 0;
    uint8_t mask_bits[NUM_ACTIONS];
    uint8_t legal[NUM_ACTIONS];

    for (int i = 0; i < v->num_envs; ++i) {
        EnvState *e = &v->envs[i];
        while (!e->done && e->current != learner) {
            if (opp_is_random[i]) {
                compute_mask_bits(e, e->current, mask_bits);
                int n_legal = 0;
                for (int a = 0; a < NUM_ACTIONS; ++a) {
                    if (mask_bits[a]) legal[n_legal++] = (uint8_t)a;
                }
                int pick = legal[rng_bounded(&e->bot_rng, (uint32_t)n_legal)];
                env_apply_action(e, pick, -1);
            } else {
                out_env_ids[pending] = i;
                encode_obs_v5(e, e->current, out_obs + (size_t)pending * OBS_DIM);
                compute_mask_bits(e, e->current, out_mask_bool + (size_t)pending * NUM_ACTIONS);
                pending++;
                break;
            }
        }
    }
    return pending;
}

SEVEN523_API void vec_apply_opponent_actions(
    VecEnv *v,
    int count,
    const int32_t *env_ids,
    const int32_t *tpl_actions,
    const int32_t *suit_actions
) {
    uint8_t mask_bits[NUM_ACTIONS];
    for (int k = 0; k < count; ++k) {
        int i = env_ids[k];
        EnvState *e = &v->envs[i];
        int aid = tpl_actions[k];
        int suit = suit_actions[k];
        /* Clamp illegal actions to first legal (matching Match._clamp) */
        compute_mask_bits(e, e->current, mask_bits);
        if (aid < 0 || aid >= NUM_ACTIONS || !mask_bits[aid]) {
            suit = -1;
            for (int a = 0; a < NUM_ACTIONS; ++a) {
                if (mask_bits[a]) { aid = a; break; }
            }
        }
        env_apply_action(e, aid, suit);
    }
}

/* Finalize learner step: compute rewards, episode stats, reset done envs.
 * Returns number of finished episodes; finished_ids[0..n_done-1] holds indices.
 */
SEVEN523_API int vec_finalize_step(
    VecEnv *v,
    float *out_rewards,
    uint8_t *out_dones,
    double *out_ep_r,
    int64_t *out_ep_l,
    int64_t *out_outcomes,
    double *out_jumps,
    int32_t *out_finished_ids
) {
    int learner = v->learner;
    int n_done = 0;
    for (int i = 0; i < v->num_envs; ++i) {
        EnvState *e = &v->envs[i];
        double after = (double)(e->scores[learner] - e->scores[1 - learner]) / (double)TOTAL_POINTS;
        double r = compute_reward(
            e, learner, e->prev_potential, after,
            v->rew_mode, v->win_jump, v->arcsin_mix, v->reward_cap
        );
        out_rewards[i] = (float)r;
        e->ep_return += r;
        e->ep_length += 1;
        if (e->done) {
            out_dones[i] = 1;
            int own = e->scores[learner];
            int opp = e->scores[1 - learner];
            int outcome = (own > opp) - (own < opp);
            out_ep_r[i] = e->ep_return;
            out_ep_l[i] = e->ep_length;
            out_outcomes[i] = outcome;
            out_jumps[i] = v->jump_scale * (double)outcome;
            out_finished_ids[n_done++] = i;
            /* SAME_STEP auto-reset */
            env_deal_new(e);
        } else {
            out_dones[i] = 0;
        }
    }
    return n_done;
}

/* Publish learner observations & float32 joint masks (134 + 4 ones) for all envs */
SEVEN523_API void vec_publish_learner(VecEnv *v, float *out_obs, float *out_mask_f32) {
    int learner = v->learner;
    uint8_t mask_bits[NUM_ACTIONS];
    for (int i = 0; i < v->num_envs; ++i) {
        const EnvState *e = &v->envs[i];
        encode_obs_v5(e, learner, out_obs + (size_t)i * OBS_DIM);
        compute_mask_bits(e, learner, mask_bits);
        float *mrow = out_mask_f32 + (size_t)i * MASK_DIM;
        for (int a = 0; a < NUM_ACTIONS; ++a) mrow[a] = (float)mask_bits[a];
        mrow[134] = 1.0f;
        mrow[135] = 1.0f;
        mrow[136] = 1.0f;
        mrow[137] = 1.0f;
    }
}

/* Publish privileged hidden state (110 floats/env) for training-only oracle critic:
 *   [0..53]   opponent hand multi-hot
 *   [54..107] remaining draw pile multi-hot
 *   [108]     opponent hand points / 100
 *   [109]     remaining draw pile points / 100
 */
SEVEN523_API void vec_publish_oracle(VecEnv *v, float *out_oracle) {
    int opp = 1 - v->learner;
    for (int i = 0; i < v->num_envs; ++i) {
        const EnvState *e = &v->envs[i];
        float *row = out_oracle + (size_t)i * 110;
        memset(row, 0, 110 * sizeof(float));
        uint64_t h = e->hands[opp];
        int opp_pts = 0;
        while (h) {
            int cid = __builtin_ctzll(h);
            row[cid] = 1.0f;
            opp_pts += CARD_PTS[cid];
            h &= h - 1;
        }
        int draw_pts = 0;
        for (int p = e->draw_pos; p < NUM_CARDS; ++p) {
            int cid = e->draw_pile[p];
            row[54 + cid] = 1.0f;
            draw_pts += CARD_PTS[cid];
        }
        row[108] = (float)((double)opp_pts / (double)TOTAL_POINTS);
        row[109] = (float)((double)draw_pts / (double)TOTAL_POINTS);
    }
}

/* Single-env query helpers for bit-exact parity testing */
SEVEN523_API void vec_get_state_summary(
    const VecEnv *v,
    int idx,
    int32_t *out_scores0,
    int32_t *out_scores1,
    int32_t *out_current,
    int32_t *out_done,
    int32_t *out_draw_count
) {
    const EnvState *e = &v->envs[idx];
    *out_scores0 = e->scores[0];
    *out_scores1 = e->scores[1];
    *out_current = e->current;
    *out_done = e->done;
    *out_draw_count = NUM_CARDS - e->draw_pos;
}
