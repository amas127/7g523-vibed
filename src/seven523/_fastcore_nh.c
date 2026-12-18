/* Fast bitboard multi-(N, H) 7g523 vectorized engine (RULES_REVISION=3).
 *
 * Supports all 65 free-for-all (N, H) tables (N in 2..10, H in 5..27, N*H <= 54)
 * over the 318-template canonical UNIVERSAL_CATALOG, with C-side encoding of
 * ego[165], opp_feats[9, 54], opp_mask[9], packed int64 events[T, 2],
 * univ_mask[322], and belief oracle targets (card_loc[54], opp_hidden_pts[9], stock_pts).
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
#define NUM_UNIV_ACTIONS 318
#define PASS_UNIV_ID 317
#define MASK_UNIV_DIM 322
#define MAX_PLAYERS 10
#define MAX_OPPS 9
#define H_MAX 27
#define MAX_EVENTS 540
#define EGO_DIM 165
#define OPP_FEAT_DIM 54
#define TOTAL_POINTS 100
#define STOCK_LOC 9
#define MASK54 ((UINT64_C(1) << 54) - 1)
#define PI_D 3.14159265358979323846

#define KIND_SINGLE 0
#define KIND_PAIR 1
#define KIND_STRAIGHT 2
#define KIND_CPAIR 3
#define KIND_SMALL_BOMB 4
#define KIND_BIG_BOMB 5
#define KIND_PASS 6

#define JOKER_RANK_BITS ((1u << 12) | (1u << 13))

static int8_t CARD_RANK[NUM_CARDS];
static int8_t CARD_SUIT[NUM_CARDS];
static uint8_t CARD_PTS[NUM_CARDS];
static uint8_t CARD_KEY[NUM_CARDS];
static uint64_t POINT_CARD_MASK = 0;
static uint8_t RANK_TO_CID_BASE[NUM_RANKS];
static float SIN_TABLE[MAX_PLAYERS + 1][MAX_PLAYERS];
static float COS_TABLE[MAX_PLAYERS + 1][MAX_PLAYERS];

typedef struct {
    uint8_t kind;
    int8_t family;
    uint8_t tier;
    uint8_t size;
    int8_t top_rank;
    uint8_t n_req;
    uint8_t req_ranks[13];
    uint8_t req_counts[13];
    uint16_t req_mask;
} NhActionInfo;

static NhActionInfo UCATALOG[NUM_UNIV_ACTIONS];
static uint16_t SINGLE_IDS[15];
static int N_SINGLES = 0;
static uint16_t PAIR_IDS[13];
static int N_PAIRS = 0;
static uint16_t STRAIGHT_IDS[150];
static int N_STRAIGHTS = 0;
static uint16_t CPAIR_IDS[150];
static int N_CPAIRS = 0;
static uint16_t SMALL_TRIPLE_IDS[13];
static int N_SMALL_TRIPLES = 0;
static uint16_t JOKER_BOMB_ID = 0;
static uint16_t BIG_BOMB_IDS[13];
static int N_BIG_BOMBS = 0;

static inline int popcount64(uint64_t x) {
    return __builtin_popcountll(x);
}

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

SEVEN523_API void nh_init_tables(
    const uint8_t *kind,
    const int8_t *family,
    const uint8_t *tier,
    const uint8_t *size,
    const int8_t *top_rank,
    const uint8_t *n_req,
    const uint8_t *req_ranks,
    const uint8_t *req_counts
) {
    POINT_CARD_MASK = 0;
    for (int cid = 0; cid < 52; ++cid) {
        int std_idx = cid >> 2;
        int suit = cid & 3;
        int rank = (std_idx == 12) ? 14 : std_idx;
        CARD_RANK[cid] = (int8_t)rank;
        CARD_SUIT[cid] = (int8_t)suit;
        CARD_KEY[cid] = (uint8_t)(rank * 5 + suit + 1);
        uint8_t pts = 0;
        if (rank == 11) pts = 5;
        else if (rank == 4) pts = 10;
        else if (rank == 7) pts = 10;
        CARD_PTS[cid] = pts;
        if (pts > 0) POINT_CARD_MASK |= (UINT64_C(1) << cid);
    }
    CARD_RANK[52] = 12; CARD_SUIT[52] = -1; CARD_PTS[52] = 0; CARD_KEY[52] = 12 * 5;
    CARD_RANK[53] = 13; CARD_SUIT[53] = -1; CARD_PTS[53] = 0; CARD_KEY[53] = 13 * 5;

    for (int r = 0; r < 12; ++r) RANK_TO_CID_BASE[r] = (uint8_t)(r * 4);
    RANK_TO_CID_BASE[12] = 52;
    RANK_TO_CID_BASE[13] = 53;
    RANK_TO_CID_BASE[14] = 48;

    for (int n = 2; n <= MAX_PLAYERS; ++n) {
        for (int k = 0; k < n; ++k) {
            double ang = (2.0 * PI_D * (double)k) / (double)n;
            SIN_TABLE[n][k] = (float)sin(ang);
            COS_TABLE[n][k] = (float)cos(ang);
        }
    }

    N_SINGLES = N_PAIRS = N_STRAIGHTS = N_CPAIRS = N_SMALL_TRIPLES = N_BIG_BOMBS = 0;
    for (int i = 0; i < NUM_UNIV_ACTIONS; ++i) {
        NhActionInfo *a = &UCATALOG[i];
        a->kind = kind[i];
        a->family = family[i];
        a->tier = tier[i];
        a->size = size[i];
        a->top_rank = top_rank[i];
        a->n_req = n_req[i];
        uint16_t rmask = 0;
        for (int k = 0; k < a->n_req; ++k) {
            uint8_t r = req_ranks[i * 13 + k];
            uint8_t c = req_counts[i * 13 + k];
            a->req_ranks[k] = r;
            a->req_counts[k] = c;
            rmask |= (uint16_t)(1u << r);
        }
        a->req_mask = rmask;

        if (a->kind == KIND_PASS) continue;
        else if (a->kind == KIND_SINGLE) SINGLE_IDS[N_SINGLES++] = (uint16_t)i;
        else if (a->kind == KIND_PAIR) PAIR_IDS[N_PAIRS++] = (uint16_t)i;
        else if (a->kind == KIND_STRAIGHT) STRAIGHT_IDS[N_STRAIGHTS++] = (uint16_t)i;
        else if (a->kind == KIND_CPAIR) CPAIR_IDS[N_CPAIRS++] = (uint16_t)i;
        else if (a->kind == KIND_SMALL_BOMB) {
            if (a->n_req == 1) SMALL_TRIPLE_IDS[N_SMALL_TRIPLES++] = (uint16_t)i;
            else JOKER_BOMB_ID = (uint16_t)i;
        } else if (a->kind == KIND_BIG_BOMB) {
            BIG_BOMB_IDS[N_BIG_BOMBS++] = (uint16_t)i;
        }
    }
}

typedef struct {
    uint64_t card_bits;
    uint8_t seat;
    uint8_t kind_id;
    uint8_t size;
    uint8_t is_pass;
    uint8_t opens_trick;
    uint8_t went_out;
} PlayRec;

typedef struct {
    uint8_t num_players;
    uint8_t hand_size;
    uint8_t straight_max;
    uint8_t cpairs_max;

    uint64_t hands[MAX_PLAYERS];
    uint8_t draw_pile[NUM_CARDS];
    uint8_t draw_pos;
    uint8_t scores[MAX_PLAYERS];
    uint8_t trick_points;
    uint64_t trick_bits;
    uint64_t played_bits;
    uint8_t revealed[MAX_PLAYERS];
    uint64_t revealed_bits;
    int8_t current;
    int8_t last_player;

    int8_t inc_kind;
    int8_t inc_family;
    uint8_t inc_tier;
    uint8_t inc_size;
    int8_t inc_top_rank;
    int8_t inc_top_suit;

    uint8_t empty_order[MAX_PLAYERS];
    uint8_t empty_len;
    uint8_t done;

    PlayRec plays[MAX_EVENTS];
    uint16_t play_len;
    uint8_t played_rank_cnt[MAX_PLAYERS][NUM_RANKS];
    uint8_t pts_played[MAX_PLAYERS];
    uint8_t cards_played[MAX_PLAYERS];
    uint16_t non_pass_cnt[MAX_PLAYERS];
    uint16_t passes_cnt[MAX_PLAYERS];
    uint16_t tricks_opened_cnt[MAX_PLAYERS];
    uint8_t went_out_cnt[MAX_PLAYERS];
    uint16_t passed_in_trick_mask;
    uint16_t passed_vs_inc_mask;
    uint16_t seat_ev_cursor[MAX_PLAYERS];

    double ep_return;
    int64_t ep_length;
    double step_reward;
    RngState rng;
    RngState bot_rng;
} NhEnvState;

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

static void compute_mask_bits(const NhEnvState *e, int seat, uint8_t out_bits[NUM_UNIV_ACTIONS]) {
    memset(out_bits, 0, NUM_UNIV_ACTIONS);
    uint64_t hand = e->hands[seat];
    int n_hand = popcount64(hand);
    if (n_hand == 0) {
        if (e->inc_kind >= 0) out_bits[PASS_UNIV_ID] = 1;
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
    if ((hand >> 52) & 1u) { m1 |= (1u << 12); max_suit[12] = -1; } else max_suit[12] = -2;
    if ((hand >> 53) & 1u) { m1 |= (1u << 13); max_suit[13] = -1; } else max_suit[13] = -2;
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

    int max_st_size = e->straight_max < n_hand ? e->straight_max : n_hand;
    int max_cp_size = (e->cpairs_max * 2) < n_hand ? (e->cpairs_max * 2) : n_hand;

    if (e->inc_kind < 0) {
        for (int i = 0; i < N_SINGLES; ++i) {
            uint16_t id = SINGLE_IDS[i];
            if (m1 & UCATALOG[id].req_mask) out_bits[id] = 1;
        }
        if (m2) {
            for (int i = 0; i < N_PAIRS; ++i) {
                uint16_t id = PAIR_IDS[i];
                if (m2 & UCATALOG[id].req_mask) out_bits[id] = 1;
            }
        }
        if (max_st_size >= 3) {
            for (int i = 0; i < N_STRAIGHTS; ++i) {
                uint16_t id = STRAIGHT_IDS[i];
                const NhActionInfo *a = &UCATALOG[id];
                if (a->size <= max_st_size && (m1 & a->req_mask) == a->req_mask) out_bits[id] = 1;
            }
        }
        if (m2 && max_cp_size >= 6) {
            for (int i = 0; i < N_CPAIRS; ++i) {
                uint16_t id = CPAIR_IDS[i];
                const NhActionInfo *a = &UCATALOG[id];
                if (a->size <= max_cp_size && (m2 & a->req_mask) == a->req_mask) out_bits[id] = 1;
            }
        }
        if (m3) {
            for (int i = 0; i < N_SMALL_TRIPLES; ++i) {
                uint16_t id = SMALL_TRIPLE_IDS[i];
                if (m3 & UCATALOG[id].req_mask) out_bits[id] = 1;
            }
        }
        if ((m1 & JOKER_RANK_BITS) == JOKER_RANK_BITS) out_bits[JOKER_BOMB_ID] = 1;
        if (m4) {
            for (int i = 0; i < N_BIG_BOMBS; ++i) {
                uint16_t id = BIG_BOMB_IDS[i];
                if (m4 & UCATALOG[id].req_mask) out_bits[id] = 1;
            }
        }
        return;
    }

    out_bits[PASS_UNIV_ID] = 1;
    if (e->inc_kind == KIND_SMALL_BOMB || e->inc_kind == KIND_BIG_BOMB) {
        int inc_r = e->inc_top_rank;
        if (e->inc_tier == 3) {
            if (m3) {
                for (int i = 0; i < N_SMALL_TRIPLES; ++i) {
                    uint16_t id = SMALL_TRIPLE_IDS[i];
                    const NhActionInfo *a = &UCATALOG[id];
                    if ((m3 & a->req_mask) && a->top_rank > inc_r) out_bits[id] = 1;
                }
            }
            if ((m1 & JOKER_RANK_BITS) == JOKER_RANK_BITS && 13 > inc_r) {
                out_bits[JOKER_BOMB_ID] = 1;
            }
            if (m4) {
                for (int i = 0; i < N_BIG_BOMBS; ++i) {
                    uint16_t id = BIG_BOMB_IDS[i];
                    if (m4 & UCATALOG[id].req_mask) out_bits[id] = 1;
                }
            }
        } else if (m4) {
            for (int i = 0; i < N_BIG_BOMBS; ++i) {
                uint16_t id = BIG_BOMB_IDS[i];
                const NhActionInfo *a = &UCATALOG[id];
                if ((m4 & a->req_mask) && a->top_rank > inc_r) out_bits[id] = 1;
            }
        }
        return;
    }

    if (m3) {
        for (int i = 0; i < N_SMALL_TRIPLES; ++i) {
            uint16_t id = SMALL_TRIPLE_IDS[i];
            if (m3 & UCATALOG[id].req_mask) out_bits[id] = 1;
        }
    }
    if ((m1 & JOKER_RANK_BITS) == JOKER_RANK_BITS) out_bits[JOKER_BOMB_ID] = 1;
    if (m4) {
        for (int i = 0; i < N_BIG_BOMBS; ++i) {
            uint16_t id = BIG_BOMB_IDS[i];
            if (m4 & UCATALOG[id].req_mask) out_bits[id] = 1;
        }
    }

    int inc_size = e->inc_size;
    int inc_r = e->inc_top_rank;
    int inc_s = e->inc_top_suit;

    if (e->inc_family == 0) {
        if (inc_size == 1) {
            for (int i = 0; i < N_SINGLES; ++i) {
                uint16_t id = SINGLE_IDS[i];
                const NhActionInfo *a = &UCATALOG[id];
                int r = a->top_rank;
                if ((m1 & a->req_mask) && (r > inc_r || (r == inc_r && max_suit[r] > inc_s))) {
                    out_bits[id] = 1;
                }
            }
            if (max_st_size >= 3) {
                for (int i = 0; i < N_STRAIGHTS; ++i) {
                    uint16_t id = STRAIGHT_IDS[i];
                    const NhActionInfo *a = &UCATALOG[id];
                    if (a->size <= max_st_size && (m1 & a->req_mask) == a->req_mask) out_bits[id] = 1;
                }
            }
        } else if (max_st_size >= inc_size) {
            for (int i = 0; i < N_STRAIGHTS; ++i) {
                uint16_t id = STRAIGHT_IDS[i];
                const NhActionInfo *a = &UCATALOG[id];
                if (a->size < inc_size || a->size > max_st_size) continue;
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
                uint16_t id = PAIR_IDS[i];
                const NhActionInfo *a = &UCATALOG[id];
                int r = a->top_rank;
                if ((m2 & a->req_mask) && (r > inc_r || (r == inc_r && max_suit[r] > inc_s))) {
                    out_bits[id] = 1;
                }
            }
            if (max_cp_size >= 6) {
                for (int i = 0; i < N_CPAIRS; ++i) {
                    uint16_t id = CPAIR_IDS[i];
                    const NhActionInfo *a = &UCATALOG[id];
                    if (a->size <= max_cp_size && (m2 & a->req_mask) == a->req_mask) out_bits[id] = 1;
                }
            }
        } else if (max_cp_size >= inc_size) {
            for (int i = 0; i < N_CPAIRS; ++i) {
                uint16_t id = CPAIR_IDS[i];
                const NhActionInfo *a = &UCATALOG[id];
                if (a->size < inc_size || a->size > max_cp_size) continue;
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

static int resolve_action(
    uint64_t hand,
    int action_id,
    int req_suit,
    uint64_t *out_bits,
    int8_t *out_top_suit
) {
    const NhActionInfo *a = &UCATALOG[action_id];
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
            for (int c = 1; c < need; ++c) {
                int low = __builtin_ctz(sm);
                bits |= (UINT64_C(1) << (base + low));
                if (low > chosen_top_suit) chosen_top_suit = (int8_t)low;
                sm &= (uint8_t)(sm - 1);
            }
        } else {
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

static int combo_beats_inc(const NhEnvState *e, const NhActionInfo *a, int8_t top_suit) {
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

static void end_trick(NhEnvState *e, int immediate_digger) {
    int n = e->num_players;
    int trick_winner = e->last_player;
    e->played_bits |= e->trick_bits;

    int refilled_mask = 0;
    if (e->draw_pos < NUM_CARDS) {
        for (int off = 1; off <= n; ++off) {
            int seat = (trick_winner + off) % n;
            int need = (int)e->hand_size - popcount64(e->hands[seat]);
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
        int gained = 0;
        for (int s = 0; s < n; ++s) {
            if (s == digger) continue;
            gained += hand_points(e->hands[s]);
            e->hands[s] &= ~POINT_CARD_MASK;
        }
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
    e->last_player = -1;
    e->passed_in_trick_mask = 0;
    e->passed_vs_inc_mask = 0;
}

static void advance_turn(NhEnvState *e) {
    int n = e->num_players;
    int nxt = (e->current + 1) % n;
    while (nxt != e->last_player && e->hands[nxt] == 0) {
        nxt = (nxt + 1) % n;
    }
    if (nxt == e->last_player) {
        end_trick(e, -1);
    } else {
        e->current = (int8_t)nxt;
    }
}

static void record_play(
    NhEnvState *e,
    int seat,
    uint64_t cbits,
    uint8_t kind_id,
    uint8_t size,
    uint8_t is_pass,
    uint8_t opens_trick,
    uint8_t went_out
) {
    if (e->play_len < MAX_EVENTS) {
        PlayRec *pr = &e->plays[e->play_len++];
        pr->card_bits = cbits;
        pr->seat = (uint8_t)seat;
        pr->kind_id = kind_id;
        pr->size = size;
        pr->is_pass = is_pass;
        pr->opens_trick = opens_trick;
        pr->went_out = went_out;
    }
    if (is_pass) {
        e->passes_cnt[seat] += 1;
        e->passed_in_trick_mask |= (uint16_t)(1u << seat);
        e->passed_vs_inc_mask |= (uint16_t)(1u << seat);
    } else {
        e->non_pass_cnt[seat] += 1;
        e->cards_played[seat] = (uint8_t)(e->cards_played[seat] + size);
        uint64_t rem = cbits;
        while (rem) {
            int cid = __builtin_ctzll(rem);
            e->played_rank_cnt[seat][CARD_RANK[cid]] += 1;
            e->pts_played[seat] = (uint8_t)(e->pts_played[seat] + CARD_PTS[cid]);
            rem &= rem - 1;
        }
        e->passed_vs_inc_mask = 0;
    }
    if (opens_trick) e->tricks_opened_cnt[seat] += 1;
    if (went_out) e->went_out_cnt[seat] += 1;
}

static void env_apply_action(NhEnvState *e, int action_id, int req_suit) {
    int seat = e->current;
    const NhActionInfo *a = &UCATALOG[action_id];
    if (a->kind == KIND_PASS) {
        record_play(e, seat, 0, KIND_PASS, 0, 1, 0, 0);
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
    int went_out = (e->hands[seat] == 0) ? 1 : 0;
    if (went_out) {
        int found = 0;
        for (int i = 0; i < e->empty_len; ++i) {
            if (e->empty_order[i] == seat) found = 1;
        }
        if (!found) e->empty_order[e->empty_len++] = (uint8_t)seat;
    }
    uint8_t opens = (e->inc_kind < 0) ? 1 : 0;
    record_play(e, seat, cbits, a->kind, a->size, 0, opens, (uint8_t)went_out);

    int pts = hand_points(cbits);
    e->trick_points = (uint8_t)(e->trick_points + pts);
    e->trick_bits |= cbits;
    e->inc_kind = (int8_t)a->kind;
    e->inc_family = a->family;
    e->inc_tier = a->tier;
    e->inc_size = a->size;
    e->inc_top_rank = a->top_rank;
    e->inc_top_suit = top_suit;
    e->last_player = (int8_t)seat;

    if (went_out && e->draw_pos == NUM_CARDS) {
        end_trick(e, seat);
    } else {
        advance_turn(e);
    }
}

static void init_env_from_deck(NhEnvState *e, const uint8_t deck[NUM_CARDS]) {
    int n = e->num_players;
    int h = e->hand_size;
    for (int s = 0; s < MAX_PLAYERS; ++s) {
        e->hands[s] = 0;
        e->scores[s] = 0;
        e->revealed[s] = 0;
        e->pts_played[s] = 0;
        e->cards_played[s] = 0;
        e->non_pass_cnt[s] = 0;
        e->passes_cnt[s] = 0;
        e->tricks_opened_cnt[s] = 0;
        e->went_out_cnt[s] = 0;
        memset(e->played_rank_cnt[s], 0, NUM_RANKS);
    }
    e->revealed_bits = 0;
    uint8_t best_key = 255;
    int starter = 0;
    for (int s = 0; s < n; ++s) {
        uint8_t min_c = 255, min_k = 255;
        for (int i = 0; i < h; ++i) {
            uint8_t cid = deck[s * h + i];
            e->hands[s] |= (UINT64_C(1) << cid);
            if (CARD_KEY[cid] < min_k) {
                min_k = CARD_KEY[cid];
                min_c = cid;
            }
        }
        e->revealed[s] = min_c;
        e->revealed_bits |= (UINT64_C(1) << min_c);
        if (min_k < best_key) {
            best_key = min_k;
            starter = s;
        }
    }
    memcpy(e->draw_pile, deck, NUM_CARDS);
    e->draw_pos = (uint8_t)(n * h);
    e->current = (int8_t)starter;
    e->last_player = -1;
    e->trick_points = 0;
    e->trick_bits = 0;
    e->played_bits = 0;
    e->inc_kind = -1;
    e->inc_family = -1;
    e->inc_tier = 0;
    e->inc_size = 0;
    e->inc_top_rank = -1;
    e->inc_top_suit = -1;
    e->empty_len = 0;
    e->done = 0;
    e->play_len = 0;
    e->passed_in_trick_mask = 0;
    e->passed_vs_inc_mask = 0;
    memset(e->seat_ev_cursor, 0, sizeof(e->seat_ev_cursor));
    e->ep_return = 0.0;
    e->ep_length = 0;
    e->step_reward = 0.0;
}

static void env_deal_new(NhEnvState *e) {
    uint8_t deck[NUM_CARDS];
    for (int i = 0; i < NUM_CARDS; ++i) deck[i] = (uint8_t)i;
    for (int i = NUM_CARDS - 1; i > 0; --i) {
        uint32_t j = rng_bounded(&e->rng, (uint32_t)(i + 1));
        uint8_t tmp = deck[i];
        deck[i] = deck[j];
        deck[j] = tmp;
    }
    init_env_from_deck(e, deck);
}

static void encode_univ_for_seat(
    const NhEnvState *e,
    int seat,
    float *out_ego,
    float *out_opp_feats,
    uint8_t *out_opp_mask,
    int64_t *out_ev_records,
    int64_t *out_ev_len,
    int ev_stride
) {
    int n = e->num_players;
    int h = e->hand_size;
    float total_pts = (float)TOTAL_POINTS;

    memset(out_ego, 0, EGO_DIM * sizeof(float));
    memset(out_opp_feats, 0, MAX_OPPS * OPP_FEAT_DIM * sizeof(float));
    memset(out_opp_mask, 0, MAX_OPPS);

    uint64_t hand = e->hands[seat];
    uint64_t rem = hand;
    while (rem) {
        int cid = __builtin_ctzll(rem);
        out_ego[cid] = 1.0f;
        rem &= rem - 1;
    }

    if (e->inc_kind >= 0) {
        out_ego[54 + e->inc_top_rank] = 1.0f;
        if (e->inc_top_suit >= 0) out_ego[69 + e->inc_top_suit] = 1.0f;
        out_ego[73 + e->inc_kind] = 1.0f;
        out_ego[79] = (float)e->inc_size / (float)h;
        out_ego[143] = (float)e->inc_size / (float)H_MAX;
    }

    out_ego[80] = (float)(NUM_CARDS - e->draw_pos) / (float)NUM_CARDS;
    int scores_sum = 0;
    for (int s = 0; s < n; ++s) scores_sum += e->scores[s];
    int point_hold = hand_points(hand);

    out_ego[81] = (float)e->scores[seat] / total_pts;
    out_ego[82] = (float)e->trick_points / total_pts;
    out_ego[83] = (float)(TOTAL_POINTS - scores_sum - e->trick_points) / total_pts;
    out_ego[84] = (float)point_hold / total_pts;

    uint64_t unseen = (~(hand | e->revealed_bits | e->played_bits | e->trick_bits)) & MASK54;
    while (unseen) {
        int cid = __builtin_ctzll(unseen);
        out_ego[85 + cid] = 1.0f;
        unseen &= unseen - 1;
    }

    out_ego[139] = 1.0f / (float)n;
    out_ego[140] = (float)(n - 2) / 8.0f;
    out_ego[141] = (float)h / (float)H_MAX;
    out_ego[142] = (float)popcount64(hand) / (float)h;
    out_ego[144] = (e->last_player == seat) ? 1.0f : 0.0f;

    uint8_t ego_rev = e->revealed[seat];
    out_ego[145 + CARD_RANK[ego_rev]] = 1.0f;
    if (CARD_SUIT[ego_rev] >= 0) out_ego[160 + CARD_SUIT[ego_rev]] = 1.0f;
    out_ego[164] = ((hand >> ego_rev) & 1u) ? 1.0f : 0.0f;

    /* Events */
    int t_len = (int)e->play_len;
    int start = (t_len > MAX_EVENTS) ? (t_len - MAX_EVENTS) : 0;
    int count = t_len - start;
    *out_ev_len = (int64_t)count;
    int copy_lim = count < ev_stride ? count : ev_stride;
    for (int t = 0; t < copy_lim; ++t) {
        const PlayRec *pr = &e->plays[start + t];
        int rel = ((int)pr->seat - seat + n) % n;
        int64_t w1 = ((int64_t)(rel & 0xF))
            | (((int64_t)(n & 0xF)) << 4)
            | (((int64_t)(pr->kind_id & 0x7)) << 8)
            | (((int64_t)(pr->size & 0x3F)) << 11)
            | (((int64_t)(pr->is_pass & 1)) << 17)
            | (((int64_t)(pr->opens_trick & 1)) << 18)
            | (((int64_t)(pr->went_out & 1)) << 19);
        out_ev_records[t * 2 + 0] = (int64_t)pr->card_bits;
        out_ev_records[t * 2 + 1] = w1;
    }

    /* Opponent ring */
    int active_opps = 0;
    for (int m = 1; m < n; ++m) {
        if (e->hands[(seat + m) % n] != 0) active_opps++;
    }
    float active_denom = (float)(active_opps > 0 ? active_opps : 1);
    int active_ahead = 0;
    for (int k = 1; k < n; ++k) {
        int s_k = (seat + k) % n;
        float *row = out_opp_feats + (size_t)(k - 1) * OPP_FEAT_DIM;
        out_opp_mask[k - 1] = 1;

        int cnt_k = popcount64(e->hands[s_k]);
        row[0] = (float)e->scores[s_k] / total_pts;
        row[1] = (float)cnt_k / (float)h;
        uint8_t rev = e->revealed[s_k];
        row[2 + CARD_RANK[rev]] = 1.0f;
        if (CARD_SUIT[rev] >= 0) row[17 + CARD_SUIT[rev]] = 1.0f;

        row[21] = (float)cnt_k / (float)H_MAX;
        row[22] = (cnt_k == 0) ? 1.0f : 0.0f;
        row[23] = (e->last_player == s_k) ? 1.0f : 0.0f;
        row[24] = (float)active_ahead / active_denom;
        if (cnt_k > 0) active_ahead++;

        row[25] = (k == 1) ? 1.0f : 0.0f;
        row[26] = (k == n - 1) ? 1.0f : 0.0f;
        row[27] = (float)k / (float)n;
        row[28] = (float)(n - k) / (float)n;
        row[29] = SIN_TABLE[n][k];
        row[30] = COS_TABLE[n][k];

        for (int r = 0; r < NUM_RANKS; ++r) {
            row[31 + r] = (float)e->played_rank_cnt[s_k][r] / 4.0f;
        }
        row[46] = (float)e->pts_played[s_k] / 100.0f;
        row[47] = (float)e->cards_played[s_k] / (float)NUM_CARDS;
        row[48] = (float)e->non_pass_cnt[s_k] / (float)H_MAX;
        row[49] = (float)e->passes_cnt[s_k] / (float)H_MAX;
        row[50] = (float)e->tricks_opened_cnt[s_k] / (float)H_MAX;
        row[51] = (float)e->went_out_cnt[s_k] / 5.0f;
        if (e->inc_kind >= 0) {
            row[52] = ((e->passed_in_trick_mask >> s_k) & 1u) ? 1.0f : 0.0f;
            row[53] = ((e->passed_vs_inc_mask >> s_k) & 1u) ? 1.0f : 0.0f;
        }
    }
}

typedef struct {
    int num_envs;
    int learner;
    double win_jump;
    double arcsin_mix;
    NhEnvState *envs;
} NhVecEnv;

SEVEN523_API NhVecEnv *nh_vec_create(int num_envs, int learner, uint64_t seed, double win_jump) {
    NhVecEnv *v = (NhVecEnv *)calloc(1, sizeof(NhVecEnv));
    v->num_envs = num_envs;
    v->learner = learner;
    v->win_jump = win_jump;
    v->arcsin_mix = 0.0;
    v->envs = (NhEnvState *)calloc((size_t)num_envs, sizeof(NhEnvState));
    for (int i = 0; i < num_envs; ++i) {
        rng_seed(&v->envs[i].rng, seed + (uint64_t)i + 1u);
        rng_seed(&v->envs[i].bot_rng, (seed + (uint64_t)i + 1u) * UINT64_C(0x9e3779b97f4a7c15) + 17u);
        v->envs[i].num_players = 2;
        v->envs[i].hand_size = 7;
        v->envs[i].straight_max = 7;
        v->envs[i].cpairs_max = 3;
    }
    return v;
}

SEVEN523_API void nh_vec_set_arcsin_mix(NhVecEnv *v, double arcsin_mix) {
    if (v) v->arcsin_mix = arcsin_mix;
}

SEVEN523_API void nh_vec_free(NhVecEnv *v) {
    if (!v) return;
    free(v->envs);
    free(v);
}

SEVEN523_API void nh_vec_configure_env(
    NhVecEnv *v, int idx, int num_players, int hand_size, int straight_max, int cpairs_max
) {
    NhEnvState *e = &v->envs[idx];
    e->num_players = (uint8_t)num_players;
    e->hand_size = (uint8_t)hand_size;
    e->straight_max = (uint8_t)straight_max;
    e->cpairs_max = (uint8_t)cpairs_max;
}

SEVEN523_API void nh_vec_deal_env(NhVecEnv *v, int idx) {
    env_deal_new(&v->envs[idx]);
}

SEVEN523_API void nh_vec_load_deck(
    NhVecEnv *v, int idx, int num_players, int hand_size, int straight_max, int cpairs_max, const uint8_t deck[NUM_CARDS]
) {
    NhEnvState *e = &v->envs[idx];
    e->num_players = (uint8_t)num_players;
    e->hand_size = (uint8_t)hand_size;
    e->straight_max = (uint8_t)straight_max;
    e->cpairs_max = (uint8_t)cpairs_max;
    init_env_from_deck(e, deck);
}

static double compute_nzs_reward(
    const NhEnvState *e, int learner, double win_jump, double arcsin_mix, double *out_rank_outcome
) {
    int n = e->num_players;
    int own = e->scores[learner];
    int sum_all = 0;
    int r_tot = 0;
    for (int s = 0; s < n; ++s) {
        sum_all += e->scores[s];
        if (s != learner) {
            r_tot += (own > e->scores[s]) - (own < e->scores[s]);
        }
    }
    double ro = (double)r_tot / (double)(n - 1);
    if (out_rank_outcome) *out_rank_outcome = ro;
    if (arcsin_mix <= 0.0) {
        double margin = ((double)own / (double)TOTAL_POINTS) - ((double)(sum_all - own) / ((double)(n - 1) * (double)TOTAL_POINTS));
        return margin + win_jump * ro;
    }
    double shaped_sum = 0.0;
    for (int s = 0; s < n; ++s) {
        if (s != learner) {
            double d = (double)(own - e->scores[s]) / (double)TOTAL_POINTS;
            if (d > 1.0) d = 1.0;
            if (d < -1.0) d = -1.0;
            shaped_sum += (1.0 - arcsin_mix) * d + arcsin_mix * (2.0 / PI_D) * asin(d);
        }
    }
    return (shaped_sum / (double)(n - 1)) + win_jump * ro;
}

SEVEN523_API void nh_vec_step_learner(
    NhVecEnv *v, const int32_t *univ_tpl_actions, const int32_t *suit_actions
) {
    int learner = v->learner;
    for (int i = 0; i < v->num_envs; ++i) {
        NhEnvState *e = &v->envs[i];
        env_apply_action(e, univ_tpl_actions[i], suit_actions[i]);
        e->ep_length += 1;
        if (e->done) {
            double r = compute_nzs_reward(e, learner, v->win_jump, v->arcsin_mix, NULL);
            e->step_reward = r;
            e->ep_return += r;
        } else {
            e->step_reward = 0.0;
        }
    }
}

SEVEN523_API int nh_vec_advance_and_gather_opponents(
    NhVecEnv *v,
    const int32_t *opp_policy_ids,
    int32_t *out_env_ids,
    int32_t *out_pol_ids,
    float *out_ego,
    float *out_opp_feats,
    uint8_t *out_opp_mask,
    int64_t *out_ev_records,
    int64_t *out_ev_lens,
    int ev_stride,
    float *out_univ_mask_f32
) {
    int learner = v->learner;
    int pending = 0;
    uint8_t mask_bits[NUM_UNIV_ACTIONS];
    uint16_t legal[NUM_UNIV_ACTIONS];

    for (int i = 0; i < v->num_envs; ++i) {
        NhEnvState *e = &v->envs[i];
        while (!e->done && e->current != learner) {
            int pid = opp_policy_ids[i * MAX_PLAYERS + e->current];
            if (pid == 0) {
                compute_mask_bits(e, e->current, mask_bits);
                int n_legal = 0;
                for (int a = 0; a < NUM_UNIV_ACTIONS; ++a) {
                    if (mask_bits[a]) legal[n_legal++] = (uint16_t)a;
                }
                int pick = legal[rng_bounded(&e->bot_rng, (uint32_t)n_legal)];
                env_apply_action(e, pick, -1);
                if (e->done) {
                    double r = compute_nzs_reward(e, learner, v->win_jump, v->arcsin_mix, NULL);
                    e->step_reward = r;
                    e->ep_return += r;
                }
            } else {
                out_env_ids[pending] = i;
                out_pol_ids[pending] = pid;
                encode_univ_for_seat(
                    e,
                    e->current,
                    out_ego + (size_t)pending * EGO_DIM,
                    out_opp_feats + (size_t)pending * MAX_OPPS * OPP_FEAT_DIM,
                    out_opp_mask + (size_t)pending * MAX_OPPS,
                    out_ev_records + (size_t)pending * ev_stride * 2,
                    out_ev_lens + pending,
                    ev_stride
                );
                compute_mask_bits(e, e->current, mask_bits);
                float *mrow = out_univ_mask_f32 + (size_t)pending * MASK_UNIV_DIM;
                for (int a = 0; a < NUM_UNIV_ACTIONS; ++a) mrow[a] = (float)mask_bits[a];
                mrow[318] = 1.0f; mrow[319] = 1.0f; mrow[320] = 1.0f; mrow[321] = 1.0f;
                pending++;
                break;
            }
        }
    }
    return pending;
}

SEVEN523_API void nh_vec_apply_opponent_actions(
    NhVecEnv *v,
    int count,
    const int32_t *env_ids,
    const int32_t *univ_tpl_actions,
    const int32_t *suit_actions
) {
    int learner = v->learner;
    uint8_t mask_bits[NUM_UNIV_ACTIONS];
    for (int k = 0; k < count; ++k) {
        int i = env_ids[k];
        NhEnvState *e = &v->envs[i];
        int aid = univ_tpl_actions[k];
        int suit = suit_actions[k];
        compute_mask_bits(e, e->current, mask_bits);
        if (aid < 0 || aid >= NUM_UNIV_ACTIONS || !mask_bits[aid]) {
            suit = -1;
            for (int a = 0; a < NUM_UNIV_ACTIONS; ++a) {
                if (mask_bits[a]) { aid = a; break; }
            }
        }
        env_apply_action(e, aid, suit);
        if (e->done) {
            double r = compute_nzs_reward(e, learner, v->win_jump, v->arcsin_mix, NULL);
            e->step_reward = r;
            e->ep_return += r;
        }
    }
}

SEVEN523_API void nh_vec_check_done_and_scores(
    const NhVecEnv *v,
    uint8_t *out_dones,
    int32_t *out_n,
    int32_t *out_scores_10,
    float *out_rewards,
    double *out_ep_returns,
    int64_t *out_ep_lengths,
    double *out_rank_outcomes
) {
    int learner = v->learner;
    for (int i = 0; i < v->num_envs; ++i) {
        const NhEnvState *e = &v->envs[i];
        out_dones[i] = e->done;
        out_n[i] = (int32_t)e->num_players;
        out_rewards[i] = (float)e->step_reward;
        out_ep_returns[i] = e->ep_return;
        out_ep_lengths[i] = e->ep_length;
        for (int s = 0; s < MAX_PLAYERS; ++s) {
            out_scores_10[i * MAX_PLAYERS + s] = (s < e->num_players) ? (int32_t)e->scores[s] : 0;
        }
        if (e->done) {
            double ro = 0.0;
            compute_nzs_reward(e, learner, v->win_jump, v->arcsin_mix, &ro);
            out_rank_outcomes[i] = ro;
        } else {
            out_rank_outcomes[i] = 0.0;
        }
    }
}

SEVEN523_API void nh_vec_publish_learner(
    const NhVecEnv *v,
    float *out_ego,
    float *out_opp_feats,
    uint8_t *out_opp_mask,
    int64_t *out_ev_records,
    int64_t *out_ev_lens,
    int ev_stride,
    float *out_univ_mask_f32,
    int8_t *out_card_loc,
    float *out_opp_hidden_pts,
    float *out_stock_pts
) {
    int learner = v->learner;
    uint8_t mask_bits[NUM_UNIV_ACTIONS];
    for (int i = 0; i < v->num_envs; ++i) {
        const NhEnvState *e = &v->envs[i];
        encode_univ_for_seat(
            e,
            learner,
            out_ego + (size_t)i * EGO_DIM,
            out_opp_feats + (size_t)i * MAX_OPPS * OPP_FEAT_DIM,
            out_opp_mask + (size_t)i * MAX_OPPS,
            out_ev_records + (size_t)i * ev_stride * 2,
            out_ev_lens + i,
            ev_stride
        );
        compute_mask_bits(e, learner, mask_bits);
        float *mrow = out_univ_mask_f32 + (size_t)i * MASK_UNIV_DIM;
        for (int a = 0; a < NUM_UNIV_ACTIONS; ++a) mrow[a] = (float)mask_bits[a];
        mrow[318] = 1.0f; mrow[319] = 1.0f; mrow[320] = 1.0f; mrow[321] = 1.0f;

        /* Oracle belief targets */
        int8_t *cloc = out_card_loc + (size_t)i * NUM_CARDS;
        float *opts = out_opp_hidden_pts + (size_t)i * MAX_OPPS;
        memset(cloc, -1, NUM_CARDS);
        memset(opts, 0, MAX_OPPS * sizeof(float));

        uint64_t visible = (e->hands[learner] | e->revealed_bits | e->played_bits | e->trick_bits) & MASK54;
        int n = e->num_players;
        for (int k = 1; k < n; ++k) {
            int s_k = (learner + k) % n;
            uint64_t hidden_k = e->hands[s_k] & (~visible) & MASK54;
            int pts = 0;
            while (hidden_k) {
                int cid = __builtin_ctzll(hidden_k);
                cloc[cid] = (int8_t)(k - 1);
                pts += CARD_PTS[cid];
                hidden_k &= hidden_k - 1;
            }
            opts[k - 1] = (float)pts / (float)TOTAL_POINTS;
        }
        int spts = 0;
        for (int p = e->draw_pos; p < NUM_CARDS; ++p) {
            int cid = e->draw_pile[p];
            if (!((visible >> cid) & 1u)) {
                cloc[cid] = STOCK_LOC;
            }
            spts += CARD_PTS[cid];
        }
        out_stock_pts[i] = (float)spts / (float)TOTAL_POINTS;
    }
}


static void encode_univ_delta_for_seat(
    const NhEnvState *e,
    int seat,
    int start_idx,
    float *out_ego,
    float *out_opp_feats,
    uint8_t *out_opp_mask,
    int64_t *out_delta_records,
    int64_t *out_delta_len,
    int ev_stride
) {
    int n = e->num_players;
    int h = e->hand_size;
    float total_pts = (float)TOTAL_POINTS;

    memset(out_ego, 0, EGO_DIM * sizeof(float));
    memset(out_opp_feats, 0, MAX_OPPS * OPP_FEAT_DIM * sizeof(float));
    memset(out_opp_mask, 0, MAX_OPPS);

    uint64_t hand = e->hands[seat];
    uint64_t rem = hand;
    while (rem) {
        int cid = __builtin_ctzll(rem);
        out_ego[cid] = 1.0f;
        rem &= rem - 1;
    }
    if (e->inc_kind >= 0) {
        out_ego[54 + e->inc_top_rank] = 1.0f;
        if (e->inc_top_suit >= 0) out_ego[69 + e->inc_top_suit] = 1.0f;
        out_ego[73 + e->inc_kind] = 1.0f;
        out_ego[79] = (float)e->inc_size / (float)h;
        out_ego[143] = (float)e->inc_size / (float)H_MAX;
    }
    out_ego[80] = (float)(NUM_CARDS - e->draw_pos) / (float)NUM_CARDS;
    int scores_sum = 0;
    for (int s = 0; s < n; ++s) scores_sum += e->scores[s];
    int point_hold = hand_points(hand);

    out_ego[81] = (float)e->scores[seat] / total_pts;
    out_ego[82] = (float)e->trick_points / total_pts;
    out_ego[83] = (float)(TOTAL_POINTS - scores_sum - e->trick_points) / total_pts;
    out_ego[84] = (float)point_hold / total_pts;

    uint64_t unseen = (~(hand | e->revealed_bits | e->played_bits | e->trick_bits)) & MASK54;
    while (unseen) {
        int cid = __builtin_ctzll(unseen);
        out_ego[85 + cid] = 1.0f;
        unseen &= unseen - 1;
    }
    out_ego[139] = 1.0f / (float)n;
    out_ego[140] = (float)(n - 2) / 8.0f;
    out_ego[141] = (float)h / (float)H_MAX;
    out_ego[142] = (float)popcount64(hand) / (float)h;
    out_ego[144] = (e->last_player == seat) ? 1.0f : 0.0f;

    uint8_t ego_rev = e->revealed[seat];
    out_ego[145 + CARD_RANK[ego_rev]] = 1.0f;
    if (CARD_SUIT[ego_rev] >= 0) out_ego[160 + CARD_SUIT[ego_rev]] = 1.0f;
    out_ego[164] = ((hand >> ego_rev) & 1u) ? 1.0f : 0.0f;

    /* Delta events from start_idx .. play_len - 1 */
    int t_len = (int)e->play_len;
    int s_idx = start_idx < 0 ? 0 : (start_idx > t_len ? t_len : start_idx);
    int count = t_len - s_idx;
    *out_delta_len = (int64_t)count;
    int copy_lim = count < ev_stride ? count : ev_stride;
    for (int t = 0; t < copy_lim; ++t) {
        const PlayRec *pr = &e->plays[s_idx + t];
        int rel = ((int)pr->seat - seat + n) % n;
        int64_t w1 = ((int64_t)(rel & 0xF))
            | (((int64_t)(n & 0xF)) << 4)
            | (((int64_t)(pr->kind_id & 0x7)) << 8)
            | (((int64_t)(pr->size & 0x3F)) << 11)
            | (((int64_t)(pr->is_pass & 1)) << 17)
            | (((int64_t)(pr->opens_trick & 1)) << 18)
            | (((int64_t)(pr->went_out & 1)) << 19);
        out_delta_records[t * 2 + 0] = (int64_t)pr->card_bits;
        out_delta_records[t * 2 + 1] = w1;
    }

    /* Opponent ring */
    int active_opps = 0;
    for (int m = 1; m < n; ++m) {
        if (e->hands[(seat + m) % n] != 0) active_opps++;
    }
    float active_denom = (float)(active_opps > 0 ? active_opps : 1);
    int active_ahead = 0;
    for (int k = 1; k < n; ++k) {
        int s_k = (seat + k) % n;
        float *row = out_opp_feats + (size_t)(k - 1) * OPP_FEAT_DIM;
        out_opp_mask[k - 1] = 1;

        int cnt_k = popcount64(e->hands[s_k]);
        row[0] = (float)e->scores[s_k] / total_pts;
        row[1] = (float)cnt_k / (float)h;
        uint8_t rev = e->revealed[s_k];
        row[2 + CARD_RANK[rev]] = 1.0f;
        if (CARD_SUIT[rev] >= 0) row[17 + CARD_SUIT[rev]] = 1.0f;

        row[21] = (float)cnt_k / (float)H_MAX;
        row[22] = (cnt_k == 0) ? 1.0f : 0.0f;
        row[23] = (e->last_player == s_k) ? 1.0f : 0.0f;
        row[24] = (float)active_ahead / active_denom;
        if (cnt_k > 0) active_ahead++;

        row[25] = (k == 1) ? 1.0f : 0.0f;
        row[26] = (k == n - 1) ? 1.0f : 0.0f;
        row[27] = (float)k / (float)n;
        row[28] = (float)(n - k) / (float)n;
        row[29] = SIN_TABLE[n][k];
        row[30] = COS_TABLE[n][k];

        for (int r = 0; r < NUM_RANKS; ++r) {
            row[31 + r] = (float)e->played_rank_cnt[s_k][r] / 4.0f;
        }
        row[46] = (float)e->pts_played[s_k] / 100.0f;
        row[47] = (float)e->cards_played[s_k] / (float)NUM_CARDS;
        row[48] = (float)e->non_pass_cnt[s_k] / (float)H_MAX;
        row[49] = (float)e->passes_cnt[s_k] / (float)H_MAX;
        row[50] = (float)e->tricks_opened_cnt[s_k] / (float)H_MAX;
        row[51] = (float)e->went_out_cnt[s_k] / 5.0f;
        if (e->inc_kind >= 0) {
            row[52] = ((e->passed_in_trick_mask >> s_k) & 1u) ? 1.0f : 0.0f;
            row[53] = ((e->passed_vs_inc_mask >> s_k) & 1u) ? 1.0f : 0.0f;
        }
    }
}

SEVEN523_API void nh_vec_reset_cursors_for_pid(NhVecEnv *v, const int32_t *seat_pids, int target_pid) {
    for (int i = 0; i < v->num_envs; ++i) {
        NhEnvState *e = &v->envs[i];
        for (int s = 0; s < e->num_players; ++s) {
            if (seat_pids[i * MAX_PLAYERS + s] == target_pid) {
                e->seat_ev_cursor[s] = 0;
            }
        }
    }
}

SEVEN523_API int nh_vec_async_step_and_gather(
    NhVecEnv *v,
    const int32_t *seat_pids,
    uint8_t *env_active,
    const uint8_t *need_learner_act,
    int32_t *out_done_envs,
    int *out_n_done,
    int32_t *out_env_ids,
    int32_t *out_seats,
    int32_t *out_pids,
    uint8_t *out_is_learner,
    float *out_ego,
    float *out_opp_feats,
    uint8_t *out_opp_mask,
    int64_t *out_delta_ev,
    int64_t *out_delta_lens,
    int ev_stride,
    float *out_univ_mask_f32,
    int8_t *out_card_loc,
    float *out_opp_hidden_pts,
    float *out_stock_pts
) {
    int learner = v->learner;
    int pending = 0;
    int n_done = 0;
    uint8_t mask_bits[NUM_UNIV_ACTIONS];
    uint16_t legal[NUM_UNIV_ACTIONS];

    for (int i = 0; i < v->num_envs; ++i) {
        if (!env_active[i]) continue;
        NhEnvState *e = &v->envs[i];
        while (!e->done && e->current != learner && seat_pids[i * MAX_PLAYERS + e->current] == 0) {
            compute_mask_bits(e, e->current, mask_bits);
            int n_legal = 0;
            for (int a = 0; a < NUM_UNIV_ACTIONS; ++a) {
                if (mask_bits[a]) legal[n_legal++] = (uint16_t)a;
            }
            int pick = legal[rng_bounded(&e->bot_rng, (uint32_t)n_legal)];
            env_apply_action(e, pick, -1);
            if (e->done) {
                double r = compute_nzs_reward(e, learner, v->win_jump, v->arcsin_mix, NULL);
                e->step_reward = r;
                e->ep_return += r;
            }
        }
        if (e->done) {
            out_done_envs[n_done++] = i;
            continue;
        }
        int seat = e->current;
        int is_learn = (seat == learner) ? 1 : 0;
        if (is_learn && !need_learner_act[i]) {
            env_active[i] = 0;
            continue;
        }
        int pid = is_learn ? 1 : seat_pids[i * MAX_PLAYERS + seat];
        out_env_ids[pending] = i;
        out_seats[pending] = seat;
        out_pids[pending] = pid;
        out_is_learner[pending] = (uint8_t)is_learn;

        int cursor = (int)e->seat_ev_cursor[seat];
        encode_univ_delta_for_seat(
            e,
            seat,
            cursor,
            out_ego + (size_t)pending * EGO_DIM,
            out_opp_feats + (size_t)pending * MAX_OPPS * OPP_FEAT_DIM,
            out_opp_mask + (size_t)pending * MAX_OPPS,
            out_delta_ev + (size_t)pending * ev_stride * 2,
            out_delta_lens + pending,
            ev_stride
        );
        e->seat_ev_cursor[seat] = e->play_len;

        compute_mask_bits(e, seat, mask_bits);
        float *mrow = out_univ_mask_f32 + (size_t)pending * MASK_UNIV_DIM;
        for (int a = 0; a < NUM_UNIV_ACTIONS; ++a) mrow[a] = (float)mask_bits[a];
        mrow[318] = 1.0f; mrow[319] = 1.0f; mrow[320] = 1.0f; mrow[321] = 1.0f;

        if (is_learn) {
            int8_t *cloc = out_card_loc + (size_t)pending * NUM_CARDS;
            float *opts = out_opp_hidden_pts + (size_t)pending * MAX_OPPS;
            memset(cloc, -1, NUM_CARDS);
            memset(opts, 0, MAX_OPPS * sizeof(float));
            uint64_t visible = (e->hands[learner] | e->revealed_bits | e->played_bits | e->trick_bits) & MASK54;
            int n = e->num_players;
            for (int k = 1; k < n; ++k) {
                int s_k = (learner + k) % n;
                uint64_t hidden_k = e->hands[s_k] & (~visible) & MASK54;
                int pts = 0;
                while (hidden_k) {
                    int cid = __builtin_ctzll(hidden_k);
                    cloc[cid] = (int8_t)(k - 1);
                    pts += CARD_PTS[cid];
                    hidden_k &= hidden_k - 1;
                }
                opts[k - 1] = (float)pts / (float)TOTAL_POINTS;
            }
            int spts = 0;
            for (int p = e->draw_pos; p < NUM_CARDS; ++p) {
                int cid = e->draw_pile[p];
                if (!((visible >> cid) & 1u)) {
                    cloc[cid] = STOCK_LOC;
                }
                spts += CARD_PTS[cid];
            }
            out_stock_pts[pending] = (float)spts / (float)TOTAL_POINTS;
        }
        pending++;
    }
    *out_n_done = n_done;
    return pending;
}

SEVEN523_API void nh_vec_apply_seat_actions(
    NhVecEnv *v,
    int count,
    const int32_t *env_ids,
    const uint8_t *is_learner,
    const int32_t *univ_tpl_actions,
    const int32_t *suit_actions
) {
    int learner = v->learner;
    uint8_t mask_bits[NUM_UNIV_ACTIONS];
    for (int k = 0; k < count; ++k) {
        int i = env_ids[k];
        NhEnvState *e = &v->envs[i];
        int aid = univ_tpl_actions[k];
        int suit = suit_actions[k];
        if (!is_learner[k]) {
            compute_mask_bits(e, e->current, mask_bits);
            if (aid < 0 || aid >= NUM_UNIV_ACTIONS || !mask_bits[aid]) {
                suit = -1;
                for (int a = 0; a < NUM_UNIV_ACTIONS; ++a) {
                    if (mask_bits[a]) { aid = a; break; }
                }
            }
        }
        env_apply_action(e, aid, suit);
        if (is_learner[k]) {
            e->ep_length += 1;
        }
        if (e->done) {
            double r = compute_nzs_reward(e, learner, v->win_jump, v->arcsin_mix, NULL);
            e->step_reward = r;
            e->ep_return += r;
        } else if (is_learner[k]) {
            e->step_reward = 0.0;
        }
    }
}

SEVEN523_API void nh_vec_get_env_full_events(
    const NhVecEnv *v,
    int env_idx,
    int64_t *out_ev_records,
    int64_t *out_ev_len,
    int ev_stride
) {
    const NhEnvState *e = &v->envs[env_idx];
    int seat = v->learner;
    int n = e->num_players;
    int t_len = (int)e->play_len;
    int start = (t_len > MAX_EVENTS) ? (t_len - MAX_EVENTS) : 0;
    int count = t_len - start;
    *out_ev_len = (int64_t)count;
    int copy_lim = count < ev_stride ? count : ev_stride;
    for (int t = 0; t < copy_lim; ++t) {
        const PlayRec *pr = &e->plays[start + t];
        int rel = ((int)pr->seat - seat + n) % n;
        int64_t w1 = ((int64_t)(rel & 0xF))
            | (((int64_t)(n & 0xF)) << 4)
            | (((int64_t)(pr->kind_id & 0x7)) << 8)
            | (((int64_t)(pr->size & 0x3F)) << 11)
            | (((int64_t)(pr->is_pass & 1)) << 17)
            | (((int64_t)(pr->opens_trick & 1)) << 18)
            | (((int64_t)(pr->went_out & 1)) << 19);
        out_ev_records[t * 2 + 0] = (int64_t)pr->card_bits;
        out_ev_records[t * 2 + 1] = w1;
    }
}

SEVEN523_API int nh_vec_get_batch_full_events(
    const NhVecEnv *v,
    int count,
    const int32_t *env_ids,
    const int32_t *step_ptrs,
    int num_envs,
    int ev_stride,
    int64_t *st_ev_r,
    int64_t *st_ev_l
) {
    int seat = v->learner;
    int max_flen = 1;
    for (int k = 0; k < count; ++k) {
        int i_env = env_ids[k];
        int sp = step_ptrs[k];
        const NhEnvState *e = &v->envs[i_env];
        int n = e->num_players;
        int t_len = (int)e->play_len;
        int start = (t_len > MAX_EVENTS) ? (t_len - MAX_EVENTS) : 0;
        int ev_cnt = t_len - start;
        size_t slot = (size_t)sp * (size_t)num_envs + (size_t)i_env;
        st_ev_l[slot] = (int64_t)ev_cnt;
        if (ev_cnt > max_flen) max_flen = ev_cnt;
        int copy_lim = ev_cnt < ev_stride ? ev_cnt : ev_stride;
        int64_t *dst = st_ev_r + slot * (size_t)ev_stride * 2u;
        for (int t = 0; t < copy_lim; ++t) {
            const PlayRec *pr = &e->plays[start + t];
            int rel = ((int)pr->seat - seat + n) % n;
            int64_t w1 = ((int64_t)(rel & 0xF))
                | (((int64_t)(n & 0xF)) << 4)
                | (((int64_t)(pr->kind_id & 0x7)) << 8)
                | (((int64_t)(pr->size & 0x3F)) << 11)
                | (((int64_t)(pr->is_pass & 1)) << 17)
                | (((int64_t)(pr->opens_trick & 1)) << 18)
                | (((int64_t)(pr->went_out & 1)) << 19);
            dst[t * 2 + 0] = (int64_t)pr->card_bits;
            dst[t * 2 + 1] = w1;
        }
    }
    return max_flen;
}

/* Exact legacy OBS_VERSION=5 encoder (119 + 21*n floats) for C99 evaluation. */
static void encode_obs_v5_for_seat(const NhEnvState *e, int seat, float *out_obs) {
    int n = e->num_players;
    int h = e->hand_size;
    int obs_dim = 119 + 21 * n;
    float total_pts = (float)TOTAL_POINTS;
    memset(out_obs, 0, (size_t)obs_dim * sizeof(float));

    uint64_t hand = e->hands[seat];
    uint64_t rem = hand;
    while (rem) {
        int cid = __builtin_ctzll(rem);
        out_obs[cid] = 1.0f;
        rem &= rem - 1;
    }
    if (e->inc_kind >= 0) {
        out_obs[54 + e->inc_top_rank] = 1.0f;
        if (e->inc_top_suit >= 0) out_obs[69 + e->inc_top_suit] = 1.0f;
        out_obs[73 + e->inc_kind] = 1.0f;
        out_obs[79] = (float)e->inc_size / (float)h;
    }
    out_obs[80] = (float)(NUM_CARDS - e->draw_pos) / (float)NUM_CARDS;

    int off = 81;
    int scores_sum = 0;
    for (int k = 0; k < n; ++k) {
        int s_k = (seat + k) % n;
        int sc = e->scores[s_k];
        scores_sum += sc;
        out_obs[off + k] = (float)sc / total_pts;
    }
    off += n;
    for (int k = 1; k < n; ++k) {
        int s_k = (seat + k) % n;
        out_obs[off + (k - 1)] = (float)popcount64(e->hands[s_k]) / (float)h;
    }
    off += (n - 1);
    for (int k = 1; k < n; ++k) {
        int s_k = (seat + k) % n;
        uint8_t rev = e->revealed[s_k];
        out_obs[off + CARD_RANK[rev]] = 1.0f;
        if (CARD_SUIT[rev] >= 0) out_obs[off + 15 + CARD_SUIT[rev]] = 1.0f;
        off += 19;
    }
    out_obs[off++] = (float)e->trick_points / total_pts;
    out_obs[off++] = (float)(TOTAL_POINTS - scores_sum - e->trick_points) / total_pts;
    out_obs[off++] = (float)hand_points(hand) / total_pts;

    uint64_t unseen = (~(hand | e->revealed_bits | e->played_bits | e->trick_bits)) & MASK54;
    while (unseen) {
        int cid = __builtin_ctzll(unseen);
        out_obs[off + cid] = 1.0f;
        unseen &= unseen - 1;
    }
    off += NUM_CARDS;
    out_obs[off] = (e->last_player >= 0) ? ((float)(e->last_player + 1) / (float)n) : 0.0f;
}

SEVEN523_API void nh_vec_eval_load_chunk(
    NhVecEnv *v,
    int count,
    int num_players,
    int hand_size,
    int straight_max,
    int cpairs_max,
    const uint8_t *decks_54,
    const uint64_t *bot_seeds
) {
    for (int i = 0; i < count; ++i) {
        NhEnvState *e = &v->envs[i];
        e->num_players = (uint8_t)num_players;
        e->hand_size = (uint8_t)hand_size;
        e->straight_max = (uint8_t)straight_max;
        e->cpairs_max = (uint8_t)cpairs_max;
        rng_seed(&e->bot_rng, bot_seeds[i]);
        init_env_from_deck(e, decks_54 + (size_t)i * NUM_CARDS);
    }
}

SEVEN523_API void nh_vec_eval_step_and_gather(
    NhVecEnv *v,
    int count,
    const int32_t *seat_pids,
    const uint8_t *pid_kind,
    int obs_v5_dim,
    int ev_stride,
    int *out_n_univ,
    int32_t *u_env_ids,
    int32_t *u_seats,
    int32_t *u_pids,
    float *u_ego,
    float *u_opp_f,
    uint8_t *u_opp_m,
    int64_t *u_delta_ev,
    int64_t *u_delta_lens,
    uint8_t *u_mask_u8,
    int *out_n_v5,
    int32_t *v5_env_ids,
    int32_t *v5_pids,
    float *v5_obs,
    uint8_t *v5_mask_u8,
    int64_t *out_random_moves
) {
    int nu = 0;
    int nv5 = 0;
    int64_t rmoves = 0;
    uint8_t mask_bits[NUM_UNIV_ACTIONS];
    uint16_t legal[NUM_UNIV_ACTIONS];

    for (int i = 0; i < count; ++i) {
        NhEnvState *e = &v->envs[i];
        while (!e->done) {
            int seat = e->current;
            int pid = seat_pids[i * MAX_PLAYERS + seat];
            if (pid == 0) {
                compute_mask_bits(e, seat, mask_bits);
                int n_legal = 0;
                for (int a = 0; a < NUM_UNIV_ACTIONS; ++a) {
                    if (mask_bits[a]) legal[n_legal++] = (uint16_t)a;
                }
                int pick = legal[rng_bounded(&e->bot_rng, (uint32_t)n_legal)];
                env_apply_action(e, pick, -1);
                rmoves++;
                continue;
            }
            uint8_t kind = pid_kind[pid];
            compute_mask_bits(e, seat, mask_bits);
            if (kind == 1) {
                u_env_ids[nu] = i;
                u_seats[nu] = seat;
                u_pids[nu] = pid;
                int cursor = (int)e->seat_ev_cursor[seat];
                encode_univ_delta_for_seat(
                    e,
                    seat,
                    cursor,
                    u_ego + (size_t)nu * EGO_DIM,
                    u_opp_f + (size_t)nu * MAX_OPPS * OPP_FEAT_DIM,
                    u_opp_m + (size_t)nu * MAX_OPPS,
                    u_delta_ev + (size_t)nu * (size_t)ev_stride * 2u,
                    u_delta_lens + nu,
                    ev_stride
                );
                e->seat_ev_cursor[seat] = e->play_len;
                memcpy(u_mask_u8 + (size_t)nu * NUM_UNIV_ACTIONS, mask_bits, NUM_UNIV_ACTIONS);
                nu++;
            } else {
                v5_env_ids[nv5] = i;
                v5_pids[nv5] = pid;
                encode_obs_v5_for_seat(e, seat, v5_obs + (size_t)nv5 * (size_t)obs_v5_dim);
                memcpy(v5_mask_u8 + (size_t)nv5 * NUM_UNIV_ACTIONS, mask_bits, NUM_UNIV_ACTIONS);
                nv5++;
            }
            break;
        }
    }
    *out_n_univ = nu;
    *out_n_v5 = nv5;
    *out_random_moves = rmoves;
}

SEVEN523_API int nh_vec_eval_apply_actions(
    NhVecEnv *v,
    int count,
    const int32_t *env_ids,
    const int32_t *univ_tpl_actions,
    const int32_t *suit_actions
) {
    int illegal = 0;
    uint8_t mask_bits[NUM_UNIV_ACTIONS];
    for (int k = 0; k < count; ++k) {
        int i = env_ids[k];
        NhEnvState *e = &v->envs[i];
        int aid = univ_tpl_actions[k];
        int suit = suit_actions[k];
        compute_mask_bits(e, e->current, mask_bits);
        if (aid < 0 || aid >= NUM_UNIV_ACTIONS || !mask_bits[aid]) {
            illegal++;
            continue;
        }
        env_apply_action(e, aid, suit);
    }
    return illegal;
}

SEVEN523_API void nh_vec_eval_get_scores(
    const NhVecEnv *v,
    int count,
    int32_t *out_scores_10,
    uint8_t *out_dones
) {
    for (int i = 0; i < count; ++i) {
        const NhEnvState *e = &v->envs[i];
        out_dones[i] = e->done;
        for (int s = 0; s < MAX_PLAYERS; ++s) {
            out_scores_10[i * MAX_PLAYERS + s] = (s < e->num_players) ? (int32_t)e->scores[s] : 0;
        }
    }
}
