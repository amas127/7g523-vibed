/* C99-accelerated multi-ply IS-MCTS & exact empty-draw alpha-beta solver
 * for 2-player 7g523 (RULES_REVISION=3, obs v5).
 *
 * Reuses the exact bitboard rules, legality mask, step transition, and v5
 * observation encoder from _fastcore.c so tree rollouts and exact minimax
 * have 100% bit-exact parity with seven523.game.Game.
 */
#include "_fastcore.c"

#include <float.h>

/* =========================================================================
 * Public root state & fast determinization sampler
 * ========================================================================= */

typedef struct {
    uint64_t own_hand;
    uint64_t played_bits;
    uint64_t trick_bits;
    uint8_t revealed[2];
    uint8_t scores[2];
    uint8_t opp_count;
    uint8_t draw_count;
    uint8_t trick_points;
    int8_t root_seat;
    int8_t last_player;
    int8_t inc_kind;
    int8_t inc_family;
    uint8_t inc_tier;
    uint8_t inc_size;
    int8_t inc_top_rank;
    int8_t inc_top_suit;
    uint8_t empty_order[2];
    uint8_t empty_len;
} PublicRoot;

/* Sample one determinized EnvState consistent with `pr`.
 * Returns 0 on success, -1 if public counts / revealed invariants are invalid.
 */
static int sample_determinization(const PublicRoot *pr, RngState *rng, EnvState *out) {
    memset(out, 0, sizeof(EnvState));
    int root = pr->root_seat;
    int opp = 1 - root;

    uint64_t pub = pr->own_hand | pr->played_bits | pr->trick_bits;
    uint64_t unseen = (~pub) & MASK54;
    int n_unseen = popcount64(unseen);
    if (n_unseen != (int)pr->opp_count + (int)pr->draw_count) {
        return -1;
    }

    uint64_t opp_hand = 0;
    int need_opp = (int)pr->opp_count;
    uint8_t opp_rev = pr->revealed[opp];
    if (opp_rev < NUM_CARDS && ((unseen >> opp_rev) & UINT64_C(1))) {
        if (need_opp <= 0) return -1;
        opp_hand |= (UINT64_C(1) << opp_rev);
        unseen &= ~(UINT64_C(1) << opp_rev);
        need_opp -= 1;
    }

    uint8_t rest[NUM_CARDS];
    int n_rest = 0;
    uint64_t tmp = unseen;
    while (tmp) {
        int cid = __builtin_ctzll(tmp);
        rest[n_rest++] = (uint8_t)cid;
        tmp &= tmp - 1;
    }
    if (n_rest != need_opp + (int)pr->draw_count) {
        return -1;
    }

    /* Fisher-Yates shuffle of remaining hidden cards */
    for (int i = n_rest - 1; i > 0; --i) {
        uint32_t j = rng_bounded(rng, (uint32_t)(i + 1));
        uint8_t swap = rest[i];
        rest[i] = rest[j];
        rest[j] = swap;
    }

    for (int i = 0; i < need_opp; ++i) {
        opp_hand |= (UINT64_C(1) << rest[i]);
    }
    int draw_pos = NUM_CARDS - (int)pr->draw_count;
    for (int i = 0; i < (int)pr->draw_count; ++i) {
        out->draw_pile[draw_pos + i] = rest[need_opp + i];
    }

    out->hands[root] = pr->own_hand;
    out->hands[opp] = opp_hand;
    out->draw_pos = (uint8_t)draw_pos;
    out->scores[0] = pr->scores[0];
    out->scores[1] = pr->scores[1];
    out->trick_points = pr->trick_points;
    out->trick_bits = pr->trick_bits;
    out->played_bits = pr->played_bits;
    out->revealed[0] = pr->revealed[0];
    out->revealed[1] = pr->revealed[1];
    out->revealed_bits = (UINT64_C(1) << pr->revealed[0]) | (UINT64_C(1) << pr->revealed[1]);
    out->current = (int8_t)root;
    out->last_player = pr->last_player;
    out->inc_kind = pr->inc_kind;
    out->inc_family = pr->inc_family;
    out->inc_tier = pr->inc_tier;
    out->inc_size = pr->inc_size;
    out->inc_top_rank = pr->inc_top_rank;
    out->inc_top_suit = pr->inc_top_suit;
    out->inc_top_key = (pr->inc_kind >= 0)
        ? (uint8_t)(pr->inc_top_rank * 5 + pr->inc_top_suit + 1)
        : 0;
    out->empty_order[0] = pr->empty_order[0];
    out->empty_order[1] = pr->empty_order[1];
    out->empty_len = pr->empty_len;
    out->done = 0;
    return 0;
}

/* =========================================================================
 * Exact Empty-Draw Alpha-Beta Minimax with 192-bit-verified TT
 * ========================================================================= */

#define EG_TT_BITS 19
#define EG_TT_SIZE (1u << EG_TT_BITS)
#define EG_TT_MASK (EG_TT_SIZE - 1u)

#define TT_EMPTY 0
#define TT_EXACT 1
#define TT_LOWER 2
#define TT_UPPER 3

#define EG_INF 10000

typedef struct {
    uint64_t h0;
    uint64_t h1;
    uint64_t meta;
    int16_t val;
    uint8_t flag;
    uint8_t best_tpl;
    int8_t best_suit;
    uint8_t pad[3];
} EndgameTTEntry;

typedef struct {
    EndgameTTEntry *tt;
    uint64_t nodes;
    uint64_t node_budget;
    int mode; /* 0 = raw margin [-100,100], 1 = win-first + margin [-1100,1100] */
    int last_mode;
    int aborted;
} EndgameSolver;

static inline uint64_t eg_pack_meta(const EnvState *e) {
    uint64_t m = 0;
    m |= ((uint64_t)e->scores[0] & 0x7Fu);
    m |= ((uint64_t)e->scores[1] & 0x7Fu) << 7;
    m |= ((uint64_t)e->trick_points & 0x7Fu) << 14;
    m |= ((uint64_t)(e->current & 1)) << 21;
    m |= ((uint64_t)(e->last_player + 1) & 0x3u) << 22;
    m |= ((uint64_t)(e->inc_kind + 1) & 0x7u) << 24;
    m |= ((uint64_t)(e->inc_size) & 0x7u) << 27;
    m |= ((uint64_t)(e->inc_top_rank + 1) & 0x1Fu) << 30;
    m |= ((uint64_t)(e->inc_top_suit + 2) & 0x7u) << 35;
    m |= ((uint64_t)(e->empty_len) & 0x3u) << 38;
    if (e->empty_len > 0) m |= ((uint64_t)(e->empty_order[0] & 1)) << 40;
    if (e->empty_len > 1) m |= ((uint64_t)(e->empty_order[1] & 1)) << 41;
    return m;
}

static inline uint64_t eg_hash(uint64_t h0, uint64_t h1, uint64_t meta) {
    uint64_t x = h0 ^ (h1 * UINT64_C(0x9e3779b97f4a7c15)) ^ (meta * UINT64_C(0xbf58476d1ce4e5b9));
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static inline int eg_terminal_score(const EnvState *e, int seat, int mode) {
    int margin = (int)e->scores[seat] - (int)e->scores[1 - seat];
    if (mode == 1) {
        int outcome = (margin > 0) - (margin < 0);
        return outcome * 1000 + margin;
    }
    return margin;
}

typedef struct {
    uint8_t tpl;
    int8_t suit;
    int16_t order_score;
    EnvState child;
} EndgameMove;

static int eg_gen_moves(
    const EnvState *e,
    int tt_tpl,
    int tt_suit,
    EndgameMove out_moves[160]
) {
    uint8_t mask_bits[NUM_ACTIONS];
    compute_mask_bits(e, e->current, mask_bits);

    uint64_t hand = e->hands[e->current];
    uint64_t seen_cbits[160];
    int n_moves = 0;

    for (int tpl = 0; tpl < NUM_ACTIONS; ++tpl) {
        if (!mask_bits[tpl]) continue;
        const ActionInfo *a = &CATALOG[tpl];
        if (a->kind == KIND_PASS) {
            EndgameMove *mv = &out_moves[n_moves];
            mv->tpl = (uint8_t)tpl;
            mv->suit = -1;
            mv->child = *e;
            env_apply_action(&mv->child, tpl, -1);
            int os = 0;
            if (tpl == tt_tpl && -1 == tt_suit) os = 10000;
            else if (mv->child.done) os = 5000;
            mv->order_score = (int16_t)os;
            seen_cbits[n_moves] = 0;
            n_moves++;
            continue;
        }

        int is_bomb = (a->kind == KIND_SMALL_BOMB || a->kind == KIND_BIG_BOMB);
        int target = is_bomb ? -1 : a->top_rank;
        int suits[4];
        int n_suits = 0;
        if (target < 0 || target == 12 || target == 13) {
            suits[0] = -1;
            n_suits = 1;
        } else {
            uint8_t sm = rank_suit_mask(hand, target);
            while (sm) {
                int s = __builtin_ctz(sm);
                suits[n_suits++] = s;
                sm &= (uint8_t)(sm - 1);
            }
            if (n_suits == 0) {
                suits[0] = -1;
                n_suits = 1;
            }
        }

        for (int si = 0; si < n_suits; ++si) {
            int req_s = suits[si];
            uint64_t cbits = 0;
            int8_t top_s = -1;
            if (!resolve_action(hand, tpl, req_s, &cbits, &top_s)) continue;
            if (!combo_beats_inc(e, a, top_s)) continue;

            /* Deduplicate identical concrete card plays */
            int dup = 0;
            for (int j = 0; j < n_moves; ++j) {
                if (seen_cbits[j] == cbits) {
                    dup = 1;
                    break;
                }
            }
            if (dup) continue;

            EndgameMove *mv = &out_moves[n_moves];
            mv->tpl = (uint8_t)tpl;
            mv->suit = (int8_t)req_s;
            mv->child = *e;
            env_apply_action(&mv->child, tpl, req_s);
            int pts = hand_points(cbits);
            int os = pts * 10 + (int)a->size;
            if (mv->child.done) os += 5000;
            if (tpl == tt_tpl && req_s == tt_suit) os = 10000;
            mv->order_score = (int16_t)os;
            seen_cbits[n_moves] = cbits;
            n_moves++;
            if (n_moves >= 160) break;
        }
        if (n_moves >= 160) break;
    }

    /* Insertion sort descending by order_score */
    for (int i = 1; i < n_moves; ++i) {
        EndgameMove key = out_moves[i];
        int j = i - 1;
        while (j >= 0 && out_moves[j].order_score < key.order_score) {
            out_moves[j + 1] = out_moves[j];
            j--;
        }
        out_moves[j + 1] = key;
    }
    return n_moves;
}

static int eg_ab(EndgameSolver *eg, const EnvState *e, int alpha, int beta) {
    if (e->done) {
        return eg_terminal_score(e, e->current, eg->mode);
    }
    eg->nodes++;
    if (eg->nodes > eg->node_budget) {
        eg->aborted = 1;
        return 0;
    }

    uint64_t h0 = e->hands[0];
    uint64_t h1 = e->hands[1];
    uint64_t meta = eg_pack_meta(e);
    uint32_t idx = (uint32_t)(eg_hash(h0, h1, meta) & EG_TT_MASK);
    EndgameTTEntry *ent = &eg->tt[idx];

    int orig_alpha = alpha;
    int orig_beta = beta;
    int tt_tpl = -1;
    int tt_suit = -2;

    if (ent->flag != TT_EMPTY && ent->h0 == h0 && ent->h1 == h1 && ent->meta == meta) {
        tt_tpl = (int)ent->best_tpl;
        tt_suit = (int)ent->best_suit;
        int cached = (int)ent->val;
        if (ent->flag == TT_EXACT) return cached;
        if (ent->flag == TT_LOWER) {
            if (cached >= beta) return cached;
            if (cached > alpha) alpha = cached;
        } else if (ent->flag == TT_UPPER) {
            if (cached <= alpha) return cached;
            if (cached < beta) beta = cached;
        }
    }

    EndgameMove moves[160];
    int n_moves = eg_gen_moves(e, tt_tpl, tt_suit, moves);
    if (n_moves == 0) {
        return eg_terminal_score(e, e->current, eg->mode);
    }

    int best_val = -EG_INF;
    uint8_t best_tpl = moves[0].tpl;
    int8_t best_suit = moves[0].suit;

    for (int i = 0; i < n_moves; ++i) {
        const EnvState *ch = &moves[i].child;
        int v;
        if (ch->done) {
            v = eg_terminal_score(ch, e->current, eg->mode);
        } else if (ch->current == e->current) {
            v = eg_ab(eg, ch, alpha, beta);
        } else {
            v = -eg_ab(eg, ch, -beta, -alpha);
        }
        if (eg->aborted) return 0;

        if (v > best_val) {
            best_val = v;
            best_tpl = moves[i].tpl;
            best_suit = moves[i].suit;
        }
        if (v > alpha) alpha = v;
        if (alpha >= beta) break;
    }

    if (!eg->aborted) {
        ent->h0 = h0;
        ent->h1 = h1;
        ent->meta = meta;
        ent->val = (int16_t)best_val;
        ent->best_tpl = best_tpl;
        ent->best_suit = best_suit;
        if (best_val <= orig_alpha) ent->flag = TT_UPPER;
        else if (best_val >= orig_beta) ent->flag = TT_LOWER;
        else ent->flag = TT_EXACT;
    }
    return best_val;
}

/* =========================================================================
 * Multi-Ply Batched Determinized PUCT / Shared-Root IS-MCTS
 * ========================================================================= */

typedef struct {
    uint8_t action_id;
    int8_t suit;
    float prior;
    int32_t visits;
    int32_t vloss;
    double value_sum;
    int32_t child; /* node index or -1 */
} MctsEdge;

typedef struct {
    EnvState state;
    int32_t parent;
    int32_t parent_edge;
    int32_t edge_start;
    uint16_t num_edges;
    uint8_t expanded;
    uint8_t terminal;
    int32_t visits;
    double value_sum;
    float terminal_val;
} MctsNode;

typedef struct {
    /* Arena storage */
    MctsNode *nodes;
    int32_t num_nodes;
    int32_t cap_nodes;

    MctsEdge *edges;
    int32_t num_edges;
    int32_t cap_edges;

    /* Per-search world roots & shared root stats */
    int32_t *roots;       /* [max_worlds] */
    int32_t max_worlds;
    int32_t num_worlds;

    /* Shared root statistics across all K worlds (when shared_root == 1) */
    MctsEdge shared_edges[NUM_ACTIONS];
    int32_t shared_num_edges;
    int32_t shared_root_visits;
    int32_t shared_root_vloss;
    double shared_root_value_sum;
    int8_t root_seat;

    /* Pending batch leaves waiting for NN evaluation */
    int32_t *pending_node;      /* [max_worlds] */
    int32_t *pending_world;     /* [max_worlds] */
    int32_t *pending_root_edge; /* [max_worlds] */
    int32_t *world_order;       /* [max_worlds] */
    int32_t num_pending;

    /* Search hyperparameters */
    int shared_root;
    int terminal_mode; /* 0 = margin, 1 = arcsin */
    int max_root_actions;
    int has_suit_head;
    double c_puct;
    double fpu_reduction;
    double leaf_bias;
    double value_scale;
    double root_prior_temp;
    double node_prior_temp;
    double root_uniform_eps;

    RngState rng;

    /* Persistent empty-draw exact solver (allocated lazily) */
    EndgameSolver *endgame;
} MctsSession;

static int ensure_node_cap(MctsSession *s, int32_t need) {
    if (s->num_nodes + need <= s->cap_nodes) return 0;
    int32_t new_cap = s->cap_nodes ? s->cap_nodes * 2 : 4096;
    while (new_cap < s->num_nodes + need) new_cap *= 2;
    MctsNode *p = (MctsNode *)realloc(s->nodes, (size_t)new_cap * sizeof(MctsNode));
    if (!p) return -1;
    s->nodes = p;
    s->cap_nodes = new_cap;
    return 0;
}

static int ensure_edge_cap(MctsSession *s, int32_t need) {
    if (s->num_edges + need <= s->cap_edges) return 0;
    int32_t new_cap = s->cap_edges ? s->cap_edges * 2 : 65536;
    while (new_cap < s->num_edges + need) new_cap *= 2;
    MctsEdge *p = (MctsEdge *)realloc(s->edges, (size_t)new_cap * sizeof(MctsEdge));
    if (!p) return -1;
    s->edges = p;
    s->cap_edges = new_cap;
    return 0;
}

static int ensure_world_cap(MctsSession *s, int32_t K) {
    if (K <= s->max_worlds) return 0;
    free(s->roots);
    free(s->pending_node);
    free(s->pending_world);
    free(s->pending_root_edge);
    free(s->world_order);
    s->roots = (int32_t *)malloc((size_t)K * sizeof(int32_t));
    s->pending_node = (int32_t *)malloc((size_t)K * sizeof(int32_t));
    s->pending_world = (int32_t *)malloc((size_t)K * sizeof(int32_t));
    s->pending_root_edge = (int32_t *)malloc((size_t)K * sizeof(int32_t));
    s->world_order = (int32_t *)malloc((size_t)K * sizeof(int32_t));
    if (!s->roots || !s->pending_node || !s->pending_world || !s->pending_root_edge || !s->world_order) {
        s->max_worlds = 0;
        return -1;
    }
    s->max_worlds = K;
    return 0;
}

SEVEN523_API MctsSession *mcts_create(uint64_t seed) {
    MctsSession *s = (MctsSession *)calloc(1, sizeof(MctsSession));
    if (!s) return NULL;
    rng_seed(&s->rng, seed ? seed : UINT64_C(0x123456789abcdef0));
    ensure_node_cap(s, 4096);
    ensure_edge_cap(s, 65536);
    ensure_world_cap(s, 128);
    return s;
}

SEVEN523_API void mcts_free(MctsSession *s) {
    if (!s) return;
    free(s->nodes);
    free(s->edges);
    free(s->roots);
    free(s->pending_node);
    free(s->pending_world);
    free(s->pending_root_edge);
    free(s->world_order);
    if (s->endgame) {
        free(s->endgame->tt);
        free(s->endgame);
    }
    free(s);
}

SEVEN523_API void mcts_reseed(MctsSession *s, uint64_t seed) {
    if (!s) return;
    rng_seed(&s->rng, seed);
}

SEVEN523_API void mcts_clear_endgame_tt(MctsSession *s) {
    if (s && s->endgame && s->endgame->tt) {
        memset(s->endgame->tt, 0, (size_t)EG_TT_SIZE * sizeof(EndgameTTEntry));
    }
}

static inline double mcts_terminal_value(const EnvState *e, int seat, int terminal_mode, double value_scale) {
    int own = e->scores[seat];
    int opp = e->scores[1 - seat];
    double margin = (double)(own - opp) / (double)TOTAL_POINTS;
    double raw;
    if (terminal_mode == 1) {
        double m = margin > 1.0 ? 1.0 : (margin < -1.0 ? -1.0 : margin);
        int outcome = (own > opp) - (own < opp);
        raw = 0.5 * m + 0.5 * (2.0 / 3.14159265358979323846) * asin(m) + (double)outcome;
    } else {
        raw = margin;
    }
    double v = raw / value_scale;
    if (v > 1.0) v = 1.0;
    if (v < -1.0) v = -1.0;
    return v;
}

static inline int pick_best_suit(const float *suit_logits, int has_suit_head) {
    if (!has_suit_head || !suit_logits) return -1;
    int best = 0;
    float best_v = suit_logits[0];
    for (int i = 1; i < 4; ++i) {
        if (suit_logits[i] > best_v) {
            best_v = suit_logits[i];
            best = i;
        }
    }
    return best;
}

/* Compute masked softmax priors over legal actions, optionally capping to top-C */
static int build_priors(
    const uint8_t mask_bits[NUM_ACTIONS],
    const float tpl_logits[NUM_ACTIONS],
    double temp,
    double uniform_eps,
    int max_actions,
    uint8_t out_ids[NUM_ACTIONS],
    float out_priors[NUM_ACTIONS]
) {
    int n_legal = 0;
    uint8_t ids[NUM_ACTIONS];
    double scores[NUM_ACTIONS];
    for (int a = 0; a < NUM_ACTIONS; ++a) {
        if (mask_bits[a]) {
            ids[n_legal] = (uint8_t)a;
            scores[n_legal] = (double)tpl_logits[a];
            n_legal++;
        }
    }
    if (n_legal == 0) return 0;

    /* Sort descending by logit so top-1 is always index 0 (ties keep lower id) */
    for (int i = 1; i < n_legal; ++i) {
        uint8_t ki = ids[i];
        double ks = scores[i];
        int j = i - 1;
        while (j >= 0 && scores[j] < ks) {
            ids[j + 1] = ids[j];
            scores[j + 1] = scores[j];
            j--;
        }
        ids[j + 1] = ki;
        scores[j + 1] = ks;
    }

    int keep = n_legal;
    if (max_actions > 0 && max_actions < keep) {
        keep = max_actions;
    }

    double inv_t = (temp > 1e-6) ? (1.0 / temp) : 1.0;
    double max_s = scores[0] * inv_t;
    double sum_exp = 0.0;
    double exps[NUM_ACTIONS];
    for (int i = 0; i < keep; ++i) {
        double z = scores[i] * inv_t - max_s;
        if (z < -60.0) z = -60.0;
        exps[i] = exp(z);
        sum_exp += exps[i];
    }
    double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : (1.0 / (double)keep);
    double u_add = (uniform_eps > 0.0) ? (uniform_eps / (double)keep) : 0.0;
    double scale = 1.0 - uniform_eps;

    for (int i = 0; i < keep; ++i) {
        out_ids[i] = ids[i];
        out_priors[i] = (float)(scale * (exps[i] * inv_sum) + u_add);
    }
    return keep;
}

static int expand_node(
    MctsSession *s,
    int32_t node_idx,
    const float *tpl_logits,
    const float *suit_logits,
    double temp,
    double uniform_eps,
    int max_actions
) {
    MctsNode *node = &s->nodes[node_idx];
    if (node->expanded || node->terminal) return 0;

    uint8_t mask_bits[NUM_ACTIONS];
    compute_mask_bits(&node->state, node->state.current, mask_bits);

    uint8_t ids[NUM_ACTIONS];
    float priors[NUM_ACTIONS];
    int n_edges = build_priors(mask_bits, tpl_logits, temp, uniform_eps, max_actions, ids, priors);
    if (n_edges == 0) {
        node->terminal = 1;
        node->terminal_val = (float)mcts_terminal_value(
            &node->state, node->state.current, s->terminal_mode, s->value_scale
        );
        node->expanded = 1;
        return 0;
    }

    if (ensure_edge_cap(s, n_edges) != 0) return -1;
    node = &s->nodes[node_idx]; /* re-fetch safe */

    int best_suit = pick_best_suit(suit_logits, s->has_suit_head);
    int32_t start = s->num_edges;
    for (int i = 0; i < n_edges; ++i) {
        MctsEdge *e = &s->edges[start + i];
        e->action_id = ids[i];
        e->suit = (int8_t)best_suit;
        e->prior = priors[i];
        e->visits = 0;
        e->vloss = 0;
        e->value_sum = 0.0;
        e->child = -1;
    }
    s->num_edges += n_edges;
    node->edge_start = start;
    node->num_edges = (uint16_t)n_edges;
    node->expanded = 1;
    return n_edges;
}

/* Initialize a new search from `pr` with K determinized worlds.
 * Writes the shared root obs[161] and mask[134] into out_root_obs / out_root_mask.
 * Returns number of legal root actions, or -1 on error.
 */
SEVEN523_API int mcts_start_search(
    MctsSession *s,
    uint64_t own_hand,
    uint64_t played_bits,
    uint64_t trick_bits,
    int rev0,
    int rev1,
    int score0,
    int score1,
    int opp_count,
    int draw_count,
    int trick_points,
    int root_seat,
    int last_player,
    int inc_kind,
    int inc_family,
    int inc_tier,
    int inc_size,
    int inc_top_rank,
    int inc_top_suit,
    int empty_len,
    int empty0,
    int empty1,
    int num_worlds,
    int shared_root,
    int terminal_mode,
    int max_root_actions,
    int has_suit_head,
    double c_puct,
    double fpu_reduction,
    double leaf_bias,
    double value_scale,
    double root_prior_temp,
    double node_prior_temp,
    double root_uniform_eps,
    float *out_root_obs,
    uint8_t *out_root_mask
) {
    if (!s || !CATALOG_READY || num_worlds < 1) return -1;
    if (ensure_world_cap(s, num_worlds) != 0) return -1;

    PublicRoot pr;
    pr.own_hand = own_hand;
    pr.played_bits = played_bits;
    pr.trick_bits = trick_bits;
    pr.revealed[0] = (uint8_t)rev0;
    pr.revealed[1] = (uint8_t)rev1;
    pr.scores[0] = (uint8_t)score0;
    pr.scores[1] = (uint8_t)score1;
    pr.opp_count = (uint8_t)opp_count;
    pr.draw_count = (uint8_t)draw_count;
    pr.trick_points = (uint8_t)trick_points;
    pr.root_seat = (int8_t)root_seat;
    pr.last_player = (int8_t)last_player;
    pr.inc_kind = (int8_t)inc_kind;
    pr.inc_family = (int8_t)inc_family;
    pr.inc_tier = (uint8_t)inc_tier;
    pr.inc_size = (uint8_t)inc_size;
    pr.inc_top_rank = (int8_t)inc_top_rank;
    pr.inc_top_suit = (int8_t)inc_top_suit;
    pr.empty_len = (uint8_t)empty_len;
    pr.empty_order[0] = (uint8_t)empty0;
    pr.empty_order[1] = (uint8_t)empty1;

    s->num_nodes = 0;
    s->num_edges = 0;
    s->num_worlds = num_worlds;
    s->num_pending = 0;
    s->shared_root = shared_root;
    s->terminal_mode = terminal_mode;
    s->max_root_actions = max_root_actions;
    s->has_suit_head = has_suit_head;
    s->c_puct = c_puct;
    s->fpu_reduction = fpu_reduction;
    s->leaf_bias = leaf_bias;
    s->value_scale = (value_scale > 1e-6) ? value_scale : 1.0;
    s->root_prior_temp = root_prior_temp;
    s->node_prior_temp = node_prior_temp;
    s->root_uniform_eps = root_uniform_eps;
    s->root_seat = (int8_t)root_seat;

    s->shared_num_edges = 0;
    s->shared_root_visits = 0;
    s->shared_root_vloss = 0;
    s->shared_root_value_sum = 0.0;

    if (ensure_node_cap(s, num_worlds + 16) != 0) return -1;

    for (int k = 0; k < num_worlds; ++k) {
        int32_t idx = s->num_nodes++;
        MctsNode *n = &s->nodes[idx];
        memset(n, 0, sizeof(MctsNode));
        if (sample_determinization(&pr, &s->rng, &n->state) != 0) {
            return -1;
        }
        n->parent = -1;
        n->parent_edge = -1;
        n->edge_start = 0;
        n->num_edges = 0;
        n->expanded = 0;
        n->terminal = 0;
        s->roots[k] = idx;
    }

    const EnvState *r0 = &s->nodes[s->roots[0]].state;
    encode_obs_v5(r0, root_seat, out_root_obs);
    compute_mask_bits(r0, root_seat, out_root_mask);
    int n_legal = 0;
    for (int a = 0; a < NUM_ACTIONS; ++a) {
        n_legal += out_root_mask[a];
    }
    return n_legal;
}

/* Populate root priors & initial root value across all K worlds. */
SEVEN523_API int mcts_init_roots(
    MctsSession *s,
    const float *root_tpl_logits,
    const float *root_suit_logits,
    float root_raw_value
) {
    if (!s || s->num_worlds < 1) return -1;
    double v_root = ((double)root_raw_value - s->leaf_bias) / s->value_scale;
    if (v_root > 1.0) v_root = 1.0;
    if (v_root < -1.0) v_root = -1.0;

    /* Expand root 0 first to get canonical edge ordering */
    int n_edges = expand_node(
        s,
        s->roots[0],
        root_tpl_logits,
        root_suit_logits,
        s->root_prior_temp,
        s->root_uniform_eps,
        s->max_root_actions
    );
    if (n_edges <= 0) return n_edges;

    s->nodes[s->roots[0]].visits = 1;
    s->nodes[s->roots[0]].value_sum = v_root;

    /* Copy exact same root edges into shared_edges and worlds 1..K-1 */
    int32_t r0_start = s->nodes[s->roots[0]].edge_start;
    s->shared_num_edges = n_edges;
    s->shared_root_visits = 1;
    s->shared_root_vloss = 0;
    s->shared_root_value_sum = v_root;
    for (int i = 0; i < n_edges; ++i) {
        s->shared_edges[i] = s->edges[r0_start + i];
    }

    if (ensure_edge_cap(s, (s->num_worlds - 1) * n_edges) != 0) return -1;
    r0_start = s->nodes[s->roots[0]].edge_start;

    for (int k = 1; k < s->num_worlds; ++k) {
        int32_t ridx = s->roots[k];
        int32_t start = s->num_edges;
        for (int i = 0; i < n_edges; ++i) {
            s->edges[start + i] = s->edges[r0_start + i];
        }
        s->num_edges += n_edges;
        MctsNode *rk = &s->nodes[ridx];
        rk->edge_start = start;
        rk->num_edges = (uint16_t)n_edges;
        rk->expanded = 1;
        rk->visits = 1;
        rk->value_sum = v_root;
    }
    return n_edges;
}

static inline int32_t select_puct_edge(
    const MctsEdge *edges,
    int num_edges,
    int32_t parent_visits,
    int32_t parent_vloss,
    double parent_value_sum,
    double c_puct,
    double fpu_reduction
) {
    double parent_q = (parent_visits > 0) ? (parent_value_sum / (double)parent_visits) : 0.0;
    double fpu = parent_q - fpu_reduction;
    if (fpu < -1.0) fpu = -1.0;

    int32_t total_n = parent_visits + parent_vloss;
    double sqrt_n = sqrt((double)(total_n > 1 ? total_n : 1));

    int32_t best_i = 0;
    double best_score = -1e30;
    for (int i = 0; i < num_edges; ++i) {
        const MctsEdge *e = &edges[i];
        int32_t n_eff = e->visits + e->vloss;
        double q;
        if (n_eff > 0) {
            /* KataGo-style mild virtual-loss Q (blends virtual visits at FPU) */
            double w_eff = e->value_sum + (double)e->vloss * fpu;
            q = w_eff / (double)n_eff;
        } else {
            q = fpu;
        }
        double u = c_puct * (double)e->prior * sqrt_n / (1.0 + (double)n_eff);
        double score = q + u;
        if (score > best_score) {
            best_score = score;
            best_i = i;
        }
    }
    return best_i;
}

static void backup_path(
    MctsSession *s,
    int32_t leaf_idx,
    int32_t root_edge_local_idx,
    double leaf_val,
    int undo_root_vloss
) {
    int8_t leaf_seat = s->nodes[leaf_idx].state.current;
    s->nodes[leaf_idx].visits += 1;
    s->nodes[leaf_idx].value_sum += leaf_val;

    int32_t cur = leaf_idx;
    while (s->nodes[cur].parent >= 0) {
        int32_t p = s->nodes[cur].parent;
        int32_t pe = s->nodes[cur].parent_edge;
        double v_p = (s->nodes[p].state.current == leaf_seat) ? leaf_val : -leaf_val;
        s->edges[pe].visits += 1;
        s->edges[pe].value_sum += v_p;
        s->nodes[p].visits += 1;
        s->nodes[p].value_sum += v_p;
        cur = p;
    }

    if (s->shared_root && root_edge_local_idx >= 0) {
        double v_r = (s->root_seat == leaf_seat) ? leaf_val : -leaf_val;
        MctsEdge *se = &s->shared_edges[root_edge_local_idx];
        se->visits += 1;
        se->value_sum += v_r;
        if (undo_root_vloss && se->vloss > 0) se->vloss -= 1;
        s->shared_root_visits += 1;
        s->shared_root_value_sum += v_r;
        if (undo_root_vloss && s->shared_root_vloss > 0) s->shared_root_vloss -= 1;
    }
}

/* Perform one lockstep selection step across all K worlds.
 * Terminal leaves are backed up immediately; non-terminal unexpanded leaves
 * have their v5 obs & legal mask written to out_obs / out_mask.
 * Returns n_pending (0..K) to be evaluated by the neural network.
 */
SEVEN523_API int mcts_select_batch(
    MctsSession *s,
    float *out_obs,
    uint8_t *out_mask
) {
    if (!s || s->num_worlds < 1) return -1;
    s->num_pending = 0;

    for (int i = 0; i < s->num_worlds; ++i) s->world_order[i] = i;
    if (s->shared_root && s->num_worlds > 1) {
        for (int i = s->num_worlds - 1; i > 0; --i) {
            uint32_t j = rng_bounded(&s->rng, (uint32_t)(i + 1));
            int32_t tmp = s->world_order[i];
            s->world_order[i] = s->world_order[j];
            s->world_order[j] = tmp;
        }
    }

    for (int wi = 0; wi < s->num_worlds; ++wi) {
        int k = s->world_order[wi];
        int32_t cur = s->roots[k];
        int32_t root_edge_local = -1;

        /* Descend from root[k] until unexpanded child or terminal */
        while (1) {
            MctsNode *node = &s->nodes[cur];
            if (node->terminal) {
                backup_path(s, cur, root_edge_local, (double)node->terminal_val, 1);
                break;
            }
            if (!node->expanded || node->num_edges == 0) {
                /* Should not happen for root (initialized), but guard anyway */
                break;
            }

            int32_t local_e;
            if (cur == s->roots[k] && s->shared_root) {
                local_e = select_puct_edge(
                    s->shared_edges,
                    s->shared_num_edges,
                    s->shared_root_visits,
                    s->shared_root_vloss,
                    s->shared_root_value_sum,
                    s->c_puct,
                    s->fpu_reduction
                );
                root_edge_local = local_e;
                s->shared_edges[local_e].vloss += 1;
                s->shared_root_vloss += 1;
            } else {
                local_e = select_puct_edge(
                    &s->edges[node->edge_start],
                    (int)node->num_edges,
                    node->visits,
                    0,
                    node->value_sum,
                    s->c_puct,
                    s->fpu_reduction
                );
                if (cur == s->roots[k]) {
                    root_edge_local = local_e;
                }
            }

            int32_t edge_idx = node->edge_start + local_e;
            int32_t child_idx = s->edges[edge_idx].child;
            if (child_idx >= 0) {
                cur = child_idx;
                continue;
            }

            /* Create new child node by applying edge action */
            if (ensure_node_cap(s, 1) != 0) return -1;
            int32_t new_idx = s->num_nodes++;
            MctsNode *parent_ptr = &s->nodes[cur];
            MctsNode *child = &s->nodes[new_idx];
            memset(child, 0, sizeof(MctsNode));
            child->state = parent_ptr->state;
            env_apply_action(
                &child->state,
                (int)s->edges[edge_idx].action_id,
                (int)s->edges[edge_idx].suit
            );
            child->parent = cur;
            child->parent_edge = edge_idx;
            s->edges[edge_idx].child = new_idx;

            if (child->state.done) {
                child->terminal = 1;
                child->expanded = 1;
                child->terminal_val = (float)mcts_terminal_value(
                    &child->state, child->state.current, s->terminal_mode, s->value_scale
                );
                backup_path(s, new_idx, root_edge_local, (double)child->terminal_val, 1);
                break;
            }

            /* Queue for batched NN evaluation */
            int32_t slot = s->num_pending++;
            s->pending_node[slot] = new_idx;
            s->pending_world[slot] = k;
            s->pending_root_edge[slot] = root_edge_local;
            encode_obs_v5(&child->state, child->state.current, out_obs + slot * OBS_DIM);
            compute_mask_bits(&child->state, child->state.current, out_mask + slot * NUM_ACTIONS);
            break;
        }
    }
    return s->num_pending;
}

/* Expand and back up all pending leaves from the latest mcts_select_batch. */
SEVEN523_API int mcts_expand_and_backup_batch(
    MctsSession *s,
    int n_eval,
    const float *tpl_logits,  /* [n_eval, 134] */
    const float *suit_logits, /* [n_eval, 4] or NULL */
    const float *raw_values   /* [n_eval] */
) {
    if (!s || n_eval != s->num_pending) return -1;
    for (int i = 0; i < n_eval; ++i) {
        int32_t node_idx = s->pending_node[i];
        int32_t root_edge_local = s->pending_root_edge[i];
        const float *tl = tpl_logits + (size_t)i * NUM_ACTIONS;
        const float *sl = suit_logits ? (suit_logits + (size_t)i * 4) : NULL;

        if (expand_node(s, node_idx, tl, sl, s->node_prior_temp, 0.0, 0) < 0) {
            return -1;
        }

        double v_leaf;
        if (s->nodes[node_idx].terminal) {
            v_leaf = (double)s->nodes[node_idx].terminal_val;
        } else {
            v_leaf = ((double)raw_values[i] - s->leaf_bias) / s->value_scale;
            if (v_leaf > 1.0) v_leaf = 1.0;
            if (v_leaf < -1.0) v_leaf = -1.0;
        }
        backup_path(s, node_idx, root_edge_local, v_leaf, 1);
    }
    s->num_pending = 0;
    return 0;
}

/* Export aggregated root action statistics across all K worlds.
 * Returns number of root actions exported.
 */
SEVEN523_API int mcts_get_root_stats(
    const MctsSession *s,
    int32_t *out_action_ids,
    int32_t *out_suits,
    float *out_priors,
    int32_t *out_visits,
    double *out_q,
    double *out_world_votes
) {
    if (!s || s->num_worlds < 1) return 0;
    int n_edges = s->shared_num_edges;
    if (n_edges <= 0) return 0;

    for (int i = 0; i < n_edges; ++i) {
        out_action_ids[i] = (int32_t)s->shared_edges[i].action_id;
        out_suits[i] = (int32_t)s->shared_edges[i].suit;
        out_priors[i] = s->shared_edges[i].prior;
        out_visits[i] = 0;
        out_q[i] = 0.0;
        out_world_votes[i] = 0.0;
    }

    if (s->shared_root) {
        for (int i = 0; i < n_edges; ++i) {
            const MctsEdge *se = &s->shared_edges[i];
            out_visits[i] = se->visits;
            out_q[i] = (se->visits > 0) ? (se->value_sum / (double)se->visits) : -2.0;
        }
    } else {
        double w_sum[NUM_ACTIONS];
        memset(w_sum, 0, sizeof(w_sum));
        for (int k = 0; k < s->num_worlds; ++k) {
            const MctsNode *rk = &s->nodes[s->roots[k]];
            int32_t best_i = 0;
            int32_t best_v = -1;
            int32_t total_v = 0;
            for (int i = 0; i < n_edges; ++i) {
                const MctsEdge *e = &s->edges[rk->edge_start + i];
                out_visits[i] += e->visits;
                w_sum[i] += e->value_sum;
                total_v += e->visits;
                if (e->visits > best_v) {
                    best_v = e->visits;
                    best_i = i;
                }
            }
            if (total_v > 0) {
                out_world_votes[best_i] += 1.0;
            }
        }
        for (int i = 0; i < n_edges; ++i) {
            out_q[i] = (out_visits[i] > 0) ? (w_sum[i] / (double)out_visits[i]) : -2.0;
        }
    }
    return n_edges;
}

/* =========================================================================
 * C Exact Empty-Draw Endgame Entry Point
 * ========================================================================= */

/* Solve an exact deck-empty (draw_count == 0) position via C alpha-beta minimax.
 * Returns 1 if solved within node_budget, 0 if budget exceeded, -1 if invalid.
 */
SEVEN523_API int mcts_solve_endgame(
    MctsSession *s,
    uint64_t own_hand,
    uint64_t played_bits,
    uint64_t trick_bits,
    int rev0,
    int rev1,
    int score0,
    int score1,
    int opp_count,
    int trick_points,
    int root_seat,
    int last_player,
    int inc_kind,
    int inc_family,
    int inc_tier,
    int inc_size,
    int inc_top_rank,
    int inc_top_suit,
    int empty_len,
    int empty0,
    int empty1,
    int endgame_mode,
    uint64_t node_budget,
    int clear_tt,
    int32_t *out_best_tpl,
    int32_t *out_best_suit,
    int32_t *out_best_val,
    uint64_t *out_nodes
) {
    if (!s || !CATALOG_READY) return -1;

    if (!s->endgame) {
        s->endgame = (EndgameSolver *)calloc(1, sizeof(EndgameSolver));
        if (!s->endgame) return -1;
        s->endgame->tt = (EndgameTTEntry *)calloc(EG_TT_SIZE, sizeof(EndgameTTEntry));
        if (!s->endgame->tt) {
            free(s->endgame);
            s->endgame = NULL;
            return -1;
        }
        s->endgame->last_mode = endgame_mode;
    }
    if (clear_tt || s->endgame->last_mode != endgame_mode) {
        memset(s->endgame->tt, 0, (size_t)EG_TT_SIZE * sizeof(EndgameTTEntry));
        s->endgame->last_mode = endgame_mode;
    }

    PublicRoot pr;
    pr.own_hand = own_hand;
    pr.played_bits = played_bits;
    pr.trick_bits = trick_bits;
    pr.revealed[0] = (uint8_t)rev0;
    pr.revealed[1] = (uint8_t)rev1;
    pr.scores[0] = (uint8_t)score0;
    pr.scores[1] = (uint8_t)score1;
    pr.opp_count = (uint8_t)opp_count;
    pr.draw_count = 0;
    pr.trick_points = (uint8_t)trick_points;
    pr.root_seat = (int8_t)root_seat;
    pr.last_player = (int8_t)last_player;
    pr.inc_kind = (int8_t)inc_kind;
    pr.inc_family = (int8_t)inc_family;
    pr.inc_tier = (uint8_t)inc_tier;
    pr.inc_size = (uint8_t)inc_size;
    pr.inc_top_rank = (int8_t)inc_top_rank;
    pr.inc_top_suit = (int8_t)inc_top_suit;
    pr.empty_len = (uint8_t)empty_len;
    pr.empty_order[0] = (uint8_t)empty0;
    pr.empty_order[1] = (uint8_t)empty1;

    EnvState root_state;
    RngState dummy_rng;
    rng_seed(&dummy_rng, 1u);
    if (sample_determinization(&pr, &dummy_rng, &root_state) != 0) {
        return -1;
    }

    EndgameSolver *eg = s->endgame;
    eg->nodes = 0;
    eg->node_budget = node_budget > 0 ? node_budget : 2000000u;
    eg->mode = endgame_mode;
    eg->aborted = 0;

    EndgameMove moves[160];
    int n_moves = eg_gen_moves(&root_state, -1, -2, moves);
    if (n_moves <= 0) return -1;

    if (n_moves == 1) {
        *out_best_tpl = (int32_t)moves[0].tpl;
        *out_best_suit = (int32_t)moves[0].suit;
        *out_best_val = 0;
        *out_nodes = 1;
        return 1;
    }

    int alpha = -EG_INF;
    int beta = EG_INF;
    int best_val = -EG_INF;
    int best_tpl = (int)moves[0].tpl;
    int best_suit = (int)moves[0].suit;

    for (int i = 0; i < n_moves; ++i) {
        const EnvState *ch = &moves[i].child;
        int v;
        if (ch->done) {
            v = eg_terminal_score(ch, root_state.current, eg->mode);
        } else if (ch->current == root_state.current) {
            v = eg_ab(eg, ch, alpha, beta);
        } else {
            v = -eg_ab(eg, ch, -beta, -alpha);
        }
        if (eg->aborted) {
            *out_nodes = eg->nodes;
            return 0;
        }
        if (v > best_val) {
            best_val = v;
            best_tpl = (int)moves[i].tpl;
            best_suit = (int)moves[i].suit;
        }
        if (v > alpha) alpha = v;
    }

    *out_best_tpl = (int32_t)best_tpl;
    *out_best_suit = (int32_t)best_suit;
    *out_best_val = (int32_t)best_val;
    *out_nodes = eg->nodes;
    return 1;
}

/* =========================================================================
 * C99 Wide Paired-World Multi-Ply Rollout + Ply-1 Opponent Branching
 * =========================================================================
 * Zero-strategy-fusion search: evaluates all C root candidates on the EXACT
 * SAME K determinized worlds (Common Random Numbers), rolls forward t plies
 * in C bitboards with optional ply-1 opponent top-2 branching (minimax or
 * policy-weighted expectimax), stops on root_turn for consistent critic sign,
 * and evaluates leaves in one batched GPU/CPU forward pass.
 */

typedef struct {
    EnvState state;
    int32_t cand_idx;
    int32_t world_idx;
    int32_t pair_slot;   /* -1 if single branch, else sibling slot index */
    int32_t ply;
    double branch_prob;  /* weight when paired (expectimax) */
    double leaf_val;     /* final value from root_seat's perspective */
    uint8_t done;
    uint8_t is_secondary;
} RollSlot;

typedef struct {
    RollSlot *slots;
    int32_t num_slots;
    int32_t cap_slots;

    int32_t *active_idx;
    int32_t cap_active;
    int32_t num_active;

    int32_t *leaf_idx;
    int32_t cap_leaf;
    int32_t num_leaf;

    int32_t num_worlds;
    int32_t num_cands;
    int32_t trunc_ply;
    int32_t max_ply;
    int32_t root_turn;
    int32_t opp_branch_mode;   /* 0=off, 1=minimax top-2, 2=expectimax top-2 */
    double opp_branch_thresh;
    int32_t terminal_mode;
    int32_t has_suit_head;
    double leaf_bias;
    double value_scale;
    int8_t root_seat;
    int32_t indep_worlds;      /* 0=shared CRN root worlds, 1=independent per candidate */
} RolloutBatch;

static int ensure_roll_cap(RolloutBatch *rb, int32_t need) {
    if (need <= rb->cap_slots) return 0;
    int32_t nc = rb->cap_slots ? rb->cap_slots * 2 : 4096;
    while (nc < need) nc *= 2;
    RollSlot *ns = (RollSlot *)realloc(rb->slots, (size_t)nc * sizeof(RollSlot));
    if (!ns) return -1;
    rb->slots = ns;
    rb->cap_slots = nc;

    int32_t *na = (int32_t *)realloc(rb->active_idx, (size_t)nc * sizeof(int32_t));
    int32_t *nl = (int32_t *)realloc(rb->leaf_idx, (size_t)nc * sizeof(int32_t));
    if (!na || !nl) return -1;
    rb->active_idx = na;
    rb->cap_active = nc;
    rb->leaf_idx = nl;
    rb->cap_leaf = nc;
    return 0;
}

static void rollout_batch_free(RolloutBatch *rb) {
    if (!rb) return;
    free(rb->slots);
    free(rb->active_idx);
    free(rb->leaf_idx);
    free(rb);
}

/* Attach RolloutBatch lazily to MctsSession via helper stored inside MctsSession?
 * Actually expose standalone RolloutBatch create/free or store inside MctsSession!
 */
SEVEN523_API RolloutBatch *rollout_create(void) {
    return (RolloutBatch *)calloc(1, sizeof(RolloutBatch));
}

SEVEN523_API void rollout_free(RolloutBatch *rb) {
    rollout_batch_free(rb);
}

SEVEN523_API void rollout_set_shared_root(RolloutBatch *rb, int shared_root) {
    if (rb) {
        rb->indep_worlds = (shared_root ? 0 : 1);
    }
}

/* Sample K determinized worlds (using sess->rng) and expand C root candidates
 * onto all K worlds (Common Random Numbers). Returns total initial slots C*K, or -1.
 */
SEVEN523_API int rollout_start(
    MctsSession *sess,
    RolloutBatch *rb,
    uint64_t own_hand,
    uint64_t played_bits,
    uint64_t trick_bits,
    int rev0,
    int rev1,
    int score0,
    int score1,
    int opp_count,
    int draw_count,
    int trick_points,
    int root_seat,
    int last_player,
    int inc_kind,
    int inc_family,
    int inc_tier,
    int inc_size,
    int inc_top_rank,
    int inc_top_suit,
    int empty_len,
    int empty0,
    int empty1,
    int num_worlds,
    int num_cands,
    const int32_t *cand_ids,
    const int32_t *cand_suits,
    int trunc_ply,
    int max_ply,
    int root_turn,
    int opp_branch_mode,
    double opp_branch_thresh,
    int terminal_mode,
    int has_suit_head,
    double leaf_bias,
    double value_scale
) {
    if (!sess || !rb || !CATALOG_READY || num_worlds < 1 || num_cands < 1) return -1;

    PublicRoot pr;
    pr.own_hand = own_hand;
    pr.played_bits = played_bits;
    pr.trick_bits = trick_bits;
    pr.revealed[0] = (uint8_t)rev0;
    pr.revealed[1] = (uint8_t)rev1;
    pr.scores[0] = (uint8_t)score0;
    pr.scores[1] = (uint8_t)score1;
    pr.opp_count = (uint8_t)opp_count;
    pr.draw_count = (uint8_t)draw_count;
    pr.trick_points = (uint8_t)trick_points;
    pr.root_seat = (int8_t)root_seat;
    pr.last_player = (int8_t)last_player;
    pr.inc_kind = (int8_t)inc_kind;
    pr.inc_family = (int8_t)inc_family;
    pr.inc_tier = (uint8_t)inc_tier;
    pr.inc_size = (uint8_t)inc_size;
    pr.inc_top_rank = (int8_t)inc_top_rank;
    pr.inc_top_suit = (int8_t)inc_top_suit;
    pr.empty_len = (uint8_t)empty_len;
    pr.empty_order[0] = (uint8_t)empty0;
    pr.empty_order[1] = (uint8_t)empty1;

    int32_t base_n = num_worlds * num_cands;
    int32_t reserve_n = (opp_branch_mode > 0) ? (base_n * 2) : base_n;
    if (ensure_roll_cap(rb, reserve_n) != 0) return -1;

    rb->num_worlds = num_worlds;
    rb->num_cands = num_cands;
    rb->num_slots = base_n;
    rb->num_active = 0;
    rb->num_leaf = 0;
    rb->trunc_ply = trunc_ply;
    rb->max_ply = max_ply > trunc_ply ? max_ply : (trunc_ply + 16);
    rb->root_turn = root_turn;
    rb->opp_branch_mode = opp_branch_mode;
    rb->opp_branch_thresh = opp_branch_thresh;
    rb->terminal_mode = terminal_mode;
    rb->has_suit_head = has_suit_head;
    rb->leaf_bias = leaf_bias;
    rb->value_scale = (value_scale > 1e-6) ? value_scale : 1.0;
    rb->root_seat = (int8_t)root_seat;

    if (!rb->indep_worlds) {
        for (int k = 0; k < num_worlds; ++k) {
            EnvState w;
            if (sample_determinization(&pr, &sess->rng, &w) != 0) {
                return -1;
            }
            for (int c = 0; c < num_cands; ++c) {
                int32_t idx = c * num_worlds + k;
                RollSlot *rs = &rb->slots[idx];
                rs->state = w;
                env_apply_action(&rs->state, (int)cand_ids[c], (int)cand_suits[c]);
                rs->cand_idx = c;
                rs->world_idx = k;
                rs->pair_slot = -1;
                rs->ply = 1;
                rs->branch_prob = 1.0;
                rs->leaf_val = 0.0;
                rs->done = rs->state.done;
                rs->is_secondary = 0;
            }
        }
    } else {
        for (int c = 0; c < num_cands; ++c) {
            for (int k = 0; k < num_worlds; ++k) {
                EnvState w;
                if (sample_determinization(&pr, &sess->rng, &w) != 0) {
                    return -1;
                }
                int32_t idx = c * num_worlds + k;
                RollSlot *rs = &rb->slots[idx];
                rs->state = w;
                env_apply_action(&rs->state, (int)cand_ids[c], (int)cand_suits[c]);
                rs->cand_idx = c;
                rs->world_idx = k;
                rs->pair_slot = -1;
                rs->ply = 1;
                rs->branch_prob = 1.0;
                rs->leaf_val = 0.0;
                rs->done = rs->state.done;
                rs->is_secondary = 0;
            }
        }
    }
    return base_n;
}

/* Gather all active (not stopped, not done) rollout slots into out_obs / out_mask.
 * Returns n_active (<= max_slots).
 */
SEVEN523_API int rollout_gather_active(
    RolloutBatch *rb,
    int max_out,
    float *out_obs,
    uint8_t *out_mask
) {
    if (!rb) return -1;
    int32_t na = 0;
    for (int32_t i = 0; i < rb->num_slots; ++i) {
        RollSlot *rs = &rb->slots[i];
        if (rs->done) continue;
        if (rs->ply >= rb->max_ply) continue;
        if (rs->ply >= rb->trunc_ply && (!rb->root_turn || rs->state.current == rb->root_seat)) {
            continue;
        }
        if (na >= max_out) return -1;
        rb->active_idx[na] = i;
        encode_obs_v5(&rs->state, rs->state.current, out_obs + (size_t)na * OBS_DIM);
        compute_mask_bits(&rs->state, rs->state.current, out_mask + (size_t)na * NUM_ACTIONS);
        na++;
    }
    rb->num_active = na;
    return na;
}

/* Step all gathered active slots using batched neural logits.
 * Optionally spawns a top-2 opponent branch at ply == 1 when opp_branch_mode > 0.
 * Returns new total slot count, or -1 on error.
 */
SEVEN523_API int rollout_step_active(
    RolloutBatch *rb,
    int n_active,
    const float *tpl_logits,   /* [n_active, 134] */
    const float *suit_logits,  /* [n_active, 4] or NULL */
    const uint8_t *masks       /* [n_active, 134] */
) {
    if (!rb || n_active != rb->num_active) return -1;

    for (int i = 0; i < n_active; ++i) {
        int32_t sidx = rb->active_idx[i];
        const float *tl = tpl_logits + (size_t)i * NUM_ACTIONS;
        const float *sl = suit_logits ? (suit_logits + (size_t)i * 4) : NULL;
        const uint8_t *mk = masks + (size_t)i * NUM_ACTIONS;

        int best_a = -1, second_a = -1;
        float best_l = -1e30f, second_l = -1e30f;
        for (int a = 0; a < NUM_ACTIONS; ++a) {
            if (!mk[a]) continue;
            float v = tl[a];
            if (v > best_l) {
                second_l = best_l;
                second_a = best_a;
                best_l = v;
                best_a = a;
            } else if (v > second_l) {
                second_l = v;
                second_a = a;
            }
        }
        if (best_a < 0) {
            rb->slots[sidx].done = 1;
            continue;
        }
        int best_suit = pick_best_suit(sl, rb->has_suit_head);

        /* Optional ply-1 opponent top-2 branching */
        RollSlot *rs = &rb->slots[sidx];
        if (rb->opp_branch_mode > 0 && rs->ply == 1 && !rs->is_secondary &&
            rs->state.current != rb->root_seat && second_a >= 0) {
            /* Compute exact softmax probabilities of top-1 and top-2 */
            double sum_exp = 0.0;
            for (int a = 0; a < NUM_ACTIONS; ++a) {
                if (!mk[a]) continue;
                double z = (double)(tl[a] - best_l);
                if (z < -60.0) z = -60.0;
                sum_exp += exp(z);
            }
            double p1 = 1.0 / sum_exp;
            double z2 = (double)(second_l - best_l);
            double p2 = (z2 > -60.0 ? exp(z2) : 0.0) / sum_exp;
            if (p2 >= rb->opp_branch_thresh) {
                if (ensure_roll_cap(rb, rb->num_slots + 1) != 0) return -1;
                rs = &rb->slots[sidx]; /* re-fetch safe after realloc */
                int32_t sib_idx = rb->num_slots++;
                RollSlot *sib = &rb->slots[sib_idx];
                *sib = *rs;
                sib->is_secondary = 1;
                sib->pair_slot = sidx;
                rs->pair_slot = sib_idx;
                double norm = p1 + p2;
                rs->branch_prob = p1 / norm;
                sib->branch_prob = p2 / norm;

                env_apply_action(&sib->state, second_a, best_suit);
                sib->ply += 1;
                sib->done = sib->state.done;
            }
        }

        rs = &rb->slots[sidx];
        env_apply_action(&rs->state, best_a, best_suit);
        rs->ply += 1;
        rs->done = rs->state.done;
    }
    return rb->num_slots;
}

/* Gather all non-terminal stopped slots for a single batched critic evaluation. */
SEVEN523_API int rollout_gather_leaves(
    RolloutBatch *rb,
    int max_out,
    float *out_obs
) {
    if (!rb) return -1;
    int32_t nl = 0;
    for (int32_t i = 0; i < rb->num_slots; ++i) {
        RollSlot *rs = &rb->slots[i];
        if (rs->done) continue;
        if (nl >= max_out) return -1;
        rb->leaf_idx[nl] = i;
        encode_obs_v5(&rs->state, rs->state.current, out_obs + (size_t)nl * OBS_DIM);
        nl++;
    }
    rb->num_leaf = nl;
    return nl;
}

/* Combine terminal & leaf critic values and aggregate per-candidate mean Q across K worlds. */
SEVEN523_API int rollout_finish(
    RolloutBatch *rb,
    int n_leaf,
    const float *leaf_raw_values,
    double *out_cand_q,
    double *out_cand_se
) {
    if (!rb || n_leaf != rb->num_leaf) return -1;

    /* Assign terminal values */
    for (int32_t i = 0; i < rb->num_slots; ++i) {
        RollSlot *rs = &rb->slots[i];
        if (rs->done) {
            rs->leaf_val = mcts_terminal_value(
                &rs->state, (int)rb->root_seat, rb->terminal_mode, rb->value_scale
            );
        }
    }

    /* Assign non-terminal critic values */
    for (int i = 0; i < n_leaf; ++i) {
        RollSlot *rs = &rb->slots[rb->leaf_idx[i]];
        double v_act = ((double)leaf_raw_values[i] - rb->leaf_bias) / rb->value_scale;
        if (v_act > 1.0) v_act = 1.0;
        if (v_act < -1.0) v_act = -1.0;
        rs->leaf_val = (rs->state.current == rb->root_seat) ? v_act : -v_act;
    }

    int32_t K = rb->num_worlds;
    int32_t C = rb->num_cands;
    for (int c = 0; c < C; ++c) {
        double sum = 0.0;
        double sum_sq = 0.0;
        for (int k = 0; k < K; ++k) {
            const RollSlot *rs = &rb->slots[c * K + k];
            double v = rs->leaf_val;
            if (rs->pair_slot >= 0) {
                const RollSlot *sib = &rb->slots[rs->pair_slot];
                if (rb->opp_branch_mode == 1) {
                    /* Opponent minimax: opponent picks lower value for root */
                    v = (sib->leaf_val < v) ? sib->leaf_val : v;
                } else if (rb->opp_branch_mode == 2) {
                    /* Policy-weighted expectimax over opponent's top-2 responses */
                    v = rs->branch_prob * v + sib->branch_prob * sib->leaf_val;
                }
            }
            sum += v;
            sum_sq += v * v;
        }
        double mean = sum / (double)K;
        double var = (K > 1) ? ((sum_sq - (double)K * mean * mean) / (double)(K - 1)) : 0.0;
        if (var < 0.0) var = 0.0;
        out_cand_q[c] = mean;
        out_cand_se[c] = sqrt(var / (double)K);
    }
    return C;
}

/* Helper for unit tests: reconstruct and encode obs_v5 directly from PublicRoot */
SEVEN523_API int mcts_debug_reconstruct_obs(
    uint64_t own_hand,
    uint64_t played_bits,
    uint64_t trick_bits,
    int rev0,
    int rev1,
    int score0,
    int score1,
    int opp_count,
    int draw_count,
    int trick_points,
    int root_seat,
    int last_player,
    int inc_kind,
    int inc_family,
    int inc_tier,
    int inc_size,
    int inc_top_rank,
    int inc_top_suit,
    int empty_len,
    int empty0,
    int empty1,
    uint64_t seed,
    float *out_obs,
    uint8_t *out_mask,
    uint64_t *out_opp_hand
) {
    if (!CATALOG_READY) return -1;
    PublicRoot pr;
    pr.own_hand = own_hand;
    pr.played_bits = played_bits;
    pr.trick_bits = trick_bits;
    pr.revealed[0] = (uint8_t)rev0;
    pr.revealed[1] = (uint8_t)rev1;
    pr.scores[0] = (uint8_t)score0;
    pr.scores[1] = (uint8_t)score1;
    pr.opp_count = (uint8_t)opp_count;
    pr.draw_count = (uint8_t)draw_count;
    pr.trick_points = (uint8_t)trick_points;
    pr.root_seat = (int8_t)root_seat;
    pr.last_player = (int8_t)last_player;
    pr.inc_kind = (int8_t)inc_kind;
    pr.inc_family = (int8_t)inc_family;
    pr.inc_tier = (uint8_t)inc_tier;
    pr.inc_size = (uint8_t)inc_size;
    pr.inc_top_rank = (int8_t)inc_top_rank;
    pr.inc_top_suit = (int8_t)inc_top_suit;
    pr.empty_len = (uint8_t)empty_len;
    pr.empty_order[0] = (uint8_t)empty0;
    pr.empty_order[1] = (uint8_t)empty1;

    EnvState e;
    RngState rng;
    rng_seed(&rng, seed);
    if (sample_determinization(&pr, &rng, &e) != 0) return -1;
    encode_obs_v5(&e, root_seat, out_obs);
    compute_mask_bits(&e, root_seat, out_mask);
    *out_opp_hand = e.hands[1 - root_seat];
    return 0;
}
