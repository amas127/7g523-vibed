/* 7g523-web — the 牌桌 page.
 *
 * The server exposes the real engine and the real ranking session as JSON;
 * this file is presentation plus one fetch helper.  No framework, no build
 * step: open the page the server prints and play. */

"use strict";

const SUIT_BY_LABEL = { "♦": 0, "♣": 1, "♥": 2, "♠": 3 };
const PROFILE_STORAGE_KEY = "seven523.profile.v1";

const DEFAULT_UNIVERSAL_PRESETS = [
  { id: "2x7", label: "经典 2×7", num_players: 2, hand_size: 7, ood: false },
  { id: "3x7", label: "三人 3×7", num_players: 3, hand_size: 7, ood: false },
  { id: "4x7", label: "四人 4×7", num_players: 4, hand_size: 7, ood: false },
  { id: "5x7", label: "五人 5×7", num_players: 5, hand_size: 7, ood: true },
  { id: "6x7", label: "六人 6×7", num_players: 6, hand_size: 7, ood: true },
  { id: "2x27", label: "全牌 2×27", num_players: 2, hand_size: 27, ood: true },
  { id: "10x5", label: "十人 10×5", num_players: 10, hand_size: 5, ood: true },
];

const S = {
  cfg: null,
  checkpoints: [],
  profile: null,
  snap: null,
  screen: "home",
  setup: {
    opponent: "random",
    customSpec: "",
    customLabel: "",
    customInput: "",
    numPlayers: 2,
    handSize: 7,
    seat: -1, // -1 = random seat
    seed: "",
    usePrior: true,
    useSearch: false,
    search: null,
    estimate: false,
    rankPreset: "quick",
    rankGames: 4,
    rankContinue: false,
    playerNameDraft: "",
  },
  rankSavedId: null,
  accountState: { active_account: null, current: null, accounts: [] },
  accountUI: {
    tab: "register",
    username: "",
    password: "",
    importGuest: true,
    loginTarget: null,
    loginPassword: "",
    curPassword: "",
    newPassword: "",
  },
  lastStart: null,
  pendingSuit: null, // { actionId }
  selected: [], // card labels tapped in hand
  hoverAction: null,
  actionFilter: "all", // all | single | pair | seq | bomb
  handSort: "natural", // natural | power
  busy: false,
  showLogA: false,
  counterOpen: false,
  showRules: false,
  rulesTab: "basics", // basics | combos | flow | controls
  careerTab: "achievements", // achievements | ranks | stats
  editingName: false,
  advOpen: {
    free: false,
    rank: false,
    acct: false,
    careerReset: false,
    resultDetails: false,
  },
};

function advToggleHTML(key, label, bodyHTML, extraClass) {
  const open = Boolean(S.advOpen && S.advOpen[key]);
  return (
    `<div class="adv-toggle ${extraClass || ""} ${open ? "open" : ""}">` +
    `<button type="button" class="adv-summary" data-toggle-adv="${esc(key)}" aria-expanded="${open}">` +
    `<span>${open ? "▾" : "▸"} ${esc(label)}</span>` +
    `</button>` +
    (open ? `<div class="adv-body">${bodyHTML}</div>` : "") +
    `</div>`
  );
}

function profileStorageKey() {
  const active = S.accountState && S.accountState.active_account;
  return active ? `${PROFILE_STORAGE_KEY}::${active.toLowerCase()}` : `${PROFILE_STORAGE_KEY}::guest`;
}

function loadLocalProfile() {
  try {
    const raw =
      window.localStorage.getItem(profileStorageKey()) ||
      window.localStorage.getItem(PROFILE_STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch (_err) {
    return null;
  }
}

function saveLocalProfile(prof) {
  if (!prof || typeof prof !== "object") return;
  S.profile = prof;
  S.setup.playerNameDraft = prof.player_name || "";
  try {
    window.localStorage.setItem(profileStorageKey(), JSON.stringify(prof));
  } catch (_err) {
    // ignore storage quota errors
  }
}

function applyAccountPayload(data) {
  if (!data) return;
  if (data.account_state) S.accountState = data.account_state;
  if (data.profile) saveLocalProfile(data.profile);
  S.setup.rankContinue = Boolean(S.profile && S.profile.current_rank);
}

function isClassicTable(n, h) {
  return Number(n) === 2 && Number(h) === 7;
}

function maxHandForPlayers(_n) {
  return 9;
}

function isRandomSpec(spec) {
  return !spec || spec === "random";
}

function isUniversalOpponent(entry) {
  if (!entry) return false;
  if (isRandomSpec(entry.spec)) return true;
  if (entry.universal === true) return true;
  return false;
}

function isCustomSpecUniversal(spec) {
  if (!spec || spec === "random") return true;
  const found = (S.checkpoints || []).find((c) => c.spec === spec);
  if (found && typeof found.universal === "boolean") return found.universal;
  return /univ/i.test(spec);
}

function isSelectedSearchable() {
  const search = S.cfg && S.cfg.search;
  if (!search) return false;
  if (S.setup.customSpec) {
    const found = (S.checkpoints || []).find((c) => c.spec === S.setup.customSpec);
    if (found && typeof found.searchable === "boolean") return found.searchable;
    if (isCustomSpecUniversal(S.setup.customSpec)) return false;
    if (isNpzSpec(S.setup.customSpec) && !search.supports_npz) return false;
    return true;
  }
  const activeGroup = selectedModelGroup();
  if (!activeGroup || activeGroup.anchor) return false;
  if (activeGroup.search) return true;
  if (activeGroup.raw && typeof activeGroup.raw.searchable === "boolean") {
    return activeGroup.raw.searchable;
  }
  return !isUniversalOpponent(activeGroup.raw);
}

function pickBestUniversalOpponent() {
  const opps = (S.cfg && S.cfg.opponents) || [];
  const uOpps = opps.filter((o) => isUniversalOpponent(o) && isSpecPlayable(o.spec, o.anchor));
  if (uOpps.length) {
    return uOpps.reduce((best, cur) => (Number(cur.mu || 0) > Number(best.mu || 0) ? cur : best), uOpps[0]);
  }
  const uLocal = (S.checkpoints || []).find((c) => c.universal && isSpecPlayable(c.spec, false));
  return uLocal || opps.find((o) => isRandomSpec(o.spec)) || opps[0] || null;
}

function formatDeltaBadge(delta) {
  if (delta == null || Number.isNaN(Number(delta))) return "";
  const v = Number(delta);
  const cls = v > 0.05 ? "up" : v < -0.05 ? "down" : "flat";
  const sign = v > 0 ? "+" : "";
  return `<span class="rank-delta ${cls}">${sign}${v.toFixed(1)}</span>`;
}

function unlockBannerHTML(items) {
  if (!items || !items.length) return "";
  return (
    `<div class="unlock-toast-banner">` +
    `<strong style="color:#ffe28a">🎉 解锁新成就：</strong>` +
    items.map((a) => `<span class="badge gold">${esc(a.icon || "🏅")} ${esc(a.title)}</span>`).join("") +
    `</div>`
  );
}

/* -- helpers ---------------------------------------------------------------- */

const $ = (sel, root) => (root || document).querySelector(sel);

function esc(value) {
  return String(value == null ? "" : value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

function fmt(value, digits) {
  if (value == null || Number.isNaN(Number(value))) return "—";
  return Number(value).toFixed(digits == null ? 0 : digits);
}

async function api(path, body) {
  const options = body === undefined
    ? undefined
    : {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      };
  const res = await fetch(path, options);
  const data = await res.json().catch(() => ({ error: "服务器返回了非 JSON" }));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

let toastTimer = null;
function toast(message, ok) {
  const el = $("#toast");
  el.textContent = message;
  el.classList.toggle("ok", Boolean(ok));
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 3400);
}

function round2(value) { return Math.round(Number(value)); }

function defaultSearch(search) {
  const out = {};
  const options = (search && search.options) || {};
  Object.keys(options).forEach((key) => { out[key] = options[key].default; });
  return out;
}

function baseCkptPath(spec) {
  if (!spec) return null;
  if (spec.startsWith("ckpt:")) return spec.slice(5);
  if (spec.startsWith("rolloutt:")) return spec.slice(9);
  return null;
}

function oppLabel(entryOrId) {
  if (!entryOrId) return "";
  if (typeof entryOrId === "object") {
    return entryOrId.label || oppLabel(entryOrId.id);
  }
  const id = String(entryOrId);
  const opps = (S.cfg && S.cfg.opponents) || [];
  const found = opps.find((o) => o.id === id);
  return (found && found.label) || id;
}

function unifiedLadderModels() {
  const opps = (S.cfg && S.cfg.opponents) || [];
  const byKey = new Map();
  const order = [];
  opps.forEach((entry) => {
    const spec = entry.spec || "";
    const isSearch = spec.startsWith("rolloutt:");
    const ckpt = baseCkptPath(spec);
    // If a search rung has its own explicit player-facing label (e.g. "Lv.7 地狱"),
    // render it as its own top-level difficulty card instead of merging it
    // under the raw model's card.
    const standaloneLabelledSearch = isSearch && Boolean(entry.label);
    const key = ckpt && !standaloneLabelledSearch ? `ckpt:${ckpt}` : `id:${entry.id}`;
    let group = byKey.get(key);
    if (!group) {
      group = {
        key,
        id: entry.id,
        label: entry.label || entry.id,
        raw: null,
        search: null,
        anchor: Boolean(entry.anchor),
      };
      byKey.set(key, group);
      order.push(group);
    }
    if (isSearch) {
      // Keep the highest-mu search variant if multiple exist for the same ckpt.
      if (!group.search || Number(entry.mu || 0) >= Number(group.search.mu || 0)) {
        group.search = entry;
        if (!group.raw) {
          group.label = entry.label || entry.id.replace(/^search_/, "");
        }
      }
    } else {
      group.raw = entry;
      group.id = entry.id;
      group.label = entry.label || entry.id;
      if (entry.anchor) group.anchor = true;
    }
  });
  order.forEach((g) => {
    if (!g.raw && g.search) {
      g.id = g.search.id.replace(/^search_/, "");
      g.label = g.search.label || g.id;
    }
    g.maxMu = Math.max(
      g.raw ? Number(g.raw.mu || 0) : -Infinity,
      g.search ? Number(g.search.mu || 0) : -Infinity,
      0
    );
  });
  order.sort((a, b) => b.maxMu - a.maxMu);
  return order;
}

function selectedModelGroup() {
  if (S.setup.customSpec) return null;
  const groups = unifiedLadderModels();
  return groups.find(
    (g) =>
      (g.raw && g.raw.id === S.setup.opponent) ||
      (g.search && g.search.id === S.setup.opponent)
  ) || null;
}

function applyPinnedSearch(opponentId) {
  const search = S.cfg && S.cfg.search;
  if (!search) return;
  const groups = unifiedLadderModels();
  const group = groups.find(
    (g) =>
      (g.raw && g.raw.id === opponentId) ||
      (g.search && g.search.id === opponentId)
  );
  const pinned =
    (group && group.search && group.search.search_config) ||
    ((S.cfg.opponents || []).find((entry) => entry.id === opponentId) || {}).search_config;
  if (!pinned) return;
  const options = search.options || {};
  const next = { ...(S.setup.search || defaultSearch(search)) };
  ["trunc_ply", "rollout_k", "outcome_blend"].forEach((key) => {
    if (pinned[key] != null && options[key]) next[key] = Number(pinned[key]);
  });
  S.setup.search = next;
}

function sameSearch(a, b) {
  if (!a || !b) return false;
  const keys = Object.keys(a).filter((key) => typeof a[key] === "number");
  if (!keys.length) return false;
  return keys.every((key) => Number(a[key]) === Number(b[key]));
}

function searchLabel(search) {
  if (!search) return "";
  const t = Number(search.trunc_ply) === 0 ? "全量" : `t=${search.trunc_ply}`;
  const beta = Number(search.outcome_blend) > 0 ? ` · β=${search.outcome_blend}` : "";
  const endgame = Number(search.endgame) > 0 ? " · 终局精确" : "";
  return `${t} · K=${search.rollout_k}${beta}${endgame}`;
}

function fmtSigned(value, digits) {
  if (value == null || Number.isNaN(Number(value))) return "—";
  const number = Number(value);
  return (number > 0 ? "+" : "") + number.toFixed(digits == null ? 1 : digits);
}

function signCounts(sign) {
  if (!sign) return "—";
  return `好 ${sign.improved || 0} / 平 ${sign.same || 0} / 差 ${sign.worsened || 0}`;
}

function fmtCi(interval) {
  if (!interval) return "";
  return `[${fmtSigned(interval[0])}, ${fmtSigned(interval[1])}]`;
}

function resultZh(result) {
  return result === "win" ? "胜" : result === "loss" ? "负" : "平";
}

function isNpzSpec(spec) {
  return (
    typeof spec === "string" &&
    (spec.startsWith("ckpt:") || spec.startsWith("rolloutt:")) &&
    spec.toLowerCase().endsWith(".npz")
  );
}

function isSpecPlayable(spec, anchor) {
  if (isRandomSpec(spec)) return true;
  if (isNpzSpec(spec)) return Boolean(S.cfg && S.cfg.npnet);
  if (anchor && !spec) return true;
  return Boolean(S.cfg && S.cfg.torch);
}

function bestLocalChampion() {
  const list = (S.checkpoints || []).filter((c) => Boolean(c.universal) && isSpecPlayable(c.spec, false));
  if (!list.length) return null;
  const preferred = list.find((c) => /univ_core_final_150m/i.test(c.id))
    || list[0];
  return preferred || null;
}

function bestManifestOpponent() {
  const opps = (S.cfg && S.cfg.opponents) || [];
  const playable = opps.filter((o) => isSpecPlayable(o.spec, o.anchor));
  if (!playable.length) return null;
  return playable.reduce((best, cur) => (Number(cur.mu || 0) > Number(best.mu || 0) ? cur : best), playable[0]);
}

function sortHandCards(cards) {
  const list = (cards || []).slice();
  if (S.handSort === "power") {
    list.sort((a, b) => {
      if (a.order !== b.order) return a.order - b.order;
      const sa = a.suit == null ? -1 : SUIT_BY_LABEL[a.suit];
      const sb = b.suit == null ? -1 : SUIT_BY_LABEL[b.suit];
      return sa - sb;
    });
  }
  return list;
}

/* -- card primitives -------------------------------------------------------- */

function cardHTML(card, opts) {
  opts = opts || {};
  const cls = ["card"];
  if (card.red) cls.push("red");
  if (card.joker) {
    cls.push("joker");
    if (card.rank === "大王") cls.push("big-joker");
  }
  if (card.rank === "7") cls.push("power7");
  if (opts.size) cls.push(opts.size);
  if (opts.highlight) cls.push("hl");
  if (opts.selected) cls.push("sel");
  const suit = card.suit == null ? (card.rank === "大王" ? "♛" : "★") : card.suit;
  const showMirrored = !opts.size;
  return (
    `<div class="${cls.join(" ")}" data-label="${esc(card.label)}" data-card="${esc(card.label)}" title="${esc(card.label)}${card.points ? `（${card.points}分）` : ""}">` +
    `<span class="card-corner"><span class="card-rank">${esc(card.rank)}</span>` +
    `<span class="card-suit">${suit}</span></span>` +
    `<span class="card-center">${suit}</span>` +
    (showMirrored
      ? `<span class="card-corner-br" aria-hidden="true"><span class="card-rank">${esc(card.rank)}</span><span class="card-suit">${suit}</span></span>`
      : "") +
    (card.points ? `<span class="card-points">+${card.points}</span>` : "") +
    `</div>`
  );
}

function cardsRow(cards, size) {
  return cards.map((card) => cardHTML(card, { size })).join("");
}

function handHTML(cards, highlight, extraClass) {
  const ordered = sortHandCards(cards);
  const hl = new Set(highlight || []);
  const sel = new Set(S.selected || []);
  const denseCls = ordered.length >= 16 ? "hand-ultra" : ordered.length >= 10 ? "hand-dense" : "";
  return (
    `<div class="hand ${denseCls} ${extraClass || ""}">` +
    ordered
      .map((card) =>
        cardHTML(card, {
          highlight: hl.has(card.label) && !sel.has(card.label),
          selected: sel.has(card.label),
        })
      )
      .join("") +
    `</div>`
  );
}

function actionFor(snap, actionId) {
  if (!snap || !snap.legal) return null;
  return snap.legal.find((a) => a.action_id === actionId) || null;
}

function highlightLabels(snap) {
  const pending = S.pendingSuit && actionFor(snap, S.pendingSuit.actionId);
  const hovered = S.hoverAction != null && actionFor(snap, S.hoverAction);
  const chosen = pending || hovered;
  const labels = chosen ? chosen.cards.map((c) => c.label) : [];
  return labels.concat(S.selected || []);
}

function lastPlayOf(snap, seat) {
  const plays = (snap.plays || []).filter((p) => p.seat === seat);
  return plays.length ? plays[plays.length - 1] : null;
}

function starterSeat(snap) {
  const revealed = snap.revealed || [];
  if (!revealed.length) return null;
  const key = (entry) => {
    const card = entry.card;
    const suit = card.suit == null ? -1 : SUIT_BY_LABEL[card.suit];
    return card.order * 10 + suit;
  };
  return revealed.reduce((best, entry) => (key(entry) < key(best) ? entry : best), revealed[0]).seat;
}

function firstTrickOver(snap) {
  if (typeof snap.tricks_completed === "number") return snap.tricks_completed >= 1;
  if ((snap.log || []).some((entry) => entry.type === "trick")) return true;
  return (snap.plays || []).filter((play) => play.opens_trick).length >= 2;
}

function revealSlot(snap, seat) {
  if (firstTrickOver(snap)) return "";
  const entry = (snap.revealed || []).find((r) => r.seat === seat);
  if (!entry) return "";
  const played = new Set(
    (snap.plays || []).flatMap((play) => (play.cards || []).map((card) => card.label))
  );
  const isPlayed = played.has(entry.card.label);
  const first = starterSeat(snap) === seat;
  const caption = first ? "亮牌 · 先手" : "亮牌";
  return (
    `<div class="reveal-slot ${isPlayed ? "played" : ""} ${first ? "first" : ""}" title="开局亮牌（最小牌）：${esc(entry.card.label)}">` +
    cardHTML(entry.card, { size: "small" }) +
    `<span class="reveal-cap">${caption}${isPlayed ? " · 已出" : ""}</span>` +
    `</div>`
  );
}

/* -- shared game pieces ----------------------------------------------------- */

function raceMeter(snap) {
  const scores = snap.scores || [0, 0];
  const n = Number(snap.num_players || scores.length || 2);
  if (n > 2) {
    const me = Number(scores[snap.human_seat] || 0);
    const best = Math.max(...scores.map(Number));
    const rank = 1 + scores.filter((s) => Number(s) > me).length;
    const totalPts = Number((snap.rules && snap.rules.total_points) || 100);
    const rem = Math.max(0, totalPts - scores.reduce((a, b) => a + Number(b || 0), 0));
    return (
      `<div class="standings-pill" title="多人即时排名（总分 ${totalPts}）">` +
      `<span>第 <b>${rank}/${n}</b> 名</span>` +
      `<span>你 <b>${me}</b></span>` +
      `<span>最高 <b>${best}</b></span>` +
      `<span>待抢 ${rem}</span>` +
      `</div>`
    );
  }
  const me = Number(scores[snap.human_seat] || 0);
  const opp = Number(scores[1 - snap.human_seat] || 0);
  const mePct = Math.min(100, Math.max(0, me));
  const oppPct = Math.min(100, Math.max(0, opp));
  return (
    `<div class="race-meter" title="双方得分（总分 100，过 50 分获胜）">` +
    `<span class="rm-side rm-me">你 <b>${me}</b></span>` +
    `<div class="rm-track">` +
    `<span class="rm-fill-me" style="width:${mePct}%"></span>` +
    `<span class="rm-fill-opp" style="width:${oppPct}%"></span>` +
    `<span class="rm-mid" title="50 分胜负线"></span>` +
    `</div>` +
    `<span class="rm-side rm-opp"><b>${opp}</b> 对手</span>` +
    `</div>`
  );
}

function modeBar(snap) {
  const modeLabel =
    snap.mode === "ranking"
      ? `排位赛 ${snap.game_index}/${snap.games_total}`
      : "自由对战";
  const nP = Number(snap.num_players || 2);
  const hS = Number(snap.hand_size || 7);
  const tableBadge = `<span class="badge ${nP > 2 || hS > 7 ? "sky" : ""}">${nP}人 · ${hS}张</span>`;
  const opp = snap.opponent;
  const oppBadge = opp
    ? `<span class="badge">${esc(oppLabel(opp))}</span>`
    : "";
  const searchBadge =
    snap.search
      ? `<span class="badge sky">Search · ${esc(searchLabel(snap.search))}</span>`
      : "";
  return (
    `<div class="modebar">` +
    `<span class="badge gold">${modeLabel}</span>` +
    tableBadge +
    oppBadge +
    searchBadge +
    `<span class="spacer"></span>` +
    raceMeter(snap) +
    `<button class="btn sm ghost" data-nav="toggle-rules" title="规则与快捷键 (?)">? 规则</button>` +
    `<button class="btn sm danger" data-nav="quit">结束本局</button>` +
    `</div>`
  );
}

function relativeSeatRole(rel, n) {
  if (n <= 2) return "";
  if (rel === 1) return "下家";
  if (rel === n - 1) return "上家";
  if (n % 2 === 0 && rel === n / 2) return "对家";
  return `顺位+${rel}`;
}

function seatBox(snap, seat, modeCls, roleTag) {
  const count = (snap.hand_counts || [])[seat] || 0;
  const last = lastPlayOf(snap, seat);
  const backsCount = modeCls === "micro" ? 0 : Math.min(count, modeCls === "compact" ? 3 : 7);
  const backs = Array.from({ length: backsCount }, () => `<div class="card back"></div>`).join("");
  const isTurn = snap.current === seat && snap.phase === "human";
  return (
    `<div class="seat-box ${modeCls || ""} ${isTurn ? "active-turn" : ""}">` +
    `<div class="seat-score"><b>${snap.scores[seat]}</b><small>分</small></div>` +
    `<div style="min-width:0">` +
    `<div class="who">${esc(snap.names[seat] || "座位" + seat)}${roleTag ? ` <span class="badge" style="padding:0 5px;font-size:10px">${roleTag}</span>` : ""}</div>` +
    `<div class="meta">余 ${count} 张` +
    (last && modeCls !== "micro" ? ` · ${esc(last.label)}` : "") +
    `</div>` +
    `</div>` +
    (modeCls === "micro" ? "" : revealSlot(snap, seat)) +
    (backs ? `<div class="oppo-cards">${backs}</div>` : "") +
    `</div>`
  );
}

function renderOpponentsBar(snap) {
  const n = Number(snap.num_players || 2);
  const h = Number(snap.human_seat || 0);
  if (n <= 2) {
    return seatBox(snap, 1 - h, "", "");
  }
  const modeCls = n >= 6 ? "micro" : "compact";
  const stripCls = n >= 6 ? "opp-strip crowd" : "opp-strip";
  const items = [];
  for (let rel = 1; rel < n; rel++) {
    const sIdx = (h + rel) % n;
    items.push(seatBox(snap, sIdx, modeCls, relativeSeatRole(rel, n)));
  }
  return `<div class="${stripCls}">${items.join("")}</div>`;
}

function drawPile(snap) {
  if (!snap.draw_count) {
    return (
      `<div class="draw-pile empty" title="底牌已空：率先出完手牌触发撬底！">` +
      `<span class="dig-label">撬底时刻</span>` +
      `<small>底牌已空</small>` +
      `</div>`
    );
  }
  const layers = Math.min(3, snap.draw_count);
  const stack = Array.from({ length: layers }, () => `<div class="card back"></div>`).join("");
  return (
    `<div class="draw-pile" title="剩余底牌 ${snap.draw_count} 张">` +
    stack +
    `<div class="count">底牌 ${snap.draw_count}</div>` +
    `</div>`
  );
}

function lastEventBanner(snap) {
  const log = snap.log || [];
  if (!log.length) {
    const starter = starterSeat(snap);
    if (starter == null) return "";
    const who = esc(snap.names[starter] || "座位" + starter);
    return `<div class="last-event-banner">亮牌定先：${who}先出</div>`;
  }
  const last = log[log.length - 1];
  if (last.type === "trick") {
    const winner = esc(snap.names[last.winner] || "座位" + last.winner);
    const refill = (last.refilled || [])
      .map((seat) => esc(snap.names[seat] || "座位" + seat))
      .join("、");
    return (
      `<div class="last-event-banner trick-win">` +
      `◆ ${winner} 收走本墩 ${last.points} 分` +
      (last.dug ? " · 撬底！" : "") +
      (refill ? ` · 补牌 ${refill}` : "") +
      `</div>`
    );
  }
  const who = esc(snap.names[last.seat] || "座位" + last.seat);
  return (
    `<div class="last-event-banner">` +
    `${who}：<b>${esc(last.text)}</b>` +
    `</div>`
  );
}

function logLines(snap, limit) {
  const log = (snap.log || []).slice(-(limit || 40));
  if (!log.length) return `<small>等待第一步…</small>`;
  return log
    .slice()
    .reverse()
    .map((entry) => {
      if (entry.type === "trick") {
        const refill = (entry.refilled || [])
          .map((seat) => esc(snap.names[seat] || "座位" + seat))
          .join("、");
        return (
          `<div class="line trick">◆ ${esc(snap.names[entry.winner] || "座位" + entry.winner)} 收 ${entry.points} 分` +
          (entry.dug ? " · 撬底！" : "") +
          (refill ? ` · 补牌 ${refill}` : "") +
          `</div>`
        );
      }
      return (
        `<div class="line"><span class="seat">${esc(snap.names[entry.seat] || "座位" + entry.seat)}</span>` +
        `<span>${esc(entry.text)}</span></div>`
      );
    })
    .join("");
}

function rankingPanel(snap) {
  const rk = snap.ranking;
  if (!rk) return "";
  const done = rk.games_played || 0;
  const total = rk.games_total || 0;
  const est = rk.estimate || {};
  const tier = est.tier || {};
  const pct = total ? Math.round((100 * done) / total) : 0;
  const rows = (rk.records || [])
    .slice(-5)
    .map(
      (r) =>
        `<div class="record-row"><span>#${r.index + 1} ${esc(oppLabel(r.opponent_id))}</span>` +
        `<span class="${r.result === "win" ? "w" : r.result === "loss" ? "l" : "d"}">` +
        `${r.scores[r.seat]}:${r.scores[1 - r.seat]} ${formatDeltaBadge(r.delta_mu)}</span></div>`
    )
    .join("");
  return (
    `<section class="panel progress-panel">` +
    `<h2>极速排位 ${tier.icon ? esc(tier.icon) : ""}</h2>` +
    `<div class="metric"><span>当前段位</span><b style="color:${esc(tier.color || "#ffe28a")}">${esc(tier.label || "定级中")}</b></div>` +
    `<div class="metric"><span>排位分</span><b>${fmt(est.mu)} ± ${fmt(est.ci_half_width)}</b></div>` +
    `<div class="metric"><span>进度</span><b>${done}/${total} 局</b></div>` +
    `<div class="bar"><i style="width:${pct}%"></i></div>` +
    (rows ? `<div class="record-list">${rows}</div>` : `<small>首局结束即给出连续分差定级估计。</small>`) +
    `</section>`
  );
}

function estimatePanel(snap) {
  const est = snap.model_estimate;
  if (!est) return "";
  const hasWin = est.win_prob != null;
  const winPct = hasWin ? Math.round(Number(est.win_prob) * 100) : null;
  const nP = Number(est.num_players || snap.num_players || 2);
  const isMulti = nP > 2 && est.expected_score != null;
  if (isMulti) {
    const avg = Number(est.avg_score != null ? est.avg_score : 100 / nP);
    const hasRank = est.expected_rank != null;
    const basePct = Math.round(100 / nP);
    return (
      `<section class="panel progress-panel">` +
      `<h2>AI 局势参考</h2>` +
      `<div class="metric"><span>预估终局得分</span><b>${Number(est.expected_score).toFixed(1)} 分</b></div>` +
      (hasRank
        ? `<div class="metric"><span>预估名次</span><b>第 ${Number(est.expected_rank).toFixed(1)} / ${nP} 名</b></div>`
        : "") +
      `<div class="metric"><span>夺冠概率（第 1 名）</span><b>${hasWin ? `${winPct}%` : "—"}</b></div>` +
      (hasWin ? `<div class="bar"><i style="width:${winPct}%"></i></div>` : "") +
      `<small>均势夺冠率 ${basePct}%，桌均 ${avg.toFixed(1)} 分。</small>` +
      `</section>`
    );
  }
  return (
    `<section class="panel progress-panel">` +
    `<h2>AI 局势参考</h2>` +
    `<div class="metric"><span>预估终局分差</span><b>${fmtSigned(est.margin, 1)}</b></div>` +
    `<div class="metric"><span>你胜率</span><b>${hasWin ? `${winPct}%` : "—"}</b></div>` +
    (hasWin ? `<div class="bar"><i style="width:${winPct}%"></i></div>` : "") +
    `<small>仅供参考，正分差表示你领先。</small>` +
    `</section>`
  );
}

function renderCounter(snap) {
  const counter = snap.counter;
  if (!counter) return "";
  const open = Boolean(S.counterOpen);
  const hotRanks = new Set(["7", "大王", "小王"]);
  const quickRanks = ["7", "大王", "小王", "5", "10", "K"];
  const byRank = {};
  (counter.rows || []).forEach((row) => { byRank[row.rank] = row; });
  const quickCells = quickRanks
    .map((rk) => {
      const r = byRank[rk] || { unseen: 0, points: 0 };
      const gone = r.unseen === 0;
      return (
        `<div class="cq-cell ${gone ? "gone" : "hot"}" title="${rk} 未见 ${r.unseen} 张">` +
        `<span>${rk}</span><b>${r.unseen}</b></div>`
      );
    })
    .join("");
  const rows = (counter.rows || [])
    .map((row) => {
      const hot = row.points > 0 || hotRanks.has(row.rank);
      const gone = row.unseen === 0;
      const points = row.points && row.unseen ? `<small> ${row.unseen * row.points}分</small>` : "";
      return (
        `<tr class="${gone ? "gone" : ""} ${hot ? "hot" : ""}">` +
        `<td class="rank">${esc(row.rank)}</td>` +
        `<td>${row.mine || "·"}</td>` +
        `<td>${row.played || "·"}</td>` +
        `<td><b>${row.unseen}</b>${points}</td>` +
        `</tr>`
      );
    })
    .join("");
  return (
    `<section class="panel counter ${open ? "open" : ""}">` +
    `<button class="counter-head" data-nav="toggle-counter-table" aria-expanded="${open}" title="${open ? "收起完整记牌表 (C)" : "展开完整记牌表 (C)"}">` +
    `<span class="counter-title">记牌器</span>` +
    `<span class="counter-summary">` +
    `<span class="badge gold">余 ${counter.unseen_cards}</span>` +
    `<span class="badge ${counter.unseen_points ? "red" : "green"}">分 ${counter.unseen_points}</span>` +
    `</span>` +
    `<span class="counter-caret">${open ? "▾" : "▸"}</span>` +
    `</button>` +
    `<div class="counter-quick">${quickCells}</div>` +
    (open
      ? `<table><thead><tr><th>牌</th><th>我</th><th>已出</th><th>未见</th></tr></thead><tbody>${rows}</tbody></table>` +
        `<small class="counter-note">未见 = 底牌堆 + 对手手牌；只由公开信息推算。</small>`
      : "") +
    `</section>`
  );
}

/* -- selection & action matching -------------------------------------------- */

function matchSelection(snap) {
  const selected = S.selected || [];
  if (!selected.length || !snap || !snap.legal) return null;
  const selSet = new Set(selected);
  for (const action of snap.legal) {
    if (action.kind_key === "pass") continue;
    const labels = action.cards.map((c) => c.label);
    if (labels.length === selected.length && labels.every((l) => selSet.has(l))) {
      return { action, suit: suitFromSelection(action, selected) };
    }
  }
  const hand = snap.your_hand || [];
  const selRanks = selected
    .map((label) => (hand.find((c) => c.label === label) || {}).rank)
    .filter(Boolean)
    .sort();
  for (const action of snap.legal) {
    if (action.kind_key === "pass") continue;
    const ranks = action.cards.map((c) => c.rank).sort();
    if (ranks.length === selRanks.length && ranks.every((r, i) => r === selRanks[i])) {
      return { action, suit: suitFromSelection(action, selected) };
    }
  }
  return null;
}

function suitFromSelection(action, selected) {
  if (!action.suits || action.suits.length <= 1) return null;
  const hand = S.snap.your_hand || [];
  const top = selected
    .map((label) => hand.find((c) => c.label === label))
    .find((card) => card && card.order === action.top_order);
  if (!top) return null;
  const value = SUIT_BY_LABEL[top.label[0]];
  if (value == null) return null;
  return action.suits.some((s) => s.value === value) ? value : null;
}

function actionContainsSelected(action, snap) {
  const selected = S.selected || [];
  if (!selected.length || action.kind_key === "pass") return false;
  const hand = snap.your_hand || [];
  const selRanks = {};
  selected.forEach((lbl) => {
    const c = hand.find((x) => x.label === lbl);
    if (c) selRanks[c.rank] = (selRanks[c.rank] || 0) + 1;
  });
  const actRanks = {};
  (action.cards || []).forEach((c) => {
    actRanks[c.rank] = (actRanks[c.rank] || 0) + 1;
  });
  return Object.keys(selRanks).every((rk) => (actRanks[rk] || 0) >= selRanks[rk]);
}

function actionCategory(action) {
  if (action.kind_key === "pass") return "pass";
  if (action.bomb) return "bomb";
  if (action.kind_key === "single") return "single";
  if (action.kind_key === "pair") return "pair";
  return "seq";
}

function visibleActions(snap) {
  const legal = (snap && snap.legal) || [];
  const nonPass = legal.filter((a) => a.kind_key !== "pass");
  const pass = legal.find((a) => a.kind_key === "pass");
  let list = nonPass;
  if (S.selected.length) {
    const matching = nonPass.filter((a) => actionContainsSelected(a, snap));
    if (matching.length) {
      const rest = nonPass.filter((a) => !actionContainsSelected(a, snap));
      list = matching.concat(rest);
    }
  } else if (S.actionFilter !== "all") {
    const filtered = nonPass.filter((a) => actionCategory(a) === S.actionFilter);
    if (filtered.length) list = filtered;
  }
  return pass ? list.concat([pass]) : list;
}

function actionFilterTabs(snap) {
  const nonPass = ((snap && snap.legal) || []).filter((a) => a.kind_key !== "pass");
  if (nonPass.length <= 7 || S.selected.length) return "";
  const counts = { all: nonPass.length, single: 0, pair: 0, seq: 0, bomb: 0 };
  nonPass.forEach((a) => { counts[actionCategory(a)] = (counts[actionCategory(a)] || 0) + 1; });
  const tabs = [
    ["all", "全部"],
    ["single", "单牌"],
    ["pair", "对子"],
    ["seq", "顺子·连对"],
    ["bomb", "炸弹"],
  ].filter(([key]) => key === "all" || counts[key] > 0);
  if (tabs.length <= 2) return "";
  return (
    `<div class="action-filters">` +
    tabs
      .map(
        ([key, label]) =>
          `<button class="filter-pill ${S.actionFilter === key ? "on" : ""} ${key === "bomb" ? "bomb-tab" : ""}" data-filter="${key}">` +
          `${label} ${counts[key]}</button>`
      )
      .join("") +
    `</div>`
  );
}

function selectionBar(snap) {
  if (!S.selected || !S.selected.length) return "";
  const hand = snap.your_hand || [];
  const cards = S.selected.map((label) => hand.find((c) => c.label === label)).filter(Boolean);
  const match = matchSelection(snap);
  return (
    `<div class="selection-bar">` +
    `<span class="sel-cards">${cardsRow(cards, "mini")}</span>` +
    (match
      ? `<span class="sel-ok">可出：${esc(match.action.label)}</span>` +
        `<button class="btn sm primary" data-nav="play-selection">出牌 <span class="kbd">Enter</span></button>`
      : `<span class="sel-bad">请继续选牌，或点击下方高亮牌型</span>`) +
    `<button class="btn sm ghost" data-nav="clear-selection">清空 <span class="kbd">Esc</span></button>` +
    `</div>`
  );
}

function passAction(snap) {
  return (snap.legal || []).find((a) => a.kind_key === "pass") || null;
}

function pendingSuitBar(snap) {
  if (!S.pendingSuit) return "";
  const action = actionFor(snap, S.pendingSuit.actionId);
  if (!action || !action.suits.length) return "";
  const buttons = action.suits
    .map(
      (suit) =>
        `<button class="suit-btn ${"♥♦".includes(suit.label) ? "red" : ""}" data-suit="${suit.value}" title="顶牌用 ${suit.label}">${suit.label}</button>`
    )
    .join("");
  return (
    `<div class="suit-bar"><span>选择顶牌花色（${esc(action.label)}）：</span>${buttons}` +
    `<small>最强花色 ${esc(action.suits[0].label)}</small>` +
    `<button class="btn sm ghost" data-cancel-suit>取消</button></div>`
  );
}

/* -- the table -------------------------------------------------------------- */

function trickBlock(snap) {
  const incumbent = new Set(((snap.incumbent || {}).cards || []).map((card) => card.label));
  const cards = (snap.trick_cards || []).filter((card) => !incumbent.has(card.label));
  if (!cards.length) return "";
  return (
    `<div class="felt-block">` +
    `<div class="felt-title">本墩弃牌 · <span style="color:var(--gold)">${snap.trick_points} 分</span></div>` +
    `<div class="trick-cards">${cardsRow(cards, "small")}</div>` +
    `</div>`
  );
}

function incumbentBlock(snap) {
  const inc = snap.incumbent;
  if (!inc) {
    return (
      `<div class="felt-block incumbent-box">` +
      `<div class="felt-title">当前台面</div>` +
      `<div class="turn-hint ${snap.current === snap.human_seat ? "yours" : ""}">` +
      `${snap.current === snap.human_seat ? "自由领出任意牌型" : "等待对手领出…"}</div>` +
      `</div>`
    );
  }
  return (
    `<div class="felt-block incumbent-box has-cards">` +
    `<div class="felt-title">当前顶牌 · ${esc(snap.names[inc.seat] || "")}${snap.trick_points ? ` · 墩内 ${snap.trick_points} 分` : ""}</div>` +
    `<div class="trick-cards hero">${cardsRow(inc.cards, "small")}</div>` +
    `<div class="turn-hint">${esc(inc.label)}</div>` +
    `</div>`
  );
}

function actionStrip(snap) {
  const items = visibleActions(snap);
  const hasSel = S.selected.length > 0;
  const chips = items.map((action, index) => {
    const isPass = action.kind_key === "pass";
    const matches = hasSel && actionContainsSelected(action, snap);
    const keyHint = isPass ? "P" : index < 9 ? String(index + 1) : "";
    const inner = isPass
      ? `<span>过</span><span class="chip-label">Pass</span>`
      : `<span class="chip-cards">${cardsRow(action.cards, "mini")}</span>` +
        `<span class="chip-label">${esc(action.label)}</span>`;
    return (
      `<button class="action-chip ${isPass ? "pass" : ""} ${action.bomb ? "bomb" : ""} ${matches ? "matches-sel" : ""}"` +
      ` data-play="${action.action_id}" title="${keyHint ? `快捷键 ${keyHint} · ` : ""}${esc(action.label)}">` +
      (keyHint ? `<span class="chip-key">${keyHint}</span>` : "") +
      `${inner}</button>`
    );
  });
  return `<div class="action-strip">${chips.join("")}</div>`;
}

function handToolbar(snap) {
  const canPass = passAction(snap);
  const match = matchSelection(snap);
  const turnText = snap.phase === "human"
    ? (snap.incumbent ? "轮到你出牌" : "轮到你领出")
    : "对手思考中…";
  return (
    `<div class="hand-toolbar">` +
    `<span class="turn-pill ${snap.phase === "human" ? "yours" : ""}">` +
    (snap.phase === "human" ? `<span class="turn-dot"></span>` : "") +
    `${turnText}</span>` +
    `<button class="btn sm" data-nav="toggle-sort" title="切换手牌排序 (S)">排序：${S.handSort === "natural" ? "3→2" : "大小"}</button>` +
    (match
      ? `<button class="btn sm primary" data-nav="play-selection">出牌 · ${esc(match.action.label)}</button>`
      : "") +
    (canPass && snap.phase === "human"
      ? `<button class="btn sm pass-btn" data-play="${canPass.action_id}">过 <span class="kbd">P</span></button>`
      : "") +
    `</div>`
  );
}

function renderTable(snap) {
  return (
    `<div class="va">` +
    `<div class="va-top">${modeBar(snap)}</div>` +
    `<div class="va-board">` +
    `<div class="va-opp">${renderOpponentsBar(snap)}</div>` +
    `<div class="va-felt ${S.showLogA ? "with-log" : ""}">` +
    lastEventBanner(snap) +
    `<button class="btn sm ghost felt-toggle" data-nav="toggle-log" title="出牌日志 (L)">${S.showLogA ? "收起日志" : "出牌日志"}</button>` +
    `<div class="felt-center">` +
    drawPile(snap) +
    trickBlock(snap) +
    incumbentBlock(snap) +
    `</div>` +
    (S.showLogA
      ? `<div class="felt-log"><div class="felt-title" style="margin-bottom:6px">最近出牌（新→旧）</div><div class="log-feed">${logLines(snap, 40)}</div></div>`
      : "") +
    `</div>` +
    `<div class="va-side">${rankingPanel(snap)}${estimatePanel(snap)}${renderCounter(snap)}</div>` +
    `</div>` +
    `<div class="va-bottom">` +
    handToolbar(snap) +
    pendingSuitBar(snap) +
    selectionBar(snap) +
    `<div class="va-hand-row">` +
    `<div class="va-mystat"><span>你的得分</span><div class="stat-val"><b>${snap.scores[snap.human_seat]}</b><small>分</small></div></div>` +
    `<div class="va-myhand">${handHTML(snap.your_hand, highlightLabels(snap))}</div>` +
    revealSlot(snap, snap.human_seat) +
    `</div>` +
    `<div class="va-actions">${actionFilterTabs(snap)}${actionStrip(snap)}</div>` +
    `</div>` +
    `</div>`
  );
}

/* -- rules cheat sheet modal ------------------------------------------------ */

function _ruleCard(rank, suit, points) {
  const isJoker = suit == null;
  const red = suit === "♥" || suit === "♦";
  return {
    rank,
    suit,
    label: isJoker ? rank : suit + rank,
    points: points || 0,
    red,
    joker: isJoker,
  };
}

function renderRulesModal() {
  if (!S.showRules) return "";
  const tab = S.rulesTab || "basics";

  let bodyHTML = "";
  if (tab === "combos") {
    const straightEx = [
      _ruleCard("Q", "♣"),
      _ruleCard("K", "♥", 10),
      _ruleCard("A", "♠"),
      _ruleCard("2", "♦"),
      _ruleCard("3", "♣"),
    ];
    const pairSeqEx = [
      _ruleCard("3", "♠"),
      _ruleCard("3", "♥"),
      _ruleCard("4", "♣"),
      _ruleCard("4", "♦"),
      _ruleCard("5", "♠", 5),
      _ruleCard("5", "♥", 5),
    ];
    const smallBombEx = [_ruleCard("7", "♠"), _ruleCard("7", "♥"), _ruleCard("7", "♣")];
    const jokerBombEx = [_ruleCard("大王", null), _ruleCard("小王", null)];
    const bigBombEx = [_ruleCard("4", "♠"), _ruleCard("4", "♥"), _ruleCard("4", "♣"), _ruleCard("4", "♦")];
    bodyHTML =
      `<div class="combo-families">` +
      `<div class="family-card">` +
      `<div class="family-head"><strong>单张族</strong><span class="badge">单牌 &lt; 顺子</span></div>` +
      `<p>顺子需要自然序连续至少 <b>3 张</b>（<code>3-4-…-A-2</code> 成环，大小王不入顺）。张数多压张数少，同张数比最大牌。</p>` +
      `<div class="combo-demo">${cardsRow(straightEx, "mini")}</div>` +
      `<small class="combo-cap">示例：循环顺子 Q-K-A-2-3</small>` +
      `</div>` +
      `<div class="family-card">` +
      `<div class="family-head"><strong>对子族</strong><span class="badge">对子 &lt; 连对</span></div>` +
      `<p>连对需要自然序连续至少 <b>3 对</b>（大小王不构成对子）。对数多压对数少，同对数比最大牌。</p>` +
      `<div class="combo-demo">${cardsRow(pairSeqEx, "mini")}</div>` +
      `<small class="combo-cap">示例：三连对 33-44-55</small>` +
      `</div>` +
      `</div>` +
      `<div class="rule-callout"><b>跨族互不可压：</b>对子不能压单牌，顺子不能压对子。比较「最大牌」时按<b>点数序</b>而非自然序（例如顺子 <code>4-5-6</code> 的最大牌是 <code>5</code>）。</div>` +
      `<div class="rules-item">` +
      `<strong>炸弹（压一切非炸弹）</strong>` +
      `<div class="combo-families" style="margin-top:8px">` +
      `<div class="bomb-card">` +
      `<div class="family-head"><strong>小炸弹</strong><span class="badge gold">只比点数</span></div>` +
      `<div class="combo-demo">${cardsRow(smallBombEx, "mini")}<span class="demo-sep">＞</span>${cardsRow(jokerBombEx, "mini")}</div>` +
      `<small class="combo-cap">3 张同点或王炸：<code>777 &gt; 王炸 &gt; 555 &gt; 222 &gt; … &gt; 444</code></small>` +
      `</div>` +
      `<div class="bomb-card big">` +
      `<div class="family-head"><strong>大炸弹</strong><span class="badge green">压一切小炸弹</span></div>` +
      `<div class="combo-demo">${cardsRow(bigBombEx, "mini")}</div>` +
      `<small class="combo-cap">4 张同点恒大于任何小炸弹（含 <code>777</code>）</small>` +
      `</div>` +
      `</div></div>`;
  } else if (tab === "flow") {
    bodyHTML =
      `<div class="rule-steps">` +
      `<div class="rule-step"><div class="step-num">1</div><div><strong>亮牌定先</strong><p>开局每人亮出牌序最小的一张牌（放回手牌，全场公开），持全局最小牌者先出。</p></div></div>` +
      `<div class="rule-step"><div class="step-num">2</div><div><strong>轮流出牌与收分</strong><p>先手领出任意合法牌型，其余玩家逆时针压牌或过牌；其余人全过后，最后出牌者赢下本墩并收走墩内所有分牌（5 / 10 / K）。</p></div></div>` +
      `<div class="rule-step"><div class="step-num">3</div><div><strong>依次补牌</strong><p>从赢家<b>下家</b>开始依次补满手牌，赢家最后补；底牌不足时发完即止。下一墩由上一墩赢家先手。</p></div></div>` +
      `<div class="rule-step"><div class="step-num">4</div><div><strong>出空即撬底</strong><p>底牌堆为空后，只要有人打出最后一张牌，本局<b>立即结束</b>（对手无权再压），出空者收走本墩及所有其他家手牌中的未收分牌（不翻倍）。若补牌时发空导致有人没补到牌，则由最早出空者撬底。</p></div></div>` +
      `</div>`;
  } else if (tab === "controls") {
    bodyHTML =
      `<div class="rules-item"><strong>鼠标操作</strong>` +
      `<div class="shortcut-grid">` +
      `<div class="shortcut-row"><span class="kbd">单击手牌</span> 选牌组型 / 筛选牌型</div>` +
      `<div class="shortcut-row"><span class="kbd">双击手牌</span> 快速单张出牌</div>` +
      `<div class="shortcut-row"><span class="kbd">悬停牌型</span> 高亮对应手牌</div>` +
      `<div class="shortcut-row"><span class="kbd">点击记牌器</span> 展开 / 收起完整余牌表</div>` +
      `</div></div>` +
      `<div class="rules-item"><strong>键盘快捷键</strong>` +
      `<div class="shortcut-grid">` +
      `<div class="shortcut-row"><span class="kbd">1</span>–<span class="kbd">9</span> 快速打出对应牌型</div>` +
      `<div class="shortcut-row"><span class="kbd">P</span> / <span class="kbd">0</span> 过牌（Pass）</div>` +
      `<div class="shortcut-row"><span class="kbd">Enter</span> / <span class="kbd">Space</span> 打出已选牌</div>` +
      `<div class="shortcut-row"><span class="kbd">Esc</span> 清空选牌 / 关闭弹窗</div>` +
      `<div class="shortcut-row"><span class="kbd">S</span> 切换理牌（3→2 / 大小）</div>` +
      `<div class="shortcut-row"><span class="kbd">C</span> 展开 / 收起记牌器</div>` +
      `<div class="shortcut-row"><span class="kbd">L</span> 展开 / 收起出牌日志</div>` +
      `<div class="shortcut-row"><span class="kbd">?</span> 打开 / 关闭规则速查</div>` +
      `</div></div>`;
  } else {
    const rankOrder = [
      ["7", true, 0],
      ["大王", true, 0],
      ["小王", true, 0],
      ["5", true, 5],
      ["2", true, 0],
      ["3", true, 0],
      ["A", false, 0],
      ["K", false, 10],
      ["Q", false, 0],
      ["J", false, 0],
      ["10", false, 10],
      ["9", false, 0],
      ["8", false, 0],
      ["6", false, 0],
      ["4", false, 0],
    ];
    const ladderHTML = rankOrder
      .map(
        ([label, isTop, pts]) =>
          `<span class="rank-chip ${isTop ? "top" : ""}">${label}${pts ? `<em class="pt">+${pts}</em>` : ""}</span>`
      )
      .join(`<span class="rank-gt">&gt;</span>`);
    const scoreItems = [
      [_ruleCard("5", "♥", 5), "5 分", "共 4 张 · 20 分"],
      [_ruleCard("10", "♠", 10), "10 分", "共 4 张 · 40 分"],
      [_ruleCard("K", "♦", 10), "10 分", "共 4 张 · 40 分"],
    ]
      .map(
        ([card, title, sub]) =>
          `<div class="score-card-box">${cardHTML(card, { size: "mini" })}<div><b>${title}</b><small>${sub}</small></div></div>`
      )
      .join("");
    bodyHTML =
      `<div class="rules-item"><strong>点数大小（大 → 小）</strong>` +
      `<div class="rank-ladder">${ladderHTML}</div>` +
      `</div>` +
      `<div class="rules-item"><strong>花色大小（同点数比花色）</strong>` +
      `<div class="suit-strip">` +
      `<span class="suit-chip">♠ 黑桃</span><span class="rank-gt">&gt;</span>` +
      `<span class="suit-chip red">♥ 红心</span><span class="rank-gt">&gt;</span>` +
      `<span class="suit-chip">♣ 梅花</span><span class="rank-gt">&gt;</span>` +
      `<span class="suit-chip red">♦ 方片</span>` +
      `<small class="suit-note">大小王无花色</small>` +
      `</div></div>` +
      `<div class="rules-item"><strong>分牌与胜负</strong>` +
      `<div class="score-cards-grid">${scoreItems}</div>` +
      `<div class="rule-callout" style="margin-top:10px;margin-bottom:0">整副牌共 <b>100 分</b>。单局得分最高者获胜（2 人局超过 50 分胜，同分算平局）。</div>` +
      `</div>`;
  }

  return (
    `<div class="modal-backdrop" data-close-modal>` +
    `<div class="modal-card" role="dialog" aria-modal="true" aria-label="7鬼523 规则速查">` +
    `<div class="modal-head"><h2>7鬼523 · 规则速查</h2>` +
    `<button class="btn sm ghost" data-nav="toggle-rules">关闭 <span class="kbd">Esc</span></button></div>` +
    `<div class="tab-bar" role="tablist">` +
    `<button class="tab-btn ${tab === "basics" ? "on" : ""}" data-rules-tab="basics">牌力与计分</button>` +
    `<button class="tab-btn ${tab === "combos" ? "on" : ""}" data-rules-tab="combos">牌型与压牌</button>` +
    `<button class="tab-btn ${tab === "flow" ? "on" : ""}" data-rules-tab="flow">流程与撬底</button>` +
    `<button class="tab-btn ${tab === "controls" ? "on" : ""}" data-rules-tab="controls">操作与快捷键</button>` +
    `</div>` +
    `<div class="rules-list">${bodyHTML}</div>` +
    `</div></div>`
  );
}

/* -- screens: home / setup --------------------------------------------------- */

function topNav(title, showBack) {
  const activeUser = S.accountState && S.accountState.active_account;
  return (
    `<div class="topbar-nav">` +
    `<div class="brand-mark">` +
    `<div class="brand-icon">7</div>` +
    `<div class="brand-text"><strong>${esc(title || "7鬼523")}</strong></div>` +
    `</div>` +
    `<div class="topbar-actions">` +
    `<button class="btn sm account-pill ${activeUser ? "signed-in" : ""}" data-nav="account">` +
    `${activeUser ? `👤 ${esc(activeUser)}` : "登录 / 注册"}</button>` +
    `<button class="btn sm ghost" data-nav="toggle-rules">? 规则</button>` +
    (showBack ? `<button class="btn sm ghost" data-nav="home">← 首页</button>` : "") +
    `</div>` +
    `</div>`
  );
}

function showcaseFan() {
  const cards = [
    { rank: "7", suit: "♠", label: "♠7", points: 0, red: false, joker: false },
    { rank: "大王", suit: null, label: "大王", points: 0, red: false, joker: true },
    { rank: "5", suit: "♥", label: "♥5", points: 5, red: true, joker: false },
    { rank: "2", suit: "♣", label: "♣2", points: 0, red: false, joker: false },
    { rank: "3", suit: "♦", label: "♦3", points: 0, red: true, joker: false },
  ];
  return `<div class="hero-fan" aria-hidden="true">${cards.map((c) => cardHTML(c, { size: "small" })).join("")}</div>`;
}

function searchControls(search) {
  const options = search.options || {};
  const t = options.trunc_ply || {};
  const k = options.rollout_k || {};
  const blend = options.outcome_blend || null;
  const endgame = options.endgame || null;
  const current = S.setup.search || defaultSearch(search);
  const presets = (search.presets || [])
    .map((preset, index) =>
      `<button data-search-preset="${index}" class="${sameSearch(preset, current) ? "on" : ""}">${esc(preset.label)}</button>`
    )
    .join("");
  const blendPresets = (search.blend_presets || [])
    .map((preset) =>
      `<button data-search-blend="${esc(preset.outcome_blend)}" class="${blend && Number(current.outcome_blend) === Number(preset.outcome_blend) ? "on" : ""}">${esc(preset.label)}</button>`
    )
    .join("");
  return (
    `<div class="field"><label>搜索深度（逐局可选）</label>` +
    `<div class="search-row">` +
    `<input type="number" id="search-t" min="${t.min}" max="${t.max}" value="${esc(current.trunc_ply)}" title="截断 t（0 = 全量）">` +
    `<input type="number" id="search-k" min="${k.min}" max="${k.max}" value="${esc(current.rollout_k)}" title="K 个隐藏世界">` +
    (blend
      ? `<input type="number" id="search-beta" min="${blend.min}" max="${blend.max}" step="${blend.step || 0.25}" value="${esc(current.outcome_blend)}" title="β：outcome 头拌进截断叶值（0 = 只用 critic）">`
      : "") +
    (endgame
      ? `<label style="display:inline-flex;align-items:center;gap:4px;font-size:12px" title="${esc(endgame.note || "")}"><input type="checkbox" id="search-endgame" ${Number(current.endgame) ? "checked" : ""}> 终局精确解</label>`
      : "") +
    `</div>` +
    (presets ? `<div class="seg" style="margin-right:8px">${presets}</div>` : "") +
    (blend && blendPresets ? `<div class="seg">${blendPresets}</div>` : "") +
    `<small>左 = t（${esc(t.note || "")}），中 = K（${esc(k.note || "")}）` +
    (blend ? `，右 = β（${esc(blend.note || "")}）` : "") + `。</small></div>`
  );
}

function renderCareerBanner() {
  const prof = S.profile;
  if (!prof) return "";
  const cr = prof.current_rank;
  const stats = prof.stats || {};
  const activeUser = S.accountState && S.accountState.active_account;
  const achTotal = (prof.achievement_catalog || []).length || 10;
  const achDone = Object.keys(prof.achievements || {}).length;
  const winRate = stats.games_played ? Math.round((100 * (stats.wins || 0)) / stats.games_played) : 0;
  const tier = (cr && cr.tier) || { icon: "🎯", label: "尚未定级", color: "#ffe28a" };
  const summaryParts = [];
  if (stats.games_played) summaryParts.push(`${stats.games_played} 局 · ${winRate}% 胜`);
  summaryParts.push(`成就 ${achDone}/${achTotal}`);
  if (!activeUser) summaryParts.push("游客模式");
  const rightBtn = cr
    ? `<button class="btn sm primary" data-nav="continue_career">继续排位</button>`
    : !activeUser
      ? `<button class="btn sm" data-nav="account">创建账号</button>`
      : "";
  return (
    `<section class="career-banner">` +
    `<div class="career-banner-left">` +
    `<div class="tier-crest">${esc(tier.icon || "🎯")}</div>` +
    `<div>` +
    `<div class="career-title">${esc(prof.player_name || "牌桌挑战者")}` +
    `<span class="career-sep">·</span>` +
    `<span style="color:${esc(tier.color || "#ffe28a")}">${esc(tier.label)}</span>` +
    (cr ? `<span class="badge gold">排位分 ${fmt(cr.mu)}</span>` : "") +
    `</div>` +
    `<div class="career-meta">${summaryParts.join(" · ")}</div>` +
    `</div>` +
    `</div>` +
    (rightBtn ? `<div class="career-actions">${rightBtn}</div>` : "") +
    `</section>`
  );
}

function renderHome() {
  const plugin = S.cfg && S.cfg.plugin;
  return (
    `<div class="screen"><div class="wrap">` +
    topNav("7鬼523", false) +
    renderCareerBanner() +
    `<section class="hero">` +
    `<div class="hero-copy">` +
    `<h1><em>7鬼523</em></h1>` +
    `<p class="sub">自由设置人数与手牌，随时开局，或挑战排位赛冲击段位。</p>` +
    `<div class="hero-cta">` +
    `<button class="btn lg primary" data-nav="quick_play" ${S.busy ? "disabled" : ""}>快速开始</button>` +
    `<button class="btn lg" data-nav="place_setup">开始排位</button>` +
    `</div>` +
    `</div>` +
    showcaseFan() +
    `</section>` +
    (plugin && plugin.error
      ? `<div class="hint-note bad" style="margin-bottom:16px">插件加载失败，已回退 raw-only：${esc(plugin.error)}</div>`
      : "") +
    `<div class="mode-cards">` +
    `<button class="mode-card" data-nav="free_setup">` +
    `<div class="mode-head"><h2>自由对战</h2></div>` +
    `<p>选择 2–4 人、5–9 张手牌和 AI 难度，轻松开局。</p>` +
    `<div class="mode-foot">去配置 →</div>` +
    `</button>` +
    `<button class="mode-card" data-nav="place_setup">` +
    `<div class="mode-head"><h2>排位赛</h2></div>` +
    `<p>根据胜负与分差自动匹配对手，快速测出你的段位。</p>` +
    `<div class="mode-foot">进入排位 →</div>` +
    `</button>` +
    `<button class="mode-card" data-nav="career">` +
    `<div class="mode-head"><h2>荣誉殿堂</h2></div>` +
    `<p>查看成就徽章、历史排位记录和对局统计。</p>` +
    `<div class="mode-foot">查看档案 →</div>` +
    `</button>` +
    `</div>` +
    `</div></div>`
  );
}

function renderFreeSetup() {
  const s = S.setup;
  const allGroups = unifiedLadderModels();
  const univGroups = allGroups.filter(
    (g) => Boolean(g.raw && (isRandomSpec(g.raw.spec) || isUniversalOpponent(g.raw)))
  );
  const groups = univGroups.length ? univGroups : allGroups;
  const search = S.cfg && S.cfg.search;
  const nP = Math.max(2, Math.min(4, Number(s.numPlayers || 2)));
  const hS = Math.max(5, Math.min(9, Number(s.handSize || 7)));
  const isClassic = isClassicTable(nP, hS);
  const maxMu = Math.max(200, ...groups.map((g) => Number(g.maxMu || 0)));
  let hasUnavailableLadder = false;

  const ladderCards = groups
    .map((group) => {
      const groupIsRandom = Boolean(
        !group.search && group.raw && isRandomSpec(group.raw.spec)
      );
      const rawPlayable = Boolean(group.raw && isSpecPlayable(group.raw.spec, group.anchor));
      const searchPlayable = Boolean(group.search && isSpecPlayable(group.search.spec, group.anchor));
      const groupIsUniv = Boolean(
        groupIsRandom || (group.raw && isUniversalOpponent(group.raw))
      );
      const tableBlocked = !isClassic && !groupIsUniv;
      const unavailable = (!groupIsRandom && !rawPlayable && !searchPlayable) || tableBlocked;
      if (!groupIsRandom && !rawPlayable && !searchPlayable) hasUnavailableLadder = true;
      const primaryId = (group.raw && group.raw.id) || (group.search && group.search.id) || group.id;
      const selected =
        !s.customSpec &&
        ((group.raw && s.opponent === group.raw.id) ||
          (group.search && s.opponent === group.search.id));
      const ratingText = groupIsRandom ? "基准" : `评分 ${round2(group.maxMu)}`;
      const warnText = tableBlocked
        ? `仅支持 2×7`
        : unavailable
          ? "需要安装运行环境"
          : "";
      const pct = Math.max(6, Math.min(100, Math.round((100 * Math.max(0, group.maxMu)) / maxMu)));
      const isTop = group.maxMu >= 260;
      return (
        `<button class="opp-card ${isTop ? "featured" : ""} ${selected ? "selected" : ""}" data-opp="${esc(primaryId)}" title="${esc(group.label || group.id)}" ${unavailable ? "disabled" : ""}>` +
        `<div class="opp-card-head">` +
        `<span class="id">${esc(group.label || group.id)}</span>` +
        `<span class="opp-mu">${ratingText}</span>` +
        `</div>` +
        (warnText ? `<div class="tag">${warnText}</div>` : "") +
        `<div class="mu-bar"><i style="width:${pct}%"></i></div>` +
        `</button>`
      );
    })
    .join("");

  const activeGroup = selectedModelGroup();
  const isAnchorSelected = !s.customSpec && Boolean(activeGroup && activeGroup.raw && isRandomSpec(activeGroup.raw.spec));
  const canSearch = Boolean(search && isClassic && !isAnchorSelected && isSelectedSearchable());
  const currentSelectionLabel = s.customSpec
    ? (s.customLabel || s.customSpec)
    : (activeGroup ? (activeGroup.label || activeGroup.id) : oppLabel(s.opponent));
  const seatButtons = [`<button data-seat="-1" class="${s.seat === -1 ? "on" : ""}">随机</button>`]
    .concat(
      Array.from({ length: nP }, (_, i) =>
        `<button data-seat="${i}" class="${s.seat === i ? "on" : ""}">${i} 号位</button>`
      )
    )
    .join("");

  const nButtons = [2, 3, 4]
    .map((n) => `<button data-set-n="${n}" class="${nP === n ? "on" : ""}">${n} 人</button>`)
    .join("");
  const hButtons = [5, 6, 7, 8, 9]
    .map((h) => `<button data-set-h="${h}" class="${hS === h ? "on" : ""}">${h} 张</button>`)
    .join("");

  const freeAdvBody =
    `<div class="field"><label>AI 局势提示</label>` +
    `<div class="seg">` +
    `<button data-estimate="0" class="${s.estimate ? "" : "on"}">关闭</button>` +
    `<button data-estimate="1" class="${s.estimate ? "on" : ""}">开启</button>` +
    `</div><small>对局右侧显示预估得分与胜率参考。</small></div>` +
    `<div class="field"><label>发牌种子（可选）</label>` +
    `<input type="text" id="seed-input" value="${esc(s.seed)}" placeholder="留空则随机，如 42"></div>` +
    (canSearch
      ? `<div class="field"><label>搜索增强（仅 2×7）</label>` +
        `<div class="seg">` +
        `<button data-use-search="0" class="${s.useSearch ? "" : "on"}">关闭</button>` +
        `<button data-use-search="1" class="${s.useSearch ? "on" : ""}">开启</button>` +
        `</div></div>` +
        (s.useSearch ? searchControls(search) : "")
      : "");

  return (
    `<div class="screen"><div class="wrap">` +
    topNav("自由对战", true) +
    `<div class="setup-grid">` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>选择对手</span><span class="badge">${groups.length} 档难度</span></div>` +
    `<div class="opp-grid">${ladderCards}</div>` +
    (hasUnavailableLadder ? `<div class="hint-note bad">部分模型需要 PyTorch 运行时，或使用导出的 <code>.npz</code> 模型。</div>` : "") +
    `</div>` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>对局设置</span><span class="badge gold">${esc(currentSelectionLabel)}</span></div>` +
    `<div class="field"><label>玩家人数</label><div class="seg">${nButtons}</div></div>` +
    `<div class="field"><label>每人手牌</label><div class="seg">${hButtons}</div></div>` +
    `<div class="field"><label>你的座位</label><div class="seg seg-wrap">${seatButtons}</div></div>` +
    `<button class="btn lg primary btn-block" data-nav="start_free" ${S.busy ? "disabled" : ""} style="margin-top:18px">开始对局</button>` +
    advToggleHTML("free", "高级选项", freeAdvBody) +
    `</div>` +
    `</div>` +
    `</div></div>`
  );
}

function renderPlaceSetup() {
  const s = S.setup;
  const prior = S.cfg && S.cfg.prior;
  const prof = S.profile;
  const cr = prof && prof.current_rank;
  const rankPresets = (S.cfg && S.cfg.ranking_presets) || [
    { id: "quick", label: "快速 4 局", games: 4, desc: "最快锁定段位" },
    { id: "standard", label: "标准 6 局", games: 6, desc: "速度与精度平衡" },
    { id: "deep", label: "深度 10 局", games: 10, desc: "定位更准确" },
  ];
  const presetBtns = rankPresets
    .map(
      (p) =>
        `<button data-rank-preset="${esc(p.id)}" data-rank-games="${p.games}" class="${s.rankPreset === p.id ? "on" : ""}">${esc(p.label)}</button>`
    )
    .join("");

  const rankAdvBody =
    `<div class="field"><label>轨迹先验</label>` +
    `<div class="seg">` +
    `<button data-prior="1" class="${s.usePrior ? "on" : ""}" ${prior ? "" : "disabled"}>开启（推荐）</button>` +
    `<button data-prior="0" class="${s.usePrior ? "" : "on"}">仅看得分</button>` +
    `</div></div>` +
    `<div class="field"><label>随机种子（可选）</label>` +
    `<input type="text" id="seed-input" value="${esc(s.seed)}" placeholder="留空则随机"></div>`;

  const tier = (cr && cr.tier) || {};
  return (
    `<div class="screen"><div class="wrap wrap-narrow">` +
    topNav("排位赛", true) +
    `<div class="setup-card">` +
    (cr
      ? `<div class="rank-inline-status">` +
        `<div class="tier-crest">${esc(tier.icon || "🏅")}</div>` +
        `<div style="flex:1;min-width:0">` +
        `<div class="career-title"><span style="color:${esc(tier.color || "#ffe28a")}">${esc(tier.label || "已定级")}</span>` +
        `<span class="badge gold">排位分 ${fmt(cr.mu)} ± ${fmt(cr.ci_half_width)}</span></div>` +
        `<div class="career-meta">已打 ${cr.games_played || 0} 局 · 可直接从当前段位继续冲分</div>` +
        `</div></div>` +
        `<div class="field"><div class="seg">` +
        `<button data-rank-continue="1" class="${s.rankContinue ? "on" : ""}">继续冲分</button>` +
        `<button data-rank-continue="0" class="${s.rankContinue ? "" : "on"}">重新定级</button>` +
        `</div></div>`
      : `<div class="section-label"><span>开始定级</span><span class="badge sky">自动匹配对手</span></div>`) +
    `<div class="field"><label>排位局数</label><div class="seg seg-wrap">${presetBtns}</div>` +
    `<small>系统会根据你的胜负与分差自动匹配对手，结束后可随时保存成绩或继续冲分。</small></div>` +
    `<button class="btn lg primary btn-block" data-nav="start_ranking" ${S.busy ? "disabled" : ""} style="margin-top:18px">` +
    `${s.rankContinue && cr ? "继续排位" : "开始排位"}</button>` +
    advToggleHTML("rank", "高级选项", rankAdvBody) +
    `</div>` +
    `</div></div>`
  );
}

/* -- screens: results -------------------------------------------------------- */

function renderResult() {
  const snap = S.snap || {};
  const result = snap.result || {};
  const aborted = snap.phase === "aborted";
  const scores = snap.scores || [];
  const nP = Number(snap.num_players || scores.length || 2);
  const hS = Number(snap.hand_size || 7);
  const humanWon = !aborted && result.winner === snap.human_seat;
  const oppWon = !aborted && result.winner != null && result.winner !== snap.human_seat;
  const opp = snap.opponent || {};
  const rankedSeats = scores
    .map((score, seat) => ({ seat, score: Number(score) }))
    .sort((a, b) => b.score - a.score);
  const scoreHTML = nP > 2
    ? rankedSeats
        .map(
          (item, idx) =>
            `<div class="score-row-item ${item.seat === snap.human_seat ? "is-me" : ""}">` +
            `<span class="score-rank">第 ${idx + 1} 名</span>` +
            `<div>${esc(snap.names[item.seat] || "座位" + item.seat)} <b>${item.score}</b></div></div>`
        )
        .join("")
    : scores.map((score, seat) => `<div>${esc(snap.names[seat])} <b>${score}</b></div>`).join("");
  const detailsHTML =
    `<dl class="kv">` +
    `<dt>你的座位</dt><dd>${snap.human_seat} 号位</dd>` +
    `<dt>发牌种子</dt><dd>${snap.seed == null ? "—" : snap.seed}</dd>` +
    (snap.search ? `<dt>搜索配置</dt><dd>${esc(searchLabel(snap.search))}</dd>` : "") +
    (result.steps ? `<dt>总步数</dt><dd>${result.steps}</dd>` : "") +
    (result.trace_path || snap.trace_path ? `<dt>回放文件</dt><dd><code>${esc(result.trace_path || snap.trace_path)}</code></dd>` : "") +
    `</dl>`;
  return (
    `<div class="screen"><div class="wrap wrap-narrow">` +
    topNav("对局结算", true) +
    `<div class="result-card">` +
    `<div class="big-outcome ${humanWon ? "win" : oppWon ? "loss" : ""}">${aborted ? "本局已中止" : esc(result.outcome || "对局结束")}</div>` +
    `<div class="scores" style="flex-wrap:wrap">${scoreHTML}</div>` +
    `<p class="result-meta">${nP} 人 · ${hS} 张 · 对手 ${esc(oppLabel(opp))}</p>` +
    unlockBannerHTML(result.newly_unlocked || snap.newly_unlocked) +
    `<div class="actions">` +
    `<button class="btn lg primary" data-nav="rematch">再来一局</button>` +
    `<button class="btn lg" data-nav="free_setup">换对手 / 规则</button>` +
    `<button class="btn lg ghost" data-nav="home">返回首页</button>` +
    `</div>` +
    advToggleHTML("resultDetails", "对局详情", detailsHTML) +
    `</div></div></div>`
  );
}

function renderRankingRound() {
  const snap = S.snap || {};
  const rk = snap.ranking || {};
  const records = rk.records || [];
  const last = records[records.length - 1] || {};
  const est = rk.estimate || {};
  const tier = est.tier || {};
  const label = last.result === "win" ? "你赢了" : last.result === "loss" ? "你输了" : "平局";
  const rows = records
    .map(
      (r) =>
        `<tr><td>#${r.index + 1}</td><td>${esc(oppLabel(r.opponent_id))}</td>` +
        `<td>${r.scores[r.seat]}:${r.scores[1 - r.seat]}</td>` +
        `<td>${r.result === "win" ? "胜" : r.result === "loss" ? "负" : "平"}</td>` +
        `<td>${fmt(r.mu_before)} → <b>${fmt(r.mu_after)}</b> ${formatDeltaBadge(r.delta_mu)}</td></tr>`
    )
    .join("");
  return (
    `<div class="screen"><div class="wrap"><div class="result-card">` +
    `<div class="big-outcome ${last.result === "win" ? "win" : last.result === "loss" ? "loss" : ""}">第 ${(last.index || 0) + 1}/${rk.games_total} 局 · ${label} ${formatDeltaBadge(last.delta_mu)}</div>` +
    `<div class="scores"><div>你 <b>${(last.scores || [])[last.seat]}</b></div><div>${esc(oppLabel(last.opponent_id))} <b>${(last.scores || [])[1 - last.seat]}</b></div></div>` +
    unlockBannerHTML(snap.newly_unlocked) +
    `<div class="rank-hero">` +
    `<div class="tier-crest">${esc(tier.icon || "🏅")}</div>` +
    `<div class="rank-hero-copy">` +
    `<div class="rank-tier-name" style="color:${esc(tier.color || "#ffe28a")}">${esc(tier.label || "定级中")}</div>` +
    `<div class="career-meta">排位分 <b>${fmt(est.mu)} ± ${fmt(est.ci_half_width)}</b> · 本局变动 ${fmtSigned(last.delta_mu, 1)}</div>` +
    `<div class="bar" style="width:240px;max-width:65vw"><i style="width:${Number(tier.progress_pct || 0)}%"></i></div>` +
    `</div></div>` +
    `<table class="games"><thead><tr><th>局</th><th>对手</th><th>比分</th><th>结果</th><th>分数变化</th></tr></thead><tbody>${rows}</tbody></table>` +
    `<div class="actions">` +
    `<button class="btn lg primary" data-nav="continue">继续下一局</button>` +
    `<button class="btn lg" data-nav="quit">保存当前成绩并结束</button>` +
    `</div>` +
    `</div></div></div>`
  );
}

function renderRound() {
  return renderRankingRound();
}

function renderError() {
  const snap = S.snap || {};
  return (
    `<div class="screen"><div class="wrap"><div class="result-card">` +
    `<div class="big-outcome loss">出错了</div>` +
    `<p>${esc(snap.error || "未知错误")}</p>` +
    `<div class="actions"><button class="btn lg primary" data-nav="home">返回首页</button></div>` +
    `</div></div></div>`
  );
}

/* -- root render ------------------------------------------------------------- */

function renderRankingSummary() {
  const snap = S.snap || {};
  const rk = snap.ranking || {};
  const report = rk.report;
  if (!report) {
    return (
      `<div class="screen"><div class="wrap"><div class="result-card">` +
      `<div class="big-outcome">未完成任何一局</div>` +
      `<div class="actions"><button class="btn lg primary" data-nav="place_setup">重新开始</button>` +
      `<button class="btn lg ghost" data-nav="home">返回首页</button></div></div></div></div>`
    );
  }
  const h = report.human || {};
  const tier = report.tier || {};
  const nearest = report.nearest_level || {};
  const peakMu = S.profile && S.profile.peak_mu;
  const saved = Boolean(S.rankSavedId && S.rankSavedId === (report.session && report.session.id));
  const rows = (report.records || [])
    .map(
      (r) =>
        `<tr><td>#${r.index + 1}</td><td>${esc(oppLabel(r.opponent_id))}</td>` +
        `<td>${r.scores[r.seat]}:${r.scores[1 - r.seat]}</td>` +
        `<td>${r.result === "win" ? "胜" : r.result === "loss" ? "负" : "平"}</td>` +
        `<td>${fmt(r.mu_before)} → <b>${fmt(r.mu_after)}</b> ${formatDeltaBadge(r.delta_mu)}</td></tr>`
    )
    .join("");
  return (
    `<div class="screen"><div class="wrap">` +
    topNav("排位定级报告", true) +
    `<div class="result-card">` +
    `<div class="rank-hero">` +
    `<div class="tier-crest lg">${esc(tier.icon || "🏅")}</div>` +
    `<div class="rank-hero-copy">` +
    `<div class="rank-tier-name" style="color:${esc(tier.color || "#ffe28a")}">${esc(tier.label || "已定级")}</div>` +
    `<div class="ci-big">${fmt(h.mu)} ± ${fmt(h.ci_half_width)} <small>（95% CI · 本轮 ${h.n} 局）</small></div>` +
    `<div class="modebar" style="padding:4px 0">` +
    `<span class="badge gold">战绩 ${h.wins || 0}胜 ${h.losses || 0}负 ${h.draws || 0}平</span>` +
    formatDeltaBadge(h.net_delta) +
    `<span class="badge">最近档 ${esc(oppLabel(nearest.id) || "—")} (${fmt(nearest.mu)})</span>` +
    (peakMu != null ? `<span class="badge sky">历史峰值 μ ${fmt(peakMu)}</span>` : "") +
    `</div></div></div>` +
    unlockBannerHTML(snap.newly_unlocked) +
    `<table class="games"><thead><tr><th>局</th><th>对手</th><th>比分</th><th>结果</th><th>分数轨迹</th></tr></thead><tbody>${rows}</tbody></table>` +
    `<div class="actions">` +
    `<button class="btn lg primary" data-nav="extend-ranking" ${S.busy ? "disabled" : ""}>继续排位 (+2 局)</button>` +
    `<button class="btn lg" data-nav="save-rank" ${saved || S.busy ? "disabled" : ""}>${saved ? "✓ 已保存到档案" : "保存本次成绩"}</button>` +
    `<button class="btn lg" data-nav="career">荣誉殿堂</button>` +
    `<button class="btn lg ghost" data-nav="place_setup">重新定级</button>` +
    `<button class="btn lg ghost" data-nav="home">返回首页</button>` +
    `</div>` +
    `</div></div></div>`
  );
}

function renderAccountScreen() {
  const st = S.accountState || { active_account: null, current: null, accounts: [] };
  const accounts = st.accounts || [];
  const active = st.current;
  const ui = S.accountUI;
  const prof = S.profile || {};
  const guestStats = prof.stats || {};
  const guestHasData =
    !st.active_account &&
    (Boolean(prof.current_rank) || Number(guestStats.games_played || 0) > 0 || (prof.saved_scores || []).length > 0);

  const listHTML = accounts.length
    ? accounts
        .map((a) => {
          const isMe = Boolean(a.active);
          const cr = a.current_rank;
          const tier = (cr && cr.tier) || { icon: "🎯", label: "未定级", color: "#ffe28a" };
          const wr = a.games_played ? Math.round((100 * (a.wins || 0)) / a.games_played) : 0;
          const needsPwPrompt = !isMe && a.has_password && ui.loginTarget === a.username;
          return (
            `<div class="account-card ${isMe ? "active" : ""}">` +
            `<div class="account-card-main">` +
            `<div class="tier-crest">${esc(tier.icon || "🎯")}</div>` +
            `<div style="flex:1;min-width:0">` +
            `<div class="career-title">${esc(a.username)} ` +
            (isMe ? `<span class="badge green">当前</span> ` : "") +
            (a.has_password ? `<span class="badge gold">🔒</span>` : "") +
            `</div>` +
            `<div class="career-meta">` +
            `${cr ? esc(tier.label) : "未定级"} · ${a.games_played || 0} 局 (${wr}% 胜) · 成就 ${a.achievements_count || 0}/10` +
            `</div>` +
            `</div>` +
            `<div class="account-card-actions">` +
            (isMe
              ? `<button class="btn sm ghost" data-nav="account-logout">切回游客</button>`
              : `<button class="btn sm primary" data-account-pick="${esc(a.username)}" data-account-has-pw="${a.has_password ? "1" : "0"}">登录</button>`) +
            `</div>` +
            `</div>` +
            (needsPwPrompt
              ? `<div class="account-inline-pw">` +
                `<input type="password" id="acct-inline-pw" value="${esc(ui.loginPassword)}" placeholder="输入密码">` +
                `<button class="btn sm primary" data-nav="account-confirm-login">确认</button>` +
                `<button class="btn sm ghost" data-nav="account-cancel-login">取消</button>` +
                `</div>`
              : "") +
            `</div>`
          );
        })
        .join("")
    : `<div class="empty-note">还没有本地账号，在右侧创建一个即可独立保存进度。</div>`;

  const securityBody = active
    ? (active.has_password
        ? `<div class="field"><label>当前密码</label><input type="password" id="acct-cur-pw" value="${esc(ui.curPassword)}" placeholder="输入当前密码"></div>`
        : "") +
      `<div class="field"><label>新密码（留空则免密）</label>` +
      `<input type="password" id="acct-new-pw" value="${esc(ui.newPassword)}" placeholder="留空 = 取消密码"></div>` +
      `<div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:12px">` +
      `<button class="btn sm primary" data-nav="account-set-password">更新密码</button>` +
      `<button class="btn sm danger" data-nav="account-delete-current">删除账号</button>` +
      `</div>`
    : "";

  return (
    `<div class="screen"><div class="wrap">` +
    topNav("本地账号", true) +
    `<div class="setup-grid even">` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>已保存账号（${accounts.length}）</span>` +
    `<span class="badge">${st.active_account ? `@${esc(st.active_account)}` : "游客模式"}</span></div>` +
    `<div class="account-list">${listHTML}</div>` +
    `</div>` +
    `<div class="setup-card">` +
    `<div class="field"><div class="seg seg-full">` +
    `<button data-account-tab="register" class="${ui.tab === "register" ? "on" : ""}">创建账号</button>` +
    `<button data-account-tab="login" class="${ui.tab === "login" ? "on" : ""}">登录账号</button>` +
    `</div></div>` +
    `<div class="field"><label>用户名</label>` +
    `<input type="text" id="acct-username" maxlength="24" value="${esc(ui.username)}" placeholder="例如：小七"></div>` +
    `<div class="field"><label>密码（可选）</label>` +
    `<input type="password" id="acct-password" maxlength="128" value="${esc(ui.password)}" placeholder="${ui.tab === "register" ? "留空则免密登录" : "未设密码可留空"}"></div>` +
    (ui.tab === "register" && guestHasData
      ? `<label class="acct-check"><input type="checkbox" id="acct-import-guest" ${ui.importGuest ? "checked" : ""}> 导入当前游客的进度与成就</label>`
      : "") +
    `<button class="btn lg primary btn-block" data-nav="account-submit" ${S.busy ? "disabled" : ""} style="margin-top:16px">${ui.tab === "login" ? "登录" : "创建并登录"}</button>` +
    (active ? advToggleHTML("acct", `账号安全与管理 (@${active.username})`, securityBody) : "") +
    `</div>` +
    `</div></div></div>`
  );
}

function renderCareer() {
  const prof = S.profile || {};
  const stats = prof.stats || {};
  const cr = prof.current_rank;
  const tier = (cr && cr.tier) || { icon: "🎯", label: "尚未定级", color: "#ffe28a" };
  const catalog = prof.achievement_catalog || [];
  const unlockedMap = prof.achievements || {};
  const savedScores = prof.saved_scores || [];
  const recentTraces = prof.recent_traces || [];
  const byTable = stats.by_table || {};
  const byOpp = stats.by_opponent || {};
  const activeUser = S.accountState && S.accountState.active_account;
  const winRate = stats.games_played ? Math.round((100 * (stats.wins || 0)) / stats.games_played) : 0;
  const tab = S.careerTab || "achievements";

  const achHTML = catalog
    .map((a) => {
      const done = Boolean(unlockedMap[a.id]);
      return (
        `<div class="ach-card ${done ? "unlocked" : ""}">` +
        `<div class="ach-icon">${esc(a.icon)}</div>` +
        `<div><div class="ach-title">${esc(a.title)} ${done ? "✓" : ""}</div>` +
        `<div class="ach-desc">${esc(a.desc)}</div></div>` +
        `</div>`
      );
    })
    .join("");

  const savedRows = savedScores.length
    ? savedScores
        .map(
          (item) =>
            `<tr><td>${esc(item.saved_at || "")}</td>` +
            `<td>${esc((item.tier && item.tier.icon) || "🏅")} ${esc(item.label || "")}</td>` +
            `<td><b>${fmt(item.mu)}</b> ± ${fmt(item.ci_half_width)}</td>` +
            `<td>${item.games_played || 0} 局 (${item.wins || 0}胜 ${item.losses || 0}负)</td>` +
            `<td><button class="btn sm" data-continue-saved-mu="${esc(item.mu)}" data-continue-saved-sd="${esc(item.sigma || 30)}">继续排位</button></td></tr>`
        )
        .join("")
    : `<tr><td colspan="5" class="muted-cell">尚未保存排位成绩；完成排位后点击「保存本次成绩」即可记录。</td></tr>`;

  const tableKeys = Object.keys(byTable).sort();
  const tableRows = tableKeys.length
    ? tableKeys
        .map((tk) => {
          const r = byTable[tk] || {};
          const g = Number(r.games || 0);
          const wr = g ? Math.round((100 * Number(r.wins || 0)) / g) : 0;
          const avg = g ? (Number(r.total_score || 0) / g).toFixed(1) : "—";
          return `<tr><td><b>${esc(tk)}</b></td><td>${g}</td><td>${r.wins || 0}/${r.losses || 0}/${r.draws || 0}</td><td>${wr}%</td><td>${avg}</td></tr>`;
        })
        .join("")
    : `<tr><td colspan="5" class="muted-cell">暂无牌桌统计</td></tr>`;

  const oppKeys = Object.keys(byOpp).sort((a, b) => Number((byOpp[b] || {}).games || 0) - Number((byOpp[a] || {}).games || 0));
  const oppRows = oppKeys.length
    ? oppKeys
        .map((ok) => {
          const r = byOpp[ok] || {};
          const g = Number(r.games || 0);
          const wr = g ? Math.round((100 * Number(r.wins || 0)) / g) : 0;
          return `<tr><td><b>${esc(r.label || oppLabel(ok))}</b></td><td>${g}</td><td>${r.wins || 0}/${r.losses || 0}/${r.draws || 0}</td><td>${wr}%</td></tr>`;
        })
        .join("")
    : `<tr><td colspan="4" class="muted-cell">暂无对手统计</td></tr>`;

  const traceRows = recentTraces.length
    ? recentTraces
        .slice(0, 20)
        .map((tr) => {
          const resZh = tr.result === "win" ? "胜" : tr.result === "loss" ? "负" : "平";
          const resCls = tr.result === "win" ? "w" : tr.result === "loss" ? "l" : "d";
          const modeZh = tr.mode === "ranking" || tr.mode === "placement" ? "排位" : "自由";
          const scoreStr = tr.opp_score != null ? `${tr.human_score}:${tr.opp_score}` : `${tr.human_score}分`;
          const tip = `步数 ${tr.steps || 0}${tr.trace_path ? ` · ${tr.trace_path}` : ""}`;
          return (
            `<tr title="${esc(tip)}"><td>${esc((tr.played_at || "").replace("T", " "))}</td>` +
            `<td><span class="badge">${modeZh}</span></td>` +
            `<td>${esc(tr.table || "2x7")}</td>` +
            `<td>${esc(tr.opponent_label || oppLabel(tr.opponent_id))}</td>` +
            `<td>${scoreStr}</td>` +
            `<td class="${resCls}"><b>${resZh}</b></td></tr>`
          );
        })
        .join("")
    : `<tr><td colspan="6" class="muted-cell">暂无对局记录</td></tr>`;

  let tabBody = "";
  if (tab === "ranks") {
    tabBody =
      `<div class="setup-card">` +
      `<div class="table-scroll"><table class="games"><thead><tr><th>保存时间</th><th>段位</th><th>排位分</th><th>局数</th><th>操作</th></tr></thead><tbody>${savedRows}</tbody></table></div>` +
      advToggleHTML(
        "careerReset",
        "管理档案",
        `<button class="btn sm danger" data-nav="reset-profile">清空当前档案</button>`
      ) +
      `</div>`;
  } else if (tab === "stats") {
    tabBody =
      `<div class="setup-card">` +
      `<div class="stats-split">` +
      `<div><table class="games"><thead><tr><th>牌桌</th><th>局数</th><th>胜/负/平</th><th>胜率</th><th>均分</th></tr></thead><tbody>${tableRows}</tbody></table></div>` +
      `<div><table class="games"><thead><tr><th>对手</th><th>局数</th><th>胜/负/平</th><th>胜率</th></tr></thead><tbody>${oppRows}</tbody></table></div>` +
      `</div>` +
      `<div class="table-scroll" style="margin-top:14px"><table class="games"><thead><tr><th>时间</th><th>模式</th><th>牌桌</th><th>对手</th><th>比分</th><th>结果</th></tr></thead><tbody>${traceRows}</tbody></table></div>` +
      `</div>`;
  } else {
    tabBody =
      `<div class="setup-card">` +
      `<div class="ach-grid">${achHTML}</div>` +
      `</div>`;
  }

  return (
    `<div class="screen"><div class="wrap">` +
    topNav("荣誉殿堂", true) +
    `<div class="setup-card" style="margin-bottom:16px">` +
    `<div class="rank-hero">` +
    `<div class="tier-crest lg">${esc(tier.icon || "🎯")}</div>` +
    `<div class="rank-hero-copy" style="flex:1;min-width:200px">` +
    `<div class="rank-tier-name" style="color:${esc(tier.color || "#ffe28a")}">${esc(prof.player_name || "牌桌挑战者")} · ${esc(tier.label)} ` +
    (activeUser ? `<span class="badge sky">@${esc(activeUser)}</span>` : `<span class="badge">游客</span>`) +
    `</div>` +
    `<div class="career-meta">${cr ? `排位分 ${fmt(cr.mu)} ± ${fmt(cr.ci_half_width)} · 已打 ${cr.games_played || 0} 局` : "完成排位即可解锁段位徽章"}</div>` +
    (S.editingName
      ? `<div class="name-row">` +
        `<input type="text" id="player-name-input" maxlength="24" value="${esc(S.setup.playerNameDraft || prof.player_name || "")}" placeholder="输入你的昵称">` +
        `<button class="btn sm primary" data-nav="save-player-name">保存</button>` +
        `<button class="btn sm ghost" data-nav="toggle-edit-name">取消</button>` +
        `</div>`
      : `<div class="name-row">` +
        (cr ? `<button class="btn sm primary" data-nav="continue_career">继续排位</button>` : `<button class="btn sm primary" data-nav="place_setup">开始定级</button>`) +
        `<button class="btn sm" data-nav="toggle-edit-name">改名</button>` +
        `<button class="btn sm ghost" data-nav="account">${activeUser ? "管理账号" : "创建账号"}</button>` +
        `</div>`) +
    `</div></div>` +
    `<div class="career-stats-grid">` +
    `<div class="career-stat-box"><b>${stats.games_played || 0}</b><span>总对局</span></div>` +
    `<div class="career-stat-box"><b>${winRate}%</b><span>胜率</span></div>` +
    `<div class="career-stat-box"><b>${stats.best_streak || 0}</b><span>最高连胜</span></div>` +
    `<div class="career-stat-box"><b>${prof.peak_mu != null ? fmt(prof.peak_mu) : "—"}</b><span>排位峰值</span></div>` +
    `</div>` +
    `</div>` +
    `<div class="tab-bar" role="tablist">` +
    `<button class="tab-btn ${tab === "achievements" ? "on" : ""}" data-career-tab="achievements">成就徽章 (${Object.keys(unlockedMap).length}/${catalog.length})</button>` +
    `<button class="tab-btn ${tab === "ranks" ? "on" : ""}" data-career-tab="ranks">排位存档 (${savedScores.length})</button>` +
    `<button class="tab-btn ${tab === "stats" ? "on" : ""}" data-career-tab="stats">对局统计</button>` +
    `</div>` +
    tabBody +
    `</div></div>`
  );
}

function screenHTML() {
  const snap = S.snap;
  switch (S.screen) {
    case "free_setup": return renderFreeSetup();
    case "place_setup": return renderPlaceSetup();
    case "career": return renderCareer();
    case "account": return renderAccountScreen();
    case "game": return renderTable(snap);
    case "result": return renderResult();
    case "round": return renderRound();
    case "ranking_summary": return renderRankingSummary();
    case "error": return renderError();
    default: return renderHome();
  }
}

function render() {
  const app = $("#app");
  app.innerHTML =
    screenHTML() +
    renderRulesModal() +
    (S.busy ? `<div class="busy"><div class="busy-pill"><span class="spinner"></span>对手思考中…</div></div>` : "");
  applyHighlight();
}

function applyHighlight() {
  const snap = S.snap;
  if (!snap || !snap.your_hand) return;
  const sel = new Set(S.selected || []);
  const labels = new Set(highlightLabels(snap));
  document.querySelectorAll("#app .hand .card").forEach((el) => {
    const lbl = el.dataset.label;
    el.classList.toggle("hl", labels.has(lbl) && !sel.has(lbl));
  });
}

/* -- actions ----------------------------------------------------------------- */

function apply(snap) {
  if (!snap) return;
  S.snap = snap;
  if (snap.profile) saveLocalProfile(snap.profile);
  S.pendingSuit = null;
  S.hoverAction = null;
  S.selected = [];
  S.actionFilter = "all";
  const phase = snap.phase;
  if (phase === "human") S.screen = "game";
  else if (phase === "game_over" || phase === "aborted") S.screen = "result";
  else if (phase === "round_over") S.screen = "round";
  else if (phase === "session_over") S.screen = "ranking_summary";
  else if (phase === "error") S.screen = "error";
  else S.screen = "home";
}

function chooseAction(actionId) {
  const snap = S.snap;
  if (!snap || snap.phase !== "human" || S.busy) return;
  const action = actionFor(snap, actionId);
  if (!action) return;
  if (action.kind_key === "pass" || action.suits.length <= 1) {
    playAction(action.action_id, null);
    return;
  }
  S.pendingSuit = { actionId: action.action_id };
  S.selected = [];
  render();
}

async function playAction(actionId, suit) {
  if (S.busy) return;
  S.busy = true;
  S.pendingSuit = null;
  S.selected = [];
  render();
  try {
    apply(await api("/api/action", { action_id: actionId, suit }));
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

async function startFree() {
  const s = S.setup;
  const seed = s.seed === "" ? null : s.seed;
  const nP = Number(s.numPlayers || 2);
  const hS = Math.min(maxHandForPlayers(nP), Math.max(5, Number(s.handSize || 7)));
  const isClassic = isClassicTable(nP, hS);
  const activeGroup = selectedModelGroup();
  const canSearch = Boolean(
    isClassic && S.cfg && S.cfg.search && !(activeGroup && activeGroup.anchor) && isSelectedSearchable()
  );
  const useSearch = Boolean(canSearch && s.useSearch);
  // When playing a unified manifest model, pick the matching raw or search subject id.
  let opponentId = s.opponent;
  if (!s.customSpec && activeGroup) {
    opponentId = useSearch
      ? (activeGroup.search ? activeGroup.search.id : activeGroup.raw.id)
      : (activeGroup.raw ? activeGroup.raw.id : activeGroup.search.id);
  }
  S.busy = true;
  render();
  try {
    const payload = {
      mode: "free",
      opponent_id: opponentId,
      num_players: nP,
      hand_size: hS,
      seat: s.seat,
      seed,
      estimate: Boolean(s.estimate),
    };
    if (s.customSpec) {
      payload.custom_spec = s.customSpec;
      if (s.customLabel) payload.custom_label = s.customLabel;
    }
    if (isClassic && S.cfg && S.cfg.search) {
      payload.use_search = useSearch;
      if (useSearch && s.search) payload.search = s.search;
    } else if (!isClassic) {
      payload.use_search = false;
    }
    apply(await api("/api/start", payload));
    S.lastStart = {
      mode: "free",
      opponent_id: opponentId,
      customSpec: s.customSpec,
      customLabel: s.customLabel,
      numPlayers: nP,
      handSize: hS,
      seat: s.seat,
      seed,
      estimate: s.estimate,
      useSearch,
      search: s.search,
    };
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

async function startRanking(overrideContinue) {
  const s = S.setup;
  S.busy = true;
  S.rankSavedId = null;
  render();
  try {
    const seed = s.seed === "" ? null : s.seed;
    const payload = {
      mode: "ranking",
      preset: s.rankPreset || "quick",
      games: s.rankGames || 4,
      use_prior: s.usePrior,
      continue_career: Boolean(
        overrideContinue === true ? true : overrideContinue === false ? false : s.rankContinue
      ),
      seed,
    };
    if (overrideContinue && typeof overrideContinue === "object") {
      payload.continue_career = true;
      payload.continue_mu = Number(overrideContinue.mu);
      payload.continue_sigma = Number(overrideContinue.sigma || 30);
    }
    apply(await api("/api/start", payload));
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

async function extendRanking(extraGames) {
  S.busy = true;
  S.rankSavedId = null;
  render();
  try {
    apply(await api("/api/ranking/extend", { extra_games: extraGames || 2 }));
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

async function saveRankScore() {
  S.busy = true;
  render();
  try {
    const prof = await api("/api/profile/save", { action: "save_rank" });
    saveLocalProfile(prof);
    const rep = (S.snap && S.snap.ranking && S.snap.ranking.report) || null;
    if (rep && rep.session && rep.session.id) S.rankSavedId = rep.session.id;
    toast("排位成绩已永久保存到本地档案！", true);
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

async function savePlayerName() {
  const name = (S.setup.playerNameDraft || "").trim();
  try {
    const prof = await api("/api/profile/save", { action: "set_name", player_name: name });
    saveLocalProfile(prof);
    S.editingName = false;
    toast(`已保存昵称：${prof.player_name}`, true);
    render();
  } catch (error) {
    toast(error.message);
  }
}

async function accountSubmit() {
  const ui = S.accountUI;
  const endpoint = ui.tab === "login" ? "/api/account/login" : "/api/account/register";
  const payload = { username: (ui.username || "").trim(), password: ui.password || "" };
  if (ui.tab === "register") payload.import_guest = Boolean(ui.importGuest);
  S.busy = true;
  render();
  try {
    const res = await api(endpoint, payload);
    applyAccountPayload(res);
    ui.password = "";
    ui.loginPassword = "";
    ui.loginTarget = null;
    toast(ui.tab === "login" ? `欢迎回来，${S.accountState.active_account}！` : `已创建并登录：${S.accountState.active_account}`, true);
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

async function accountLoginDirect(username, password) {
  S.busy = true;
  render();
  try {
    const res = await api("/api/account/login", { username, password: password || "" });
    applyAccountPayload(res);
    S.accountUI.loginTarget = null;
    S.accountUI.loginPassword = "";
    toast(`已切换至账号：${S.accountState.active_account}`, true);
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

async function accountLogout() {
  S.busy = true;
  render();
  try {
    const res = await api("/api/account/logout", {});
    applyAccountPayload(res);
    toast("已切回游客模式", true);
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

async function accountSetPassword() {
  const ui = S.accountUI;
  S.busy = true;
  render();
  try {
    const res = await api("/api/account/password", {
      current_password: ui.curPassword || "",
      new_password: ui.newPassword || "",
    });
    applyAccountPayload(res);
    ui.curPassword = "";
    ui.newPassword = "";
    toast(res.account_state && res.account_state.current && res.account_state.current.has_password ? "密码已更新！" : "已取消密码保护", true);
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

async function accountDeleteCurrent() {
  const cur = S.accountState && S.accountState.current;
  if (!cur) return;
  const pw = cur.has_password ? (S.accountUI.curPassword || "") : "";
  if (cur.has_password && !pw) {
    toast("请先在「当前密码」输入框填写密码后再删除账号");
    return;
  }
  S.busy = true;
  render();
  try {
    const res = await api("/api/account/delete", { username: cur.username, password: pw });
    applyAccountPayload(res);
    S.accountUI.curPassword = "";
    S.accountUI.newPassword = "";
    toast(`已删除账号：${cur.username}`, true);
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

async function resetProfile() {
  try {
    const prof = await api("/api/profile/reset", {});
    saveLocalProfile(prof);
    S.rankSavedId = null;
    toast("已清空本地档案", true);
    render();
  } catch (error) {
    toast(error.message);
  }
}

function setUniversalTable(nextN, nextH) {
  const n = Math.max(2, Math.min(4, Number(nextN || 2)));
  const h = Math.max(5, Math.min(9, Number(nextH || 7)));
  S.setup.numPlayers = n;
  S.setup.handSize = h;
  if (S.setup.seat >= n) S.setup.seat = -1;
  if (!isClassicTable(n, h)) {
    S.setup.useSearch = false;
  }
}

async function quickPlay() {
  const top = bestManifestOpponent();
  if (top) {
    S.setup.customSpec = "";
    S.setup.customLabel = "";
    S.setup.opponent = top.id;
    S.setup.useSearch = Boolean(top.spec && top.spec.startsWith("rolloutt:"));
    S.setup.seed = "";
    applyPinnedSearch(top.id);
    await startFree();
    return;
  }
  S.screen = "free_setup";
  render();
}

async function postControl(path) {
  S.busy = true;
  render();
  try {
    apply(await api(path, {}));
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

/* -- events ------------------------------------------------------------------ */

function bindEvents() {
  const app = $("#app");

  app.addEventListener("dblclick", (event) => {
    const cardEl = event.target.closest("[data-card]");
    if (!cardEl || !cardEl.closest(".hand") || cardEl.closest("[data-play]")) return;
    if (!S.snap || S.snap.phase !== "human" || S.busy) return;
    const label = cardEl.dataset.card;
    const prevSel = S.selected;
    S.selected = [label];
    const match = matchSelection(S.snap);
    if (match) {
      playAction(match.action.action_id, match.suit);
    } else {
      S.selected = prevSel;
      render();
    }
  });

  app.addEventListener("click", (event) => {
    if (event.target.hasAttribute && event.target.hasAttribute("data-close-modal")) {
      S.showRules = false;
      render();
      return;
    }
    const cardEl = event.target.closest("[data-card]");
    if (cardEl && cardEl.closest(".hand") && !cardEl.closest("[data-play]")) {
      const label = cardEl.dataset.card;
      const index = S.selected.indexOf(label);
      if (index >= 0) S.selected.splice(index, 1);
      else S.selected.push(label);
      S.pendingSuit = null;
      render();
      return;
    }
    const filterEl = event.target.closest("[data-filter]");
    if (filterEl) {
      S.actionFilter = filterEl.dataset.filter;
      render();
      return;
    }
    const playEl = event.target.closest("[data-play]");
    if (playEl) {
      chooseAction(Number(playEl.dataset.play));
      return;
    }
    const suitEl = event.target.closest("[data-suit]");
    if (suitEl && S.pendingSuit) {
      playAction(S.pendingSuit.actionId, Number(suitEl.dataset.suit));
      return;
    }
    if (event.target.closest("[data-cancel-suit]")) {
      S.pendingSuit = null;
      render();
      return;
    }
    const ckptEl = event.target.closest("[data-custom-ckpt]");
    if (ckptEl) {
      S.setup.customSpec = ckptEl.dataset.customCkpt;
      S.setup.customLabel = ckptEl.dataset.customLabel || "";
      S.setup.customInput = S.setup.customSpec.replace(/^ckpt:/, "");
      if (!isSelectedSearchable()) S.setup.useSearch = false;
      render();
      return;
    }
    const oppEl = event.target.closest("[data-opp]");
    if (oppEl) {
      S.setup.customSpec = "";
      S.setup.customLabel = "";
      S.setup.opponent = oppEl.dataset.opp;
      const pickedGroup = selectedModelGroup();
      if (pickedGroup && !pickedGroup.raw && pickedGroup.search) {
        S.setup.useSearch = true;
      } else if (pickedGroup && pickedGroup.raw && !pickedGroup.search) {
        S.setup.useSearch = false;
      }
      if (!isSelectedSearchable()) S.setup.useSearch = false;
      applyPinnedSearch(S.setup.opponent);
      render();
      return;
    }
    const seatEl = event.target.closest("[data-seat]");
    if (seatEl) {
      S.setup.seat = Number(seatEl.dataset.seat);
      render();
      return;
    }
    const useSearchEl = event.target.closest("[data-use-search]");
    if (useSearchEl) {
      S.setup.useSearch = useSearchEl.dataset.useSearch === "1";
      if (S.setup.useSearch && !S.setup.customSpec) applyPinnedSearch(S.setup.opponent);
      render();
      return;
    }
    const estimateEl = event.target.closest("[data-estimate]");
    if (estimateEl) {
      S.setup.estimate = estimateEl.dataset.estimate === "1";
      render();
      return;
    }
    const presetEl = event.target.closest("[data-search-preset]");
    if (presetEl && S.cfg && S.cfg.search) {
      const preset = (S.cfg.search.presets || [])[Number(presetEl.dataset.searchPreset)] || {};
      const current = S.setup.search || {};
      const next = { trunc_ply: preset.trunc_ply, rollout_k: preset.rollout_k };
      if (preset.outcome_blend != null) next.outcome_blend = preset.outcome_blend;
      else if (current.outcome_blend != null) next.outcome_blend = current.outcome_blend;
      S.setup.search = next;
      render();
      return;
    }
    const blendEl = event.target.closest("[data-search-blend]");
    if (blendEl && S.cfg && S.cfg.search) {
      S.setup.search = { ...(S.setup.search || {}), outcome_blend: Number(blendEl.dataset.searchBlend) };
      render();
      return;
    }
    const setNEl = event.target.closest("[data-set-n]");
    if (setNEl) {
      setUniversalTable(Number(setNEl.dataset.setN), S.setup.handSize);
      render();
      return;
    }
    const setHEl = event.target.closest("[data-set-h]");
    if (setHEl) {
      setUniversalTable(S.setup.numPlayers, Number(setHEl.dataset.setH));
      render();
      return;
    }
    const acctTabEl = event.target.closest("[data-account-tab]");
    if (acctTabEl) {
      S.accountUI.tab = acctTabEl.dataset.accountTab;
      render();
      return;
    }
    const acctPickEl = event.target.closest("[data-account-pick]");
    if (acctPickEl) {
      const uname = acctPickEl.dataset.accountPick;
      if (acctPickEl.dataset.accountHasPw === "1") {
        S.accountUI.loginTarget = uname;
        S.accountUI.loginPassword = "";
        render();
      } else {
        accountLoginDirect(uname, "");
      }
      return;
    }
    const rankPresetEl = event.target.closest("[data-rank-preset]");
    if (rankPresetEl) {
      S.setup.rankPreset = rankPresetEl.dataset.rankPreset;
      S.setup.rankGames = Number(rankPresetEl.dataset.rankGames || 4);
      render();
      return;
    }
    const rankContEl = event.target.closest("[data-rank-continue]");
    if (rankContEl) {
      S.setup.rankContinue = rankContEl.dataset.rankContinue === "1";
      render();
      return;
    }
    const contSavedEl = event.target.closest("[data-continue-saved-mu]");
    if (contSavedEl) {
      startRanking({
        mu: Number(contSavedEl.dataset.continueSavedMu),
        sigma: Number(contSavedEl.dataset.continueSavedSd || 30),
      });
      return;
    }
    const priorEl = event.target.closest("[data-prior]");
    if (priorEl) {
      S.setup.usePrior = priorEl.dataset.prior === "1";
      render();
      return;
    }
    const rulesTabEl = event.target.closest("[data-rules-tab]");
    if (rulesTabEl) {
      S.rulesTab = rulesTabEl.dataset.rulesTab;
      render();
      return;
    }
    const careerTabEl = event.target.closest("[data-career-tab]");
    if (careerTabEl) {
      S.careerTab = careerTabEl.dataset.careerTab;
      render();
      return;
    }
    const advEl = event.target.closest("[data-toggle-adv]");
    if (advEl) {
      const k = advEl.dataset.toggleAdv;
      S.advOpen = S.advOpen || {};
      S.advOpen[k] = !S.advOpen[k];
      render();
      return;
    }
    const navEl = event.target.closest("[data-nav]");
    if (navEl) {
      onNav(navEl.dataset.nav);
    }
  });

  app.addEventListener("mouseover", (event) => {
    const playEl = event.target.closest("[data-play]");
    if (!playEl) return;
    const actionId = Number(playEl.dataset.play);
    if (S.hoverAction === actionId) return;
    S.hoverAction = actionId;
    applyHighlight();
  });

  app.addEventListener("mouseout", (event) => {
    const playEl = event.target.closest("[data-play]");
    if (!playEl) return;
    S.hoverAction = null;
    applyHighlight();
  });

  app.addEventListener("input", (event) => {
    if (event.target.id === "seed-input") S.setup.seed = event.target.value;
    if (event.target.id === "custom-ckpt-input") S.setup.customInput = event.target.value;
    if (event.target.id === "player-name-input") S.setup.playerNameDraft = event.target.value;
    if (event.target.id === "acct-username") S.accountUI.username = event.target.value;
    if (event.target.id === "acct-password") S.accountUI.password = event.target.value;
    if (event.target.id === "acct-inline-pw") S.accountUI.loginPassword = event.target.value;
    if (event.target.id === "acct-cur-pw") S.accountUI.curPassword = event.target.value;
    if (event.target.id === "acct-new-pw") S.accountUI.newPassword = event.target.value;
    if (event.target.id === "acct-import-guest") S.accountUI.importGuest = Boolean(event.target.checked);
    if (event.target.id === "univ-n-slider") {
      setUniversalTable(Number(event.target.value), S.setup.handSize);
      render();
    }
    if (event.target.id === "univ-h-slider") {
      setUniversalTable(S.setup.numPlayers, Number(event.target.value));
      render();
    }
    if (S.cfg && S.cfg.search && S.setup.search) {
      if (event.target.id === "search-t" && event.target.value !== "") {
        S.setup.search.trunc_ply = Number(event.target.value);
      }
      if (event.target.id === "search-k" && event.target.value !== "") {
        S.setup.search.rollout_k = Number(event.target.value);
      }
      if (event.target.id === "search-beta" && event.target.value !== "") {
        S.setup.search.outcome_blend = Number(event.target.value);
      }
      if (event.target.id === "search-endgame") {
        S.setup.search.endgame = event.target.checked ? 1 : 0;
      }
    }
  });

  document.addEventListener("keydown", (event) => {
    const tag = (event.target.tagName || "").toLowerCase();
    const typing = tag === "input" || tag === "textarea" || event.target.isContentEditable;
    if (typing) return;
    if (event.key === "Escape") {
      if (S.showRules) { S.showRules = false; render(); return; }
      if (S.pendingSuit) { S.pendingSuit = null; render(); return; }
      if (S.selected.length) { S.selected = []; render(); return; }
      return;
    }
    if (event.key === "?") {
      event.preventDefault();
      S.showRules = !S.showRules;
      render();
      return;
    }
    const snap = S.snap;
    if (S.screen !== "game" || !snap || snap.phase !== "human" || S.busy || S.showRules) return;
    if (event.key === "s" || event.key === "S") {
      event.preventDefault();
      S.handSort = S.handSort === "natural" ? "power" : "natural";
      render();
      return;
    }
    if (event.key === "c" || event.key === "C") {
      event.preventDefault();
      S.counterOpen = !S.counterOpen;
      render();
      return;
    }
    if (event.key === "l" || event.key === "L") {
      event.preventDefault();
      S.showLogA = !S.showLogA;
      render();
      return;
    }
    if ((event.key === "Enter" || event.key === " ") && S.selected.length) {
      const match = matchSelection(snap);
      if (match) {
        event.preventDefault();
        playAction(match.action.action_id, match.suit);
      }
      return;
    }
    if (/^[1-9]$/.test(event.key)) {
      const items = visibleActions(snap).filter((a) => a.kind_key !== "pass");
      const action = items[Number(event.key) - 1];
      if (action) {
        event.preventDefault();
        chooseAction(action.action_id);
      }
    } else if (event.key === "p" || event.key === "P" || event.key === "0") {
      const pass = passAction(snap);
      if (pass) {
        event.preventDefault();
        chooseAction(pass.action_id);
      }
    }
  });
}

function onNav(nav) {
  switch (nav) {
    case "home":
      S.screen = "home";
      render();
      break;
    case "free_setup":
      S.screen = "free_setup";
      render();
      break;
    case "place_setup":
      S.screen = "place_setup";
      render();
      break;
    case "career":
      S.screen = "career";
      render();
      break;
    case "account":
      S.screen = "account";
      render();
      break;
    case "account-submit":
      accountSubmit();
      break;
    case "account-confirm-login":
      if (S.accountUI.loginTarget) {
        accountLoginDirect(S.accountUI.loginTarget, S.accountUI.loginPassword);
      }
      break;
    case "account-cancel-login":
      S.accountUI.loginTarget = null;
      S.accountUI.loginPassword = "";
      render();
      break;
    case "account-logout":
      accountLogout();
      break;
    case "account-set-password":
      accountSetPassword();
      break;
    case "account-delete-current":
      accountDeleteCurrent();
      break;
    case "quick_play":
      quickPlay();
      break;
    case "start_free":
      startFree();
      break;
    case "start_ranking":
      startRanking();
      break;
    case "continue_career":
      S.setup.rankContinue = true;
      startRanking(true);
      break;
    case "extend-ranking":
      extendRanking(2);
      break;
    case "save-rank":
      saveRankScore();
      break;
    case "save-player-name":
      savePlayerName();
      break;
    case "toggle-edit-name":
      S.editingName = !S.editingName;
      render();
      break;
    case "reset-profile":
      resetProfile();
      break;
    case "apply-custom-ckpt": {
      const raw = (S.setup.customInput || "").trim();
      if (!raw) {
        toast("请输入 checkpoint 路径，例如 runs/innov_exp/.../agent.pt");
        return;
      }
      S.setup.customSpec = raw.startsWith("ckpt:") ? raw : `ckpt:${raw}`;
      const clean = S.setup.customSpec.replace(/^ckpt:/, "").split("/").slice(-2, -1)[0] || "custom";
      S.setup.customLabel = clean.split("__", 1)[0];
      if (!isSelectedSearchable()) S.setup.useSearch = false;
      toast(`已选中自定义模型：${S.setup.customLabel}`, true);
      render();
      break;
    }
    case "rematch":
      if (S.lastStart) {
        S.setup.opponent = S.lastStart.opponent_id;
        S.setup.customSpec = S.lastStart.customSpec || "";
        S.setup.customLabel = S.lastStart.customLabel || "";
        S.setup.numPlayers = S.lastStart.numPlayers || 2;
        S.setup.handSize = S.lastStart.handSize || 7;
        S.setup.seat = S.lastStart.seat;
        S.setup.useSearch = Boolean(S.lastStart.useSearch);
        if (S.lastStart.search) S.setup.search = { ...S.lastStart.search };
      }
      startFree();
      break;
    case "continue":
      postControl("/api/continue");
      break;
    case "quit":
      postControl("/api/quit");
      break;
    case "clear-selection":
      S.selected = [];
      render();
      break;
    case "play-selection": {
      const match = matchSelection(S.snap);
      if (match) playAction(match.action.action_id, match.suit);
      break;
    }
    case "toggle-sort":
      S.handSort = S.handSort === "natural" ? "power" : "natural";
      render();
      break;
    case "toggle-log":
      S.showLogA = !S.showLogA;
      render();
      break;
    case "toggle-counter-table":
      S.counterOpen = !S.counterOpen;
      render();
      break;
    case "toggle-rules":
      S.showRules = !S.showRules;
      render();
      break;
    default:
      break;
  }
}

/* -- boot -------------------------------------------------------------------- */

async function boot() {
  bindEvents();
  const localProf = loadLocalProfile();
  if (localProf) S.profile = localProf;
  try {
    S.cfg = await api("/api/config");
  } catch (error) {
    toast("无法连接牌桌服务器：" + error.message);
  }
  try {
    const ck = await api("/api/checkpoints");
    S.checkpoints = Array.isArray(ck.checkpoints) ? ck.checkpoints : [];
  } catch (_err) {
    S.checkpoints = [];
  }
  if (S.cfg) {
    if (S.cfg.account_state) {
      S.accountState = S.cfg.account_state;
    }
    // Sync persistent profile between server profile.json and browser localStorage (guest only)
    const srvProf = S.cfg.profile;
    const isGuest = !S.accountState.active_account;
    const srvEmpty =
      !srvProf ||
      (!srvProf.current_rank &&
        !(srvProf.saved_scores || []).length &&
        !((srvProf.stats || {}).games_played));
    if (isGuest && srvEmpty && localProf && localProf.schema === "seven523.profile.v1") {
      try {
        const merged = await api("/api/profile/save", { action: "sync", profile: localProf });
        saveLocalProfile(merged);
      } catch (_err) {
        if (srvProf) saveLocalProfile(srvProf);
      }
    } else if (srvProf) {
      saveLocalProfile(srvProf);
    }
    if (S.profile && S.profile.current_rank) {
      S.setup.rankContinue = true;
    }
    if (Number(S.cfg.proto_version || 0) < 2) {
      toast("服务端进程较旧（缺 tricks_completed）：请重启 7g523-web；已启用兼容模式");
    }
    if (S.cfg.plugin && Number(S.cfg.proto_version || 0) < 6) {
      S.cfg.plugin = null;
      toast("服务端进程较旧（无 v6 插件能力）：请重启 7g523-web；已隐藏插件信息");
    }
    const top = bestManifestOpponent();
    if (top) {
      S.setup.opponent = top.id;
      S.setup.customSpec = "";
      S.setup.customLabel = "";
      S.setup.useSearch = Boolean(top.spec && top.spec.startsWith("rolloutt:"));
    } else {
      const first = (S.cfg.opponents || [])[0];
      S.setup.opponent = first ? first.id : "lv1";
      S.setup.useSearch = false;
    }
    S.setup.usePrior = Boolean(S.cfg.prior);
    if (S.cfg.search) S.setup.search = defaultSearch(S.cfg.search);
  }
  render();
}

boot();
