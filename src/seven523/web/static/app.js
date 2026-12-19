/* 7g523-web — the 牌桌 page.
 *
 * The server exposes the real engine and the real placement session as JSON;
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
    games: 10,
    usePrior: true,
    useSearch: false,
    search: null,
    estimate: false,
    twinPairs: 30,
    twinSeed: "",
    rankPreset: "quick",
    rankGames: 4,
    rankContinue: false,
    rankEngine: "fast", // fast | classic
    playerNameDraft: "",
  },
  rankSavedId: null,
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
};

function loadLocalProfile() {
  try {
    const raw = window.localStorage.getItem(PROFILE_STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch (_err) {
    return null;
  }
}

function saveLocalProfile(prof) {
  if (!prof || typeof prof !== "object") return;
  S.profile = prof;
  if (!S.setup.playerNameDraft && prof.player_name) {
    S.setup.playerNameDraft = prof.player_name;
  }
  try {
    window.localStorage.setItem(PROFILE_STORAGE_KEY, JSON.stringify(prof));
  } catch (_err) {
    // ignore storage quota errors
  }
}

function isClassicTable(n, h) {
  return Number(n) === 2 && Number(h) === 7;
}

function maxHandForPlayers(n) {
  return Math.min(27, Math.floor(54 / Math.max(2, Number(n || 2))));
}

function isUniversalOpponent(entry) {
  if (!entry) return false;
  if (entry.anchor || !entry.spec || entry.spec === "random") return true;
  if (entry.universal === true) return true;
  return false;
}

function isCustomSpecUniversal(spec) {
  if (!spec || spec === "random") return true;
  const found = (S.checkpoints || []).find((c) => c.spec === spec);
  if (found && typeof found.universal === "boolean") return found.universal;
  return /univ/i.test(spec);
}

function pickBestUniversalOpponent() {
  const opps = (S.cfg && S.cfg.opponents) || [];
  const uOpps = opps.filter((o) => isUniversalOpponent(o) && isSpecPlayable(o.spec, o.anchor));
  if (uOpps.length) {
    return uOpps.reduce((best, cur) => (Number(cur.mu || 0) > Number(best.mu || 0) ? cur : best), uOpps[0]);
  }
  const uLocal = (S.checkpoints || []).find((c) => c.universal && isSpecPlayable(c.spec, false));
  return uLocal || opps.find((o) => o.id === "random" || o.anchor) || null;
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

function armLabel(twin, arm) {
  const arms = (twin && twin.arms) || {};
  const entry = arm === "search" ? arms.search : arms.raw;
  if (entry && entry.label) return entry.label;
  return arm === "search" ? "搜索" : "raw";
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
  if (anchor || !spec || spec === "random") return true;
  if (isNpzSpec(spec)) return Boolean(S.cfg && S.cfg.npnet);
  return Boolean(S.cfg && S.cfg.torch);
}

function bestLocalChampion() {
  const list = (S.checkpoints || []).filter((c) => isSpecPlayable(c.spec, false));
  if (!list.length) return null;
  const preferred = list.find((c) => /univ_core_final_150m/i.test(c.id))
    || list.find((c) => c.universal)
    || list.find((c) => /F1_actcond/i.test(c.id))
    || list.find((c) => /D_res_h512/i.test(c.id))
    || list.find((c) => c.group === "innov_exp" || c.group === "scale_exp")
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
  const twin = snap.mode === "twin" ? (snap.twin || {}) : null;
  const current = twin && twin.current;
  const modeLabel =
    snap.mode === "twin"
      ? `deal-twin · pair ${current ? current.pair + 1 : "—"}/${twin.pairs_total || "—"}`
      : snap.mode === "ranking"
        ? `极速排位 ${snap.game_index}/${snap.games_total}`
        : snap.mode === "placement"
          ? `经典定级 ${snap.game_index}/${snap.games_total}`
          : "自由对战";
  const nP = Number(snap.num_players || 2);
  const hS = Number(snap.hand_size || 7);
  const tableBadge = `<span class="badge ${nP > 2 || hS > 7 ? "sky" : ""}">${nP}人 · ${hS}张</span>`;
  const opp = snap.opponent;
  const oppBadge = opp
    ? opp.custom
      ? `<span class="badge green">模型 ${esc(oppLabel(opp))}</span>`
      : `<span class="badge">对手 ${esc(oppLabel(opp))} · μ${round2(opp.mu)}</span>`
    : "";
  const searchBadge =
    snap.mode === "free" && isClassicTable(nP, hS) && opp && !opp.anchor
      ? snap.search
        ? `<span class="badge sky">Search · ${esc(searchLabel(snap.search))}</span>`
        : `<span class="badge">Raw 无搜索</span>`
      : snap.search
        ? `<span class="badge sky">搜索 ${esc(searchLabel(snap.search))}</span>`
        : "";
  return (
    `<div class="modebar">` +
    `<span class="badge gold">${modeLabel}</span>` +
    tableBadge +
    oppBadge +
    (twin && current
      ? `<span class="badge ${current.arm === "search" ? "red" : ""}">当前臂 ${esc(armLabel(twin, current.arm))}</span>`
      : "") +
    searchBadge +
    `<span class="badge">种子 ${snap.seed == null ? "—" : snap.seed}</span>` +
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

function placementPanel(snap) {
  const p = snap.placement;
  if (!p) return "";
  const done = p.games_played || 0;
  const total = p.games_total || 0;
  const est = p.estimate;
  const pct = total ? Math.round((100 * done) / total) : 0;
  const rows = (p.records || [])
    .slice(-6)
    .map(
      (r) =>
        `<div class="record-row"><span>#${r.index + 1} ${esc(oppLabel(r.opponent_id))} · ${r.seat}号位</span>` +
        `<span class="${r.result === "win" ? "w" : r.result === "loss" ? "l" : "d"}">` +
        `${r.scores[r.seat]}:${r.scores[1 - r.seat]} ${r.result === "win" ? "胜" : r.result === "loss" ? "负" : "平"}</span></div>`
    )
    .join("");
  return (
    `<section class="panel progress-panel">` +
    `<h2>定级进度</h2>` +
    `<div class="metric"><span>已完成</span><b>${done}/${total}</b></div>` +
    `<div class="bar"><i style="width:${pct}%"></i></div>` +
    (est
      ? `<div class="metric"><span>当前估计</span><b>${fmt(est.mu)}</b></div>` +
        `<div class="metric"><span>95% CI</span><b>± ${fmt(est.ci_half_width)}</b></div>` +
        `<div class="metric"><span>最近档</span><b>${esc(oppLabel((est.nearest_level || {}).id) || "—")} (${fmt((est.nearest_level || {}).mu)})</b></div>` +
        `<div class="metric"><span>状态</span><b>${est.provisional ? "临时 provisional" : "已达 ±50"}</b></div>`
      : `<small>第一局结束后给出双通道估计。</small>`) +
    (rows ? `<div class="record-list">${rows}</div>` : "") +
    `</section>`
  );
}

function estimatePanel(snap) {
  const est = snap.model_estimate;
  if (!est) return "";
  const hasWin = est.win_prob != null;
  const winPct = hasWin ? Math.round(Number(est.win_prob) * 100) : null;
  return (
    `<section class="panel progress-panel">` +
    `<h2>对手模型预估</h2>` +
    `<div class="metric"><span>预估终局分差</span><b>${fmtSigned(est.margin, 1)}</b></div>` +
    `<div class="metric"><span>你胜率</span><b>${hasWin ? `${winPct}%` : "—（无 outcome 头）"}</b></div>` +
    (hasWin ? `<div class="bar"><i style="width:${winPct}%"></i></div>` : "") +
    `<small>critic/outcome 头即时读出；正分差 = 你领先。</small>` +
    `</section>`
  );
}

function twinPanel(snap) {
  const t = snap.twin;
  if (!t) return "";
  const interim = t.interim || {};
  const pct = t.games_total ? Math.round((100 * t.games_played) / t.games_total) : 0;
  const current = t.current;
  return (
    `<section class="panel progress-panel">` +
    `<h2>deal-twin 进度</h2>` +
    `<div class="metric"><span>完成 pair</span><b>${t.pairs_complete || 0}/${t.pairs_total || 0}</b></div>` +
    `<div class="bar"><i style="width:${pct}%"></i></div>` +
    `<div class="metric"><span>当前臂</span><b>${current ? esc(armLabel(t, current.arm)) : "—"}</b></div>` +
    `<div class="metric"><span>Δ 分差</span><b>${fmtSigned(interim.margin_points_delta)}</b></div>` +
    `<div class="metric"><span>Δ 胜率</span><b>${fmtSigned(interim.winrate_delta, 2)}</b></div>` +
    `<div class="metric"><span>符号（Δ>0）</span><b>${signCounts(interim.sign)}</b></div>` +
    (t.pairs_incomplete
      ? `<div class="metric"><span>未完成 pair</span><b>${t.pairs_incomplete}</b></div>`
      : "") +
    `<small>Δ = 对搜索臂 − 对 raw 臂（完整 pair 统计）。</small>` +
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
    ? (snap.incumbent ? "轮到你压牌（双击单牌快出，或选下方牌型）" : "轮到你领出")
    : "对手思考中…";
  return (
    `<div class="hand-toolbar">` +
    `<span class="turn-pill ${snap.phase === "human" ? "yours" : ""}">` +
    (snap.phase === "human" ? `<span class="turn-dot"></span>` : "") +
    `${turnText}</span>` +
    `<button class="btn sm" data-nav="toggle-sort" title="切换手牌排序 (S)">理牌：${S.handSort === "natural" ? "自然序 3→2" : "大小序 4→7"}</button>` +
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
    `<div class="va-side">${rankingPanel(snap)}${placementPanel(snap)}${twinPanel(snap)}${estimatePanel(snap)}${renderCounter(snap)}</div>` +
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

function renderRulesModal() {
  if (!S.showRules) return "";
  return (
    `<div class="modal-backdrop" data-close-modal>` +
    `<div class="modal-card" role="dialog" aria-modal="true" aria-label="7鬼523 规则速查">` +
    `<div class="modal-head"><h2>7鬼523 · 规则与操作速查</h2>` +
    `<button class="btn sm ghost" data-nav="toggle-rules">关闭 <span class="kbd">Esc</span></button></div>` +
    `<div class="rules-list">` +
    `<div class="rules-item"><strong>牌力大小顺序</strong>7 &gt; 大王 &gt; 小王 &gt; 5 &gt; 2 &gt; 3 &gt; A &gt; K &gt; Q &gt; J &gt; 10 &gt; 9 &gt; 8 &gt; 6 &gt; 4；同点数花色 ♠ &gt; ♥ &gt; ♣ &gt; ♦。</div>` +
    `<div class="rules-item"><strong>计分与胜负</strong>5 = 5 分，10 = 10 分，K = 10 分，整副牌共 100 分。每墩最大牌收走该墩全部分牌；游戏结束分数超过 50 分获胜。</div>` +
    `<div class="rules-item"><strong>合法牌型与炸弹</strong>单牌、对子、顺子（3张以上，自然序 3-4-…-K-A-2 循环）、连对（2对以上）。小炸弹（3张同点或双王）压一切非炸弹，大炸弹（4张同点）压小炸弹。</div>` +
    `<div class="rules-item"><strong>亮牌定先与撬底</strong>开局各自亮出最小牌，较小者先手。底牌抓完后，率先出完手牌者触发「撬底」，直接收走对手剩余手牌中的分牌。</div>` +
    `<div class="rules-item"><strong>便捷操作与快捷键</strong>` +
    `<div class="shortcut-grid">` +
    `<div class="shortcut-row"><span class="kbd">单击手牌</span> 选牌组型 / 筛选牌型</div>` +
    `<div class="shortcut-row"><span class="kbd">双击手牌</span> 快速单张出牌</div>` +
    `<div class="shortcut-row"><span class="kbd">1</span>–<span class="kbd">9</span> 快速点击对应牌型</div>` +
    `<div class="shortcut-row"><span class="kbd">P</span> / <span class="kbd">0</span> 过（Pass）</div>` +
    `<div class="shortcut-row"><span class="kbd">Enter</span> 打出已选中的手牌</div>` +
    `<div class="shortcut-row"><span class="kbd">S</span> 切换自然序 / 大小序理牌</div>` +
    `<div class="shortcut-row"><span class="kbd">C</span> 展开/收起完整记牌器</div>` +
    `<div class="shortcut-row"><span class="kbd">L</span> 展开/收起出牌日志</div>` +
    `</div></div>` +
    `</div></div></div>`
  );
}

/* -- screens: home / setup --------------------------------------------------- */

function topNav(title, showBack) {
  return (
    `<div class="topbar-nav">` +
    `<div class="brand-mark">` +
    `<div class="brand-icon">7</div>` +
    `<div class="brand-text"><strong>${esc(title || "7鬼523 · 牌桌")}</strong>` +
    `<span>实引擎对战 · 自适应定级 · 本地模型挑战</span></div>` +
    `</div>` +
    `<div style="display:flex;gap:8px;align-items:center">` +
    `<button class="btn sm ghost" data-nav="toggle-rules">? 规则速查</button>` +
    (showBack ? `<button class="btn sm" data-nav="home">返回首页</button>` : "") +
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
  const achTotal = (prof.achievement_catalog || []).length || 10;
  const achDone = Object.keys(prof.achievements || {}).length;
  const winRate = stats.games_played ? Math.round((100 * (stats.wins || 0)) / stats.games_played) : 0;
  const tier = (cr && cr.tier) || { icon: "🎯", label: "尚未定级", color: "#ffe28a" };
  return (
    `<section class="career-banner">` +
    `<div class="career-banner-left">` +
    `<div class="tier-crest">${esc(tier.icon || "🎯")}</div>` +
    `<div>` +
    `<div class="career-title">${esc(prof.player_name || "牌桌挑战者")} · ` +
    `<span style="color:${esc(tier.color || "#ffe28a")}">${esc(tier.label)}</span>` +
    (cr ? `<span class="badge gold">μ ${fmt(cr.mu)} ± ${fmt(cr.ci_half_width)}</span>` : "") +
    `</div>` +
    `<div class="career-meta">` +
    `战绩 ${stats.wins || 0}胜 ${stats.losses || 0}负 (${winRate}%) · ` +
    `最高连胜 ${stats.best_streak || 0} · ` +
    (prof.peak_mu != null ? `历史峰值 μ ${fmt(prof.peak_mu)} · ` : "") +
    `成就 ${achDone}/${achTotal}` +
    `</div>` +
    `</div>` +
    `</div>` +
    `<div class="career-actions">` +
    (cr ? `<button class="btn sm primary" data-nav="continue_career">继续排位</button>` : `<button class="btn sm primary" data-nav="place_setup">极速定级</button>`) +
    `<button class="btn sm" data-nav="career">荣誉殿堂</button>` +
    `</div>` +
    `</section>`
  );
}

function renderHome() {
  const search = S.cfg && S.cfg.search;
  const twin = S.cfg && S.cfg.twin;
  const plugin = S.cfg && S.cfg.plugin;
  const torch = Boolean(S.cfg && S.cfg.torch);
  const npnet = Boolean(S.cfg && S.cfg.npnet);
  const topLadder = bestManifestOpponent();
  const champ = bestLocalChampion();
  const preferLadder = Boolean(topLadder && Number(topLadder.mu || 0) > 0 && isSpecPlayable(topLadder.spec, topLadder.anchor));
  const engineBadgeClass = torch || npnet ? "green" : "red";
  const engineBadgeText = torch ? "PyTorch + NumPy 就绪" : npnet ? "纯 NumPy 通用推理就绪" : "无推理引擎（仅 Random）";
  const quickTargetLabel = preferLadder
    ? `一键挑战 ${oppLabel(topLadder)} (μ ${round2(topLadder.mu)})`
    : champ
      ? `一键挑战 ${champ.id}`
      : topLadder
        ? `快速开局 · ${oppLabel(topLadder)}`
        : "快速开局";
  return (
    `<div class="screen"><div class="wrap">` +
    topNav("7鬼523 · 万象智能牌桌", false) +
    renderCareerBanner() +
    `<section class="hero">` +
    `<div class="hero-copy">` +
    `<h1><em>7鬼523</em> 智能牌桌</h1>` +
    `<p class="sub">搭载最新 <strong>150M 通用万象大模型</strong>，开局前自由调节 <b>2–10 人</b> / <b>5–27 张手牌</b>；新版极速排位支持 <b>3–6 局速定段位</b>、续打冲分与本地成就存档。</p>` +
    `<div class="hero-cta">` +
    `<button class="btn lg primary" data-nav="quick_play" ${S.busy ? "disabled" : ""}>${esc(quickTargetLabel)}</button>` +
    `<button class="btn lg" data-nav="free_setup">自由设置开局</button>` +
    `<button class="btn lg" data-nav="place_setup">极速排位</button>` +
    `</div>` +
    `<div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:14px">` +
    `<span class="badge ${engineBadgeClass}">${engineBadgeText}</span>` +
    `<span class="badge gold">支持 2–10 人 · 5–27 张</span>` +
    `<span class="badge">天梯 ${(S.cfg && S.cfg.opponents ? S.cfg.opponents.length : 0)} 档</span>` +
    (S.checkpoints.length ? `<span class="badge sky">本地模型 ${S.checkpoints.length} 个</span>` : "") +
    `</div>` +
    `</div>` +
    showcaseFan() +
    `</section>` +
    (plugin && plugin.error
      ? `<div class="hint-note bad" style="margin-bottom:16px">插件加载失败，已回退 raw-only：${esc(plugin.error)}</div>`
      : "") +
    `<div class="mode-cards">` +
    `<button class="mode-card" data-nav="free_setup">` +
    `<div class="mode-head"><h2>自由对战</h2><span class="badge gold">2–10人 · 5–27张</span></div>` +
    `<p>开局前自由调节玩家人数、手牌张数与座位，挑战 <code>Lv.8 万象宗师</code>（Universal 150M）或任意天梯/本地模型。</p>` +
    `<div class="mode-foot">配置通用牌桌 →</div>` +
    `</button>` +
    `<button class="mode-card" data-nav="place_setup">` +
    `<div class="mode-head"><h2>极速排位</h2><span class="badge sky">3–6局速定</span></div>` +
    `<p>连续分差软似然 + 区间选档，最快 4 局锁定真实段位。支持一键继续排位冲分、保存历史高分与本地持久化。</p>` +
    `<div class="mode-foot">进入排位赛 →</div>` +
    `</button>` +
    `<button class="mode-card" data-nav="career">` +
    `<div class="mode-head"><h2>荣誉殿堂</h2><span class="badge green">成就与存档</span></div>` +
    `<p>查看你的当前段位、历史峰值、10 枚成就徽章与保存过的排位记录，随时从任意历史进度继续挑战。</p>` +
    `<div class="mode-foot">查看我的成就 →</div>` +
    `</button>` +
    (twin
      ? `<button class="mode-card" data-nav="twin_setup">` +
        `<div class="mode-head"><h2>deal-twin 对比</h2><span class="badge green">配对实验</span></div>` +
        `<p>同一副牌、同一座位分别对阵 raw 与搜索臂，输出配对分差 Δ 与 bootstrap CI。</p>` +
        `<div class="mode-foot">进入 deal-twin →</div>` +
        `</button>`
      : "") +
    `</div>` +
    `<details class="tech-note"><summary>▸ 环境与技术口径说明</summary><div class="tech-body">` +
    `桌面端与网页端共享同一套纯 NumPy 通用推理引擎（无需 PyTorch 即可运行 <code>Lv.8 万象宗师</code>）。` +
    `排位档案与成就双层保存在本地 <code>profile.json</code> 与浏览器 <code>localStorage</code> 中，重启不丢失。` +
    (search ? `<br>经典 2×7 搜索包装已启用（${esc(search.label)}）。` : "") +
    `</div></details>` +
    `</div></div>`
  );
}

function renderUniversalRulesCard() {
  const s = S.setup;
  const presets = (S.cfg && S.cfg.universal_domain && S.cfg.universal_domain.presets) || DEFAULT_UNIVERSAL_PRESETS;
  const n = Number(s.numPlayers || 2);
  const maxH = maxHandForPlayers(n);
  const h = Math.min(maxH, Math.max(5, Number(s.handSize || 7)));
  const dealt = n * h;
  const stock = 54 - dealt;
  const stMax = Math.min(h, 13);
  const cpMax = Math.max(3, Math.min(Math.floor(h / 2), 13));
  const isOod = n >= 5 || h >= 10;
  const presetHTML = presets
    .map(
      (p) =>
        `<button class="preset-pill ${p.ood ? "ood" : ""} ${n === p.num_players && h === p.hand_size ? "on" : ""}" ` +
        `data-preset-n="${p.num_players}" data-preset-h="${p.hand_size}">${esc(p.label)}${p.ood ? " · OOD" : ""}</button>`
    )
    .join("");
  return (
    `<div class="setup-card univ-panel">` +
    `<div class="section-label"><span>通用牌桌规则（开局前自由调节）</span>` +
    `<span class="badge ${isOod ? "sky" : "gold"}">${n}人 · ${h}张${isOod ? " · 零样本 OOD" : ""}</span></div>` +
    `<div class="preset-pills">${presetHTML}</div>` +
    `<div class="field"><label>玩家人数 N（2..10）</label>` +
    `<div class="slider-row">` +
    `<button class="btn sm" data-n-step="-1" ${n <= 2 ? "disabled" : ""}>−</button>` +
    `<input type="range" id="univ-n-slider" min="2" max="10" value="${n}">` +
    `<button class="btn sm" data-n-step="1" ${n >= 10 ? "disabled" : ""}>+</button>` +
    `</div></div>` +
    `<div class="field"><label>每人手牌张数 H（5..${maxH}）</label>` +
    `<div class="slider-row">` +
    `<button class="btn sm" data-h-step="-1" ${h <= 5 ? "disabled" : ""}>−</button>` +
    `<input type="range" id="univ-h-slider" min="5" max="${maxH}" value="${h}">` +
    `<button class="btn sm" data-h-step="1" ${h >= maxH ? "disabled" : ""}>+</button>` +
    `</div></div>` +
    `<div class="rule-chips">` +
    `<span class="badge">发牌 ${dealt}/54 张</span>` +
    `<span class="badge ${stock === 0 ? "gold" : ""}">底牌 ${stock} 张${stock === 0 ? "（零底牌）" : ""}</span>` +
    `<span class="badge">顺子上限 ${stMax}</span>` +
    `<span class="badge">连对上限 ${cpMax}</span>` +
    `</div>` +
    `</div>`
  );
}

function renderFreeSetup() {
  const s = S.setup;
  const groups = unifiedLadderModels();
  const torch = Boolean(S.cfg && S.cfg.torch);
  const npnet = Boolean(S.cfg && S.cfg.npnet);
  const search = S.cfg && S.cfg.search;
  const nP = Number(s.numPlayers || 2);
  const hS = Math.min(maxHandForPlayers(nP), Math.max(5, Number(s.handSize || 7)));
  const isClassic = isClassicTable(nP, hS);
  const maxMu = Math.max(200, ...groups.map((g) => Number(g.maxMu || 0)));
  let hasUnavailableLadder = false;

  const localCards = S.checkpoints.length
    ? S.checkpoints
        .slice(0, 12)
        .map((ckpt) => {
          const selected = s.customSpec === ckpt.spec;
          const isUniv = Boolean(ckpt.universal);
          const playable = isSpecPlayable(ckpt.spec, false) && (isClassic || isUniv);
          const isTop = /univ_core_final_150m|F1_actcond/i.test(ckpt.id);
          return (
            `<button class="opp-card featured ${selected ? "selected" : ""}" data-custom-ckpt="${esc(ckpt.spec)}" data-custom-label="${esc(ckpt.id)}" title="${esc(ckpt.path)}" ${playable ? "" : "disabled"}>` +
            `<div class="id">${esc(ckpt.id)}</div>` +
            `<div class="mu-row">` +
            `<span class="mu-pill ${isUniv ? "univ" : "classic-only"}">${isUniv ? "通用 N×H" : "仅限 2×7"}</span>` +
            (isTop ? `<span class="mu-pill raw">★ 旗舰</span>` : "") +
            `</div>` +
            `<div class="tag">${esc(ckpt.group)} · ${isNpzSpec(ckpt.spec) ? "npz" : "agent.pt"}</div>` +
            `</button>`
          );
        })
        .join("")
    : "";

  const ladderCards = groups
    .map((group) => {
      const rawPlayable = Boolean(group.raw && isSpecPlayable(group.raw.spec, group.anchor));
      const searchPlayable = Boolean(group.search && isSpecPlayable(group.search.spec, group.anchor));
      const groupIsUniv = Boolean(
        group.anchor || (group.raw && isUniversalOpponent(group.raw))
      );
      const tableBlocked = !isClassic && !groupIsUniv;
      const unavailable = (!group.anchor && !rawPlayable && !searchPlayable) || tableBlocked;
      if (!group.anchor && !rawPlayable && !searchPlayable) hasUnavailableLadder = true;
      const primaryId = (group.raw && group.raw.id) || (group.search && group.search.id) || group.id;
      const selected =
        !s.customSpec &&
        ((group.raw && s.opponent === group.raw.id) ||
          (group.search && s.opponent === group.search.id));
      const pills = [];
      if (group.anchor) {
        pills.push(`<span class="mu-pill raw">μ 0 · 基准</span>`);
        pills.push(`<span class="mu-pill univ">通用 N×H</span>`);
      } else {
        if (group.raw) {
          pills.push(`<span class="mu-pill raw">Raw μ ${round2(group.raw.mu)}</span>`);
        }
        if (group.search) {
          const delta = group.raw ? round2(group.search.mu - group.raw.mu) : null;
          pills.push(
            `<span class="mu-pill search">Search μ ${round2(group.search.mu)}${delta != null ? ` (+${delta})` : ""}</span>`
          );
        }
        pills.push(
          `<span class="mu-pill ${groupIsUniv ? "univ" : "classic-only"}">${groupIsUniv ? "通用 N×H" : "仅限 2×7"}</span>`
        );
      }
      const tag = tableBlocked
        ? `仅支持 2×7（当前 ${nP}×${hS}）`
        : group.anchor
          ? "RandomBot（任意牌桌）"
          : unavailable
            ? "需要 torch"
            : groupIsUniv
              ? "150M 通用万象 · 任意人数/手牌"
              : group.search
                ? "已标定搜索配置"
                : "标准天梯模型";
      const pct = Math.max(4, Math.min(100, Math.round((100 * Math.max(0, group.maxMu)) / maxMu)));
      const isTop = group.maxMu >= 260;
      return (
        `<button class="opp-card ${isTop ? "featured" : ""} ${selected ? "selected" : ""}" data-opp="${esc(primaryId)}" title="${esc(group.label || group.id)}" ${unavailable ? "disabled" : ""}>` +
        `<div class="id">${esc(group.label || group.id)}</div>` +
        `<div class="mu-row">${pills.join("")}</div>` +
        `<div class="tag">${tag}</div>` +
        `<div class="mu-bar"><i style="width:${pct}%"></i></div>` +
        `</button>`
      );
    })
    .join("");

  const activeGroup = selectedModelGroup();
  const isAnchorSelected = !s.customSpec && Boolean(activeGroup && activeGroup.anchor);
  const currentSelectionLabel = s.customSpec
    ? `模型：${s.customLabel || s.customSpec}`
    : `模型：${activeGroup ? (activeGroup.label || activeGroup.id) : oppLabel(s.opponent)}`;
  const seatButtons = [`<button data-seat="-1" class="${s.seat === -1 ? "on" : ""}">随机</button>`]
    .concat(
      Array.from({ length: nP }, (_, i) =>
        `<button data-seat="${i}" class="${s.seat === i ? "on" : ""}">${i} 号位</button>`
      )
    )
    .join("");

  return (
    `<div class="screen"><div class="wrap">` +
    topNav("自由对战 · 通用牌桌配置", true) +
    `<div class="setup-grid">` +
    `<div style="display:flex;flex-direction:column;gap:16px">` +
    renderUniversalRulesCard() +
    `<div class="setup-card">` +
    `<div class="section-label"><span>天梯模型（${groups.length} 个独立模型，按强度排序）</span><span class="badge">${isClassic ? "全部可用" : `已筛选 ${nP}×${hS} 通用模型`}</span></div>` +
    `<div class="opp-grid">${ladderCards}</div>` +
    (hasUnavailableLadder ? `<div class="hint-note bad">部分 .pt 对手需要 PyTorch 运行时；用 <code>uv run --group train 7g523-web</code> 启动，或导出为 <code>.npz</code> 模型。</div>` : "") +
    `</div>` +
    (localCards
      ? `<div class="setup-card">` +
        `<div class="section-label"><span>其他本地训练模型（${S.checkpoints.length}）</span><span class="badge green">runs / models</span></div>` +
        `<div class="opp-grid">${localCards}</div>` +
        `<div class="custom-ckpt-row">` +
        `<input type="text" id="custom-ckpt-input" value="${esc(s.customInput)}" placeholder="也可直接粘贴任意路径，如 runs/univ_core_final_150m__1__.../agent.pt">` +
        `<button class="btn sm" data-nav="apply-custom-ckpt" ${torch || npnet ? "" : "disabled"}>选中路径</button>` +
        `</div>` +
        `</div>`
      : "") +
    `</div>` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>对局配置</span><span class="badge gold">${esc(currentSelectionLabel)}</span></div>` +
    (search && !isAnchorSelected && isClassic
      ? `<div class="field"><label>推理模式（仅经典 2×7 支持搜索）</label>` +
        `<div class="seg">` +
        `<button data-use-search="0" class="${s.useSearch ? "" : "on"}">无搜索（Raw）</button>` +
        `<button data-use-search="1" class="${s.useSearch ? "on" : ""}">开启搜索（C99）</button>` +
        `</div><small>${s.useSearch ? "使用 C99 并行世界搜索增强当前 2×7 模型。" : "直接运行神经网络策略（极速响应，零搜索）。"}</small></div>`
      : !isClassic
        ? `<div class="hint-note" style="margin-top:0;margin-bottom:12px">当前为 <b>${nP}×${hS}</b> 通用牌桌，自动使用 Raw 神经推理（所有 AI 座位均由通用模型驱动）。</div>`
        : "") +
    (search && !isAnchorSelected && isClassic && s.useSearch ? searchControls(search) : "") +
    `<div class="field"><label>你的座位（共 ${nP} 个座位）</label>` +
    `<div class="seg" style="flex-wrap:wrap">${seatButtons}</div><small>先手由开局亮牌最小者决定。</small></div>` +
    `<div class="field"><label>发牌种子（可留空）</label>` +
    `<input type="text" id="seed-input" value="${esc(s.seed)}" placeholder="留空则随机，如 42"></div>` +
    `<div class="field"><label>对手价值头实时读出</label>` +
    `<div class="seg">` +
    `<button data-estimate="0" class="${s.estimate ? "" : "on"}">关闭</button>` +
    `<button data-estimate="1" class="${s.estimate ? "on" : ""}">开启</button>` +
    `</div><small>对局右侧实时显示模型对当前局面的预估分差与胜率。</small></div>` +
    `<div style="display:flex;gap:10px;margin-top:20px;flex-wrap:wrap">` +
    `<button class="btn lg primary" style="flex:1" data-nav="start_free" ${S.busy ? "disabled" : ""}>开始 ${nP}×${hS} 对局</button>` +
    `<button class="btn lg ghost" data-nav="home">返回</button>` +
    `</div>` +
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
    { id: "quick", label: "极速定级 (4局)", games: 4, desc: "最快 3–4 局锁定段位" },
    { id: "standard", label: "标准排位 (6局)", games: 6, desc: "速度与精度平衡" },
    { id: "deep", label: "深度校准 (10局)", games: 10, desc: "更窄 95% 区间" },
  ];
  const presetBtns = rankPresets
    .map(
      (p) =>
        `<button data-rank-preset="${esc(p.id)}" data-rank-games="${p.games}" class="${s.rankPreset === p.id ? "on" : ""}">${esc(p.label)}</button>`
    )
    .join("");
  const classicGameButtons = [2, 4, 6, 10]
    .map((n) => `<button data-games="${n}" class="${s.games === n ? "on" : ""}">${n} 局</button>`)
    .join("");
  return (
    `<div class="screen"><div class="wrap">` +
    topNav("极速排位赛", true) +
    `<div class="setup-grid">` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>排位引擎</span><span class="badge gold">${s.rankEngine === "fast" ? "极速连续分差引擎" : "经典 OpenSkill"}</span></div>` +
    `<div class="field"><label>模式选择</label>` +
    `<div class="seg">` +
    `<button data-rank-engine="fast" class="${s.rankEngine === "fast" ? "on" : ""}">极速排位（推荐）</button>` +
    `<button data-rank-engine="classic" class="${s.rankEngine === "classic" ? "on" : ""}">经典定级 (7g523-elo)</button>` +
    `</div></div>` +
    (s.rankEngine === "fast"
      ? `<div class="field"><label>排位局数（结束可一键续打 +2 局）</label><div class="seg">${presetBtns}</div>` +
        `<small>${esc((rankPresets.find((p) => p.id === s.rankPreset) || {}).desc || "")}</small></div>` +
        (cr
          ? `<div class="field"><label>存档进度（当前 ${(cr.tier && cr.tier.icon) || "🏅"} ${(cr.tier && cr.tier.label) || ""} · μ ${fmt(cr.mu)} ± ${fmt(cr.ci_half_width)}）</label>` +
            `<div class="seg">` +
            `<button data-rank-continue="1" class="${s.rankContinue ? "on" : ""}">从当前段位继续排位</button>` +
            `<button data-rank-continue="0" class="${s.rankContinue ? "" : "on"}">从零重新定级</button>` +
            `</div><small>续打将基于你已保存的 μ=${fmt(cr.mu)} 直接匹配同段位 AI 冲分。</small></div>`
          : "")
      : `<div class="field"><label>对局数（偶数，0/1 号位轮换）</label><div class="seg">${classicGameButtons}</div></div>`) +
    `<div class="field"><label>估计通道</label>` +
    `<div class="seg">` +
    `<button data-prior="1" class="${s.usePrior ? "on" : ""}" ${prior ? "" : "disabled"}>轨迹先验 + 得分（推荐）</button>` +
    `<button data-prior="0" class="${s.usePrior ? "" : "on"}">只看得分（冷启动）</button>` +
    `</div></div>` +
    `<div class="field"><label>随机种子（可留空）</label>` +
    `<input type="text" id="seed-input" value="${esc(s.seed)}" placeholder="留空则随机"></div>` +
    `<div style="display:flex;gap:10px;margin-top:20px">` +
    `<button class="btn lg primary" style="flex:1" data-nav="start_ranking" ${S.busy ? "disabled" : ""}>${s.rankEngine === "fast" ? (s.rankContinue && cr ? "继续排位冲分" : "开始极速定级") : "开始经典定级"}</button>` +
    `<button class="btn lg ghost" data-nav="home">返回</button>` +
    `</div>` +
    `</div>` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>为什么更快？</span><span class="badge sky">3–6 局锁定段位</span></div>` +
    `<div class="hint-note" style="margin-top:0">` +
    `<b>1. 连续分差软似然</b>：每局不只是胜/负 1 位信息，<code>90:10</code> 大胜比 <code>55:45</code> 险胜提供更强的实力信号。<br><br>` +
    `<b>2. 区间二分选档</b>：取消盲目随机局，赢了立即向上试探强敌（直通 Lv.8），输了快速回落匹配相近档位。<br><br>` +
    `<b>3. 永久档案 & 续打</b>：每一局自动记录成就与连胜；排位结束后可随时点击<b>「保存成绩」</b>或<b>「继续排位 (+2局)」</b>。` +
    `</div>` +
    `</div>` +
    `</div>` +
    `</div></div>`
  );
}

function renderTwinSetup() {
  const twin = S.cfg && S.cfg.twin;
  if (!twin) return renderHome();
  const s = S.setup;
  const raw = twin.raw || {};
  const search = twin.search || {};
  const params = search.params || {};
  const minPairs = twin.min_pairs || 30;
  const options = twin.pairs_options || [10, 20, 30, 50];
  const pairs = options
    .map(
      (n) =>
        `<button data-twin-pairs="${n}" class="${s.twinPairs === n ? "on" : ""}">${n} 对</button>`
    )
    .join("");
  return (
    `<div class="screen"><div class="wrap">` +
    topNav("deal-twin 对比", true) +
    `<div class="setup-grid">` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>对照两臂（由启动器固定）</span></div>` +
    `<div class="field"><label>raw 臂（对照）</label>` +
    `<div class="hint-note" style="margin-top:0"><b>${esc(raw.label || raw.id || "raw")}</b><br>` +
    `<code>${esc(raw.spec || "")}</code></div></div>` +
    `<div class="field"><label>搜索臂</label>` +
    `<div class="hint-note" style="margin-top:0"><b>${esc(search.label || search.id || "search")}</b><br>` +
    `<code>${esc(search.identity || search.base_spec || "")}</code><br>` +
    `t=${esc(params.trunc_ply)} · K=${esc(params.rollout_k)} · C=${esc(params.max_candidates)}</div></div>` +
    `</div>` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>会话设置</span></div>` +
    `<div class="field"><label>pair 数（2..100 偶数）</label><div class="seg" style="margin-bottom:8px">${pairs}</div>` +
    `<input type="number" id="twin-pairs-input" min="2" max="100" step="2" value="${esc(s.twinPairs)}">` +
    (s.twinPairs < minPairs
      ? `<small style="color:var(--red-ink)">只有 ${s.twinPairs} 对（&lt;${minPairs}）：点估计/CI 仅作流程验证。</small>`
      : `<small>≥${minPairs} 对（${minPairs * 2} 局）具备统计分辨力。</small>`) +
    `</div>` +
    `<div class="field"><label>调度种子（可留空）</label>` +
    `<input type="text" id="twin-seed-input" value="${esc(s.twinSeed)}" placeholder="例如 7"></div>` +
    `<div style="display:flex;gap:10px;margin-top:20px">` +
    `<button class="btn lg primary" style="flex:1" data-nav="start_twin" ${S.busy ? "disabled" : ""}>开始 twin 会话</button>` +
    `<button class="btn lg ghost" data-nav="home">返回</button>` +
    `</div>` +
    `</div>` +
    `</div>` +
    `</div></div>`
  );
}

/* -- screens: results -------------------------------------------------------- */

function maybeProbabilisticTag(est) {
  if (!est) return "";
  return est.provisional
    ? `<span class="badge red">临时 provisional</span>`
    : `<span class="badge green">已达 ±50</span>`;
}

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
  return (
    `<div class="screen"><div class="wrap">` +
    topNav("对局结算", true) +
    `<div class="result-card">` +
    `<div class="big-outcome ${humanWon ? "win" : oppWon ? "loss" : ""}">${aborted ? "本局已中止" : esc(result.outcome || "对局结束")}</div>` +
    `<div class="scores" style="flex-wrap:wrap">${scoreHTML}</div>` +
    unlockBannerHTML(result.newly_unlocked || snap.newly_unlocked) +
    `<dl class="kv">` +
    `<dt>牌桌规格</dt><dd>${nP} 人 · ${hS} 张手牌${nP >= 5 || hS >= 10 ? "（零样本 OOD）" : ""}</dd>` +
    `<dt>对手</dt><dd>${esc(oppLabel(opp))}${opp.custom ? "（本地模型）" : ` (μ ${round2(opp.mu)})`}</dd>` +
    `<dt>你的座位</dt><dd>${snap.human_seat} 号位</dd>` +
    `<dt>发牌种子</dt><dd>${snap.seed == null ? "—" : snap.seed}</dd>` +
    (snap.search ? `<dt>搜索配置</dt><dd>${esc(searchLabel(snap.search))}</dd>` : "") +
    (result.steps ? `<dt>总步数</dt><dd>${result.steps}</dd>` : "") +
    (result.trace_path || snap.trace_path ? `<dt>回放文件</dt><dd><code>${esc(result.trace_path || snap.trace_path)}</code></dd>` : "") +
    `</dl>` +
    `<div class="actions">` +
    `<button class="btn lg primary" data-nav="rematch">再来一局 (${nP}×${hS})</button>` +
    `<button class="btn lg" data-nav="free_setup">调整规则 / 换对手</button>` +
    `<button class="btn lg" data-nav="career">荣誉殿堂</button>` +
    `<button class="btn lg ghost" data-nav="home">返回首页</button>` +
    `</div></div></div></div>`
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
        `<tr><td>#${r.index + 1}</td><td>${esc(oppLabel(r.opponent_id))} (μ${round2(r.opponent_mu)})</td>` +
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
  const snap = S.snap || {};
  if (snap.mode === "twin") return renderTwinRound();
  if (snap.mode === "ranking") return renderRankingRound();
  const p = snap.placement || {};
  const records = p.records || [];
  const last = records[records.length - 1] || {};
  const est = p.estimate;
  const label = last.result === "win" ? "你赢了" : last.result === "loss" ? "你输了" : "平局";
  const rows = records
    .map(
      (r) =>
        `<tr><td>#${r.index + 1}</td><td>${esc(oppLabel(r.opponent_id))} (μ${round2(r.opponent_mu)})</td>` +
        `<td>${r.seat} 号位</td><td>${r.scores[r.seat]}:${r.scores[1 - r.seat]}</td>` +
        `<td>${r.result === "win" ? "胜" : r.result === "loss" ? "负" : "平"}</td></tr>`
    )
    .join("");
  return (
    `<div class="screen"><div class="wrap"><div class="result-card">` +
    `<div class="big-outcome ${last.result === "win" ? "win" : last.result === "loss" ? "loss" : ""}">第 ${(last.index || 0) + 1}/${p.games_total} 局 · ${label}</div>` +
    `<div class="scores"><div>你 <b>${(last.scores || [])[last.seat]}</b></div><div>${esc(oppLabel(last.opponent_id))} <b>${(last.scores || [])[1 - last.seat]}</b></div></div>` +
    `<div class="modebar" style="padding:4px 0">` +
    `<span class="badge gold">当前估计 ${est ? fmt(est.mu) + " ± " + fmt(est.ci_half_width) : "—"}</span>` +
    (est && est.nearest_level ? `<span class="badge">最近档 ${esc(oppLabel(est.nearest_level.id))} (${fmt(est.nearest_level.mu)})</span>` : "") +
    maybeProbabilisticTag(est) +
    `</div>` +
    `<div class="bar"><i style="width:${p.games_total ? Math.round((100 * p.games_played) / p.games_total) : 0}%"></i></div>` +
    `<table class="games"><thead><tr><th>局</th><th>对手</th><th>座位</th><th>比分</th><th>结果</th></tr></thead><tbody>${rows}</tbody></table>` +
    `<div class="actions">` +
    `<button class="btn lg primary" data-nav="continue">继续下一局</button>` +
    `<button class="btn lg" data-nav="quit">提前结束并出报告</button>` +
    `</div>` +
    `</div></div></div>`
  );
}

function renderTwinRound() {
  const snap = S.snap || {};
  const t = snap.twin || {};
  const last = t.last || {};
  const interim = t.interim || {};
  const lastPair = interim.last_pair;
  const label = resultZh(last.result) === "胜" ? "你赢了" : last.result === "loss" ? "你输了" : "平局";
  const pairTable = lastPair
    ? `<table class="games"><thead><tr><th>pair ${lastPair.pair + 1} 臂</th><th>分差（你−对手）</th><th>结果</th><th>Δ分差</th></tr></thead><tbody>` +
      `<tr><td>raw</td><td>${fmtSigned(lastPair.margin_raw, 0)}</td><td>${resultZh(lastPair.result_raw)}</td>` +
      `<td rowspan="2"><b>${fmtSigned(lastPair.d_margin, 0)}</b></td></tr>` +
      `<tr><td>${esc(armLabel(t, "search"))}</td><td>${fmtSigned(lastPair.margin_search, 0)}</td><td>${resultZh(lastPair.result_search)}</td></tr>` +
      `</tbody></table>`
    : "";
  return (
    `<div class="screen"><div class="wrap"><div class="result-card">` +
    `<div class="big-outcome">第 ${t.games_played || 0}/${t.games_total || 0} 局 · ${label}</div>` +
    `<div class="scores">` +
    (last.scores || [])
      .map((score, seat) => `<div>${esc((snap.names || [])[seat] || "座位" + seat)} <b>${score}</b></div>`)
      .join("") +
    `</div>` +
    `<div class="modebar" style="padding:4px 0">` +
    `<span class="badge gold">pair ${last.pair != null ? last.pair + 1 : "—"} · ${esc(armLabel(t, last.arm))}</span>` +
    `<span class="badge">完成 pair ${t.pairs_complete || 0}/${t.pairs_total || 0}</span>` +
    `<span class="badge">Δ 分差 ${fmtSigned(interim.margin_points_delta)}</span>` +
    `<span class="badge">Δ 胜率 ${fmtSigned(interim.winrate_delta, 2)}</span>` +
    `</div>` +
    pairTable +
    `<div class="actions">` +
    `<button class="btn lg primary" data-nav="continue">继续下一局</button>` +
    `<button class="btn lg" data-nav="quit">提前结束并出报告</button>` +
    `</div>` +
    `</div></div></div>`
  );
}

function renderTwinSummary() {
  const snap = S.snap || {};
  const t = snap.twin || {};
  const report = t.report;
  if (!report) {
    return (
      `<div class="screen"><div class="wrap"><div class="result-card">` +
      `<div class="big-outcome">未完成任何 pair</div>` +
      `<div class="actions"><button class="btn lg primary" data-nav="twin_setup">重新开始</button>` +
      `<button class="btn lg ghost" data-nav="home">返回首页</button></div></div></div></div>`
    );
  }
  const delta = report.delta || {};
  const counts = report.counts || {};
  const margin = delta.margin_points || {};
  const winrate = delta.winrate || {};
  const elo = delta.elo || {};
  const sign = delta.sign || {};
  const swing = delta.outcome_swing || {};
  const resolution = report.resolution || {};
  const arms = report.arms || {};
  const caveats = (report.caveats || []).map((line) => `<li>${esc(line)}</li>`).join("");
  const okBadge = resolution.ok
    ? `<span class="badge green">≥${resolution.min_pairs} 对：可读</span>`
    : `<span class="badge red">仅流程验证</span>`;
  return (
    `<div class="screen"><div class="wrap"><div class="result-card">` +
    `<div class="big-outcome">deal-twin 报告${resolution.ok ? "" : "（样本不足）"}</div>` +
    `<div class="ci-big">Δ 分差 ${fmtSigned(margin.value)} ${esc(fmtCi(margin.ci95))}` +
    `<small> 分（95% CI）</small></div>` +
    `<div class="modebar" style="padding:6px 0">` +
    okBadge +
    `<span class="badge">完成 pair ${counts.pairs_complete || 0}/${counts.pairs_total || 0}</span>` +
    `<span class="badge ${counts.pairs_incomplete ? "red" : ""}">未完成 ${counts.pairs_incomplete || 0}</span>` +
    `<span class="badge">中途放弃 ${counts.abandoned_games || 0}</span>` +
    `</div>` +
    `<dl class="kv">` +
    `<dt>Δ 胜率</dt><dd>${fmtSigned(winrate.value, 3)} ${esc(fmtCi(winrate.ci95))}</dd>` +
    `<dt>raw / search 胜率</dt><dd>${fmt(winrate.raw_winrate, 2)} / ${fmt(winrate.search_winrate, 2)}</dd>` +
    `<dt>Δ Elo（描述）</dt><dd>${fmtSigned(elo.value, 1)} ${esc(fmtCi(elo.ci95))}</dd>` +
    `<dt>pair 符号</dt><dd>${signCounts(sign)} · p=${fmt(sign.p_value, 4)}</dd>` +
    `<dt>胜负翻转</dt><dd>更好 ${swing.better || 0} / 不变 ${swing.same || 0} / 更差 ${swing.worse || 0}</dd>` +
    `<dt>MDE80</dt><dd>${fmt(resolution.mde80_points)} 分</dd>` +
    `<dt>raw 臂</dt><dd><code>${esc((arms.raw || {}).spec || "")}</code></dd>` +
    `<dt>search 臂</dt><dd><code>${esc((arms.search || {}).identity || "")}</code></dd>` +
    `<dt>报告文件</dt><dd><code>${esc((report.session || {}).report || "")}</code></dd>` +
    `</dl>` +
    `<details class="tech-note"><summary>▸ 读数提醒与 caveats</summary><div class="tech-body">${esc(resolution.note || "")}<ul>${caveats}</ul></div></details>` +
    `<div class="actions">` +
    `<button class="btn lg primary" data-nav="twin_setup">再测一次</button>` +
    `<button class="btn lg ghost" data-nav="home">返回首页</button>` +
    `</div>` +
    `</div></div></div>`
  );
}

function renderPlacementSummary() {
  const snap = S.snap || {};
  const p = snap.placement || {};
  const report = p.report;
  if (!report) {
    return (
      `<div class="screen"><div class="wrap"><div class="result-card">` +
      `<div class="big-outcome">未完成任何一局</div>` +
      `<div class="actions"><button class="btn lg primary" data-nav="place_setup">重新开始</button>` +
      `<button class="btn lg ghost" data-nav="home">返回首页</button></div></div></div></div>`
    );
  }
  const human = report.human;
  const nearest = report.nearest_level || {};
  const weights = (report.channels || {}).weights || {};
  const bandLabel =
    report.band === "placed" ? "已定级（±50 内）" : report.band === "provisional" ? "临时 provisional" : "粗略 coarse";
  const rows = (report.plan && report.plan.played ? report.plan.played : [])
    .map(
      (r) =>
        `<tr><td>#${r.index + 1}</td><td>${esc(oppLabel(r.opponent_id))}</td><td>${r.seat}</td>` +
        `<td>${r.scores[r.seat]}:${r.scores[1 - r.seat]}</td><td>${r.result === "win" ? "胜" : r.result === "loss" ? "负" : "平"}</td>` +
        `<td>${r.posterior_mu == null ? "—" : fmt(r.posterior_mu)}</td></tr>`
    )
    .join("");
  return (
    `<div class="screen"><div class="wrap"><div class="result-card">` +
    `<div class="big-outcome">定级报告</div>` +
    `<div class="ci-big">${fmt(human.mu)} ± ${fmt(human.ci_half_width)}<small> （95% CI，${human.n} 局）</small></div>` +
    `<div class="modebar" style="padding:6px 0">` +
    `<span class="badge gold">${bandLabel}</span>` +
    `<span class="badge">最近档 ${esc(oppLabel(nearest.id) || "—")} (${fmt(nearest.mu)})</span>` +
    `<span class="badge">停止原因 ${esc((report.stop || {}).reason || "—")}</span>` +
    `</div>` +
    `<dl class="kv">` +
    `<dt>轨迹 / 结果权重</dt><dd>${weights.trace == null ? "—" : fmt(weights.trace, 2)} / ${weights.result == null ? "—" : fmt(weights.result, 2)}</dd>` +
    `<dt>会话目录</dt><dd><code>${esc((report.session || {}).directory || p.session_dir || "")}</code></dd>` +
    `<dt>报告文件</dt><dd><code>${esc((report.session || {}).report || "")}</code></dd>` +
    `</dl>` +
    `<table class="games"><thead><tr><th>局</th><th>对手</th><th>座位</th><th>比分</th><th>结果</th><th>后验 μ</th></tr></thead><tbody>${rows}</tbody></table>` +
    `<div class="actions">` +
    `<button class="btn lg primary" data-nav="place_setup">再测一次</button>` +
    `<button class="btn lg" data-nav="free_setup">去自由对战</button>` +
    `<button class="btn lg ghost" data-nav="home">返回首页</button>` +
    `</div>` +
    `</div></div></div>`
  );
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
        `<tr><td>#${r.index + 1}</td><td>${esc(oppLabel(r.opponent_id))} (μ${round2(r.opponent_mu)})</td>` +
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

function renderCareer() {
  const prof = S.profile || {};
  const stats = prof.stats || {};
  const cr = prof.current_rank;
  const tier = (cr && cr.tier) || { icon: "🎯", label: "尚未定级", color: "#ffe28a" };
  const catalog = prof.achievement_catalog || [];
  const unlockedMap = prof.achievements || {};
  const savedScores = prof.saved_scores || [];
  const winRate = stats.games_played ? Math.round((100 * (stats.wins || 0)) / stats.games_played) : 0;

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
    : `<tr><td colspan="5" style="color:var(--ink-muted)">尚未保存排位成绩；完成一轮排位后点击「保存本次成绩」即可永久记录。</td></tr>`;

  return (
    `<div class="screen"><div class="wrap">` +
    topNav("荣誉殿堂 · 排位与成就", true) +
    `<div class="setup-card" style="margin-bottom:16px">` +
    `<div class="rank-hero">` +
    `<div class="tier-crest lg">${esc(tier.icon || "🎯")}</div>` +
    `<div class="rank-hero-copy" style="flex:1">` +
    `<div class="rank-tier-name" style="color:${esc(tier.color || "#ffe28a")}">${esc(prof.player_name || "牌桌挑战者")} · ${esc(tier.label)}</div>` +
    `<div class="career-meta">${cr ? `当前排位分 μ ${fmt(cr.mu)} ± ${fmt(cr.ci_half_width)} · 已打 ${cr.games_played || 0} 局` : "完成极速定级即可解锁段位徽章"}</div>` +
    `<div class="name-row">` +
    `<input type="text" id="player-name-input" maxlength="24" value="${esc(S.setup.playerNameDraft || prof.player_name || "")}" placeholder="输入你的昵称">` +
    `<button class="btn sm" data-nav="save-player-name">保存昵称</button>` +
    (cr ? `<button class="btn sm primary" data-nav="continue_career">继续排位</button>` : `<button class="btn sm primary" data-nav="place_setup">去定级</button>`) +
    `</div>` +
    `</div></div>` +
    `<div class="career-stats-grid">` +
    `<div class="career-stat-box"><b>${stats.games_played || 0}</b><span>总对局</span></div>` +
    `<div class="career-stat-box"><b>${winRate}%</b><span>胜率 (${stats.wins || 0}胜)</span></div>` +
    `<div class="career-stat-box"><b>${stats.best_streak || 0}</b><span>最高连胜</span></div>` +
    `<div class="career-stat-box"><b>${stats.best_score || 0}</b><span>单局最高分</span></div>` +
    `<div class="career-stat-box"><b>${prof.peak_mu != null ? fmt(prof.peak_mu) : "—"}</b><span>排位峰值 μ</span></div>` +
    `<div class="career-stat-box"><b>${(stats.tables_won || []).length}</b><span>已征服牌桌</span></div>` +
    `</div>` +
    `</div>` +
    `<div class="setup-card" style="margin-bottom:16px">` +
    `<div class="section-label"><span>成就徽章（${Object.keys(unlockedMap).length}/${catalog.length}）</span><span class="badge gold">本地持久存档</span></div>` +
    `<div class="ach-grid">${achHTML}</div>` +
    `</div>` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>已保存的排位成绩（${savedScores.length}）</span>` +
    `<button class="btn sm danger" data-nav="reset-profile">清空本地档案</button></div>` +
    `<table class="games"><thead><tr><th>保存时间</th><th>段位记录</th><th>排位分</th><th>局数</th><th>操作</th></tr></thead><tbody>${savedRows}</tbody></table>` +
    `</div>` +
    `</div></div>`
  );
}

function screenHTML() {
  const snap = S.snap;
  switch (S.screen) {
    case "free_setup": return renderFreeSetup();
    case "place_setup": return renderPlaceSetup();
    case "twin_setup": return renderTwinSetup();
    case "career": return renderCareer();
    case "game": return renderTable(snap);
    case "result": return renderResult();
    case "round": return renderRound();
    case "ranking_summary": return renderRankingSummary();
    case "placement_summary": return renderPlacementSummary();
    case "twin_summary": return renderTwinSummary();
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
  else if (phase === "session_over") {
    if (snap.mode === "twin") S.screen = "twin_summary";
    else if (snap.mode === "ranking") S.screen = "ranking_summary";
    else S.screen = "placement_summary";
  }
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
  const useSearch = Boolean(
    isClassic && S.cfg && S.cfg.search && s.useSearch && !(activeGroup && activeGroup.anchor)
  );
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
  if (s.rankEngine === "classic" && !overrideContinue) {
    await startPlacement();
    return;
  }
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
    toast(`已保存昵称：${prof.player_name}`, true);
    render();
  } catch (error) {
    toast(error.message);
  }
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
  const n = Math.max(2, Math.min(10, Number(nextN || 2)));
  const maxH = maxHandForPlayers(n);
  const h = Math.max(5, Math.min(maxH, Number(nextH || 7)));
  S.setup.numPlayers = n;
  S.setup.handSize = h;
  if (S.setup.seat >= n) S.setup.seat = -1;
  if (!isClassicTable(n, h)) {
    S.setup.useSearch = false;
    const ok = S.setup.customSpec
      ? isCustomSpecUniversal(S.setup.customSpec)
      : isUniversalOpponent(
          ((S.cfg && S.cfg.opponents) || []).find((o) => o.id === S.setup.opponent)
        );
    if (!ok) {
      const u = pickBestUniversalOpponent();
      if (u) {
        if (u.path) {
          S.setup.customSpec = u.spec;
          S.setup.customLabel = u.id;
        } else {
          S.setup.customSpec = "";
          S.setup.customLabel = "";
          S.setup.opponent = u.id;
        }
        toast(`已自动切换为通用模型：${oppLabel(u)}（支持 ${n}×${h}）`, true);
      }
    }
  }
}

async function quickPlay() {
  const top = bestManifestOpponent();
  if (top && Number(top.mu || 0) > 0 && isSpecPlayable(top.spec, top.anchor)) {
    S.setup.customSpec = "";
    S.setup.customLabel = "";
    S.setup.opponent = top.id;
    S.setup.useSearch = Boolean(top.spec && top.spec.startsWith("rolloutt:"));
    S.setup.seed = "";
    applyPinnedSearch(top.id);
    await startFree();
    return;
  }
  const champ = bestLocalChampion();
  if (champ) {
    S.setup.customSpec = champ.spec;
    S.setup.customLabel = champ.id;
    S.setup.useSearch = false;
    S.setup.seed = "";
    await startFree();
    return;
  }
  if (top) {
    S.setup.customSpec = "";
    S.setup.customLabel = "";
    S.setup.opponent = top.id;
    S.setup.useSearch = false;
    S.setup.seed = "";
    await startFree();
    return;
  }
  S.screen = "free_setup";
  render();
}

async function startPlacement() {
  const s = S.setup;
  S.busy = true;
  render();
  try {
    const seed = s.seed === "" ? null : s.seed;
    const payload = {
      mode: "placement",
      games: s.games,
      use_prior: s.usePrior,
      seed,
    };
    apply(await api("/api/start", payload));
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

async function startTwin() {
  const s = S.setup;
  S.busy = true;
  render();
  try {
    apply(await api("/api/start", {
      mode: "twin",
      pairs: s.twinPairs,
      seed: s.twinSeed === "" ? null : s.twinSeed,
    }));
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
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
    const presetNhEl = event.target.closest("[data-preset-n]");
    if (presetNhEl) {
      setUniversalTable(Number(presetNhEl.dataset.presetN), Number(presetNhEl.dataset.presetH));
      render();
      return;
    }
    const nStepEl = event.target.closest("[data-n-step]");
    if (nStepEl) {
      setUniversalTable(Number(S.setup.numPlayers) + Number(nStepEl.dataset.nStep), S.setup.handSize);
      render();
      return;
    }
    const hStepEl = event.target.closest("[data-h-step]");
    if (hStepEl) {
      setUniversalTable(S.setup.numPlayers, Number(S.setup.handSize) + Number(hStepEl.dataset.hStep));
      render();
      return;
    }
    const rankEngineEl = event.target.closest("[data-rank-engine]");
    if (rankEngineEl) {
      S.setup.rankEngine = rankEngineEl.dataset.rankEngine;
      render();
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
    const gamesEl = event.target.closest("[data-games]");
    if (gamesEl) {
      S.setup.games = Number(gamesEl.dataset.games);
      render();
      return;
    }
    const twinPairsEl = event.target.closest("[data-twin-pairs]");
    if (twinPairsEl) {
      S.setup.twinPairs = Number(twinPairsEl.dataset.twinPairs);
      render();
      return;
    }
    const priorEl = event.target.closest("[data-prior]");
    if (priorEl) {
      S.setup.usePrior = priorEl.dataset.prior === "1";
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
    if (event.target.id === "twin-seed-input") S.setup.twinSeed = event.target.value;
    if (event.target.id === "twin-pairs-input") S.setup.twinPairs = Number(event.target.value);
    if (event.target.id === "player-name-input") S.setup.playerNameDraft = event.target.value;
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
    case "twin_setup":
      S.screen = "twin_setup";
      render();
      break;
    case "career":
      S.screen = "career";
      render();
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
      S.setup.rankEngine = "fast";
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
    case "reset-profile":
      resetProfile();
      break;
    case "start_placement":
      startPlacement();
      break;
    case "start_twin":
      startTwin();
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
    // Sync persistent profile between server profile.json and browser localStorage
    const srvProf = S.cfg.profile;
    const srvEmpty =
      !srvProf ||
      (!srvProf.current_rank &&
        !(srvProf.saved_scores || []).length &&
        !((srvProf.stats || {}).games_played));
    if (srvEmpty && localProf && localProf.schema === "seven523.profile.v1") {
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
    if (S.cfg.twin && Number(S.cfg.proto_version || 0) < 4) {
      S.cfg.twin = null;
      toast("服务端进程较旧（无 twin 支持）：请重启 web_twin.py；已隐藏 twin 模式");
    }
    if (S.cfg.plugin && Number(S.cfg.proto_version || 0) < 6) {
      S.cfg.plugin = null;
      toast("服务端进程较旧（无 v6 插件能力）：请重启 7g523-web；已隐藏插件信息");
    }
    const top = bestManifestOpponent();
    const champ = bestLocalChampion();
    if (top && Number(top.mu || 0) > 0 && isSpecPlayable(top.spec, top.anchor)) {
      S.setup.opponent = top.id;
      S.setup.customSpec = "";
      S.setup.customLabel = "";
      S.setup.useSearch = Boolean(top.spec && top.spec.startsWith("rolloutt:"));
    } else if (champ) {
      S.setup.customSpec = champ.spec;
      S.setup.customLabel = champ.id;
      S.setup.customInput = champ.path;
      S.setup.useSearch = false;
    } else {
      const first = (S.cfg.opponents || [])[0];
      S.setup.opponent = first ? first.id : "random";
      S.setup.useSearch = false;
    }
    S.setup.usePrior = Boolean(S.cfg.prior);
    if (S.cfg.search) S.setup.search = defaultSearch(S.cfg.search);
    if (S.cfg.twin) S.setup.twinPairs = Number(S.cfg.twin.default_pairs || 30);
  }
  render();
}

boot();
