/* 7g523-web — the 牌桌 page.
 *
 * The server exposes the real engine and the real ranking session as JSON;
 * this file is presentation plus one fetch helper.  No framework, no build
 * step: open the page the server prints and play. */

"use strict";

const SUIT_BY_LABEL = { "♦": 0, "♣": 1, "♥": 2, "♠": 3 };
const PROFILE_STORAGE_KEY = "seven523.profile.v1";

const S = {
  cfg: null,
  profile: null,
  snap: null,
  screen: "home",
  setup: {
    opponent: "lv3",
    numPlayers: 2,
    handSize: 7,
    seat: -1, // -1 = random seat
    seed: "",
    usePrior: true,
    estimate: false,
    counter: true,
    rankContinue: true,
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
  poster: null, // { dataUrl, filename }
  legendPassedModal: null, // { wins, losses, history, maxGames, mu, oppName }
  activeCallout: null, // { kind, title, detail, id }
  lastHighlightSeq: 0,
  lastMatchPointKey: "",
  lastSweepKey: "",
  lastTrialPassedKey: "",
  careerTab: "achievements", // achievements | ranks | stats
  traceFilter: "all", // all | ranking | free
  traceSort: "desc", // desc | asc
  trendSelectedIdx: null,
  statsExpanded: {}, // { "2": true, "3": false, ... }
  editingName: false,
  advOpen: {
    free: false,
    rank: false,
    acct: false,
    resultDetails: false,
  },
  replay: {
    data: null,
    step: 0,
    revealAll: true,
    showAdvisor: true,
    source: null,
    playing: false,
    speed: 1,
    returnTo: "career",
  },
};

let replayTimer = null;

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

function syncActiveAccountFromProfile(prof) {
  if (!prof || typeof prof !== "object" || !S.accountState) return;
  const activeName = S.accountState.active_account;
  if (!activeName) return;
  const stats = prof.stats || {};
  const achCount = prof.achievements ? Object.keys(prof.achievements).length : 0;
  const patch = {
    current_rank: prof.current_rank || null,
    peak_mu: prof.peak_mu != null ? prof.peak_mu : null,
    games_played: Number(stats.games_played || 0),
    wins: Number(stats.wins || 0),
    losses: Number(stats.losses || 0),
    best_streak: Number(stats.best_streak || 0),
    achievements_count: achCount,
  };
  if (S.accountState.current && S.accountState.current.username === activeName) {
    Object.assign(S.accountState.current, patch);
  }
  if (Array.isArray(S.accountState.accounts)) {
    for (const a of S.accountState.accounts) {
      if (a && (a.active || a.username === activeName)) {
        Object.assign(a, patch);
      }
    }
  }
}

function saveLocalProfile(prof) {
  if (!prof || typeof prof !== "object") return;
  S.profile = prof;
  S.setup.playerNameDraft = prof.player_name || "";
  syncActiveAccountFromProfile(prof);
  try {
    window.localStorage.setItem(profileStorageKey(), JSON.stringify(prof));
  } catch (_err) {
    // ignore storage quota errors
  }
}

function syncUsePriorFromProfile() {
  const prefs = S.profile && S.profile.preferences;
  const hasPrior = Boolean(S.cfg && S.cfg.prior);
  if (prefs && typeof prefs.use_prior === "boolean") {
    S.setup.usePrior = hasPrior ? prefs.use_prior : false;
  } else {
    S.setup.usePrior = hasPrior;
  }
}

function applyAccountPayload(data) {
  if (!data) return;
  if (data.account_state) S.accountState = data.account_state;
  if (data.profile) saveLocalProfile(data.profile);
  S.setup.rankContinue = Boolean(S.profile && S.profile.current_rank);
  syncUsePriorFromProfile();
}

function isRandomSpec(spec) {
  return !spec || spec === "random" || spec === "strongest";
}

function isUniversalOpponent(entry) {
  if (!entry) return false;
  if (isRandomSpec(entry.spec)) return true;
  if (entry.universal === true) return true;
  return false;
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

function fmtSigned(value, digits) {
  if (value == null || Number.isNaN(Number(value))) return "—";
  const number = Number(value);
  return (number > 0 ? "+" : "") + number.toFixed(digits == null ? 1 : digits);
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

function defaultManifestOpponent() {
  const opps = (S.cfg && S.cfg.opponents) || [];
  const playable = opps.filter((o) => isSpecPlayable(o.spec, o.anchor));
  if (!playable.length) return null;
  const lv3 = playable.find(
    (o) => String(o.id || "").toLowerCase() === "lv3" || /lv\.?\s*3\b/i.test(String(o.label || ""))
  );
  if (lv3) return lv3;
  const sorted = playable.slice().sort((a, b) => Number(a.mu || 0) - Number(b.mu || 0));
  return sorted[Math.floor(sorted.length / 2)];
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
  return (
    `<div class="hand ${extraClass || ""}">` +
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
  const played = Array.isArray(snap.played_labels)
    ? new Set(snap.played_labels)
    : new Set(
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
      ? "排位赛"
      : "自由对战";
  const nP = Number(snap.num_players || 2);
  const hS = Number(snap.hand_size || 7);
  const tableBadge = `<span class="badge ${nP > 2 || hS > 7 ? "sky" : ""}">${nP}人 · ${hS}张</span>`;
  const opp = snap.opponent;
  const oppBadge = opp
    ? `<span class="badge">${esc(oppLabel(opp))}</span>`
    : "";
  return (
    `<div class="modebar">` +
    `<span class="badge gold">${modeLabel}</span>` +
    tableBadge +
    oppBadge +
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

function seatBox(snap, seat, compact, roleTag, opts) {
  const openCards = opts && opts.openCards ? sortHandCards(opts.openCards) : null;
  const count = openCards ? openCards.length : ((snap.hand_counts || [])[seat] || 0);
  const last = opts && "lastPlay" in opts ? opts.lastPlay : lastPlayOf(snap, seat);
  const handBlock = count > 0
    ? `<div class="oppo-cards">${
        openCards
          ? cardsRow(openCards, "mini")
          : Array.from({ length: count }, () => `<div class="card mini back"></div>`).join("")
      }</div>`
    : "";
  const isTurn = opts && "activeTurn" in opts
    ? Boolean(opts.activeTurn)
    : (snap.current === seat && snap.phase === "human");
  return (
    `<div class="seat-box ${compact ? "compact" : ""} ${isTurn ? "active-turn" : ""}">` +
    `<div class="seat-score"><b>${snap.scores[seat]}</b><small>分</small></div>` +
    `<div style="min-width:0">` +
    `<div class="who">${esc(snap.names[seat] || "座位" + seat)}${roleTag ? ` <span class="badge" style="padding:0 5px;font-size:10px">${roleTag}</span>` : ""}</div>` +
    `<div class="meta">余 ${count} 张` +
    (last ? ` · ${esc(last.label)}` : "") +
    `</div>` +
    `</div>` +
    revealSlot(snap, seat) +
    handBlock +
    `</div>`
  );
}

function renderOpponentsBar(snap, seatOptsFn) {
  const n = Number(snap.num_players || 2);
  const h = Number(snap.human_seat || 0);
  if (n <= 2) {
    const oppSeat = 1 - h;
    return seatBox(snap, oppSeat, false, "", seatOptsFn ? seatOptsFn(oppSeat) : null);
  }
  const items = [];
  for (let rel = 1; rel < n; rel++) {
    const sIdx = (h + rel) % n;
    items.push(seatBox(snap, sIdx, true, relativeSeatRole(rel, n), seatOptsFn ? seatOptsFn(sIdx) : null));
  }
  return `<div class="opp-strip">${items.join("")}</div>`;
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

function trialPipsHTML(wins, losses, history = [], maxGames = 5) {
  const decided = Array.isArray(history) ? history.filter((x) => x === "W" || x === "L") : [];
  const slots = [];
  if (decided.length > 0) {
    for (let i = 0; i < maxGames; i++) {
      const ch = decided[i];
      if (ch === "W") slots.push(`<span class="trial-pip w" title="胜">✓</span>`);
      else if (ch === "L") slots.push(`<span class="trial-pip l" title="负">✕</span>`);
      else slots.push(`<span class="trial-pip empty"></span>`);
    }
  } else {
    for (let i = 0; i < maxGames; i++) {
      if (i < wins) slots.push(`<span class="trial-pip w" title="胜">✓</span>`);
      else if (i < wins + losses) slots.push(`<span class="trial-pip l" title="负">✕</span>`);
      else slots.push(`<span class="trial-pip empty"></span>`);
    }
  }
  return `<div class="trial-pips">${slots.join("")}</div>`;
}

function trialBannerHTML(rec, trial) {
  const ev = rec && rec.trial_event;
  if (!ev && !(trial && trial.active)) return "";
  const w = ev ? Number(rec.trial_wins || 0) : Number((trial && trial.wins) || 0);
  const l = ev ? Number(rec.trial_losses || 0) : Number((trial && trial.losses) || 0);
  const hist = ev ? (rec.trial_history || []) : ((trial && trial.history) || []);
  const target = Number((trial && trial.target_wins) || 3);
  const maxG = Number((trial && trial.max_games) || 5);
  if (ev === "passed") {
    return (
      `<div class="trial-banner passed">` +
      `<div>🏆 <b>渡劫成功！晋升 ⚡ 传说牌圣！</b>（${w} 胜 ${l} 负击败 Lv.6 万象宗师）</div>` +
      trialPipsHTML(w, l, hist, maxG) +
      `</div>`
    );
  }
  if (ev === "failed") {
    return (
      `<div class="trial-banner failed">` +
      `<div>🔥 <b>传说渡劫未成（${w} 胜 ${l} 负）</b> · 排位分暂退至 255.0，再赢 2–3 局即可再次渡劫！</div>` +
      trialPipsHTML(w, l, hist, maxG) +
      `</div>`
    );
  }
  if (ev === "entered") {
    return (
      `<div class="trial-banner active">` +
      `<div>⚡ <b>触发传说渡劫赛！</b> 排位分已达 260 门槛——对阵 <b>Lv.6 万象宗师</b> 五局三胜（Bo${maxG}，渡劫期间不触发保护卡），先胜 ${target} 局即登顶传说牌圣！</div>` +
      trialPipsHTML(0, 0, [], maxG) +
      `</div>`
    );
  }
  const need = Math.max(1, target - w);
  const drawNote = rec && rec.result === "draw" ? "（本局平局不计胜负）" : "";
  return (
    `<div class="trial-banner active">` +
    `<div>⚡ <b>传说渡劫赛（Bo${maxG}）</b>：<b>${w} 胜 ${l} 负</b> · 还差 <b>${need}</b> 胜晋升传说牌圣${drawNote}</div>` +
    trialPipsHTML(w, l, hist, maxG) +
    `</div>`
  );
}

function shieldBannerHTML(rec, shields) {
  if (!rec) return "";
  const parts = [];
  if (rec.shield_used) {
    const saved = rec.unprotected_delta_mu ? `（已抵消 ${fmtSigned(rec.unprotected_delta_mu, 1)} 分）` : "";
    parts.push(`<div class="shield-banner active">🛡️ <b>段位保护卡生效！</b> 本局免于掉段${saved}</div>`);
  }
  if (Number(rec.shields_earned || 0) > 0) {
    parts.push(`<div class="shield-banner earned">🎁 <b>获得 +${Number(rec.shields_earned)} 张段位保护卡！</b></div>`);
  }
  const bg = Number(rec.bravery_gained || 0);
  const sh = shields || {};
  const cards = sh.cards != null ? Number(sh.cards) : Number(rec.shields_after || 0);
  const maxC = Number(sh.max_cards || 1);
  const brav = sh.bravery != null ? Number(sh.bravery) : null;
  const target = Number(sh.bravery_target || 100);
  const reasons = Array.isArray(rec.shield_reasons) && rec.shield_reasons.length
    ? ` · ${rec.shield_reasons.map((x) => esc(x)).join(" / ")}`
    : "";
  if (bg > 0 || rec.shield_used || Number(rec.shields_earned || 0) > 0) {
    const bravText = cards >= maxC
      ? " · 勇者积分 <b>已满（持卡暂停累积）</b>"
      : (brav != null ? ` · 勇者积分 ${bg > 0 ? `+${bg} → ` : ""}<b>${brav}/${target}</b>` : "");
    parts.push(
      `<div class="shield-meta">🛡️ 保护卡 <b>${cards}/${maxC}</b>${bravText}${reasons}</div>`
    );
  }
  return parts.join("");
}

function formatRecordDelta(r) {
  if (r && r.trial_event === "passed") {
    return `<span class="rank-delta trial-pass">⚡ 渡劫成功</span>`;
  }
  if (r && r.trial_event === "failed") {
    return `<span class="rank-delta trial-fail">渡劫未成</span>`;
  }
  if (r && r.trial_event === "progress") {
    return `<span class="rank-delta trial">⚡ 渡劫 ${r.trial_wins}-${r.trial_losses}</span>`;
  }
  if (r && r.trial_event === "entered") {
    return `${formatDeltaBadge(r.delta_mu)} <span class="rank-delta trial">⚡ 渡劫开启</span>`;
  }
  if (r && r.shield_used) {
    return `<span class="rank-delta shield">🛡️ 免扣</span>`;
  }
  return formatDeltaBadge(r ? r.delta_mu : 0);
}

function rankingPanel(snap) {
  const rk = snap.ranking;
  if (!rk) return "";
  const est = rk.estimate || {};
  const tier = est.tier || {};
  const sh = rk.shields || {};
  const trial = rk.legend_trial || {};
  const inTrial = Boolean(trial.active);
  const shCards = Number(sh.cards || 0);
  const shMax = Number(sh.max_cards || 1);
  const shSuffix = inTrial ? " (渡劫禁用)" : " (掉段触发)";
  const rows = (rk.records || [])
    .slice(-5)
    .map(
      (r) =>
        `<div class="record-row"><span>#${r.index + 1} ${esc(oppLabel(r.opponent_id))}</span>` +
        `<span class="${r.result === "win" ? "w" : r.result === "loss" ? "l" : "d"}">` +
        `${r.scores[r.seat]}:${r.scores[1 - r.seat]} ${formatRecordDelta(r)}</span></div>`
    )
    .join("");
  const w = Number(trial.wins || 0);
  const l = Number(trial.losses || 0);
  const isMatchPoint = inTrial && (w === 2 || l === 2);
  const mpBadge = isMatchPoint
    ? `<span class="mp-chip">${w === 2 && l === 2 ? "⚡ 决胜赛点" : (w === 2 ? "⚡ 晋级赛点" : "🔥 生死赛点")}</span>`
    : "";
  return (
    `<section class="panel progress-panel">` +
    `<h2>${inTrial ? `⚡ 传说渡劫赛 ${mpBadge}` : `排位赛 ${tier.icon ? esc(tier.icon) : ""}`}</h2>` +
    (inTrial
      ? `<div class="trial-panel-box ${isMatchPoint ? "match-point" : ""}">` +
        `<div class="metric"><span>Bo${Number(trial.max_games || 5)} 进度</span><b>${w} 胜 ${l} 负</b></div>` +
        trialPipsHTML(w, l, trial.history || [], Number(trial.max_games || 5)) +
        `</div>`
      : "") +
    (rk.use_prior === false ? `<div class="metric"><span>计分模式</span><b>仅看得分</b></div>` : "") +
    `<div class="metric"><span>当前段位</span><b style="color:${esc(tier.color || "#ffe28a")}">${esc(tier.label || "定级中")}</b></div>` +
    `<div class="metric"><span>排位分</span><b>${fmt(est.mu)}</b></div>` +
    `<div class="metric"><span>🛡️ 保护卡</span><b>${shCards}/${shMax}${shSuffix}</b></div>` +
    (inTrial ? "" : `<div class="bar"><i style="width:${Number(tier.progress_pct || 0)}%"></i></div>`) +
    (rows ? `<div class="record-list">${rows}</div>` : `<small>${inTrial ? `对阵 Lv.6 万象宗师，先胜 ${Number(trial.target_wins || 3)} 局晋升传说牌圣。` : "本局结束后自动更新并保存排位分。"}</small>`) +
    `</section>`
  );
}

function estimatePanel(snap) {
  if (!snap || snap.mode === "ranking") return "";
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
  if (!snap || snap.mode === "ranking") return "";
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
  const shakeFelt =
    S.activeCallout &&
    (S.activeCallout.kind === "big_bomb" ||
      S.activeCallout.kind === "counter_bomb" ||
      S.activeCallout.kind === "big_dig");
  return (
    `<div class="va">` +
    `<div class="va-top">${modeBar(snap)}</div>` +
    `<div class="va-board">` +
    `<div class="va-opp">${renderOpponentsBar(snap)}</div>` +
    `<div class="va-felt ${S.showLogA ? "with-log" : ""} ${shakeFelt ? "felt-shake" : ""}">` +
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

function renderCareerBanner() {
  const prof = S.profile;
  if (!prof) return "";
  const cr = prof.current_rank;
  const stats = prof.stats || {};
  const activeUser = S.accountState && S.accountState.active_account;
  const catalog = prof.achievement_catalog || [];
  const achTotal = catalog.length || 8;
  const achDone = catalog.length
    ? catalog.filter((a) => Boolean((prof.achievements || {})[a.id])).length
    : Object.keys(prof.achievements || {}).length;
  const winRate = stats.games_played ? Math.round((100 * (stats.wins || 0)) / stats.games_played) : 0;
  const tier = (cr && cr.tier) || { icon: "🎯", label: "尚未定级", color: "#ffe28a" };
  const summaryParts = [];
  if (stats.games_played) summaryParts.push(`${stats.games_played} 局 · ${winRate}% 胜`);
  summaryParts.push(`成就 ${achDone}/${achTotal}`);
  if (!activeUser) summaryParts.push("游客模式");
  const rightBtn = cr
    ? `<button class="btn sm primary" data-nav="continue_career">再来一局排位</button>`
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
    `<button class="mode-card" data-nav="replay_file">` +
    `<div class="mode-head"><h2>复盘回放</h2></div>` +
    `<p>打开本地单局回放文件（.json），支持逐手复盘与最强模型出牌评分。</p>` +
    `<div class="mode-foot">选择文件 →</div>` +
    `</button>` +
    `</div>` +
    `<input type="file" id="replay-file-input" accept=".json,application/json" hidden>` +
    `</div></div>`
  );
}

function opponentMuForPlayers(opp, numPlayers) {
  if (!opp) return 0;
  const byP = opp.mu_by_players;
  const key = String(numPlayers || 2);
  if (byP && byP[key] != null && Number.isFinite(Number(byP[key]))) {
    return Number(byP[key]);
  }
  return Number(opp.mu || 0);
}

function renderFreeSetup() {
  const s = S.setup;
  const nP = Math.max(2, Math.min(4, Number(s.numPlayers || 2)));
  const hS = Math.max(5, Math.min(9, Number(s.handSize || 7)));
  const allOpps = ((S.cfg && S.cfg.opponents) || []).slice();
  const univOpps = allOpps.filter((o) => isUniversalOpponent(o));
  const opps = (univOpps.length ? univOpps : allOpps).sort(
    (a, b) => opponentMuForPlayers(b, nP) - opponentMuForPlayers(a, nP)
  );
  const hasPerPlayerMu = opps.some(
    (o) => o.mu_by_players && o.mu_by_players[String(nP)] != null
  );
  const maxMu = Math.max(100, ...opps.map((o) => opponentMuForPlayers(o, nP)));
  const topOppId = opps.length ? opps[0].id : null;
  let hasUnavailableLadder = false;

  const ladderCards = opps
    .map((opp) => {
      const oppIsRandom = isRandomSpec(opp.spec);
      const playable = isSpecPlayable(opp.spec, opp.anchor);
      const unavailable = !oppIsRandom && !playable;
      if (unavailable) hasUnavailableLadder = true;
      const selected = s.opponent === opp.id;
      const mu = opponentMuForPlayers(opp, nP);
      const ratingText = oppIsRandom ? "基准" : `评分 ${round2(mu)}`;
      const pct = Math.max(6, Math.min(100, Math.round((100 * Math.max(0, mu)) / maxMu)));
      const isTop = !oppIsRandom && opp.id === topOppId && mu > 0;
      const label = oppLabel(opp);
      return (
        `<button class="opp-card ${isTop ? "featured" : ""} ${selected ? "selected" : ""}" data-opp="${esc(opp.id)}" title="${esc(label)}" ${unavailable ? "disabled" : ""}>` +
        `<div class="opp-card-head">` +
        `<span class="id">${esc(label)}</span>` +
        `<span class="opp-mu">${ratingText}</span>` +
        `</div>` +
        (unavailable ? `<div class="tag">需要安装运行环境</div>` : "") +
        `<div class="mu-bar"><i style="width:${pct}%"></i></div>` +
        `</button>`
      );
    })
    .join("");

  const currentSelectionLabel = oppLabel(s.opponent);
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
    `<div class="field"><label>记牌器</label>` +
    `<div class="seg">` +
    `<button data-counter="0" class="${s.counter ? "" : "on"}">关闭</button>` +
    `<button data-counter="1" class="${s.counter ? "on" : ""}">开启</button>` +
    `</div><small>对局右侧显示已出与未见牌统计。</small></div>` +
    `<div class="field"><label>AI 局势提示</label>` +
    `<div class="seg">` +
    `<button data-estimate="0" class="${s.estimate ? "" : "on"}">关闭</button>` +
    `<button data-estimate="1" class="${s.estimate ? "on" : ""}">开启</button>` +
    `</div><small>对局右侧显示预估得分与胜率参考。</small></div>` +
    `<div class="field"><label>发牌种子（可选）</label>` +
    `<input type="text" id="seed-input" value="${esc(s.seed)}" placeholder="留空则随机，如 42"></div>`;

  return (
    `<div class="screen"><div class="wrap">` +
    topNav("自由对战", true) +
    `<div class="setup-grid">` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>选择对手</span><span class="badge">${hasPerPlayerMu ? `${nP}人桌评分 · ` : ""}${opps.length} 档难度</span></div>` +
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

  const sh = (prof && prof.shields) || {};
  const shCards = Number(sh.cards || 0);
  const shMax = Number(sh.max_cards || 1);
  const shBrav = Number(sh.bravery || 0);
  const shTarget = Number(sh.bravery_target || 100);
  const trial = (prof && prof.legend_trial) || {};
  const trialActive = Boolean(trial.active && cr && s.rankContinue);

  const rankAdvBody =
    (cr
      ? `<div class="field"><label>排位进度</label><div class="seg">` +
        `<button data-rank-continue="1" class="${s.rankContinue ? "on" : ""}">继续冲分</button>` +
        `<button data-rank-continue="0" class="${s.rankContinue ? "" : "on"}">重新定级</button>` +
        `</div></div>`
      : "") +
    `<div class="field"><label>轨迹先验</label>` +
    `<div class="seg">` +
    `<button data-prior="1" class="${s.usePrior ? "on" : ""}" ${prior ? "" : "disabled"}>开启（推荐）</button>` +
    `<button data-prior="0" class="${s.usePrior ? "" : "on"}">仅看得分</button>` +
    `</div><small>${
      s.usePrior
        ? "前 5 局定级结合出牌质量加速定位，并温和修正发牌牌运（胜负方向严格单调）。"
        : "已开启仅看得分：关闭轨迹先验与牌运修正，仅按对局胜负与分差计算排位分。"
    }</small></div>`;

  const shieldFull = shCards >= shMax;
  const shieldLobbyHTML =
    `<div class="rank-shield-row">` +
    `<div class="rank-shield-head">` +
    `<span>🛡️ 段位保护卡 <b>${shCards}/${shMax}</b> <small class="muted-cell">（仅掉段自动生效）</small></span>` +
    (shieldFull
      ? `<span class="muted-cell">勇者积分 <b>已满（暂停累积）</b></span>`
      : `<span class="muted-cell">勇者积分 <b>${shBrav}/${shTarget}</b></span>`) +
    `</div>` +
    `<div class="bar bar-shield"><i style="width:${shieldFull ? 100 : Math.min(100, Math.round((shBrav / Math.max(1, shTarget)) * 100))}%"></i></div>` +
    `<small class="muted-cell">满 ${shTarget} 勇者积分或首次升段自动获得（每账号最多 ${shMax} 张，持卡暂停累积）；渡劫赛与中途退出不生效。</small>` +
    `</div>`;

  const trialLobbyHTML = trialActive
    ? `<div class="trial-banner active" style="margin-top:12px">` +
      `<div class="trial-lobby-head"><span>⚡ <b>传说渡劫赛进行中（Bo${Number(trial.max_games || 5)}）</b></span>` +
      `<span><b>${Number(trial.wins || 0)} 胜 ${Number(trial.losses || 0)} 负</b> · 对阵 Lv.6 万象宗师</span></div>` +
      trialPipsHTML(Number(trial.wins || 0), Number(trial.losses || 0), trial.history || [], Number(trial.max_games || 5)) +
      `<small class="muted-cell">先胜 ${Number(trial.target_wins || 3)} 局晋升 ⚡ 传说牌圣；先负 ${Number(trial.target_wins || 3)} 局暂退至 255 分（渡劫期间不触发保护卡）。</small>` +
      `</div>`
    : "";

  const tier = (cr && cr.tier) || {};
  const stats = (prof && prof.stats) || {};
  let lobbyHTML = "";
  if (cr) {
    const hist = Array.isArray(cr.history) ? cr.history : [];
    const lastDelta = hist.length >= 2
      ? Number(hist[hist.length - 1].mu) - Number(hist[hist.length - 2].mu)
      : null;
    const allTiers = (S.cfg && S.cfg.rank_tiers) || [];
    const nextTier = tier.next_mu != null
      ? allTiers.find((t) => Number(t.min_mu) === Number(tier.next_mu))
      : null;
    const gap = tier.next_mu != null ? Math.max(0, Number(tier.next_mu) - Number(cr.mu)) : 0;
    const progressCap = tier.next_mu != null
      ? `距离 ${nextTier ? `${esc(nextTier.icon || "")} ${esc(nextTier.label)}` : "下一段位"} 还差 ${gap.toFixed(1)} 分`
      : "已达最高段位";
    const peakVal = prof && prof.peak_mu != null ? fmt(prof.peak_mu) : fmt(cr.mu);
    lobbyHTML =
      `<div class="rank-lobby">` +
      `<div class="rank-lobby-head">` +
      `<div class="tier-crest lg">${esc(tier.icon || "🏅")}</div>` +
      `<div class="rank-lobby-info">` +
      `<div class="rank-tier-name" style="color:${esc(tier.color || "#ffe28a")}">${esc(tier.label || "已定级")}</div>` +
      `<div class="rank-score-row">` +
      `<span class="rank-score-big">${fmt(cr.mu)}</span>` +
      (lastDelta != null ? formatDeltaBadge(lastDelta) : "") +
      `</div></div></div>` +
      `<div class="rank-progress-wrap">` +
      `<div class="bar"><i style="width:${Number(tier.progress_pct || 0)}%"></i></div>` +
      `<div class="rank-progress-cap">${progressCap}</div>` +
      `</div>` +
      `<div class="rank-lobby-stats">` +
      `<div class="career-stat-box"><b>${cr.games_played || 0}</b><span>排位局数</span></div>` +
      `<div class="career-stat-box"><b>${peakVal}</b><span>历史峰值</span></div>` +
      `<div class="career-stat-box"><b>${stats.current_streak || 0}</b><span>当前连胜</span></div>` +
      `</div></div>`;
  } else {
    lobbyHTML =
      `<div class="rank-lobby unranked">` +
      `<div class="rank-lobby-head">` +
      `<div class="tier-crest lg">🎯</div>` +
      `<div class="rank-lobby-info">` +
      `<div class="rank-tier-name">尚未定级</div>` +
      `<div class="rank-score-row"><span class="rank-score-big muted">—</span></div>` +
      `</div></div>` +
      `<p class="result-meta" style="margin:6px 0 0">完成 1 局即可获得排位分与段位，每局结束自动保存。</p>` +
      `</div>`;
  }
  return (
    `<div class="screen"><div class="wrap wrap-narrow">` +
    topNav("排位赛", true) +
    `<div class="setup-card">` +
    lobbyHTML +
    trialLobbyHTML +
    shieldLobbyHTML +
    `<button class="btn lg primary btn-block" data-nav="start_ranking" ${S.busy ? "disabled" : ""} style="margin-top:18px">` +
    `${cr && !s.rankContinue ? "重新定级" : (trialActive ? `继续传说渡劫赛 (${Number(trial.wins || 0)}-${Number(trial.losses || 0)})` : "开始排位")}</button>` +
    (!s.usePrior ? `<p class="result-meta" style="margin:8px 0 0;text-align:center">当前模式：仅看得分（已忽略轨迹先验与牌运修正）</p>` : "") +
    advToggleHTML("rank", "高级选项", rankAdvBody) +
    `</div>` +
    `</div></div>`
  );
}

/* -- screens: results -------------------------------------------------------- */

function sweepBannerHTML(scores, humanSeat, aborted = false) {
  if (aborted || !Array.isArray(scores) || scores.length < 2) return "";
  const hs = Number(humanSeat || 0);
  const myScore = Number(scores[hs] || 0);
  const othersZero = scores.every((v, idx) => idx === hs || Number(v || 0) === 0);
  if (myScore >= 100 && othersZero) {
    return `<div class="sweep-banner">🏆 <b>100:0 满贯横扫！</b> 零封对手，一分未失！</div>`;
  }
  return "";
}

function renderCalloutOverlay() {
  const c = S.activeCallout;
  if (!c) return "";
  return (
    `<div class="callout-overlay kind-${esc(c.kind)}" data-callout-id="${c.id}">` +
    `<div class="callout-card">` +
    `<div class="callout-title">${esc(c.title)}</div>` +
    (c.detail ? `<div class="callout-detail">${esc(c.detail)}</div>` : "") +
    `</div></div>`
  );
}

function renderLegendPassedModal() {
  const m = S.legendPassedModal;
  if (!m) return "";
  return (
    `<div class="modal-backdrop" data-close-legend-modal="1">` +
    `<div class="modal-card legend-pass-modal" role="dialog" aria-modal="true" aria-label="渡劫成功">` +
    `<div class="legend-pass-crest">⚡</div>` +
    `<div class="legend-pass-kicker">LEGEND ASCENDED</div>` +
    `<h2 class="legend-pass-title">渡劫成功 · 传说牌圣！</h2>` +
    `<p class="legend-pass-sub">以 <b>${m.wins} 胜 ${m.losses} 负</b> 力克 <b>${esc(m.oppName || "Lv.6 万象宗师")}</b>，正式登顶最高段位！</p>` +
    `<div style="display:flex;justify-content:center;margin:10px 0 14px">${trialPipsHTML(m.wins, m.losses, m.history, m.maxGames)}</div>` +
    `<div class="legend-pass-mu">当前排位分 μ <b>${fmt(m.mu)}</b></div>` +
    `<div class="actions" style="margin-top:18px;justify-content:center">` +
    `<button class="btn lg primary" data-nav="legend-modal-poster">🖼️ 生成传说海报</button>` +
    `<button class="btn lg ghost" data-nav="close-legend-modal">收下荣耀 <span class="kbd">Esc</span></button>` +
    `</div>` +
    `</div></div>`
  );
}

function renderPosterModal() {
  const p = S.poster;
  if (!p) return "";
  return (
    `<div class="modal-backdrop" data-close-poster="1">` +
    `<div class="modal-card poster-modal" role="dialog" aria-modal="true" aria-label="战绩海报">` +
    `<div class="modal-head">` +
    `<h2>🖼️ 战绩海报</h2>` +
    `<button class="btn sm ghost" data-nav="close-poster">关闭 <span class="kbd">Esc</span></button>` +
    `</div>` +
    `<div class="poster-preview-wrap"><img class="poster-preview-img" src="${p.dataUrl}" alt="7鬼523 战绩海报" /></div>` +
    `<div class="actions" style="margin-top:14px;justify-content:center">` +
    `<button class="btn lg primary" data-nav="download-poster">💾 保存 PNG</button>` +
    `<button class="btn lg" data-nav="copy-poster">📋 复制图片</button>` +
    `<button class="btn lg ghost" data-nav="close-poster">关闭</button>` +
    `</div>` +
    `</div></div>`
  );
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
  const detailsHTML =
    `<dl class="kv">` +
    `<dt>你的座位</dt><dd>${snap.human_seat} 号位</dd>` +
    `<dt>发牌种子</dt><dd>${snap.seed == null ? "—" : snap.seed}</dd>` +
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
    sweepBannerHTML(scores, snap.human_seat, aborted) +
    unlockBannerHTML(result.newly_unlocked || snap.newly_unlocked) +
    `<div class="actions">` +
    `<button class="btn lg primary" data-nav="rematch">再来一局</button>` +
    (!aborted ? `<button class="btn lg" data-nav="battle-poster">🖼️ 战绩海报</button>` : "") +
    (result.trace_path || snap.trace_path
      ? `<button class="btn lg" data-replay-path="${esc(result.trace_path || snap.trace_path)}">复盘回放</button>`
      : "") +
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
        `<td>${fmt(r.mu_before)} → <b>${fmt(r.mu_after)}</b> ${formatRecordDelta(r)}</td></tr>`
    )
    .join("");
  return (
    `<div class="screen"><div class="wrap"><div class="result-card">` +
    `<div class="big-outcome ${last.result === "win" ? "win" : last.result === "loss" ? "loss" : ""}">第 ${(last.index || 0) + 1}/${rk.games_total} 局 · ${label} ${formatRecordDelta(last)}</div>` +
    `<div class="scores"><div>你 <b>${(last.scores || [])[last.seat]}</b></div><div>${esc(oppLabel(last.opponent_id))} <b>${(last.scores || [])[1 - last.seat]}</b></div></div>` +
    sweepBannerHTML(last.scores, last.seat, Boolean(last.forfeited)) +
    trialBannerHTML(last, rk.legend_trial) +
    shieldBannerHTML(last, rk.shields) +
    unlockBannerHTML(snap.newly_unlocked) +
    `<div class="rank-hero">` +
    `<div class="tier-crest">${esc(tier.icon || "🏅")}</div>` +
    `<div class="rank-hero-copy">` +
    `<div class="rank-tier-name" style="color:${esc(tier.color || "#ffe28a")}">${esc(tier.label || "定级中")}</div>` +
    `<div class="career-meta">排位分 <b>${fmt(est.mu)}</b> · 本局变动 ${fmtSigned(last.delta_mu, 1)}${rk.use_prior === false ? " · 仅看得分" : ""} · 已自动保存</div>` +
    `<div class="bar" style="width:240px;max-width:65vw"><i style="width:${Number(tier.progress_pct || 0)}%"></i></div>` +
    `</div></div>` +
    `<table class="games"><thead><tr><th>局</th><th>对手</th><th>比分</th><th>结果</th><th>分数变化</th></tr></thead><tbody>${rows}</tbody></table>` +
    `<div class="actions">` +
    `<button class="btn lg primary" data-nav="continue">继续下一局</button>` +
    `<button class="btn lg" data-nav="battle-poster">🖼️ 战绩海报</button>` +
    (snap.trace_path
      ? `<button class="btn lg" data-replay-path="${esc(snap.trace_path)}">复盘回放</button>`
      : "") +
    `<button class="btn lg" data-nav="quit">先停在这里</button>` +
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
  const recs = report.records || [];
  const lastRec = recs[recs.length - 1] || null;
  const rows = recs
    .map(
      (r) =>
        `<tr><td>#${r.index + 1}</td><td>${esc(oppLabel(r.opponent_id))}</td>` +
        `<td>${r.scores[r.seat]}:${r.scores[1 - r.seat]}</td>` +
        `<td>${r.result === "win" ? "胜" : r.result === "loss" ? "负" : "平"}</td>` +
        `<td>${fmt(r.mu_before)} → <b>${fmt(r.mu_after)}</b> ${formatRecordDelta(r)}</td></tr>`
    )
    .join("");
  return (
    `<div class="screen"><div class="wrap">` +
    topNav("排位结算", true) +
    `<div class="result-card">` +
    `<div class="rank-hero">` +
    `<div class="tier-crest lg">${esc(tier.icon || "🏅")}</div>` +
    `<div class="rank-hero-copy">` +
    `<div class="rank-tier-name" style="color:${esc(tier.color || "#ffe28a")}">${esc(tier.label || "已定级")}</div>` +
    `<div class="ci-big">${fmt(h.mu)} <small>（本轮 ${h.n} 局）</small></div>` +
    `<div class="modebar" style="padding:4px 0">` +
    `<span class="badge green">✓ 进度已自动保存</span>` +
    (rk.use_prior === false ? `<span class="badge">仅看得分</span>` : "") +
    `<span class="badge gold">战绩 ${h.wins || 0}胜 ${h.losses || 0}负 ${h.draws || 0}平</span>` +
    formatDeltaBadge(h.net_delta) +
    `<span class="badge">最近档 ${esc(oppLabel(nearest.id) || "—")} (${fmt(nearest.mu)})</span>` +
    (peakMu != null ? `<span class="badge sky">历史峰值 μ ${fmt(peakMu)}</span>` : "") +
    `</div></div></div>` +
    (lastRec ? sweepBannerHTML(lastRec.scores, lastRec.seat, Boolean(lastRec.forfeited)) : "") +
    trialBannerHTML(lastRec, report.legend_trial || rk.legend_trial) +
    shieldBannerHTML(lastRec, report.shields || rk.shields) +
    unlockBannerHTML(snap.newly_unlocked) +
    `<table class="games"><thead><tr><th>局</th><th>对手</th><th>比分</th><th>结果</th><th>分数轨迹</th></tr></thead><tbody>${rows}</tbody></table>` +
    `<div class="actions">` +
    `<button class="btn lg primary" data-nav="extend-ranking" ${S.busy ? "disabled" : ""}>${
      (report.legend_trial && report.legend_trial.active)
        ? `继续渡劫赛 (${Number(report.legend_trial.wins || 0)}-${Number(report.legend_trial.losses || 0)})`
        : "再来一局"
    }</button>` +
    `<button class="btn lg" data-nav="battle-poster">🖼️ 战绩海报</button>` +
    (snap.trace_path
      ? `<button class="btn lg" data-replay-path="${esc(snap.trace_path)}">复盘回放</button>`
      : "") +
    `<button class="btn lg" data-nav="save-rank" ${saved || S.busy ? "disabled" : ""}>${saved ? "✓ 已记录生涯" : "记录生涯"}</button>` +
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
            `${cr ? esc(tier.label) : "未定级"} · ${a.games_played || 0} 局 (${wr}% 胜) · 成就 ${a.achievements_count || 0}/${(prof.achievement_catalog || []).length || 12}` +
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

function parsePlayersKey(tableKey) {
  const head = String(tableKey || "").trim().toLowerCase().split("x")[0];
  return /^\d+$/.test(head) && Number(head) > 0 ? String(Number(head)) : null;
}

function buildStatsByPlayers(stats, recentTraces) {
  const existing = stats && stats.by_players;
  if (existing && typeof existing === "object" && Object.keys(existing).length > 0) {
    return existing;
  }
  const byTable = (stats && stats.by_table) || {};
  const out = {};
  Object.keys(byTable).forEach((tk) => {
    const nk = parsePlayersKey(tk);
    if (!nk) return;
    const row = byTable[tk] || {};
    if (!out[nk]) {
      out[nk] = { games: 0, wins: 0, losses: 0, draws: 0, total_score: 0, by_opponent: {} };
    }
    out[nk].games += Number(row.games || 0);
    out[nk].wins += Number(row.wins || 0);
    out[nk].losses += Number(row.losses || 0);
    out[nk].draws += Number(row.draws || 0);
    out[nk].total_score += Number(row.total_score || 0);
  });
  (recentTraces || []).forEach((tr) => {
    if (!tr) return;
    const nk = parsePlayersKey(tr.table);
    const oid = String(tr.opponent_id || "").trim();
    if (!nk || !oid || !out[nk]) return;
    const sub = out[nk].by_opponent;
    if (!sub[oid]) {
      sub[oid] = {
        label: tr.opponent_label || oppLabel(oid),
        games: 0,
        wins: 0,
        losses: 0,
        draws: 0,
        total_score: 0,
      };
    }
    if (tr.opponent_label) sub[oid].label = tr.opponent_label;
    sub[oid].games += 1;
    sub[oid].total_score += Number(tr.human_score || 0);
    if (tr.result === "win") sub[oid].wins += 1;
    else if (tr.result === "draw") sub[oid].draws += 1;
    else sub[oid].losses += 1;
  });
  return out;
}

function opponentSortRank(oppId, label) {
  const opps = (S.cfg && S.cfg.opponents) || [];
  const idx = opps.findIndex((o) => o && o.id === oppId);
  if (idx >= 0) return idx;
  const m = String(oppId || "").match(/lv\.?\s*(\d+)/i) || String(label || "").match(/lv\.?\s*(\d+)/i);
  if (m) return 100 + Number(m[1]);
  return 1000;
}

function isRankedTrace(tr) {
  const m = String((tr && tr.mode) || "");
  return m === "ranking" || m === "placement";
}

function buildRankedStats(stats, recentTraces) {
  const rs = stats && stats.ranked_stats;
  if (rs && typeof rs === "object" && Number(rs.games || 0) > 0) {
    return {
      games: Number(rs.games || 0),
      wins: Number(rs.wins || 0),
      losses: Number(rs.losses || 0),
      draws: Number(rs.draws || 0),
      total_score: Number(rs.total_score || 0),
      by_players: rs.by_players && typeof rs.by_players === "object" ? rs.by_players : {},
    };
  }
  const out = { games: 0, wins: 0, losses: 0, draws: 0, total_score: 0, by_players: {} };
  (recentTraces || []).forEach((tr) => {
    if (!tr || !isRankedTrace(tr)) return;
    const nk = parsePlayersKey(tr.table) || "2";
    const oid = String(tr.opponent_id || "").trim() || "unknown";
    const sc = Number(tr.human_score || 0);
    out.games += 1;
    out.total_score += sc;
    if (!out.by_players[nk]) {
      out.by_players[nk] = { games: 0, wins: 0, losses: 0, draws: 0, total_score: 0, by_opponent: {} };
    }
    const p = out.by_players[nk];
    p.games += 1;
    p.total_score += sc;
    if (!p.by_opponent[oid]) {
      p.by_opponent[oid] = {
        label: tr.opponent_label || oppLabel(oid),
        games: 0,
        wins: 0,
        losses: 0,
        draws: 0,
        total_score: 0,
      };
    }
    const o = p.by_opponent[oid];
    if (tr.opponent_label) o.label = tr.opponent_label;
    o.games += 1;
    o.total_score += sc;
    if (tr.result === "win") {
      out.wins += 1;
      p.wins += 1;
      o.wins += 1;
    } else if (tr.result === "draw") {
      out.draws += 1;
      p.draws += 1;
      o.draws += 1;
    } else {
      out.losses += 1;
      p.losses += 1;
      o.losses += 1;
    }
  });
  return out;
}

function renderRankTrendChart(prof) {
  const winSize = Number((prof && prof.rank_window_size) || 20);
  const cr = prof && prof.current_rank;
  const rawHist = (cr && Array.isArray(cr.history) ? cr.history : []).filter(
    (h) => h && typeof h.mu === "number" && Number.isFinite(h.mu)
  );
  let points = rawHist.slice(-winSize).map((h, i, arr) => {
    const prevMu = i > 0 ? Number(arr[i - 1].mu) : null;
    const delta = h.delta_mu != null ? Number(h.delta_mu) : (prevMu != null ? Number(h.mu) - prevMu : null);
    let res = h.result || null;
    if (!res && delta != null) {
      res = delta > 0.01 ? "win" : (delta < -0.01 ? "loss" : (h.shield_used ? "loss" : "draw"));
    }
    return {
      mu: Number(h.mu),
      delta,
      result: res,
      opponent: h.opponent_label || "",
      score: h.score_text || "",
      shieldUsed: Boolean(h.shield_used),
      trialEvent: h.trial_event || null,
      at: h.at ? String(h.at).replace("T", " ") : "",
    };
  });

  if (!points.length) {
    const rankedTraces = ((prof && prof.recent_traces) || [])
      .filter((tr) => tr && isRankedTrace(tr) && tr.mu_after != null)
      .slice(0, winSize)
      .reverse();
    points = rankedTraces.map((tr) => ({
      mu: Number(tr.mu_after),
      delta: tr.delta_mu != null ? Number(tr.delta_mu) : null,
      result: tr.result || null,
      opponent: tr.opponent_label || oppLabel(tr.opponent_id),
      score: tr.opp_score != null ? `${tr.human_score}:${tr.opp_score}` : `${tr.human_score}分`,
      shieldUsed: Boolean(tr.shield_used),
      trialEvent: tr.trial_event || null,
      at: tr.played_at ? String(tr.played_at).replace("T", " ") : "",
    }));
  }

  if (!points.length) {
    return (
      `<div class="trend-card">` +
      `<div class="trend-head"><span class="trend-title">📈 最近 ${winSize} 场排位走势</span></div>` +
      `<div class="trend-empty muted-cell">完成排位赛后，将在此展示最近 ${winSize} 场排位分折线走势图。</div>` +
      `</div>`
    );
  }

  const n = points.length;
  const mus = points.map((p) => p.mu);
  const rawMin = Math.min(...mus);
  const rawMax = Math.max(...mus);
  const pad = Math.max(6, (rawMax - rawMin) * 0.18);
  const yMin = Math.floor((rawMin - pad) / 5) * 5;
  const yMax = Math.ceil((rawMax + pad) / 5) * 5;
  const ySpan = Math.max(10, yMax - yMin);

  const W = 680;
  const H = 200;
  const PL = 46;
  const PR = 74;
  const PT = 18;
  const PB = 26;
  const plotW = W - PL - PR;
  const plotH = H - PT - PB;

  const xOf = (i) => (n === 1 ? PL + plotW / 2 : PL + (i / (n - 1)) * plotW);
  const yOf = (mu) => PT + ((yMax - mu) / ySpan) * plotH;

  const tiers = (S.cfg && Array.isArray(S.cfg.rank_tiers) ? S.cfg.rank_tiers : [
    { label: "白银", color: "#c0c8d4", min_mu: 80 },
    { label: "黄金", color: "#f4c553", min_mu: 125 },
    { label: "铂金", color: "#67e8f9", min_mu: 175 },
    { label: "钻石", color: "#a78bfa", min_mu: 215 },
    { label: "宗师", color: "#fb923c", min_mu: 240 },
    { label: "传说", color: "#fde047", min_mu: 260 },
  ]).filter((t) => Number(t.min_mu) > 0 && Number(t.min_mu) >= yMin && Number(t.min_mu) <= yMax);

  const yTicks = [yMax, yMin + ySpan / 2, yMin];
  const gridSVG = yTicks
    .map((val) => {
      const y = yOf(val).toFixed(1);
      return (
        `<line x1="${PL}" y1="${y}" x2="${W - PR}" y2="${y}" class="trend-grid-line" />` +
        `<text x="${PL - 8}" y="${(Number(y) + 4).toFixed(1)}" text-anchor="end" class="trend-axis-txt">${val.toFixed(0)}</text>`
      );
    })
    .join("");

  const tierSVG = tiers
    .map((t) => {
      const y = yOf(Number(t.min_mu)).toFixed(1);
      const shortLbl = String(t.label || "").slice(0, 2);
      return (
        `<line x1="${PL}" y1="${y}" x2="${W - PR}" y2="${y}" stroke="${esc(t.color || "#f4c553")}" stroke-opacity="0.45" stroke-dasharray="4 4" stroke-width="1.2" />` +
        `<text x="${W - PR + 6}" y="${(Number(y) + 3.5).toFixed(1)}" fill="${esc(t.color || "#f4c553")}" class="trend-tier-txt">${Number(t.min_mu)} ${esc(shortLbl)}</text>`
      );
    })
    .join("");

  const coords = points.map((p, i) => [xOf(i), yOf(p.mu)]);
  const linePts = coords.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const areaPath =
    n >= 2
      ? `M ${coords[0][0].toFixed(1)},${(PT + plotH).toFixed(1)} ` +
        coords.map(([x, y]) => `L ${x.toFixed(1)},${y.toFixed(1)}`).join(" ") +
        ` L ${coords[n - 1][0].toFixed(1)},${(PT + plotH).toFixed(1)} Z`
      : "";

  const selIdx =
    S.trendSelectedIdx != null && S.trendSelectedIdx >= 0 && S.trendSelectedIdx < n
      ? S.trendSelectedIdx
      : n - 1;
  const selPt = points[selIdx];

  const dotsSVG = points
    .map((p, i) => {
      const [x, y] = coords[i];
      const isSel = i === selIdx;
      const isLast = i === n - 1;
      let fill = "#f4c553";
      if (p.shieldUsed) fill = "#67e8f9";
      else if (p.trialEvent === "passed") fill = "#fde047";
      else if (p.result === "win") fill = "#5ce09e";
      else if (p.result === "loss") fill = "#ff7b72";
      const r = isSel ? 5.6 : (isLast ? 4.8 : 3.9);
      const tipParts = [
        `第 ${i + 1}/${n} 场`,
        p.opponent || null,
        p.score || null,
        `μ ${fmt(p.mu)}`,
        p.shieldUsed ? "🛡️免掉段" : (p.delta != null ? fmtSigned(p.delta, 1) : null),
        p.at || null,
      ].filter(Boolean);
      return (
        `<g class="trend-dot-g" data-trend-idx="${i}" role="button" tabindex="0">` +
        (isSel ? `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="9.5" fill="${fill}" fill-opacity="0.22" />` : "") +
        `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${fill}" stroke="#081a13" stroke-width="1.6">` +
        `<title>${esc(tipParts.join(" · "))}</title></circle>` +
        `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="12" fill="transparent" />` +
        `</g>`
      );
    })
    .join("");

  const xLabels = [];
  if (n >= 2) {
    xLabels.push(`<text x="${PL}" y="${H - 6}" text-anchor="start" class="trend-axis-txt">#1</text>`);
    if (n >= 5) {
      const mid = Math.floor(n / 2);
      xLabels.push(`<text x="${xOf(mid).toFixed(1)}" y="${H - 6}" text-anchor="middle" class="trend-axis-txt">#${mid + 1}</text>`);
    }
    xLabels.push(`<text x="${W - PR}" y="${H - 6}" text-anchor="end" class="trend-axis-txt">最新 (#${n})</text>`);
  }

  const netWindow = n >= 2 ? points[n - 1].mu - points[0].mu : (points[0].delta || 0);
  const netBadge = formatDeltaBadge(netWindow);

  const formStrip = points
    .map((p, i) => {
      let cls = "d";
      let txt = "平";
      if (p.trialEvent === "passed") { cls = "tr"; txt = "圣"; }
      else if (p.shieldUsed) { cls = "sh"; txt = "保"; }
      else if (p.result === "win") { cls = "w"; txt = "胜"; }
      else if (p.result === "loss") { cls = "l"; txt = "负"; }
      return `<button type="button" class="form-chip ${cls} ${i === selIdx ? "on" : ""}" data-trend-idx="${i}" title="第 ${i + 1} 场 · μ ${fmt(p.mu)}">${txt}</button>`;
    })
    .join("");

  const selDeltaHTML = selPt.shieldUsed
    ? `<span class="rank-delta shield">🛡️ 免掉段</span>`
    : (selPt.trialEvent === "passed"
        ? `<span class="rank-delta trial-pass">⚡ 渡劫成功</span>`
        : (selPt.delta != null ? formatDeltaBadge(selPt.delta) : ""));
  const selMeta = [
    `第 ${selIdx + 1}/${n} 场`,
    selPt.opponent ? `vs ${esc(selPt.opponent)}` : "",
    selPt.score ? esc(selPt.score) : "",
    `μ <b>${fmt(selPt.mu)}</b>`,
    selDeltaHTML,
    selPt.at ? `<span class="muted-cell">${esc(selPt.at)}</span>` : "",
  ].filter(Boolean).join(" · ");

  return (
    `<div class="trend-card">` +
    `<div class="trend-head">` +
    `<div class="trend-title-row"><span class="trend-title">📈 最近 ${n} 场排位走势</span><span class="badge">窗口 ${winSize} 场</span>${netBadge}</div>` +
    `<div class="trend-legend"><span><i class="dot w"></i>胜</span><span><i class="dot l"></i>负</span><span><i class="dot d"></i>平</span><span><i class="dot sh"></i>保护</span></div>` +
    `</div>` +
    `<div class="trend-readout">${selMeta}</div>` +
    `<div class="trend-svg-wrap">` +
    `<svg viewBox="0 0 ${W} ${H}" class="trend-svg" role="img" aria-label="最近 ${n} 场排位分数变化折线图">` +
    `<defs><linearGradient id="trendAreaGrad" x1="0" y1="0" x2="0" y2="1">` +
    `<stop offset="0%" stop-color="#f4c553" stop-opacity="0.28" />` +
    `<stop offset="100%" stop-color="#f4c553" stop-opacity="0.01" />` +
    `</linearGradient></defs>` +
    gridSVG +
    tierSVG +
    (areaPath ? `<path d="${areaPath}" fill="url(#trendAreaGrad)" />` : "") +
    (n >= 2 ? `<polyline points="${linePts}" fill="none" stroke="#f4c553" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" />` : "") +
    dotsSVG +
    xLabels.join("") +
    `</svg>` +
    `</div>` +
    `<div class="trend-form-row"><span class="muted-cell">近期战绩</span><div class="trend-form-strip">${formStrip}</div></div>` +
    `</div>`
  );
}

function renderCareer() {
  const prof = S.profile || {};
  const stats = prof.stats || {};
  const cr = prof.current_rank;
  const tier = (cr && cr.tier) || { icon: "🎯", label: "尚未定级", color: "#ffe28a" };
  const catalog = prof.achievement_catalog || [];
  const unlockedMap = prof.achievements || {};
  const careerRecords = prof.career_records || prof.saved_scores || [];
  const recentTraces = prof.recent_traces || [];
  const rankedStats = buildRankedStats(stats, recentTraces);
  const byPlayers = rankedStats.by_players || {};
  const activeUser = S.accountState && S.accountState.active_account;
  const rankedGames = rankedStats.games || 0;
  const winRate = rankedGames ? Math.round((100 * (rankedStats.wins || 0)) / rankedGames) : 0;
  const tab = S.careerTab || "achievements";

  const achHTML = catalog
    .map((a) => {
      const rec = unlockedMap[a.id];
      const done = Boolean(rec);
      const unlockedAt = rec && rec.unlocked_at ? String(rec.unlocked_at).replace("T", " ") : "";
      return (
        `<div class="ach-card ${done ? "unlocked" : ""}">` +
        `<div class="ach-icon">${esc(a.icon)}</div>` +
        `<div><div class="ach-title">${esc(a.title)} ${done ? "✓" : ""}</div>` +
        `<div class="ach-desc">${esc(a.desc)}</div>` +
        (unlockedAt ? `<div class="ach-time">达成于 ${esc(unlockedAt)}</div>` : "") +
        `</div>` +
        `</div>`
      );
    })
    .join("");

  const savedRows = careerRecords.length
    ? careerRecords
        .map((item) => {
          const acctTag = item.account
            ? `<span class="badge sky">@${esc(item.account)}</span>`
            : `<span class="badge">游客</span>`;
          const isMe = (item.account || null) === (activeUser || null);
          return (
            `<tr class="${isMe ? "career-row-me" : ""}"><td>${esc((item.saved_at || "").replace("T", " "))}</td>` +
            `<td><b>${esc(item.player_name || "牌桌挑战者")}</b> ${acctTag}</td>` +
            `<td>${esc((item.tier && item.tier.icon) || "🏅")} ${esc(item.label || "")}</td>` +
            `<td><b>${fmt(item.mu)}</b></td>` +
            `<td>${item.games_played || 0} 局 (${item.wins || 0}胜 ${item.losses || 0}负)</td></tr>`
          );
        })
        .join("")
    : `<tr><td colspan="5" class="muted-cell">暂无生涯记录；完成排位后点击「记录生涯」即可写入跨账号荣誉墙。</td></tr>`;

  const playerKeys = Object.keys(byPlayers).sort((a, b) => Number(a) - Number(b));
  const playerStatRows = playerKeys.length
    ? playerKeys
        .map((nk) => {
          const p = byPlayers[nk] || {};
          const g = Number(p.games || 0);
          const w = Number(p.wins || 0);
          const l = Number(p.losses || 0);
          const d = Number(p.draws || 0);
          const ts = Number(p.total_score || 0);
          const wr = g ? Math.round((100 * w) / g) : 0;
          const avg = g ? (ts / g).toFixed(1) : "—";
          const subMap = p.by_opponent || {};
          const oppKeys = Object.keys(subMap).sort((a, b) => {
            const ra = opponentSortRank(a, (subMap[a] || {}).label);
            const rb = opponentSortRank(b, (subMap[b] || {}).label);
            if (ra !== rb) return ra - rb;
            const gd = Number((subMap[b] || {}).games || 0) - Number((subMap[a] || {}).games || 0);
            if (gd !== 0) return gd;
            return String((subMap[a] || {}).label || a).localeCompare(String((subMap[b] || {}).label || b));
          });
          const isOpen = Boolean(S.statsExpanded && S.statsExpanded[nk]);
          let html =
            `<tr class="stats-group-row ${isOpen ? "open" : ""}" data-toggle-stats-n="${esc(nk)}" role="button" tabindex="0" aria-expanded="${isOpen}">` +
            `<td><span class="stats-caret">${isOpen ? "▾" : "▸"}</span><b>${esc(nk)}人局</b></td>` +
            `<td class="num"><b>${g}</b></td>` +
            `<td class="num">${w}/${l}/${d}</td>` +
            `<td class="num"><b>${wr}%</b></td>` +
            `<td class="num">${avg}</td></tr>`;
          if (isOpen) {
            let trackedG = 0;
            let trackedW = 0;
            let trackedL = 0;
            let trackedD = 0;
            let trackedScore = 0;
            oppKeys.forEach((ok) => {
              const r = subMap[ok] || {};
              const og = Number(r.games || 0);
              const ow = Number(r.wins || 0);
              const ol = Number(r.losses || 0);
              const od = Number(r.draws || 0);
              const ots = Number(r.total_score || 0);
              trackedG += og;
              trackedW += ow;
              trackedL += ol;
              trackedD += od;
              trackedScore += ots;
              const owr = og ? Math.round((100 * ow) / og) : 0;
              const oavg = og ? (ots / og).toFixed(1) : "—";
              html +=
                `<tr class="stats-sub-row">` +
                `<td><span class="stats-sub-indent"></span>${esc(r.label || oppLabel(ok))}</td>` +
                `<td class="num">${og}</td>` +
                `<td class="num">${ow}/${ol}/${od}</td>` +
                `<td class="num">${owr}%</td>` +
                `<td class="num">${oavg}</td></tr>`;
            });
            const remG = g - trackedG;
            if (remG > 0 && oppKeys.length > 0) {
              const remW = Math.max(0, w - trackedW);
              const remL = Math.max(0, l - trackedL);
              const remD = Math.max(0, d - trackedD);
              const remScore = ts - trackedScore;
              const remWr = Math.round((100 * remW) / remG);
              const remAvg = (remScore / remG).toFixed(1);
              html +=
                `<tr class="stats-sub-row muted">` +
                `<td><span class="stats-sub-indent"></span>历史未分组</td>` +
                `<td class="num">${remG}</td>` +
                `<td class="num">${remW}/${remL}/${remD}</td>` +
                `<td class="num">${remWr}%</td>` +
                `<td class="num">${remAvg}</td></tr>`;
            } else if (oppKeys.length === 0) {
              html +=
                `<tr class="stats-sub-row muted"><td colspan="5"><span class="stats-sub-indent"></span>暂无按对手细分记录（后续对局将自动记录）</td></tr>`;
            }
          }
          return html;
        })
        .join("")
    : `<tr><td colspan="5" class="muted-cell">暂无排位对局统计（自由对战不计入排位统计）</td></tr>`;

  const totalTraceCount = recentTraces.length;
  const rankedTraceCount = recentTraces.filter((tr) => isRankedTrace(tr)).length;
  const freeTraceCount = totalTraceCount - rankedTraceCount;
  const traceFilter = S.traceFilter || "all";
  const traceSort = S.traceSort || "desc";

  let filteredTraces = recentTraces.filter((tr) => {
    if (!tr) return false;
    if (traceFilter === "ranking") return isRankedTrace(tr);
    if (traceFilter === "free") return !isRankedTrace(tr);
    return true;
  });
  filteredTraces = filteredTraces.slice().sort((a, b) => {
    const ta = String((a && a.played_at) || "");
    const tb = String((b && b.played_at) || "");
    return traceSort === "asc" ? ta.localeCompare(tb) : tb.localeCompare(ta);
  });

  const traceRows = filteredTraces.length
    ? filteredTraces
        .map((tr) => {
          const isRk = isRankedTrace(tr);
          const resZh = tr.result === "win" ? "胜" : tr.result === "loss" ? "负" : "平";
          const resCls = tr.result === "win" ? "w" : tr.result === "loss" ? "l" : "d";
          const modeBadge = isRk
            ? `<span class="badge gold">排位赛</span>`
            : `<span class="badge">自由对战</span>`;
          const scoreStr = tr.opp_score != null ? `${tr.human_score}:${tr.opp_score}` : `${tr.human_score}分`;
          let rankDeltaCell = `<span class="muted-cell">—</span>`;
          if (isRk && tr.mu_after != null) {
            const arrow = tr.mu_before != null ? `${fmt(tr.mu_before)} → ` : "";
            rankDeltaCell = `<span class="trace-rank-delta">${arrow}<b>${fmt(tr.mu_after)}</b> ${formatRecordDelta(tr)}</span>`;
          }
          const tip = `步数 ${tr.steps || 0}${tr.trace_path ? ` · ${tr.trace_path}` : ""}`;
          const canReplay = Boolean(tr.trace_path);
          return (
            `<tr title="${esc(tip)}"><td>${esc((tr.played_at || "").replace("T", " "))}</td>` +
            `<td>${modeBadge}</td>` +
            `<td>${esc(tr.table || "2x7")}</td>` +
            `<td>${esc(tr.opponent_label || oppLabel(tr.opponent_id))}</td>` +
            `<td>${scoreStr}</td>` +
            `<td class="${resCls}"><b>${resZh}</b></td>` +
            `<td>${rankDeltaCell}</td>` +
            `<td>${canReplay ? `<button class="btn sm ghost" data-replay-id="${esc(tr.id || "")}" data-replay-path="${esc(tr.trace_path)}">回放</button>` : `<span class="muted-cell">—</span>`}</td></tr>`
          );
        })
        .join("")
    : `<tr><td colspan="8" class="muted-cell">暂无符合筛选条件的对局记录</td></tr>`;

  let tabBody = "";
  if (tab === "ranks") {
    tabBody =
      `<div class="setup-card">` +
      `<div class="table-scroll stats-scroll"><table class="games"><thead><tr><th>记录时间</th><th>玩家 / 账号</th><th>段位</th><th>排位分</th><th>局数</th></tr></thead><tbody>${savedRows}</tbody></table></div>` +
      `</div>`;
  } else if (tab === "stats") {
    tabBody =
      `<div class="setup-card">` +
      `<div class="stats-section-head"><span>排位赛对局统计</span><small class="muted-cell">仅统计排位赛数据，不含自由对战</small></div>` +
      `<div class="table-scroll stats-scroll"><table class="games stats-table"><thead><tr><th>牌桌人数 / 对手</th><th class="num">局数</th><th class="num">胜/负/平</th><th class="num">胜率</th><th class="num">均分</th></tr></thead><tbody>${playerStatRows}</tbody></table></div>` +
      `<div class="trace-filter-bar">` +
      `<div class="seg trace-filter-seg">` +
      `<button data-trace-filter="all" class="${traceFilter === "all" ? "on" : ""}">全部 (${totalTraceCount})</button>` +
      `<button data-trace-filter="ranking" class="${traceFilter === "ranking" ? "on" : ""}">排位赛 (${rankedTraceCount})</button>` +
      `<button data-trace-filter="free" class="${traceFilter === "free" ? "on" : ""}">自由对战 (${freeTraceCount})</button>` +
      `</div>` +
      `<button class="btn sm ghost" data-trace-sort="toggle">按时间：${traceSort === "desc" ? "↓ 最新优先" : "↑ 最早优先"}</button>` +
      `</div>` +
      `<div class="table-scroll stats-scroll stats-traces-scroll"><table class="games"><thead><tr><th>时间</th><th>模式</th><th>牌桌</th><th>对手</th><th>比分</th><th>结果</th><th>分数变化</th><th>复盘</th></tr></thead><tbody>${traceRows}</tbody></table></div>` +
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
    `<div class="career-meta">${cr ? `排位分 ${fmt(cr.mu)} · 已打 ${cr.games_played || 0} 局` : "完成排位即可解锁段位徽章"}</div>` +
    (S.editingName
      ? `<div class="name-row">` +
        `<input type="text" id="player-name-input" maxlength="24" value="${esc(S.setup.playerNameDraft || prof.player_name || "")}" placeholder="输入你的昵称">` +
        `<button class="btn sm primary" data-nav="save-player-name">保存</button>` +
        `<button class="btn sm ghost" data-nav="toggle-edit-name">取消</button>` +
        `</div>`
      : `<div class="name-row">` +
        `<button class="btn sm" data-nav="toggle-edit-name">改名</button>` +
        `<button class="btn sm ghost" data-nav="account">${activeUser ? "管理账号" : "创建账号"}</button>` +
        `<button class="btn sm danger" data-nav="reset-profile">清空当前档案</button>` +
        `</div>`) +
    `</div></div>` +
    `<div class="career-stats-grid">` +
    `<div class="career-stat-box"><b>${rankedGames}</b><span>排位局数</span></div>` +
    `<div class="career-stat-box"><b>${rankedGames ? `${winRate}%` : "—"}</b><span>排位胜率</span></div>` +
    `<div class="career-stat-box"><b>${stats.best_ranked_streak || 0}</b><span>排位最高连胜</span></div>` +
    `<div class="career-stat-box"><b>${prof.peak_mu != null ? fmt(prof.peak_mu) : "—"}</b><span>排位峰值</span></div>` +
    `</div>` +
    renderRankTrendChart(prof) +
    `</div>` +
    `<div class="tab-bar" role="tablist">` +
    `<button class="tab-btn ${tab === "achievements" ? "on" : ""}" data-career-tab="achievements">成就徽章 (${Object.keys(unlockedMap).length}/${catalog.length})</button>` +
    `<button class="tab-btn ${tab === "ranks" ? "on" : ""}" data-career-tab="ranks">生涯记录 (${careerRecords.length})</button>` +
    `<button class="tab-btn ${tab === "stats" ? "on" : ""}" data-career-tab="stats">对局统计</button>` +
    `</div>` +
    tabBody +
    `</div></div>`
  );
}

/* -- screen: interactive replay viewer --------------------------------------- */

function replaySnapshotFor(data, frame) {
  return {
    mode: data.mode,
    phase: frame.done ? "game_over" : "human",
    human_seat: data.human_seat,
    num_players: data.num_players,
    hand_size: data.hand_size,
    rules: { total_points: data.total_points || 100 },
    names: data.names,
    scores: frame.scores,
    hand_counts: frame.hand_counts,
    draw_count: frame.draw_count,
    trick_points: frame.trick_points,
    trick_cards: frame.trick_cards,
    incumbent: frame.incumbent,
    last_player: frame.last_player,
    current: frame.current,
    revealed: data.revealed,
    played_labels: frame.played_labels,
    tricks_completed: frame.trick_index,
    log: (data.log || []).slice(0, frame.log_len),
    plays: [],
  };
}

function replayBanner(data, frame, rSnap) {
  const act = frame.action;
  if (!act) {
    const starter = starterSeat(rSnap);
    const who = starter != null ? esc(data.names[starter] || "座位" + starter) : "";
    return `<div class="last-event-banner">开局发牌${who ? ` · ${who}先出` : ""}（共 ${data.total_steps} 步）</div>`;
  }
  const actor = esc(data.names[act.seat] || "座位" + act.seat);
  if (act.trick_over) {
    const winner = esc(data.names[act.winner] || "座位" + act.winner);
    const refill = (act.refilled || []).map((s) => esc(data.names[s] || "座位" + s)).join("、");
    return (
      `<div class="last-event-banner trick-win">` +
      `${actor} ${act.pass ? "过" : `打出 ${esc(act.text)}`} · ◆ ${winner} 收走 ${act.points} 分` +
      (act.dug ? "（撬底！）" : refill ? `（补牌：${refill}）` : "") +
      `</div>`
    );
  }
  return (
    `<div class="last-event-banner">` +
    `${actor} ${act.pass ? "过" : `打出 <b>${esc(act.text)}</b>`}` +
    (data.forfeited && frame.step === data.total_steps ? " · 中途退出判负" : "") +
    `</div>`
  );
}

function renderReplayLog(data, step) {
  const entries = data.log || [];
  if (!entries.length) {
    return `<div class="empty-note">本局暂无出牌步骤。</div>`;
  }
  const mistakeSet = new Set(
    (S.replay.showAdvisor && data.advisor && data.advisor.human_mistake_steps) || []
  );
  return entries
    .map((entry) => {
      const isActive = entry.step === step;
      const isFuture = entry.step > step;
      const isMistake = entry.type === "play" && mistakeSet.has(entry.step);
      const cls = ["line", "replay-log-item"];
      if (entry.type === "trick") cls.push("trick");
      if (isActive) cls.push("active");
      if (isFuture) cls.push("future");
      if (entry.type === "trick") {
        const who = esc(data.names[entry.winner] || "座位" + entry.winner);
        return (
          `<button type="button" class="${cls.join(" ")}" data-replay-step="${entry.step}">` +
          `<span class="step-num-tag">#${entry.step}</span>` +
          `<span>◆ ${who} 收 ${entry.points} 分${entry.dug ? "（撬底）" : ""}</span>` +
          `</button>`
        );
      }
      const who = esc(data.names[entry.seat] || "座位" + entry.seat);
      return (
        `<button type="button" class="${cls.join(" ")}" data-replay-step="${entry.step}">` +
        `<span class="step-num-tag">#${entry.step}</span>` +
        `<span class="seat">${who}</span>` +
        `<span style="flex:1">${esc(entry.text)}</span>` +
        (isMistake ? `<span class="adv-mistake-dot" title="与最强模型分歧较大，点击跳转查看">!</span>` : "") +
        `</button>`
      );
    })
    .join("");
}

function advisorScoreTier(score) {
  if (score >= 85) return "top";
  if (score >= 60) return "good";
  if (score >= 35) return "mid";
  return "low";
}

function renderAdvisorPanel(data, frame) {
  const adv = data.advisor;
  if (!adv || !S.replay.showAdvisor) return "";
  const modelLabel = adv.model_label || oppLabel(adv.model_id) || "最强模型";
  const advice = frame.advice;
  const humanTurns = adv.human_turns || [];
  const mistakes = adv.human_mistake_steps || [];
  const navBar =
    `<div class="adv-turn-nav">` +
    `<button class="btn sm ghost" data-replay-act="prev-my-turn" ${!humanTurns.length ? "disabled" : ""}>← 我的上一手</button>` +
    `<button class="btn sm ghost" data-replay-act="next-my-turn" ${!humanTurns.length ? "disabled" : ""}>我的下一手 →</button>` +
    (mistakes.length
      ? `<button class="btn sm ghost adv-mistake-btn" data-replay-act="next-mistake" title="跳到下一个与 AI 分歧较大的回合">失误 (${mistakes.length})</button>`
      : "") +
    `</div>`;

  const hintHTML =
    `<div class="adv-hint">不透视对手手牌与剩余牌堆，由最强模型按自身牌风独立评分，仅供参考。</div>`;

  if (!advice) {
    const avgStr = adv.human_avg_score != null ? `${Number(adv.human_avg_score).toFixed(1)} / 100` : "—";
    const mistakePills = mistakes.length
      ? `<div class="adv-mistake-list">` +
        mistakes
          .map(
            (st) =>
              `<button type="button" class="btn sm ghost" data-replay-step="${Math.max(0, st - 1)}">第 ${st} 手</button>`
          )
          .join("") +
        `</div>`
      : `<div class="empty-note" style="padding:6px 0">整局发挥稳健，无明显低分失误。</div>`;
    return (
      `<section class="panel advisor-panel">` +
      `<h2><span>${esc(modelLabel)} · 复盘总评</span></h2>` +
      hintHTML +
      navBar +
      `<div class="metric"><span>你的平均决策分</span><b>${avgStr}</b></div>` +
      `<div class="metric"><span>接近最优手数</span><b>${adv.human_optimal_count || 0} / ${adv.human_total_turns || 0}</b></div>` +
      `<div class="adv-subhead">关键改进点（点击跳转至出牌前）</div>` +
      mistakePills +
      `</section>`
    );
  }

  const actorName = data.names[advice.seat] || `座位${advice.seat}`;
  const isHumanTurn = advice.seat === data.human_seat;
  const winPct = Math.round(Number(advice.win_prob || 0) * 100);
  const candidates = advice.candidates || [];
  const rows = candidates
    .map((c, idx) => {
      const tier = advisorScoreTier(Number(c.score || 0));
      const probPct = Math.round(Number(c.prob || 0) * 100);
      return (
        `<div class="adv-cand ${c.actual ? "is-actual" : ""} tier-${tier}">` +
        `<div class="adv-cand-head">` +
        `<span class="adv-rank">#${idx + 1}</span>` +
        `<span class="adv-label ${c.bomb ? "is-bomb" : ""}">${esc(c.label)}</span>` +
        (c.actual ? `<span class="adv-actual-tag">实际</span>` : "") +
        `<span class="adv-score">${c.score}分</span>` +
        `<span class="adv-prob">${probPct}%</span>` +
        `</div>` +
        `<div class="adv-bar"><i style="width:${Math.max(2, Number(c.score || 0))}%"></i></div>` +
        `</div>`
      );
    })
    .join("");

  return (
    `<section class="panel advisor-panel">` +
    `<h2>` +
    `<span>${esc(modelLabel)} 建议</span>` +
    `<span class="badge ${isHumanTurn ? "gold" : ""}" style="margin-left:auto">轮到：${esc(actorName)}</span>` +
    `</h2>` +
    hintHTML +
    `<div class="adv-meta-row">` +
    `<span>该手胜率 <b>${winPct}%</b></span>` +
    (advice.actual_rating != null
      ? `<span>实际出牌 <b>${advice.actual_rating}分</b>（第 ${advice.actual_rank}/${candidates.length}）</span>`
      : "") +
    `</div>` +
    navBar +
    `<div class="adv-cand-list">${rows}</div>` +
    `</section>`
  );
}

function renderReplay() {
  const data = S.replay && S.replay.data;
  if (!data || !data.frames || !data.frames.length) {
    return renderHome();
  }
  const total = Number(data.total_steps || data.frames.length - 1);
  const step = Math.max(0, Math.min(total, Number(S.replay.step || 0)));
  const frame = data.frames[step];
  const rSnap = replaySnapshotFor(data, frame);
  const nP = Number(data.num_players || 2);
  const hS = Number(data.hand_size || 7);
  const modeZh = data.mode === "ranking" || data.mode === "placement" ? "排位赛" : "自由对战";
  const myHand = (frame.hands && frame.hands[data.human_seat]) || [];
  const speeds = [0.5, 1, 2];
  const advisorActive = Boolean(S.replay.showAdvisor && data.advisor);
  const finalBanner = frame.done
    ? `<div class="replay-final-pill">终局比分：` +
      data.names.map((nm, i) => `${esc(nm)} <b>${frame.scores[i]}</b>`).join(" · ") +
      `</div>`
    : "";

  return (
    `<div class="va replay-mode ${advisorActive ? "with-advisor" : ""}">` +
    `<div class="va-top"><div class="modebar">` +
    `<span class="badge gold">复盘回放</span>` +
    `<span class="badge">${modeZh}</span>` +
    `<span class="badge ${nP > 2 || hS > 7 ? "sky" : ""}">${nP}人 · ${hS}张</span>` +
    `<span class="badge">${esc(data.opponent_label || oppLabel(data.opponent_id))}</span>` +
    (advisorActive && data.advisor.human_avg_score != null
      ? `<span class="badge sky">均分 ${Number(data.advisor.human_avg_score).toFixed(1)}</span>`
      : "") +
    `<span class="spacer"></span>` +
    raceMeter(rSnap) +
    `<button class="btn sm ${advisorActive ? "primary" : "ghost"}" data-replay-act="toggle-advisor" title="开启 / 关闭最强模型出牌评分 (A)">${advisorActive ? "AI 建议：开" : "AI 建议：关"}</button>` +
    `<button class="btn sm ${S.replay.revealAll ? "primary" : "ghost"}" data-replay-act="toggle-reveal" title="切换是否显示对手手牌 (V)">${S.replay.revealAll ? "明牌：开" : "明牌：关"}</button>` +
    `<button class="btn sm ghost" data-replay-act="exit" title="退出回放 (Esc)">返回</button>` +
    `</div></div>` +
    `<div class="va-board">` +
    `<div class="va-opp">${renderOpponentsBar(rSnap, (seat) => {
      const act = frame.action;
      return {
        openCards: S.replay.revealAll ? ((frame.hands && frame.hands[seat]) || []) : null,
        lastPlay: (frame.last_plays && frame.last_plays[seat]) || null,
        activeTurn: Boolean((act && act.seat === seat) || (!frame.done && !act && frame.current === seat)),
      };
    })}</div>` +
    `<div class="va-felt">` +
    replayBanner(data, frame, rSnap) +
    `<div class="felt-center">` +
    drawPile(rSnap) +
    trickBlock(rSnap) +
    incumbentBlock(rSnap) +
    `</div>` +
    finalBanner +
    `</div>` +
    `<div class="va-side">` +
    renderAdvisorPanel(data, frame) +
    `<section class="panel replay-log-panel">` +
    `<h2><span>出牌时间轴</span><span class="badge" style="margin-left:auto">${step}/${total}</span></h2>` +
    `<div class="log-feed replay-log-feed" id="replay-log-feed">${renderReplayLog(data, step)}</div>` +
    `</section>` +
    `</div>` +
    `</div>` +
    `<div class="va-bottom">` +
    `<div class="va-hand-row">` +
    `<div class="va-mystat"><span>你的得分</span><div class="stat-val"><b>${frame.scores[data.human_seat]}</b><small>分</small></div></div>` +
    `<div class="va-myhand">${handHTML(myHand, [], "readonly")}</div>` +
    revealSlot(rSnap, data.human_seat) +
    `</div>` +
    `<div class="replay-controls">` +
    `<div class="replay-btn-group">` +
    `<button class="btn sm" data-replay-act="first" ${step <= 0 ? "disabled" : ""} title="回到开局 (Home)">⏮</button>` +
    `<button class="btn sm" data-replay-act="prev-trick" ${step <= 0 ? "disabled" : ""} title="上一墩 (Shift+←)">⟪</button>` +
    `<button class="btn sm" data-replay-act="prev" ${step <= 0 ? "disabled" : ""} title="上一步 (←)">◀</button>` +
    `<button class="btn sm primary" data-replay-act="toggle-play" title="播放 / 暂停 (Space)">${S.replay.playing ? "⏸ 暂停" : "▶ 播放"}</button>` +
    `<button class="btn sm" data-replay-act="next" ${step >= total ? "disabled" : ""} title="下一步 (→)">▶</button>` +
    `<button class="btn sm" data-replay-act="next-trick" ${step >= total ? "disabled" : ""} title="下一墩 (Shift+→)">⟫</button>` +
    `<button class="btn sm" data-replay-act="last" ${step >= total ? "disabled" : ""} title="跳到终局 (End)">⏭</button>` +
    `</div>` +
    `<input type="range" id="replay-scrubber" class="replay-scrubber" min="0" max="${total}" value="${step}" aria-label="回放进度">` +
    `<div class="replay-meta-controls">` +
    `<span class="replay-step-label">第 <b>${step}</b> / ${total} 步</span>` +
    `<div class="seg replay-speed">` +
    speeds
      .map(
        (sp) =>
          `<button class="${Number(S.replay.speed) === sp ? "on" : ""}" data-replay-speed="${sp}">${sp}×</button>`
      )
      .join("") +
    `</div>` +
    `<button class="btn sm ghost" data-nav="toggle-sort" title="切换手牌排序 (S)">${S.handSort === "power" ? "大小序" : "自然序"}</button>` +
    `</div>` +
    `</div>` +
    `</div>` +
    `</div>`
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
    case "replay": return renderReplay();
    case "result": return renderResult();
    case "round": return renderRankingRound();
    case "ranking_summary": return renderRankingSummary();
    case "error": return renderError();
    default: return renderHome();
  }
}

function render() {
  const app = $("#app");
  app.innerHTML =
    screenHTML() +
    renderCalloutOverlay() +
    renderRulesModal() +
    renderLegendPassedModal() +
    renderPosterModal() +
    (S.busy ? `<div class="busy"><div class="busy-pill"><span class="spinner"></span>对手思考中…</div></div>` : "");
  applyHighlight();
  if (S.screen === "replay") {
    const activeLog = app.querySelector("#replay-log-feed .replay-log-item.active");
    if (activeLog && typeof activeLog.scrollIntoView === "function") {
      activeLog.scrollIntoView({ block: "nearest" });
    }
  }
}

function applyHighlight() {
  if (S.screen !== "game") return;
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

function stopReplayAuto() {
  if (replayTimer != null) {
    clearInterval(replayTimer);
    replayTimer = null;
  }
  if (S.replay) S.replay.playing = false;
}

function startReplayAuto() {
  const data = S.replay && S.replay.data;
  if (!data) return;
  stopReplayAuto();
  const total = Number(data.total_steps || 0);
  if (S.replay.step >= total) S.replay.step = 0;
  S.replay.playing = true;
  const intervalMs = Math.max(220, Math.round(950 / Number(S.replay.speed || 1)));
  replayTimer = setInterval(() => {
    if (S.screen !== "replay" || !S.replay.data) {
      stopReplayAuto();
      return;
    }
    const maxStep = Number(S.replay.data.total_steps || 0);
    if (S.replay.step >= maxStep) {
      stopReplayAuto();
      render();
      return;
    }
    S.replay.step += 1;
    render();
  }, intervalMs);
  render();
}

function setReplayStep(nextStep) {
  const data = S.replay && S.replay.data;
  if (!data) return;
  const total = Number(data.total_steps || 0);
  S.replay.step = Math.max(0, Math.min(total, Number(nextStep || 0)));
  if (S.replay.step >= total && S.replay.playing) {
    stopReplayAuto();
  }
  render();
}

function stepReplayTrick(dir) {
  const data = S.replay && S.replay.data;
  if (!data) return;
  const starts = data.trick_starts || [0];
  const cur = Number(S.replay.step || 0);
  if (dir < 0) {
    let target = 0;
    for (let i = 0; i < starts.length; i++) {
      if (starts[i] < cur) target = starts[i];
      else break;
    }
    setReplayStep(target);
  } else {
    const total = Number(data.total_steps || 0);
    let target = total;
    for (let i = 0; i < starts.length; i++) {
      if (starts[i] > cur) {
        target = starts[i];
        break;
      }
    }
    setReplayStep(target);
  }
}

function stepReplayHumanTurn(dir) {
  const data = S.replay && S.replay.data;
  const turns = (data && data.advisor && data.advisor.human_turns) || [];
  if (!turns.length) return;
  const cur = Number(S.replay.step || 0);
  if (dir < 0) {
    let target = turns[0];
    for (let i = 0; i < turns.length; i++) {
      if (turns[i] < cur) target = turns[i];
      else break;
    }
    setReplayStep(target);
  } else {
    let target = turns[turns.length - 1];
    for (let i = 0; i < turns.length; i++) {
      if (turns[i] > cur) {
        target = turns[i];
        break;
      }
    }
    setReplayStep(target);
  }
}

function stepReplayMistake() {
  const data = S.replay && S.replay.data;
  const mistakes = (data && data.advisor && data.advisor.human_mistake_steps) || [];
  if (!mistakes.length) return;
  const targets = mistakes.map((st) => Math.max(0, Number(st) - 1));
  const cur = Number(S.replay.step || 0);
  const next = targets.find((t) => t > cur);
  setReplayStep(next != null ? next : targets[0]);
}

async function openReplay(opts) {
  stopReplayAuto();
  S.busy = true;
  render();
  try {
    const requireAdvisor = Boolean(opts && opts.requireAdvisor);
    const keepStep = Boolean(opts && opts.keepStep);
    const payload = { with_advisor: requireAdvisor ? true : "auto" };
    if (opts && opts.trace) payload.trace = opts.trace;
    if (opts && opts.filename) payload.filename = opts.filename;
    if (opts && opts.traceId) payload.trace_id = opts.traceId;
    if (opts && opts.tracePath) payload.trace_path = opts.tracePath;
    const data = await api("/api/replay", payload);
    S.replay.returnTo = S.screen === "replay" ? S.replay.returnTo : S.screen;
    S.replay.source = {
      trace: (opts && opts.trace) || null,
      filename: (opts && opts.filename) || "",
      traceId: (opts && opts.traceId) || "",
      tracePath: (opts && opts.tracePath) || "",
    };
    S.replay.data = data;
    if (requireAdvisor) {
      S.replay.showAdvisor = Boolean(data.advisor);
    } else if (!data.advisor) {
      S.replay.showAdvisor = false;
    }
    if (!keepStep) {
      S.replay.step = 0;
    } else {
      const total = Number(data.total_steps || 0);
      S.replay.step = Math.max(0, Math.min(total, Number(S.replay.step || 0)));
    }
    S.replay.playing = false;
    S.screen = "replay";
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

async function toggleReplayAdvisor() {
  const data = S.replay && S.replay.data;
  if (!data) return;
  if (S.replay.showAdvisor && data.advisor) {
    S.replay.showAdvisor = false;
    render();
    return;
  }
  if (data.advisor) {
    S.replay.showAdvisor = true;
    render();
    return;
  }
  if (S.replay.source) {
    await openReplay({ ...S.replay.source, requireAdvisor: true, keepStep: true });
  }
}

async function handleReplayFileChosen(file) {
  if (!file) return;
  try {
    const text = await file.text();
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (_err) {
      toast("所选文件不是合法的 JSON 回放文件");
      return;
    }
    await openReplay({ trace: parsed, filename: file.name });
  } catch (error) {
    toast("读取回放文件失败：" + error.message);
  }
}

function closeReplay() {
  stopReplayAuto();
  S.replay.data = null;
  S.screen = S.replay.returnTo || "home";
  render();
}

let calloutTimer = null;

function showHighlightCallout(kind, title, detail, durationMs = 2100) {
  if (calloutTimer != null) {
    clearTimeout(calloutTimer);
    calloutTimer = null;
  }
  const id = Date.now() + Math.floor(Math.random() * 1000);
  S.activeCallout = { kind, title, detail, id };
  calloutTimer = setTimeout(() => {
    calloutTimer = null;
    if (S.activeCallout && S.activeCallout.id === id) {
      S.activeCallout = null;
      const el = document.querySelector(`.callout-overlay[data-callout-id="${id}"]`);
      if (el) el.remove();
      const felt = document.querySelector(".va-felt.felt-shake");
      if (felt) felt.classList.remove("felt-shake");
    }
  }, durationMs);
}

function checkSnapshotCallouts(snap) {
  if (!snap) return;
  const phase = snap.phase;

  // 0. Bo5 Legend Promotion Trial PASSED -> celebratory modal popup!
  const rk = snap.ranking;
  if ((phase === "round_over" || phase === "session_over") && rk) {
    const recs = (rk.report && rk.report.records) || rk.records || [];
    const last = recs[recs.length - 1];
    if (last && last.trial_event === "passed") {
      const passKey = `pass:${rk.session_id || ""}:${last.index}:${last.seed}`;
      if (passKey !== S.lastTrialPassedKey) {
        S.lastTrialPassedKey = passKey;
        const tr = (rk.report && rk.report.legend_trial) || rk.legend_trial || {};
        S.legendPassedModal = {
          wins: Number(last.trial_wins || 3),
          losses: Number(last.trial_losses || 0),
          history: Array.isArray(last.trial_history) ? last.trial_history : [],
          maxGames: Number(tr.max_games || 5),
          mu: Number(last.mu_after != null ? last.mu_after : 262.0),
          oppName: oppLabel(last.opponent_id || "lv6"),
        };
      }
    }
  }

  // 1. Live engine highlights (counter_bomb > big_dig > big_bomb).
  const hls = Array.isArray(snap.highlights) ? snap.highlights : [];
  const fresh = hls.filter((h) => Number(h.seq || 0) > S.lastHighlightSeq);
  if (fresh.length) {
    S.lastHighlightSeq = Math.max(...fresh.map((h) => Number(h.seq || 0)));
    const prio = { counter_bomb: 3, big_dig: 2, big_bomb: 1 };
    const top = fresh.reduce((best, cur) =>
      (prio[cur.kind] || 0) >= (prio[best.kind] || 0) ? cur : best
    );
    showHighlightCallout(top.kind, top.title, top.detail, 2100);
    return;
  }

  // 2. Bo5 Legend Promotion Trial match point banner on game start.
  if (phase === "human" && rk && rk.legend_trial && rk.legend_trial.active) {
    const tr = rk.legend_trial;
    const w = Number(tr.wins || 0);
    const l = Number(tr.losses || 0);
    if (w === 2 || l === 2) {
      const mpKey = `${rk.session_id || "s"}:${rk.games_played || 0}:${w}-${l}`;
      if (mpKey !== S.lastMatchPointKey) {
        S.lastMatchPointKey = mpKey;
        if (w === 2 && l === 2) {
          showHighlightCallout("trial_match_point", "⚡ 渡劫决胜局 · 2-2 赛点！", "一局定乾坤，胜即登顶传说牌圣！", 2600);
        } else if (w === 2) {
          showHighlightCallout("trial_match_point", `⚡ 渡劫晋级赛点（${w}-${l}）！`, "再胜 1 局即可晋升传说牌圣！", 2400);
        } else {
          showHighlightCallout("trial_match_point", `🔥 渡劫背水一战（${w}-${l}）！`, "退无可退，顶住压力绝地反击！", 2400);
        }
        return;
      }
    }
  }

  // 3. 100:0 sweep celebration on game end.
  if (phase === "game_over" || phase === "round_over" || phase === "session_over") {
    let scores = snap.scores || [];
    let seat = Number(snap.human_seat || 0);
    let forfeited = false;
    let sweepKey = `${phase}:${snap.seed || 0}:${snap.turn || 0}`;
    if (rk) {
      const recs = (rk.report && rk.report.records) || rk.records || [];
      const last = recs[recs.length - 1];
      if (last) {
        scores = last.scores || [];
        seat = Number(last.seat || 0);
        forfeited = Boolean(last.forfeited);
        sweepKey = `rk:${rk.session_id || ""}:${last.index}:${last.seed}`;
      }
    }
    const myScore = Number(scores[seat] || 0);
    const othersZero = scores.length >= 2 && scores.every((v, idx) => idx === seat || Number(v || 0) === 0);
    if (!forfeited && myScore >= 100 && othersZero && sweepKey !== S.lastSweepKey) {
      S.lastSweepKey = sweepKey;
      showHighlightCallout("sweep_100", "🏆 100:0 满贯横扫！", "零封对手，一分未失！", 2600);
    }
  }
}

function _roundRectPath(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function buildBattlePosterData() {
  const snap = S.snap || {};
  const prof = S.profile || {};
  const acct = (S.accountState && S.accountState.current) || snap.account || null;
  const playerName = (acct && acct.username) || prof.player_name || "牌桌挑战者";
  const rk = snap.ranking || null;
  const report = rk && rk.report;
  const recs = (report && report.records) || (rk && rk.records) || [];
  const lastRec = recs.length ? recs[recs.length - 1] : null;
  const isRanked = snap.mode === "ranking" && Boolean(rk);
  const feats = snap.game_feats || {};
  const now = new Date();
  const dateStr = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")} ${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;

  let myScore = 0;
  let oppScore = 0;
  let oppName = "";
  let outcome = "draw";
  let scoreDisplay = "";
  let subline = "";
  let tier = (report && report.tier) || (rk && rk.estimate && rk.estimate.tier) || (prof.current_rank && prof.current_rank.tier) || null;
  let muVal = report && report.human ? Number(report.human.mu) : (rk && rk.estimate ? Number(rk.estimate.mu) : (prof.current_rank ? Number(prof.current_rank.mu) : null));
  let deltaText = "";
  let sessionText = "";
  let trial = (report && report.legend_trial) || (rk && rk.legend_trial) || null;
  let trialEvent = lastRec && lastRec.trial_event;
  let shieldUsed = Boolean(lastRec && lastRec.shield_used);
  let seedVal = (lastRec && lastRec.seed) || snap.seed;

  if (isRanked && lastRec) {
    myScore = Number((lastRec.scores || [])[lastRec.seat] || 0);
    oppScore = Number((lastRec.scores || [])[1 - lastRec.seat] || 0);
    oppName = oppLabel(lastRec.opponent_id);
    outcome = lastRec.result || "draw";
    scoreDisplay = `${myScore} : ${oppScore}`;
    const h = report && report.human;
    if (h) {
      sessionText = `本轮 ${h.wins || 0}胜 ${h.losses || 0}负${h.draws ? ` ${h.draws}平` : ""}`;
    }
    if (trialEvent === "passed") deltaText = "⚡ 渡劫成功";
    else if (trialEvent === "failed") deltaText = "渡劫未成 → 255.0";
    else if (trialEvent === "progress") deltaText = `⚡ 渡劫 ${lastRec.trial_wins}-${lastRec.trial_losses}`;
    else if (shieldUsed) deltaText = "🛡️ 保护卡免掉段";
    else deltaText = `本局 ${fmtSigned(lastRec.delta_mu, 1)}`;
    subline = trialEvent || (trial && trial.active) ? "排位赛 · 传说渡劫赛 (Bo5)" : "排位赛 · 2人 7张";
  } else {
    const scores = snap.scores || [];
    const hs = Number(snap.human_seat || 0);
    const nP = Number(snap.num_players || scores.length || 2);
    const hS = Number(snap.hand_size || 7);
    myScore = Number(scores[hs] || 0);
    oppName = oppLabel(snap.opponent || {});
    subline = `自由对局 · ${nP}人 ${hS}张`;
    if (nP === 2) {
      oppScore = Number(scores[1 - hs] || 0);
      scoreDisplay = `${myScore} : ${oppScore}`;
      outcome = myScore > oppScore ? "win" : (myScore < oppScore ? "loss" : "draw");
    } else {
      const sorted = scores.map((s, i) => ({ s: Number(s), i })).sort((a, b) => b.s - a.s);
      const rank = sorted.findIndex((x) => x.i === hs) + 1;
      scoreDisplay = `第 ${rank} 名 · ${myScore} 分`;
      outcome = rank === 1 ? "win" : "loss";
    }
  }

  const isSweep = outcome === "win" && myScore >= 100 && oppScore === 0;
  let heroTitle = outcome === "win" ? "✨ 对局告捷" : (outcome === "loss" ? "🎴 牌局战报" : "🤝 势均力敌");
  let heroColor = outcome === "win" ? "#5ce09e" : (outcome === "loss" ? "#f4c553" : "#67e8f9");
  if (trialEvent === "passed") {
    heroTitle = "🏆 渡劫成功 · 传说牌圣";
    heroColor = "#fde047";
  } else if (isSweep) {
    heroTitle = "🏆 100:0 满贯横扫";
    heroColor = "#fde047";
  } else if (feats.desperate_comeback && outcome === "win") {
    heroTitle = "⚔️ 绝境翻盘";
    heroColor = "#fb923c";
  } else if (trialEvent === "entered") {
    heroTitle = "⚡ 开启传说渡劫赛";
    heroColor = "#fde047";
  } else if (trialEvent === "progress") {
    heroTitle = `⚡ 传说渡劫赛 ${lastRec.trial_wins}-${lastRec.trial_losses}`;
    heroColor = "#fde047";
  } else if (shieldUsed) {
    heroTitle = "🛡️ 段位保护卡护体";
    heroColor = "#67e8f9";
  }

  const tags = [];
  if (Number(feats.bombs_played || 0) > 0) tags.push(`💣 炸弹 ×${feats.bombs_played}`);
  if (feats.counter_bomb) tags.push("💥 反压炸弹");
  if (feats.big_dig) tags.push("⛏️ 满载撬底");
  if (feats.decisive_blow) tags.push("🔨 一锤定音");
  if (prof.peak_mu != null) tags.push(`历史峰值 ${fmt(prof.peak_mu)}`);
  if (seedVal != null) tags.push(`种子 #${seedVal}`);

  return {
    playerName,
    dateStr,
    subline,
    heroTitle,
    heroColor,
    scoreDisplay,
    oppName,
    outcome,
    isRanked,
    tier,
    muVal,
    deltaText,
    sessionText,
    trial,
    trialEvent,
    lastRec,
    tags: tags.slice(0, 6),
  };
}

function openBattlePoster() {
  try {
  const d = buildBattlePosterData();
  const W = 900;
  const H = 1200;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    toast("当前浏览器不支持 Canvas 绘图");
    return;
  }

  const fontStack = '"PingFang SC", "Microsoft YaHei", "Noto Sans SC", system-ui, sans-serif';

  // Background felt gradient
  const bg = ctx.createRadialGradient(W * 0.5, H * 0.28, 60, W * 0.5, H * 0.5, H * 0.72);
  bg.addColorStop(0, "#144935");
  bg.addColorStop(0.55, "#0b2a1f");
  bg.addColorStop(1, "#06150f");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  // Subtle decorative rings
  ctx.save();
  ctx.strokeStyle = "rgba(244, 197, 83, 0.10)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(W * 0.85, H * 0.14, 190, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(W * 0.14, H * 0.86, 220, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // Outer gold card frame
  _roundRectPath(ctx, 36, 36, W - 72, H - 72, 34);
  ctx.strokeStyle = "rgba(244, 197, 83, 0.42)";
  ctx.lineWidth = 2.5;
  ctx.stroke();

  _roundRectPath(ctx, 48, 48, W - 96, H - 96, 26);
  ctx.strokeStyle = "rgba(244, 197, 83, 0.14)";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Top header: brand + timestamp
  ctx.fillStyle = "#f4c553";
  ctx.font = `800 40px ${fontStack}`;
  ctx.textAlign = "left";
  ctx.fillText("7鬼523", 84, 118);

  ctx.fillStyle = "rgba(235, 246, 240, 0.65)";
  ctx.font = `500 22px ${fontStack}`;
  ctx.fillText(d.subline, 84, 154);

  ctx.textAlign = "right";
  ctx.fillStyle = "rgba(235, 246, 240, 0.52)";
  ctx.font = `500 20px ${fontStack}`;
  ctx.fillText(d.dateStr, W - 84, 116);

  // Hero highlight stamp pill
  ctx.textAlign = "center";
  _roundRectPath(ctx, 130, 192, W - 260, 76, 38);
  ctx.fillStyle = "rgba(255, 255, 255, 0.06)";
  ctx.fill();
  ctx.strokeStyle = d.heroColor;
  ctx.lineWidth = 2.5;
  ctx.stroke();
  ctx.fillStyle = d.heroColor;
  ctx.font = `800 34px ${fontStack}`;
  ctx.fillText(d.heroTitle, W / 2, 243);

  // Player + Tier block
  const tierIcon = (d.tier && d.tier.icon) || "🏅";
  const tierLabel = (d.tier && d.tier.label) || "牌桌挑战者";
  const tierColor = (d.tier && d.tier.color) || "#ffe28a";

  ctx.fillStyle = "#f4faf6";
  ctx.font = `700 38px ${fontStack}`;
  ctx.fillText(d.playerName, W / 2, 338);

  if (d.tier) {
    ctx.fillStyle = tierColor;
    ctx.font = `800 30px ${fontStack}`;
    ctx.fillText(`${tierIcon} ${tierLabel}`, W / 2, 386);
  }

  // Central Scoreboard panel
  _roundRectPath(ctx, 84, 428, W - 168, 250, 28);
  ctx.fillStyle = "rgba(5, 19, 14, 0.62)";
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = "rgba(235, 246, 240, 0.65)";
  ctx.font = `600 24px ${fontStack}`;
  ctx.fillText(`你  VS  ${d.oppName || "AI 对手"}`, W / 2, 484);

  ctx.fillStyle = d.outcome === "win" ? "#8cf0bc" : (d.outcome === "loss" ? "#ffaaa3" : "#fef08a");
  ctx.font = `900 94px ${fontStack}`;
  ctx.fillText(d.scoreDisplay, W / 2, 594);

  if (d.deltaText || d.sessionText) {
    ctx.fillStyle = "#ffe28a";
    ctx.font = `700 26px ${fontStack}`;
    ctx.fillText([d.deltaText, d.sessionText].filter(Boolean).join("  ·  "), W / 2, 648);
  }

  // Ranked Rating + Bo5 Trial panel
  let nextY = 716;
  if (d.muVal != null) {
    _roundRectPath(ctx, 84, nextY, W - 168, 152, 24);
    ctx.fillStyle = "rgba(255, 255, 255, 0.045)";
    ctx.fill();
    ctx.strokeStyle = "rgba(244, 197, 83, 0.24)";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.textAlign = "left";
    ctx.fillStyle = "rgba(235, 246, 240, 0.62)";
    ctx.font = `600 22px ${fontStack}`;
    ctx.fillText("当前排位分 μ", 124, nextY + 52);

    ctx.fillStyle = "#ffffff";
    ctx.font = `900 58px ${fontStack}`;
    ctx.fillText(fmt(d.muVal), 124, nextY + 120);

    // Optional Bo5 pips on right side if trial active or just finished
    const showTrial = Boolean(d.trialEvent || (d.trial && d.trial.active));
    if (showTrial) {
      const tw = d.trialEvent ? Number(d.lastRec.trial_wins || 0) : Number((d.trial && d.trial.wins) || 0);
      const tl = d.trialEvent ? Number(d.lastRec.trial_losses || 0) : Number((d.trial && d.trial.losses) || 0);
      const maxG = Number((d.trial && d.trial.max_games) || 5);
      const hist = d.trialEvent ? (d.lastRec.trial_history || []) : ((d.trial && d.trial.history) || []);
      const decided = hist.filter((x) => x === "W" || x === "L");

      ctx.textAlign = "right";
      ctx.fillStyle = "#fde047";
      ctx.font = `700 24px ${fontStack}`;
      ctx.fillText(`⚡ Bo${maxG} 渡劫 ${tw}胜 ${tl}负`, W - 124, nextY + 54);

      const pipR = 20;
      const gap = 52;
      const startX = W - 124 - (maxG - 1) * gap - pipR;
      const pipY = nextY + 102;
      for (let i = 0; i < maxG; i++) {
        const cx = startX + i * gap;
        const ch = decided.length ? decided[i] : (i < tw ? "W" : (i < tw + tl ? "L" : null));
        ctx.beginPath();
        ctx.arc(cx, pipY, pipR, 0, Math.PI * 2);
        if (ch === "W") {
          ctx.fillStyle = "rgba(92, 224, 158, 0.28)";
          ctx.fill();
          ctx.strokeStyle = "#5ce09e";
          ctx.lineWidth = 3;
          ctx.stroke();
          ctx.fillStyle = "#8cf0bc";
          ctx.textAlign = "center";
          ctx.font = `800 22px ${fontStack}`;
          ctx.fillText("✓", cx, pipY + 8);
        } else if (ch === "L") {
          ctx.fillStyle = "rgba(229, 83, 75, 0.28)";
          ctx.fill();
          ctx.strokeStyle = "#e5534b";
          ctx.lineWidth = 3;
          ctx.stroke();
          ctx.fillStyle = "#ffaaa3";
          ctx.textAlign = "center";
          ctx.font = `800 22px ${fontStack}`;
          ctx.fillText("✕", cx, pipY + 8);
        } else {
          ctx.fillStyle = "rgba(255, 255, 255, 0.06)";
          ctx.fill();
          ctx.strokeStyle = "rgba(253, 224, 71, 0.45)";
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      }
    } else if (d.tier) {
      ctx.textAlign = "right";
      ctx.fillStyle = tierColor;
      ctx.font = `800 32px ${fontStack}`;
      ctx.fillText(`${tierIcon} ${tierLabel}`, W - 124, nextY + 94);
    }
    nextY += 186;
  }

  // Highlight tags pills
  if (d.tags.length) {
    ctx.textAlign = "center";
    ctx.font = `600 22px ${fontStack}`;
    let curX = 84;
    let curY = nextY + 12;
    const maxW = W - 84;
    for (const tag of d.tags) {
      const tw = ctx.measureText(tag).width + 38;
      if (curX + tw > maxW) {
        curX = 84;
        curY += 56;
      }
      _roundRectPath(ctx, curX, curY, tw, 44, 22);
      ctx.fillStyle = "rgba(255, 255, 255, 0.08)";
      ctx.fill();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.fillStyle = "#e8f5ee";
      ctx.fillText(tag, curX + tw / 2, curY + 30);
      curX += tw + 14;
    }
  }

  // Footer watermark
  ctx.textAlign = "center";
  ctx.fillStyle = "rgba(235, 246, 240, 0.42)";
  ctx.font = `500 20px ${fontStack}`;
  ctx.fillText("7鬼523 · AI 排位对弈战报", W / 2, H - 82);

  const dataUrl = canvas.toDataURL("image/png");
  const now = new Date();
  const stamp = `${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, "0")}${String(now.getDate()).padStart(2, "0")}-${String(now.getHours()).padStart(2, "0")}${String(now.getMinutes()).padStart(2, "0")}`;
  S.poster = { dataUrl, filename: `7g523-poster-${stamp}.png` };
  render();
  } catch (err) {
    toast(`生成战绩海报失败：${err && err.message ? err.message : err}`);
  }
}

async function downloadBattlePoster() {
  if (!S.poster) return;
  const filename = S.poster.filename || "7g523-poster.png";
  // 1. Trigger standard browser download (works in browsers & WebView2 with ALLOW_DOWNLOADS).
  try {
    const a = document.createElement("a");
    a.href = S.poster.dataUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  } catch (_err) {
    /* ignore */
  }
  // 2. Also persist via local server so desktop webview users always get a real file on disk.
  try {
    const res = await api("/api/poster/save", {
      data_url: S.poster.dataUrl,
      filename,
    });
    if (res && res.path) {
      toast(`战绩海报已保存：${res.path}`, true);
      return;
    }
  } catch (_err) {
    /* fall back to generic message if browser download succeeded */
  }
  toast("战绩海报已保存", true);
}

async function copyBattlePoster() {
  if (!S.poster) return;
  try {
    if (!navigator.clipboard || !window.ClipboardItem) {
      throw new Error("当前环境不支持直接复制图片，请点击「保存 PNG」");
    }
    const resp = await fetch(S.poster.dataUrl);
    const blob = await resp.blob();
    await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
    toast("已复制海报图片到剪贴板");
  } catch (err) {
    toast(err && err.message ? err.message : "复制失败，请点击「保存 PNG」");
  }
}

function apply(snap) {
  if (!snap) return;
  stopReplayAuto();
  S.snap = snap;
  if (snap.account_state) S.accountState = snap.account_state;
  if (snap.profile) saveLocalProfile(snap.profile);
  S.pendingSuit = null;
  S.hoverAction = null;
  S.selected = [];
  S.actionFilter = "all";
  checkSnapshotCallouts(snap);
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
  const nP = Math.max(2, Math.min(4, Number(s.numPlayers || 2)));
  const hS = Math.max(5, Math.min(9, Number(s.handSize || 7)));
  const opponentId = s.opponent;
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
      counter: Boolean(s.counter),
    };
    apply(await api("/api/start", payload));
    S.lastStart = {
      mode: "free",
      opponent_id: opponentId,
      numPlayers: nP,
      handSize: hS,
      seat: s.seat,
      seed,
      estimate: s.estimate,
      counter: s.counter,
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
  _exitBeaconSent = false;
  render();
  try {
    const payload = {
      mode: "ranking",
      preset: "single",
      games: 1,
      use_prior: s.usePrior,
      continue_career: Boolean(
        overrideContinue === true ? true : overrideContinue === false ? false : s.rankContinue
      ),
    };
    if (overrideContinue && typeof overrideContinue === "object") {
      payload.preset = "single";
      payload.games = 1;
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
    toast("排位战绩已记录到生涯殿堂！", true);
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
}

async function quickPlay() {
  const def = defaultManifestOpponent();
  if (def) {
    S.setup.opponent = def.id;
    S.setup.seed = "";
    await startFree();
    return;
  }
  S.screen = "free_setup";
  render();
}

async function postControl(path, body) {
  S.busy = true;
  render();
  try {
    apply(await api(path, body || {}));
  } catch (error) {
    toast(error.message);
  }
  S.busy = false;
  render();
}

let _exitBeaconSent = false;

function _sendRankedExitBeacon() {
  if (_exitBeaconSent) return;
  if (!S.snap || S.snap.mode !== "ranking" || S.snap.phase !== "human") return;
  _exitBeaconSent = true;
  const payload = JSON.stringify({ reason: "page_exit" });
  try {
    if (navigator.sendBeacon) {
      navigator.sendBeacon(
        "/api/quit",
        new Blob([payload], { type: "application/json" })
      );
    }
  } catch (_err) {
    /* ignore unload errors */
  }
}

window.addEventListener("pagehide", _sendRankedExitBeacon);
window.addEventListener("beforeunload", _sendRankedExitBeacon);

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
    if (event.target.hasAttribute && event.target.hasAttribute("data-close-poster")) {
      S.poster = null;
      render();
      return;
    }
    if (event.target.hasAttribute && event.target.hasAttribute("data-close-legend-modal")) {
      S.legendPassedModal = null;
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
    const oppEl = event.target.closest("[data-opp]");
    if (oppEl) {
      S.setup.opponent = oppEl.dataset.opp;
      render();
      return;
    }
    const seatEl = event.target.closest("[data-seat]");
    if (seatEl) {
      S.setup.seat = Number(seatEl.dataset.seat);
      render();
      return;
    }
    const estimateEl = event.target.closest("[data-estimate]");
    if (estimateEl) {
      S.setup.estimate = estimateEl.dataset.estimate === "1";
      render();
      return;
    }
    const counterEl = event.target.closest("[data-counter]");
    if (counterEl) {
      S.setup.counter = counterEl.dataset.counter === "1";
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
    const rankContEl = event.target.closest("[data-rank-continue]");
    if (rankContEl) {
      S.setup.rankContinue = rankContEl.dataset.rankContinue === "1";
      render();
      return;
    }
    const priorEl = event.target.closest("[data-prior]");
    if (priorEl) {
      S.setup.usePrior = priorEl.dataset.prior === "1";
      render();
      api("/api/profile/save", { action: "set_prefs", use_prior: S.setup.usePrior })
        .then((prof) => saveLocalProfile(prof))
        .catch(() => {});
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
    const statsToggleEl = event.target.closest("[data-toggle-stats-n]");
    if (statsToggleEl) {
      const nk = statsToggleEl.dataset.toggleStatsN;
      S.statsExpanded = S.statsExpanded || {};
      S.statsExpanded[nk] = !S.statsExpanded[nk];
      render();
      return;
    }
    const traceFilterEl = event.target.closest("[data-trace-filter]");
    if (traceFilterEl) {
      S.traceFilter = traceFilterEl.dataset.traceFilter || "all";
      render();
      return;
    }
    const traceSortEl = event.target.closest("[data-trace-sort]");
    if (traceSortEl) {
      S.traceSort = S.traceSort === "asc" ? "desc" : "asc";
      render();
      return;
    }
    const trendDotEl = event.target.closest("[data-trend-idx]");
    if (trendDotEl) {
      S.trendSelectedIdx = Number(trendDotEl.dataset.trendIdx);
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
    const replayOpenEl = event.target.closest("[data-replay-path], [data-replay-id]");
    if (replayOpenEl) {
      openReplay({
        traceId: replayOpenEl.dataset.replayId || "",
        tracePath: replayOpenEl.dataset.replayPath || "",
      });
      return;
    }
    const replayStepEl = event.target.closest("[data-replay-step]");
    if (replayStepEl) {
      stopReplayAuto();
      setReplayStep(Number(replayStepEl.dataset.replayStep));
      return;
    }
    const replaySpeedEl = event.target.closest("[data-replay-speed]");
    if (replaySpeedEl) {
      S.replay.speed = Number(replaySpeedEl.dataset.replaySpeed || 1);
      if (S.replay.playing) startReplayAuto();
      else render();
      return;
    }
    const replayActEl = event.target.closest("[data-replay-act]");
    if (replayActEl) {
      const act = replayActEl.dataset.replayAct;
      const total = Number((S.replay.data && S.replay.data.total_steps) || 0);
      if (act === "exit") { closeReplay(); return; }
      if (act === "toggle-reveal") { S.replay.revealAll = !S.replay.revealAll; render(); return; }
      if (act === "toggle-advisor") { toggleReplayAdvisor(); return; }
      if (act === "toggle-play") {
        if (S.replay.playing) { stopReplayAuto(); render(); }
        else startReplayAuto();
        return;
      }
      stopReplayAuto();
      if (act === "first") setReplayStep(0);
      else if (act === "last") setReplayStep(total);
      else if (act === "prev") setReplayStep(S.replay.step - 1);
      else if (act === "next") setReplayStep(S.replay.step + 1);
      else if (act === "prev-trick") stepReplayTrick(-1);
      else if (act === "next-trick") stepReplayTrick(1);
      else if (act === "prev-my-turn") stepReplayHumanTurn(-1);
      else if (act === "next-my-turn") stepReplayHumanTurn(1);
      else if (act === "next-mistake") stepReplayMistake();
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
    if (event.target.id === "player-name-input") S.setup.playerNameDraft = event.target.value;
    if (event.target.id === "acct-username") S.accountUI.username = event.target.value;
    if (event.target.id === "acct-password") S.accountUI.password = event.target.value;
    if (event.target.id === "acct-inline-pw") S.accountUI.loginPassword = event.target.value;
    if (event.target.id === "acct-cur-pw") S.accountUI.curPassword = event.target.value;
    if (event.target.id === "acct-new-pw") S.accountUI.newPassword = event.target.value;
    if (event.target.id === "acct-import-guest") S.accountUI.importGuest = Boolean(event.target.checked);
    if (event.target.id === "replay-scrubber") {
      stopReplayAuto();
      setReplayStep(Number(event.target.value));
    }
  });

  app.addEventListener("change", (event) => {
    if (event.target.id === "replay-file-input") {
      const file = event.target.files && event.target.files[0];
      event.target.value = "";
      if (file) handleReplayFileChosen(file);
    }
  });

  document.addEventListener("keydown", (event) => {
    const tag = (event.target.tagName || "").toLowerCase();
    const typing =
      (tag === "input" && event.target.type !== "range") ||
      tag === "textarea" ||
      event.target.isContentEditable;
    if (typing) return;
    if (event.key === "Enter" || event.key === " ") {
      const statsToggleEl = event.target.closest && event.target.closest("[data-toggle-stats-n]");
      if (statsToggleEl) {
        event.preventDefault();
        const nk = statsToggleEl.dataset.toggleStatsN;
        S.statsExpanded = S.statsExpanded || {};
        S.statsExpanded[nk] = !S.statsExpanded[nk];
        render();
        return;
      }
    }
    if (event.key === "Escape") {
      if (S.showRules) { S.showRules = false; render(); return; }
      if (S.poster) { S.poster = null; render(); return; }
      if (S.legendPassedModal) { S.legendPassedModal = null; render(); return; }
      if (S.screen === "replay") { closeReplay(); return; }
      if (S.pendingSuit) { S.pendingSuit = null; render(); return; }
      if (S.selected.length) { S.selected = []; render(); return; }
      return;
    }
    if (S.screen === "replay" && !S.showRules && S.replay.data) {
      const total = Number(S.replay.data.total_steps || 0);
      if (event.key === "ArrowLeft") {
        event.preventDefault();
        stopReplayAuto();
        if (event.shiftKey) stepReplayTrick(-1);
        else setReplayStep(S.replay.step - 1);
        return;
      }
      if (event.key === "ArrowRight") {
        event.preventDefault();
        stopReplayAuto();
        if (event.shiftKey) stepReplayTrick(1);
        else setReplayStep(S.replay.step + 1);
        return;
      }
      if (event.key === "Home") {
        event.preventDefault();
        stopReplayAuto();
        setReplayStep(0);
        return;
      }
      if (event.key === "End") {
        event.preventDefault();
        stopReplayAuto();
        setReplayStep(total);
        return;
      }
      if (event.key === " ") {
        event.preventDefault();
        if (S.replay.playing) { stopReplayAuto(); render(); }
        else startReplayAuto();
        return;
      }
      if (event.key === "a" || event.key === "A") {
        event.preventDefault();
        toggleReplayAdvisor();
        return;
      }
      if (event.key === "v" || event.key === "V") {
        event.preventDefault();
        S.replay.revealAll = !S.replay.revealAll;
        render();
        return;
      }
      if (event.key === "s" || event.key === "S") {
        event.preventDefault();
        S.handSort = S.handSort === "natural" ? "power" : "natural";
        render();
        return;
      }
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
      if (snap.mode === "ranking" || !snap.counter) return;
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
    case "replay_file": {
      const input = $("#replay-file-input");
      if (input) input.click();
      break;
    }
    case "account":
      S.screen = "account";
      render();
      api("/api/accounts")
        .then((st) => {
          if (st && Array.isArray(st.accounts)) {
            S.accountState = st;
            if (S.screen === "account") render();
          }
        })
        .catch(() => {});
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
      extendRanking(1);
      break;
    case "save-rank":
      saveRankScore();
      break;
    case "battle-poster":
      openBattlePoster();
      break;
    case "download-poster":
      downloadBattlePoster();
      break;
    case "copy-poster":
      copyBattlePoster();
      break;
    case "close-poster":
      S.poster = null;
      render();
      break;
    case "close-legend-modal":
      S.legendPassedModal = null;
      render();
      break;
    case "legend-modal-poster":
      S.legendPassedModal = null;
      openBattlePoster();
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
    case "rematch":
      if (S.lastStart) {
        S.setup.opponent = S.lastStart.opponent_id;
        S.setup.numPlayers = S.lastStart.numPlayers || 2;
        S.setup.handSize = S.lastStart.handSize || 7;
        S.setup.seat = S.lastStart.seat;
      }
      startFree();
      break;
    case "continue":
      postControl("/api/continue");
      break;
    case "quit":
      if (S.snap && S.snap.mode === "ranking" && S.snap.phase === "human") {
        if (!window.confirm("排位对局进行中，直接退出将按负局结算并计入排位分。确定退出吗？")) {
          break;
        }
        _exitBeaconSent = true;
      }
      postControl("/api/quit", { reason: "quit" });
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
      if (S.snap && (S.snap.mode === "ranking" || !S.snap.counter)) break;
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
    const def = defaultManifestOpponent();
    if (def) {
      S.setup.opponent = def.id;
    } else {
      const first = (S.cfg.opponents || [])[0];
      S.setup.opponent = first ? first.id : "lv1";
    }
    syncUsePriorFromProfile();
  }
  render();
}

boot();
