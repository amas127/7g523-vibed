/* 7g523-web — the 牌桌 page.
 *
 * The server exposes the real engine and the real placement session as JSON;
 * this file is presentation plus one fetch helper.  No framework, no build
 * step: open the page the server prints and play. */

"use strict";

const SUIT_BY_LABEL = { "♦": 0, "♣": 1, "♥": 2, "♠": 3 };

const S = {
  cfg: null,
  checkpoints: [],
  snap: null,
  screen: "home",
  setup: {
    opponent: "random",
    customSpec: "",
    customLabel: "",
    customInput: "",
    seat: 0,
    seed: "",
    games: 10,
    usePrior: true,
    useSearch: false,
    search: null,
    estimate: false,
    twinPairs: 30,
    twinSeed: "",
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
};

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
  const preferred = list.find((c) => /F1_actcond/i.test(c.id))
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
      : snap.mode === "placement"
        ? `定级 ${snap.game_index}/${snap.games_total}`
        : "自由对战";
  const opp = snap.opponent;
  const oppBadge = opp
    ? opp.custom
      ? `<span class="badge green">模型 ${esc(oppLabel(opp))}</span>`
      : `<span class="badge">对手 ${esc(oppLabel(opp))} · μ${round2(opp.mu)}</span>`
    : "";
  const searchBadge =
    snap.mode === "free" && opp && !opp.anchor
      ? snap.search
        ? `<span class="badge sky">Search · ${esc(searchLabel(snap.search))}</span>`
        : `<span class="badge">Raw 无搜索</span>`
      : snap.search
        ? `<span class="badge sky">搜索 ${esc(searchLabel(snap.search))}</span>`
        : "";
  return (
    `<div class="modebar">` +
    `<span class="badge gold">${modeLabel}</span>` +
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

function seatBox(snap, seat) {
  const count = (snap.hand_counts || [])[seat] || 0;
  const last = lastPlayOf(snap, seat);
  const backs = Array.from({ length: Math.min(count, 7) }, () => `<div class="card back"></div>`).join("");
  const isTurn = snap.current === seat && snap.phase === "human";
  return (
    `<div class="seat-box ${isTurn ? "active-turn" : ""}">` +
    `<div class="seat-score"><b>${snap.scores[seat]}</b><small>分</small></div>` +
    `<div>` +
    `<div class="who">${esc(snap.names[seat] || "座位" + seat)}${seat === snap.human_seat ? "（你）" : ""}</div>` +
    `<div class="meta">剩余手牌 ${count} 张` +
    (last ? ` · 上一手 ${esc(last.label)}` : "") +
    `</div>` +
    `</div>` +
    revealSlot(snap, seat) +
    `<div class="oppo-cards">${backs}</div>` +
    `</div>`
  );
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
  const oppSeat = 1 - snap.human_seat;
  return (
    `<div class="va">` +
    `<div class="va-top">${modeBar(snap)}</div>` +
    `<div class="va-board">` +
    `<div class="va-opp">${seatBox(snap, oppSeat)}</div>` +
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
    `<div class="va-side">${placementPanel(snap)}${twinPanel(snap)}${estimatePanel(snap)}${renderCounter(snap)}</div>` +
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
  const engineBadgeText = torch ? "PyTorch 就绪" : npnet ? "内置 AI 推理就绪" : "无推理引擎（仅 Random）";
  const quickTargetLabel = preferLadder
    ? `一键挑战 ${oppLabel(topLadder)} (μ ${round2(topLadder.mu)})`
    : champ
      ? `一键挑战 ${champ.id}`
      : topLadder
        ? `快速开局 · ${oppLabel(topLadder)}`
        : "快速开局";
  return (
    `<div class="screen"><div class="wrap">` +
    topNav("7鬼523 · 牌桌", false) +
    `<section class="hero">` +
    `<div class="hero-copy">` +
    `<h1><em>7鬼523</em> 智能牌桌</h1>` +
    `<p class="sub">直连真实引擎、天梯定级与最新强化学习模型。支持单击组牌、双击快出、自然序/大小序一键理牌与实时公开记牌器。</p>` +
    `<div class="hero-cta">` +
    `<button class="btn lg primary" data-nav="quick_play" ${S.busy ? "disabled" : ""}>${esc(quickTargetLabel)}</button>` +
    `<button class="btn lg" data-nav="free_setup">选择对手</button>` +
    `<button class="btn lg" data-nav="place_setup">开始定级</button>` +
    `</div>` +
    `<div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:14px">` +
    `<span class="badge ${engineBadgeClass}">${engineBadgeText}</span>` +
    `<span class="badge">天梯 ${(S.cfg && S.cfg.opponents ? S.cfg.opponents.length : 0)} 档</span>` +
    (S.checkpoints.length ? `<span class="badge gold">本地训练模型 ${S.checkpoints.length} 个</span>` : "") +
    (search ? `<span class="badge sky">搜索包装：${esc(search.label)}</span>` : "") +
    `</div>` +
    `</div>` +
    showcaseFan() +
    `</section>` +
    (plugin && plugin.error
      ? `<div class="hint-note bad" style="margin-bottom:16px">插件加载失败，已回退 raw-only：${esc(plugin.error)}</div>`
      : "") +
    `<div class="mode-cards">` +
    `<button class="mode-card" data-nav="free_setup">` +
    `<div class="mode-head"><h2>自由对战</h2><span class="badge gold">含本地新模型</span></div>` +
    `<p>自由挑选天梯任意档位，或直接加载本地新训练的 checkpoint（如 <code>F1_actcond_h512_40m</code>），可选座位、种子与对手实时胜率读出。</p>` +
    `<div class="mode-foot">进入选对手 →</div>` +
    `</button>` +
    `<button class="mode-card" data-nav="place_setup">` +
    `<div class="mode-head"><h2>定级模式</h2><span class="badge sky">自适应 Elo</span></div>` +
    `<p>按 Thompson + Fisher 信息自适应选档，融合轨迹先验与胜负结果输出诚实 95% CI 水平估计，产物与 <code>7g523-elo</code> 完全一致。</p>` +
    `<div class="mode-foot">配置定级会话 →</div>` +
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
    `对手强度采用 RandomBot=0 的 probit-MLE 绝对表口径；自由对战每局 trace 保存至 <code>traces/web/</code>（可用 <code>7g523-play --replay</code> 回放校验）。` +
    (search ? `<br>搜索包装已启用（${esc(search.label)}），自由对战设置页可逐局调节 t / K / β。` : "") +
    (twin ? `<br>deal-twin 已启用（${esc(twin.label || "")}），结果写入 <code>traces/twins/</code>。` : "") +
    `</div></details>` +
    `</div></div>`
  );
}

function renderFreeSetup() {
  const s = S.setup;
  const groups = unifiedLadderModels();
  const torch = Boolean(S.cfg && S.cfg.torch);
  const npnet = Boolean(S.cfg && S.cfg.npnet);
  const search = S.cfg && S.cfg.search;
  const maxMu = Math.max(200, ...groups.map((g) => Number(g.maxMu || 0)));
  let hasUnavailableLadder = false;

  const localCards = S.checkpoints.length
    ? S.checkpoints
        .slice(0, 12)
        .map((ckpt) => {
          const selected = s.customSpec === ckpt.spec;
          const playable = isSpecPlayable(ckpt.spec, false);
          const isTop = /F1_actcond|D_res_h512/i.test(ckpt.id);
          return (
            `<button class="opp-card featured ${selected ? "selected" : ""}" data-custom-ckpt="${esc(ckpt.spec)}" data-custom-label="${esc(ckpt.id)}" title="${esc(ckpt.path)}" ${playable ? "" : "disabled"}>` +
            `<div class="id">${esc(ckpt.id)}</div>` +
            `<div class="mu">${isTop ? "★ 强力新模型" : "本地训练模型"}</div>` +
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
      const unavailable = !group.anchor && !rawPlayable && !searchPlayable;
      if (unavailable) hasUnavailableLadder = true;
      const primaryId = (group.raw && group.raw.id) || (group.search && group.search.id) || group.id;
      const selected =
        !s.customSpec &&
        ((group.raw && s.opponent === group.raw.id) ||
          (group.search && s.opponent === group.search.id));
      const pills = [];
      if (group.anchor) {
        pills.push(`<span class="mu-pill raw">μ 0 · 基准锚</span>`);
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
      }
      const pinned = (group.search && group.search.search_config) || {};
      const pinBits = [];
      if (pinned.trunc_ply != null) {
        pinBits.push(Number(pinned.trunc_ply) === 0 ? "t全" : `t${pinned.trunc_ply}`);
      }
      if (pinned.rollout_k != null) pinBits.push(`K${pinned.rollout_k}`);
      if (Number(pinned.outcome_blend) > 0) pinBits.push(`β${pinned.outcome_blend}`);
      const tag = group.anchor
        ? "RandomBot（无搜索）"
        : unavailable
          ? "需要 torch"
          : group.search
            ? `已标定搜索配置 · ${pinBits.join("·")}`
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

  return (
    `<div class="screen"><div class="wrap">` +
    topNav("自由对战", true) +
    `<div class="setup-grid">` +
    `<div style="display:flex;flex-direction:column;gap:16px">` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>天梯模型（${groups.length} 个独立模型，按强度排序）</span><span class="badge">Raw / Search 统一视图</span></div>` +
    `<div class="opp-grid">${ladderCards}</div>` +
    (hasUnavailableLadder ? `<div class="hint-note bad">部分 .pt 对手需要 PyTorch 运行时；用 <code>uv run --group train 7g523-web</code> 启动，或导出为 <code>.npz</code> 模型。</div>` : "") +
    `</div>` +
    (localCards
      ? `<div class="setup-card">` +
        `<div class="section-label"><span>其他本地训练模型（${S.checkpoints.length}）</span><span class="badge green">runs/**/agent.pt</span></div>` +
        `<div class="opp-grid">${localCards}</div>` +
        `<div class="custom-ckpt-row">` +
        `<input type="text" id="custom-ckpt-input" value="${esc(s.customInput)}" placeholder="也可直接粘贴任意路径，如 runs/innov_exp/.../agent.pt 或 models/master.npz">` +
        `<button class="btn sm" data-nav="apply-custom-ckpt" ${torch || npnet ? "" : "disabled"}>选中路径</button>` +
        `</div>` +
        `</div>`
      : "") +
    `</div>` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>对局配置</span><span class="badge gold">${esc(currentSelectionLabel)}</span></div>` +
    (search && !isAnchorSelected
      ? `<div class="field"><label>推理模式（同一模型自由切换）</label>` +
        `<div class="seg">` +
        `<button data-use-search="0" class="${s.useSearch ? "" : "on"}">无搜索（Raw）</button>` +
        `<button data-use-search="1" class="${s.useSearch ? "on" : ""}">开启搜索（O4-lite）</button>` +
        `</div><small>${s.useSearch ? "使用 O4-lite 蒙特卡洛搜索增强当前选中模型。" : "直接运行选中模型的神经网络策略（极速响应，零搜索）。"}</small></div>`
      : "") +
    (search && !isAnchorSelected && s.useSearch ? searchControls(search) : "") +
    `<div class="field"><label>你的座位</label>` +
    `<div class="seg">` +
    `<button data-seat="0" class="${s.seat === 0 ? "on" : ""}">0 号位</button>` +
    `<button data-seat="1" class="${s.seat === 1 ? "on" : ""}">1 号位</button>` +
    `</div><small>先手由开局亮牌最小者决定，座位不影响强弱。</small></div>` +
    `<div class="field"><label>发牌种子（可留空）</label>` +
    `<input type="text" id="seed-input" value="${esc(s.seed)}" placeholder="留空则随机，如 42"></div>` +
    `<div class="field"><label>对手价值头实时读出</label>` +
    `<div class="seg">` +
    `<button data-estimate="0" class="${s.estimate ? "" : "on"}">关闭</button>` +
    `<button data-estimate="1" class="${s.estimate ? "on" : ""}">开启</button>` +
    `</div><small>对局右侧实时显示模型对当前局面的预估分差与胜率（不含搜索）。</small></div>` +
    `<div style="display:flex;gap:10px;margin-top:20px;flex-wrap:wrap">` +
    `<button class="btn lg primary" style="flex:1" data-nav="start_free" ${S.busy ? "disabled" : ""}>开始对局</button>` +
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
  const gameButtons = (values) =>
    values
      .map((n) => `<button data-games="${n}" class="${s.games === n ? "on" : ""}">${n} 局</button>`)
      .join("");
  return (
    `<div class="screen"><div class="wrap">` +
    topNav("定级模式", true) +
    `<div class="setup-grid">` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>定级参数</span><span class="badge sky">与 7g523-elo 一致</span></div>` +
    `<div class="field"><label>对局数（偶数，0/1 号位轮换）</label><div class="seg">${gameButtons([2, 4, 6, 10])}</div></div>` +
    `<div class="field"><label>估计通道</label>` +
    `<div class="seg">` +
    `<button data-prior="1" class="${s.usePrior ? "on" : ""}" ${prior ? "" : "disabled"}>轨迹先验 + 结果（推荐）</button>` +
    `<button data-prior="0" class="${s.usePrior ? "" : "on"}">只用结果（冷启动）</button>` +
    `</div>` +
    (prior
      ? `<small>先验：<code>${esc(prior.path)}</code> · v${prior.version}${prior.kind ? " · " + esc(prior.kind) : ""}</small>`
      : `<small>服务端以 --no-trace-prior 启动，仅支持冷启动。</small>`) +
    `</div>` +
    `<div class="field"><label>随机种子（可留空）</label>` +
    `<input type="text" id="seed-input" value="${esc(s.seed)}" placeholder="留空则随机"></div>` +
    `<div style="display:flex;gap:10px;margin-top:20px">` +
    `<button class="btn lg primary" data-nav="start_placement" ${S.busy ? "disabled" : ""}>开始定级</button>` +
    `<button class="btn lg ghost" data-nav="home">返回</button>` +
    `</div>` +
    `</div>` +
    `<div class="setup-card">` +
    `<div class="section-label"><span>定级说明</span></div>` +
    `<div class="hint-note" style="margin-top:0">` +
    `<b>调度机制</b>：前 2 局 Thompson 探索，后续按 Fisher 信息挑选最能区分水平的档位；若 95% CI 收敛到 ±50 以内会提前结束。<br><br>` +
    `<b>诚实区间</b>：10 局给出点估计与 95% CI（provisional 属正常状态），所有 trace 与报告写入 <code>traces/sessions/</code>。` +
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
  const humanWon = !aborted && result.winner === snap.human_seat;
  const oppWon = !aborted && result.winner != null && result.winner !== snap.human_seat;
  const opp = snap.opponent || {};
  return (
    `<div class="screen"><div class="wrap">` +
    topNav("对局结算", true) +
    `<div class="result-card">` +
    `<div class="big-outcome ${humanWon ? "win" : oppWon ? "loss" : ""}">${aborted ? "本局已中止" : esc(result.outcome || "对局结束")}</div>` +
    `<div class="scores">${scores.map((score, seat) => `<div>${esc(snap.names[seat])} <b>${score}</b></div>`).join("")}</div>` +
    `<dl class="kv">` +
    `<dt>对手</dt><dd>${esc(oppLabel(opp))}${opp.custom ? "（本地模型）" : ` (μ ${round2(opp.mu)})`}</dd>` +
    `<dt>你的座位</dt><dd>${snap.human_seat} 号位</dd>` +
    `<dt>发牌种子</dt><dd>${snap.seed == null ? "—" : snap.seed}</dd>` +
    (snap.search ? `<dt>搜索配置</dt><dd>${esc(searchLabel(snap.search))}</dd>` : "") +
    (result.steps ? `<dt>总步数</dt><dd>${result.steps}</dd>` : "") +
    (result.trace_path || snap.trace_path ? `<dt>回放文件</dt><dd><code>${esc(result.trace_path || snap.trace_path)}</code></dd>` : "") +
    `</dl>` +
    `<div class="actions">` +
    `<button class="btn lg primary" data-nav="rematch">再来一局</button>` +
    `<button class="btn lg" data-nav="free_setup">换对手</button>` +
    `<button class="btn lg ghost" data-nav="home">返回首页</button>` +
    `</div></div></div></div>`
  );
}

function renderRound() {
  const snap = S.snap || {};
  if (snap.mode === "twin") return renderTwinRound();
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

function screenHTML() {
  const snap = S.snap;
  switch (S.screen) {
    case "free_setup": return renderFreeSetup();
    case "place_setup": return renderPlaceSetup();
    case "twin_setup": return renderTwinSetup();
    case "game": return renderTable(snap);
    case "result": return renderResult();
    case "round": return renderRound();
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
  S.pendingSuit = null;
  S.hoverAction = null;
  S.selected = [];
  S.actionFilter = "all";
  const phase = snap.phase;
  if (phase === "human") S.screen = "game";
  else if (phase === "game_over" || phase === "aborted") S.screen = "result";
  else if (phase === "round_over") S.screen = "round";
  else if (phase === "session_over") {
    S.screen = snap.mode === "twin" ? "twin_summary" : "placement_summary";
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
  const activeGroup = selectedModelGroup();
  const useSearch = Boolean(S.cfg && S.cfg.search && s.useSearch && !(activeGroup && activeGroup.anchor));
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
      seat: s.seat,
      seed,
      estimate: Boolean(s.estimate),
    };
    if (s.customSpec) {
      payload.custom_spec = s.customSpec;
      if (s.customLabel) payload.custom_label = s.customLabel;
    }
    if (S.cfg && S.cfg.search) {
      payload.use_search = useSearch;
      if (useSearch && s.search) payload.search = s.search;
    }
    apply(await api("/api/start", payload));
    S.lastStart = {
      mode: "free",
      opponent_id: opponentId,
      customSpec: s.customSpec,
      customLabel: s.customLabel,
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
    case "quick_play":
      quickPlay();
      break;
    case "start_free":
      startFree();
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
