/* My Stocks: phone app. Reads data.json (rebuilt by each refresh).
   Your positions are kept ONLY in this browser (localStorage), never uploaded. */
"use strict";

const POS_KEY = "mystocks.positions.v1";
const LINE_KEY = "mystocks.line.v1";
const TAB_KEY = "mystocks.tab.v1";
let D = null;                 // data.json
let tab = load(TAB_KEY, "mine");
let positions = load(POS_KEY, {});
let openTicker = null;        // watchlist detail
let editing = null;           // ticker whose position form is open
let wlFilter = "all";
const chartRange = {};        // ticker -> days shown

function load(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch (e) { return d; } }
function save(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { } }

/* ---------------------------------------------------------------- helpers */
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const money = (x) => x == null ? "–" : (Math.abs(x) >= 1000 ? "$" + Math.round(x).toLocaleString("en-US") : "$" + x.toFixed(2));
const pct = (x, d = 0) => x == null ? "–" : (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x * 100).toFixed(d) + "%";
const pctAbs = (x, d = 0) => x == null ? "–" : Math.abs(x * 100).toFixed(d) + "%";
const sgn = (x) => x > 0 ? "pos" : x < 0 ? "neg" : "";
const fmtDate = (s) => { const d = new Date(s + "T12:00:00"); return d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" }); };
const shortDate = (s) => { const d = new Date(s + "T12:00:00"); return d.toLocaleDateString("en-US", { month: "short", day: "numeric" }); };
function ago(iso) {
  const m = (Date.now() - new Date(iso).getTime()) / 60000;
  if (m < 2) return "just now"; if (m < 60) return Math.round(m) + " min ago";
  if (m < 48 * 60) return Math.round(m / 60) + " h ago"; return Math.round(m / 1440) + " days ago";
}
const stock = (t) => D.stocks.find((s) => s.ticker === t);
const LINE_RULES = {
  trail_pct15: "15% below the high", trail_pct25: "25% below the high",
  "trail_m1.5": "1.5 typical months below the high", "trail_m2.0": "2 typical months below the high",
  "trail_m2.5": "2.5 typical months below the high", "trail_m3.0": "3 typical months below the high",
};
const pickedRule = () => D.research?.safety?.pick || "trail_pct25";
const lineRule = () => { const k = load(LINE_KEY, null); return LINE_RULES[k] ? k : pickedRule(); };
/** Safety-line price for a given high and typical-month move, under rule k. */
function lineFrom(peak, month, k = lineRule()) {
  return k.startsWith("trail_pct") ? peak * (1 - parseFloat(k.slice(9)) / 100) : peak * Math.exp(-parseFloat(k.slice(7)) * month);
}

function myTickers() {
  const own = Object.keys(positions).filter((t) => stock(t));
  if (own.length) return own;
  return D.stocks.filter((s) => s.holding).map((s) => s.ticker);
}

/* --------------------------------------------------------------- the plan */
function volMonthAt(closes, i) {
  const r = [];
  for (let k = Math.max(1, i - 250); k <= i; k++) {
    if (closes[k] != null && closes[k - 1] != null) r.push(Math.log(closes[k] / closes[k - 1]));
  }
  if (r.length < 60) return null;
  const m = r.reduce((a, b) => a + b, 0) / r.length;
  const v = r.reduce((a, b) => a + (b - m) ** 2, 0) / (r.length - 1);
  return Math.sqrt(v) * Math.sqrt(21);
}

/** Safety line + profit targets for a position. */
function plan(s, p) {
  const dates = D.dates, closes = s.closes;
  let i0 = dates.findIndex((d) => d >= p.date);
  const beforeData = p.date < dates[0];
  if (i0 < 0) i0 = dates.length - 1;
  while (i0 < closes.length - 1 && closes[i0] == null) i0++;
  const month = volMonthAt(closes, i0) ?? s.turning?.month ?? (s.typical_week || 0.05) * Math.sqrt(21 / 5);
  let peak = p.price, peakDate = p.date;
  for (let k = i0; k < closes.length; k++) if (closes[k] != null && closes[k] > peak) { peak = closes[k]; peakDate = dates[k]; }
  const rule = lineRule();
  const line = lineFrom(peak, month, rule);
  const t1 = p.price * Math.exp(2 * month), t2 = p.price * Math.exp(4 * month);
  // Days the price closed below the line since buying (rule would have said sell)
  let brokeOn = null, pk = p.price;
  for (let k = i0; k < closes.length; k++) {
    const c = closes[k]; if (c == null) continue;
    pk = Math.max(pk, c);
    if (c < lineFrom(pk, month, rule)) { brokeOn = dates[k]; break; }
  }
  const price = s.price;
  return {
    month, peak, peakDate, line, t1, t2, rule, beforeData, brokeOn,
    gain: price / p.price - 1, value: price * (p.shares || 0), cost: p.price * (p.shares || 0),
    toLine: line / price - 1,
  };
}

/** One clear instruction per stock. */
function action(s, p, pl) {
  const ck = s.check;
  if (p && pl) {
    if (s.price < pl.line) return { c: "bad", icon: "⛔", t: "Below your safety line: the plan says sell",
      w: `It closed at ${money(s.price)}, under your safety line of ${money(pl.line)}. The rule exists to stop a drop from eating your money. Selling now keeps the rest.` };
    if (s.price >= pl.t2) return { c: "info", icon: "💰", t: "Second profit target hit: sell another third",
      w: `You're up ${pct(pl.gain)}. The profit plan sells a third at ${money(pl.t1)} and another third at ${money(pl.t2)}. Keep the last third with the safety line (${money(pl.line)}).` };
    if (s.price >= pl.t1) return { c: "info", icon: "💰", t: "Profit target hit: sell a third",
      w: `You're up ${pct(pl.gain)}. Selling a third at ${money(pl.t1)} or above locks in some profit. Keep the rest while it stays above the safety line (${money(pl.line)}).` };
    const near = pl.toLine > -0.08;
    if (ck.verdict === "avoid") return { c: "warn", icon: "✋", t: near ? "Keep for now, but it's close to your safety line" : "Keep, but don't buy more",
      w: `${ck.reason} Sell if it closes below ${money(pl.line)}.` };
    if (near) return { c: "warn", icon: "👀", t: "Keep, but it's close to your safety line",
      w: `Only ${pctAbs(pl.toLine)} above the line (${money(pl.line)}). If it closes below that, the plan says sell.` };
    if (ck.verdict === "trim") return { c: "warn", icon: "✂️", t: "Keep, consider taking some profit", w: ck.reason };
    if (ck.verdict === "watch") return { c: "warn", icon: "👀", t: "Keep, watch closely", w: `${ck.reason} Safety line: ${money(pl.line)}.` };
    return { c: "good", icon: "✅", t: "Keep holding", w: `Above your safety line (${money(pl.line)}, ${pctAbs(pl.toLine)} below today). ${ck.verdict === "hold" ? ck.reason : ""}` };
  }
  const map = { hold: ["good", "✅", "Healthy: fine to hold"], watch: ["warn", "👀", "Hold, but watch closely"],
    trim: ["warn", "✂️", "Consider taking some profit"], avoid: ["bad", "✋", "Avoid adding more"],
    unknown: ["none", "❔", "Not enough data to judge"] };
  const [c, icon, t] = map[ck.verdict] || map.unknown;
  return { c, icon, t, w: ck.reason };
}

/* ----------------------------------------------------------------- chart */
function sma(a, n) {
  const out = new Array(a.length).fill(null); let sum = 0, cnt = 0; const q = [];
  for (let i = 0; i < a.length; i++) {
    const v = a[i]; q.push(v); if (v != null) { sum += v; cnt++; }
    if (q.length > n) { const o = q.shift(); if (o != null) { sum -= o; cnt--; } }
    if (q.length === n && cnt === n) out[i] = sum / n;
  }
  return out;
}

function drawChart(el) {
  const s = stock(el.dataset.t); if (!s) return;
  const days = chartRange[s.ticker] || 252;
  const W = Math.max(260, el.clientWidth), H = Math.round(Math.min(240, Math.max(170, W * 0.5)));
  const padL = 4, padR = 52, padT = 10, padB = 22;
  const n = s.closes.length, start = Math.max(0, n - days);
  const c = s.closes.slice(start), dates = D.dates.slice(start);
  const ma50 = sma(s.closes, 50).slice(start), ma200 = sma(s.closes, 200).slice(start);
  const p = positions[s.ticker]; const pl = p ? plan(s, p) : null;
  const vals = [...c, ...ma50, ...ma200].filter((v) => v != null);
  if (p) vals.push(p.price); if (pl) vals.push(pl.line);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const padY = (hi - lo) * 0.06 || hi * 0.05; lo -= padY; hi += padY;
  const x = (i) => padL + (i / Math.max(1, c.length - 1)) * (W - padL - padR);
  const y = (v) => padT + (1 - (v - lo) / (hi - lo)) * (H - padT - padB);
  const path = (arr) => { let d = "", pen = false; arr.forEach((v, i) => { if (v == null) { pen = false; return; } d += (pen ? "L" : "M") + x(i).toFixed(1) + "," + y(v).toFixed(1); pen = true; }); return d; };
  // y ticks
  const step = niceStep((hi - lo) / 4); const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) ticks.push(v);
  // x ticks: first trading day of some months
  const xt = []; let lastM = null; const every = days > 300 ? 3 : days > 130 ? 2 : 1;
  dates.forEach((d, i) => { const m = d.slice(0, 7); if (m !== lastM) { lastM = m; const mo = +d.slice(5, 7); if (i > 8 && i < dates.length - 8 && (mo - 1) % every === 0) xt.push(i); } });
  const hl = (v, cls, color, dash, label) => {
    const yy = y(v);
    return `<line x1="${padL}" x2="${W - padR}" y1="${yy}" y2="${yy}" stroke="${color}" stroke-width="2" ${dash ? 'stroke-dasharray="5 4"' : ""}/>` +
      `<text x="${W - padR + 4}" y="${yy + 4}" class="ax" style="fill:${color};font-weight:700">${label}</text>`;
  };
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(s.ticker)} price chart">`;
  const refY = [p ? y(p.price) : null, pl ? y(pl.line) : null].filter((v) => v != null);
  const clash = (v) => refY.some((r) => Math.abs(r - y(v)) < 13);
  svg += ticks.map((v) => `<line class="gl" x1="${padL}" x2="${W - padR}" y1="${y(v)}" y2="${y(v)}"/>${clash(v) ? "" : `<text class="ax" x="${W - padR + 4}" y="${y(v) + 4}">${tickFmt(v)}</text>`}`).join("");
  svg += xt.map((i) => `<text class="ax" x="${x(i)}" y="${H - 5}" text-anchor="middle">${new Date(dates[i] + "T12:00:00").toLocaleDateString("en-US", { month: "short" })}</text>`).join("");
  svg += `<path d="${path(ma200)}" fill="none" stroke="var(--s-ma200)" stroke-width="2" stroke-linejoin="round"/>`;
  svg += `<path d="${path(ma50)}" fill="none" stroke="var(--s-ma50)" stroke-width="2" stroke-linejoin="round"/>`;
  if (p) svg += hl(p.price, "", "var(--s-buy)", true, "Buy");
  if (pl) svg += hl(pl.line, "", "var(--s-safe)", true, "Safety");
  svg += `<path d="${path(c)}" fill="none" stroke="var(--s-price)" stroke-width="2.25" stroke-linejoin="round" stroke-linecap="round"/>`;
  const li = c.length - 1;
  svg += `<circle cx="${x(li)}" cy="${y(c[li])}" r="4" fill="var(--s-price)" stroke="var(--card)" stroke-width="2"/>`;
  svg += `<g class="hover" style="display:none"><line y1="${padT}" y2="${H - padB}" stroke="var(--faint)" stroke-width="1"/><circle r="5" fill="var(--s-price)" stroke="var(--card)" stroke-width="2"/></g>`;
  svg += `<rect x="0" y="0" width="${W}" height="${H}" fill="transparent"/></svg>`;
  el.innerHTML = svg;
  const svgEl = el.querySelector("svg"), g = svgEl.querySelector(".hover"), tip = $("#tip");
  const move = (ev) => {
    const r = svgEl.getBoundingClientRect();
    const px = (ev.clientX - r.left) * (W / r.width);
    let i = Math.round(((px - padL) / (W - padL - padR)) * (c.length - 1));
    i = Math.max(0, Math.min(c.length - 1, i));
    while (i > 0 && c[i] == null) i--;
    if (c[i] == null) return;
    g.style.display = ""; g.querySelector("line").setAttribute("x1", x(i)); g.querySelector("line").setAttribute("x2", x(i));
    const ci = g.querySelector("circle"); ci.setAttribute("cx", x(i)); ci.setAttribute("cy", y(c[i]));
    let txt = `${shortDate(dates[i])}: ${money(c[i])}`;
    if (ma50[i] != null) txt += ` · 50-day ${money(ma50[i])}`;
    tip.textContent = txt; tip.hidden = false;
    tip.style.left = Math.min(window.innerWidth - 90, Math.max(90, r.left + x(i) * (r.width / W))) + "px";
    tip.style.top = (r.top + y(c[i]) * (r.height / H) - 8) + "px";
  };
  const leave = () => { g.style.display = "none"; tip.hidden = true; };
  svgEl.addEventListener("pointermove", move); svgEl.addEventListener("pointerdown", move);
  svgEl.addEventListener("pointerleave", leave); svgEl.addEventListener("pointercancel", leave);
}
function niceStep(raw) { const p = Math.pow(10, Math.floor(Math.log10(raw))); const f = raw / p; return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p; }
function tickFmt(v) { return v >= 1000 ? "$" + (v / 1000).toFixed(v >= 10000 ? 0 : 1) + "k" : v >= 10 ? "$" + Math.round(v) : "$" + v.toFixed(2); }
function drawCharts() { document.querySelectorAll(".chart-box").forEach(drawChart); }

/* --------------------------------------------------------------- sections */
function turningSection(s) {
  const tp = s.turning, R = D.research?.turning;
  if (!tp) return `<div class="sec"><div class="sec-t">📈 Turning point</div><p class="muted">Not enough price history yet.</p></div>`;
  const signNames = { overheated: ["Overheated", "lots of up days in a row (RSI 70+)"], stretched: ["Stretched", "far above its 50-day average"], losing_steam: ["Losing steam", "slipped below its 10-day average"] };
  const chips = Object.entries(signNames).map(([k, [n, d]]) => `<span class="sign ${tp.signs[k] ? "on" : ""}" title="${esc(d)}">${tp.signs[k] ? "⚠︎ " : ""}${n}</span>`).join("");
  const dropTxt = `${pctAbs(tp.drop_size)}+`;
  if (!tp.climbing) {
    return `<div class="sec"><div class="sec-t">📈 Turning point</div>
      <p>Not on a big climb right now: it's ${pct(tp.climb)} above its 3-month low (${money(tp.low_price)} on ${shortDate(tp.low_date)}), which is normal for this stock.</p>
      <div class="signs">${chips}</div>
      <p class="hint">This check switches on when a stock has climbed well off a recent low, the moment you'd be deciding whether to lock in profit.</p></div>`;
  }
  const rate = tp.rate, base = tp.base;
  let level = "Normal", cls = "c-none";
  if (rate != null && base != null) {
    if (rate >= base + 0.05) { level = "Higher than usual"; cls = "c-bad"; }
    else if (rate <= base - 0.05) { level = "Lower than usual"; cls = "c-good"; }
  }
  const useful = R?.useful;
  const width = rate != null ? Math.min(100, Math.round(rate * 100 / 0.6 * 100) / 100) : 0;
  return `<div class="sec"><div class="sec-t">📈 Turning point <span class="badge ${cls}">Drop risk: ${level}</span></div>
    <p>Climbing from a low: <b>${pct(tp.climb)}</b> since ${shortDate(tp.low_date)} (${money(tp.low_price)}). Warning signs showing: <b>${tp.n_signs} of 3</b>.</p>
    <div class="signs">${chips}</div>
    ${rate != null ? `<p>In the past, after climbs like this with ${tp.n_signs} sign${tp.n_signs === 1 ? "" : "s"}, a sharp drop (${dropTxt} for this stock) came within a month <b>${pctAbs(rate)}</b> of the time. For climbing stocks in general: ${pctAbs(base)}.</p>
    <div class="meter" aria-hidden="true"><i class="${cls}" style="width:${width}%;background:currentColor"></i></div><div class="meter-l"><span>0%</span><span>chance of a sharp drop within a month</span><span>60%</span></div>` : ""}
    <p class="hint">${useful ? "In testing, more warning signs did come before more drops, in both older and recent years." :
      "Honest note: in our tests these warning signs did <b>not</b> reliably predict drops, so nobody can time the turn from them. Your safety line is what actually protects you."}</p></div>`;
}

function positionSection(s, p, pl) {
  if (editing === s.ticker) return positionForm(s, p);
  if (!p) return `<button class="btn wide" data-edit="${s.ticker}">＋ Add my buy price to get a safety line</button>`;
  return `<div class="sec"><div class="sec-t">🛟 My position</div>
    <div class="facts">
      <div class="fact"><b>Bought</b><span>${money(p.price)}</span><small>${fmtDate(p.date)}${p.shares ? ` · ${p.shares} sh` : ""}</small></div>
      <div class="fact"><b>Gain</b><span class="${sgn(pl.gain)}">${pct(pl.gain, 1)}</span><small>${p.shares ? `${money(pl.value)} now (${pl.value >= pl.cost ? "+" : "−"}${money(Math.abs(pl.value - pl.cost))})` : "add shares to see $"}</small></div>
      <div class="fact"><b>Safety line</b><span style="color:var(--s-safe)">${money(pl.line)}</span><small>${pctAbs(pl.toLine)} below today · sell if it closes under</small></div>
      <div class="fact"><b>Profit plan</b><span>${money(pl.t1)} / ${money(pl.t2)}</span><small>sell ⅓ at each (${pct(pl.t1 / p.price - 1)} / ${pct(pl.t2 / p.price - 1)})</small></div>
    </div>
    <p class="hint">Your safety line is ${LINE_RULES[pl.rule]} (${pctAbs(1 - pl.line / pl.peak)} below ${money(pl.peak)}, the highest close since you bought) and only ever moves up. Change it in Learn.${pl.beforeData ? " You bought before the data here starts, so the highest point is counted from 2 years ago." : ""}${pl.brokeOn && s.price >= pl.line ? ` It was broken once already, on ${shortDate(pl.brokeOn)}.` : ""}</p>
    <button class="btn" data-edit="${s.ticker}">Edit position</button></div>`;
}

function positionForm(s, p) {
  const today = new Date().toISOString().slice(0, 10);
  return `<form class="form sec" data-form="${s.ticker}"><div class="sec-t">My ${esc(s.ticker)} position</div>
    <label>Price I paid per share ($)<input name="price" inputmode="decimal" required value="${p ? p.price : ""}" placeholder="e.g. ${s.price.toFixed(2)}"></label>
    <label>Number of shares (optional, can be a fraction)<input name="shares" inputmode="decimal" value="${p?.shares ?? ""}" placeholder="e.g. 2.5"></label>
    <label>Date I bought<input name="date" type="date" required max="${today}" value="${p ? p.date : ""}"></label>
    <div class="hint">Saved only on this phone. Nothing is uploaded.</div>
    <div class="btns"><button class="btn primary" type="submit">Save</button><button class="btn" type="button" data-cancel>Cancel</button>
    ${p ? `<button class="btn danger" type="button" data-remove="${s.ticker}">Remove</button>` : ""}</div></form>`;
}

function stockCard(s) {
  const p = positions[s.ticker]; const pl = p ? plan(s, p) : null; const a = action(s, p, pl);
  const ck = s.check; const icons = { 1: "✅", 0: "➖", "-1": "⚠️", "-2": "❌", null: "❔" };
  const trendWord = s.trend === 1 ? "🟢 Uptrend" : s.trend === -1 ? "🔴 Downtrend" : "⚪ No trend yet";
  const days = chartRange[s.ticker] || 252;
  return `<article class="card" id="card-${s.ticker}">
    <div class="head"><div><div class="tk">${esc(s.ticker)}</div><div class="nm">${esc(s.name)}</div></div>
      <div class="px"><div class="p">${money(s.price)}</div><div class="d ${sgn(s.chg_1d)}">${pct(s.chg_1d, 1)} today</div></div></div>
    <div class="action c-${a.c}"><div class="a-t"><span aria-hidden="true">${a.icon}</span><span>${esc(a.t)}</span></div><div class="a-w">${esc(a.w)}</div></div>
    <div class="chart chart-box" data-t="${s.ticker}"></div>
    <div class="legend"><span><i style="border-color:var(--s-price)"></i>Price</span><span><i style="border-color:var(--s-ma50)"></i>50-day avg</span><span><i style="border-color:var(--s-ma200)"></i>200-day avg</span>
      ${p ? `<span><i class="dash" style="border-color:var(--s-buy)"></i>My buy</span><span><i class="dash" style="border-color:var(--s-safe)"></i>Safety line</span>` : ""}</div>
    <div class="chart-ranges">${[[63, "3M"], [126, "6M"], [252, "1Y"], [504, "2Y"]].map(([d, l]) => `<button data-range="${s.ticker}:${d}" aria-pressed="${d === days}">${l}</button>`).join("")}</div>
    ${positionSection(s, p, pl)}
    ${turningSection(s)}
    <div class="sec"><div class="sec-t">🧭 Trend <span class="badge ${s.trend === 1 ? "c-good" : s.trend === -1 ? "c-bad" : "c-none"}">${trendWord}</span></div>
      ${s.trend ? `<p>${esc(s.label)}, for ${esc(s.age_text)}.</p><p>${esc(s.how_long)}</p>` : `<p>${esc(s.label)}</p>`}
      <p class="hint">The trend tells you where it has been, not where it's going: in our tests it didn't predict the next 3 months.</p></div>
    <div class="facts">
      <div class="fact"><b>Tomorrow</b><span>${money(s.low_1d)} – ${money(s.high_1d)}</span><small>likely range (4 in 5 days)</small></div>
      <div class="fact"><b>Next week</b><span>${money(s.low_week)} – ${money(s.high_week)}</span><small>likely range (4 in 5 weeks)</small></div>
      <div class="fact"><b>Last 5 days</b><span class="${sgn(s.ret_5)}">${pct(s.ret_5, 1)}</span><small>${esc(s.move_word)} (normal ±${pctAbs(s.typical_week)})</small></div>
      <div class="fact"><b>Past year</b><span class="${sgn(s.price_1y)}">${s.price_1y == null ? "–" : pct(s.price_1y)}</span><small>${s.off_high == null ? "" : pct(s.off_high) + " from 52-wk high"}</small></div>
    </div>
    ${s.earn_date ? `<p class="hint">📅 Next earnings report around <b>${esc(s.earn_date)}</b>${s.earn_days <= 7 ? " ⚠️ expect a big move" : ""}.</p>` : ""}
    <details><summary>Business checkup: ${esc(ck.label)}</summary>
      <p>${esc(ck.reason)}</p>
      ${ck.areas.map((x) => `<div class="area">${icons[x.score] ?? "❔"} <span class="t">${esc(x.title)}</span><br>${esc(x.why)}</div>`).join("")}
      ${ck.watch?.length ? `<div class="area">👀 <span class="t">Watch for</span><br>${esc(ck.watch.join("; "))}.</div>` : ""}
    </details>
    ${s.short_history ? `<p class="hint">Newer company: less history, so treat everything here as rougher.</p>` : ""}
  </article>`;
}

/* ------------------------------------------------------------------ pages */
function marketStrip() {
  const m = D.market;
  return `<div class="market">
    <div><b>Market</b><span class="${sgn(m.spy_week)}">${pct(m.spy_week, 1)}</span><small>this week</small></div>
    <div><b>Chip stocks</b><span class="${sgn(m.chips_week)}">${pct(m.chips_week, 1)}</span><small>this week</small></div>
    <div><b>Mood</b><span>${esc(m.mood)}</span><small>fear gauge ${Math.round(m.vix)}</small></div></div>`;
}

function pageMine() {
  const ts = myTickers(); const any = Object.keys(positions).length > 0;
  let h = (D.synthetic ? `<div class="banner c-warn"><b>Test data.</b> Not real prices.</div>` : "") + marketStrip();
  if (!any) h += `<div class="banner c-info">Add your buy price on each stock below to get your own safety line and profit targets. It stays on this phone.</div>`;
  h += ts.map((t) => stockCard(stock(t))).join("");
  h += `<button class="btn wide" data-goto="watch">＋ Add another stock from the watchlist</button>`;
  return h;
}

function pageWatch() {
  if (openTicker && stock(openTicker)) {
    const s = stock(openTicker); const own = !!positions[s.ticker];
    return `<button class="back" data-back>‹ Watchlist</button>${stockCard(s)}
      ${own ? "" : `<button class="btn wide primary" data-edit="${s.ticker}" data-addmine>★ Add to My stocks</button>`}`;
  }
  const order = { avoid: 0, trim: 1, watch: 2, hold: 3, unknown: 4 };
  const filters = [["all", "All"], ["up", "Uptrend"], ["climb", "Climbing"], ["hold", "Healthy"], ["avoid", "Risky"]];
  let list = D.stocks.slice();
  if (wlFilter === "up") list = list.filter((s) => s.trend === 1);
  if (wlFilter === "climb") list = list.filter((s) => s.turning?.climbing);
  if (wlFilter === "hold") list = list.filter((s) => s.check.verdict === "hold");
  if (wlFilter === "avoid") list = list.filter((s) => ["avoid", "trim", "watch"].includes(s.check.verdict));
  list.sort((a, b) => (order[a.check.verdict] - order[b.check.verdict]) || a.ticker.localeCompare(b.ticker));
  const cls = { good: "c-good", mid: "c-warn", down: "c-bad", up: "c-good", blue: "c-info", none: "c-none" };
  return `<div class="filter">${filters.map(([k, l]) => `<button data-filter="${k}" aria-pressed="${wlFilter === k}">${l}</button>`).join("")}</div>
    <div class="card list">${list.map((s) => `<button class="li" data-open="${s.ticker}">
      <span class="l"><span><span class="tk">${esc(s.ticker)}</span> ${positions[s.ticker] ? "★" : ""}</span><span><span class="badge ${cls[s.check.color] || "c-none"}">${esc(s.check.label)}</span></span></span>
      <span class="r"><span class="p">${money(s.price)}</span><br><span class="${sgn(s.ret_5)}">${pct(s.ret_5, 1)}</span> wk ${s.trend === 1 ? "🟢" : s.trend === -1 ? "🔴" : "⚪"}${s.turning?.climbing ? " 📈" : ""}</span></button>`).join("") || `<p class="muted">Nothing matches.</p>`}</div>
    <p class="hint">🟢 uptrend · 🔴 downtrend · 📈 climbing well off a recent low. Tap a stock for its chart and details.</p>`;
}

function pageLearn() {
  const S = D.research?.safety, T = D.research?.turning, rule = lineRule(), picked = pickedRule();
  const names = { hold: "Just hold 1 year", "trail_m1.5": "Safety line, tight (1.5)", "trail_m2.0": "Safety line, medium (2)", "trail_m2.5": "Safety line, wide (2.5)", "trail_m3.0": "Safety line, very wide (3)", trail_pct15: "15% below the high", trail_pct25: "25% below the high", staged: "Profit plan + line (2.5)" };
  const safetyTable = (P) => `<div class="tbl"><table><tr><th>Rule</th><th>Typical</th><th>Bad case</th><th>Lost 30%+</th><th>Sold early*</th></tr>
    ${Object.keys(names).filter((k) => P[k]).map((k) => `<tr><td>${names[k]}${k === picked ? " ◀" : ""}</td><td>${pct(P[k].median)}</td><td>${pct(P[k].p10)}</td><td>${pctAbs(P[k].big_loss)}</td><td>${P[k].regret == null ? "–" : pctAbs(P[k].regret * P[k].sold)}</td></tr>`).join("")}</table></div>`;
  const signsTable = (rows) => `<div class="tbl"><table><tr><th>Warning signs</th><th>Times</th><th>Sharp drop within 1 month</th><th>Typical next month</th></tr>
    ${rows.filter((r) => r.n).map((r) => `<tr><td>${r.signs} of 3</td><td>${r.n.toLocaleString()}</td><td>${pctAbs(r.gave_back)}</td><td>${pct(r.fwd_1m, 1)}</td></tr>`).join("")}</table></div>`;
  return `<div class="learn">
  <h2>Safety line</h2><div class="card">
    <p><b>What it is:</b> a price under your stock that follows it up but never down. If the stock closes below it, you sell. It's how you "secure the profit" when a stock rises from a low: you don't have to guess the top, you just let the line catch the fall.</p>
    <p><b>Yours:</b> sell if it closes <b>${LINE_RULES[rule]}</b> (the highest close since you bought). ${rule === picked ? "This is the rule the test picked (below)." : ""}</p>
    <p class="hint">"Typical month" lines adjust to how wild each stock is: a calm stock like MSFT gets a closer line than a wild one like CRWV. For very wild stocks that line ends up far away, which is why the simple % rule won.</p>
    <p><b>Profit plan:</b> sell a third when you're up 2 typical months, another third at 4, and keep the rest with the safety line. Locking in part of a gain means a drop can't take all of it.</p>
    <label class="form"><span class="hint">Change my line (saved on this phone)</span>
      <select id="width">${Object.entries(LINE_RULES).map(([k, l]) => `<option value="${k}" ${k === rule ? "selected" : ""}>${l}${k === picked ? " (picked by the test)" : ""}</option>`).join("")}</select></label>
  </div>
  ${S ? `<h2>Did it work? (honest test)</h2><div class="card">
    <p>We pretended to buy ${S.n_stocks} chip and tech stocks on ${S.n_entries.toLocaleString()} different dates since ${S.since.slice(0, 4)}, held up to a year, and compared rules. The default rule was picked using years before 2022 (of the rules that at least halved the chance of a 30%+ loss, the one that sold least often); this is how it did <b>from 2022 on</b>:</p>
    ${safetyTable(S.newer)}
    <p class="hint">Typical = middle result. Bad case = 1 in 10 outcomes was worse than this. *Sold early = it sold, and 3 months later the stock was higher. ◀ = the rule picked by the test.</p>
    <details><summary>Before 2022</summary>${safetyTable(S.older)}</details>
    ${safetyVerdict(S)}</div>` : ""}
  ${T ? `<h2>Can anyone call the turning point?</h2><div class="card">
    <p>We looked at ${T.n.toLocaleString()} days when one of ${T.n_stocks} stocks had climbed well off its 3-month low, and checked three common warning signs: <b>overheated</b> (RSI 70+), <b>stretched</b> (far above the 50-day average) and <b>losing steam</b> (below the 10-day average).</p>
    ${signsTable(T.by_signs)}
    <p><b>Verdict:</b> ${T.useful ? "more warning signs did come before more sharp drops, in both older and recent years. Useful as a heads-up, not a guarantee." :
      "the warning signs did <b>not</b> reliably come before more drops, in older and recent years. Nobody can time the top from these. That's why the app leans on the safety line instead."}</p>
    <details><summary>Older (before 2022) vs newer</summary><p class="hint">Before 2022:</p>${signsTable(T.by_signs_older)}<p class="hint">2022 on:</p>${signsTable(T.by_signs_newer)}</details></div>` : ""}
  <h2>Rules of thumb</h2><div class="card">${D.rules.map(([q, a]) => `<div class="row"><b>${esc(q)}</b>${esc(a)}</div>`).join("")}</div>
  <h2>How the business checkup works</h2><div class="card">
    <div class="row"><b>Money safety</b>Debt compared with yearly earnings, whether profits cover interest, and how long the cash lasts.</div>
    <div class="row"><b>Growth</b>Revenue now vs a year ago, and whether profit margins are improving.</div>
    <div class="row"><b>Price vs value</b>How much you pay per $1 of yearly sales, compared with the other stocks here.</div>
    <div class="row"><b>Insiders &amp; big funds</b>From SEC filings: executives buying or selling their own shares, and whether the 10 biggest funds added or cut (reported ~6 weeks late).</div>
    <div class="row"><b>Price trend</b>${esc(D.history_sentence)}</div>
    <div class="row"><b>Data</b>Yahoo Finance (prices, company financials, SEC filings). Free, no account.</div></div>
  <h2>Put it on your home screen</h2><div class="card">
    <p><b>iPhone:</b> open this page in Safari → tap Share → <b>Add to Home Screen</b>.</p>
    <p><b>Android:</b> open in Chrome → ⋮ menu → <b>Install app</b> (or Add to Home screen).</p>
    <p class="hint">It then opens full screen like an app.</p></div>
  <h2>Your data</h2><div class="card">
    <p>Your buy prices and shares are stored only in this browser on this phone. They're never sent anywhere. Clearing Safari/Chrome website data erases them.</p>
    <button class="btn danger" id="clear">Delete all my positions</button></div>
  <p class="hint">${esc(D.model_line)} · <a href="report.html">Short-term model test (advanced)</a> · Not investment advice.</p>
  </div>`;
}

function safetyVerdict(S) {
  const k = S.pick || "trail_pct25", N = S.newer, O = S.older;
  if (!N[k]) return "";
  const cut = (P) => P.hold.big_loss > 0 ? 1 - P[k].big_loss / P.hold.big_loss : 0;
  return `<p><b>What it means:</b> on these stocks, <b>just holding beat every safety line</b> on the typical result
    (${pct(N.hold.median)} vs ${pct(N[k].median)} from 2022 on). What the line buys you is protection from the worst cases:
    before 2022 it cut the chance of losing 30%+ by ${pctAbs(cut(O))}; from 2022 on, by ${pctAbs(Math.max(0, cut(N)))}${cut(N) < 0.25 ? " (it barely helped in these wild recent years; only tighter lines did)" : ""}.
    The price: when it sells, the stock is higher 3 months later about ${pctAbs(N[k].regret)} of the time.</p>
    <p><b>So:</b> use it as insurance for money you can't afford to lose, not as a way to make more. Wider = fewer false alarms, tighter = more protection.
    And "just holding" looks better here than it really is: these are today's popular stocks, and ones that crashed and vanished aren't in the test.</p>`;
}

function render() {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === tab));
  $("#asof").textContent = `${fmtDate(D.asof)} close · updated ${ago(D.generated_utc)}`;
  $("#app").innerHTML = tab === "mine" ? pageMine() : tab === "watch" ? pageWatch() : pageLearn();
  drawCharts();
  const w = $("#width"); if (w) w.onchange = () => { save(LINE_KEY, w.value); render(); };
  const cl = $("#clear"); if (cl) cl.onclick = () => { if (confirm("Delete all saved positions on this phone?")) { positions = {}; save(POS_KEY, positions); render(); } };
}

/* ----------------------------------------------------------------- events */
document.addEventListener("click", (ev) => {
  const t = ev.target.closest("button, [data-open]"); if (!t) return;
  if (t.dataset.tab) { tab = t.dataset.tab; save(TAB_KEY, tab); openTicker = null; editing = null; render(); window.scrollTo(0, 0); return; }
  if (t.dataset.goto) { tab = t.dataset.goto; save(TAB_KEY, tab); render(); window.scrollTo(0, 0); return; }
  if (t.dataset.open) { openTicker = t.dataset.open; render(); window.scrollTo(0, 0); return; }
  if (t.hasAttribute("data-back")) { openTicker = null; editing = null; render(); return; }
  if (t.dataset.filter) { wlFilter = t.dataset.filter; render(); return; }
  if (t.dataset.range) { const [tk, d] = t.dataset.range.split(":"); chartRange[tk] = +d; const card = document.getElementById("card-" + tk); card.querySelectorAll("[data-range]").forEach((b) => b.setAttribute("aria-pressed", b === t)); drawChart(card.querySelector(".chart-box")); return; }
  if (t.dataset.edit) { editing = t.dataset.edit; render(); const f = document.querySelector(`[data-form="${editing}"]`); if (f) { f.scrollIntoView({ block: "center" }); f.querySelector("input").focus(); } return; }
  if (t.hasAttribute("data-cancel")) { editing = null; render(); return; }
  if (t.dataset.remove) { if (confirm(`Remove your ${t.dataset.remove} position?`)) { delete positions[t.dataset.remove]; save(POS_KEY, positions); editing = null; render(); } return; }
});
document.addEventListener("submit", (ev) => {
  const f = ev.target.closest("[data-form]"); if (!f) return; ev.preventDefault();
  const tk = f.dataset.form, fd = new FormData(f);
  const price = parseFloat(String(fd.get("price")).replace(/[$,]/g, "")), shares = parseFloat(String(fd.get("shares")).replace(/,/g, ""));
  const date = String(fd.get("date"));
  if (!(price > 0) || !date) { alert("Please enter the price you paid and the date."); return; }
  positions[tk] = { price, shares: shares > 0 ? shares : null, date };
  save(POS_KEY, positions); editing = null;
  if (tab === "watch") { tab = "mine"; save(TAB_KEY, tab); openTicker = null; }
  render(); document.getElementById("card-" + tk)?.scrollIntoView({ block: "start" });
});
let rz; window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(drawCharts, 150); });

/* ---------------------------------------------------------------- refresh */
let hasApi = null, polling = null;
function setStatus(msg, busy) {
  const st = $("#status"); st.hidden = !msg; st.textContent = msg || "";
  const b = $("#refresh"); b.classList.toggle("spin", !!busy); b.disabled = !!busy;
  $("#refresh-label").textContent = busy ? "Updating" : "Refresh";
}
async function api(method) {
  const r = await fetch("api/refresh", { method, headers: { "content-type": "application/json" }, cache: "no-store" });
  if (r.status === 404) throw new Error("noapi");
  return r.json();
}
/* watching = we started (or saw) a run and should load the new data when it ends */
async function checkRun(watching, startedMs) {
  try {
    const s = await api("GET"); hasApi = true;
    // Right after pressing, GitHub may still show the PREVIOUS run for a few seconds
    const old = startedMs && s.created_at && new Date(s.created_at).getTime() < startedMs - 30000;
    if (old && Date.now() - startedMs < 180000) { setStatus("Update starting…", true); return false; }
    if (s.state === "running") { setStatus(`Updating… ${s.message || ""} Takes 5–10 min; you can close the app.`, true); return false; }
    if (!watching) { setStatus("", false); return true; }
    if (s.state === "failed") { setStatus("The update failed. Try again in a bit.", false); return true; }
    setStatus("Update finished. Loading new prices…", true);
    const before = D?.generated_utc;
    for (let i = 0; i < 18; i++) { await loadData(); if (D.generated_utc !== before) break; await sleep(10000); }
    setStatus(D.generated_utc !== before ? "" : "Finished, but the new page isn't live yet. Reopen in a minute.", false);
    render(); return true;
  } catch (e) { if (e.message === "noapi") hasApi = false; setStatus("", false); return true; }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function poll(startedMs) {
  clearInterval(polling);
  polling = setInterval(async () => { if (await checkRun(true, startedMs)) clearInterval(polling); }, 20000);
}
$("#refresh").addEventListener("click", async () => {
  if (hasApi === false) { window.open(D.workflow_url, "_blank"); return; }
  setStatus("Starting the update…", true);
  try {
    const r = await api("POST");
    if (r.ok) { setStatus("Update started. Takes 5–10 min; you can close the app.", true); poll(Date.now()); }
    else if (r.state === "running") { setStatus(r.message, true); poll(); }
    else if (r.state === "setup") { setStatus("", false); window.open(D.workflow_url, "_blank"); }
    else setStatus(r.message || "Couldn't start the update.", false);
  } catch (e) {
    if (e.message === "noapi") { hasApi = false; setStatus("", false); window.open(D.workflow_url, "_blank"); }
    else setStatus("Couldn't reach the update service. Check your connection.", false);
  }
});

/* ------------------------------------------------------------------- boot */
async function loadData() {
  const r = await fetch("data.json?t=" + Date.now(), { cache: "no-store" });
  D = await r.json();
}
(async function boot() {
  try { await loadData(); } catch (e) { $("#app").innerHTML = `<div class="card">Couldn't load data. Check your connection and reopen.</div>`; return; }
  render();
  checkRun(false).then((done) => { if (!done) poll(); });
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => { });
})();
