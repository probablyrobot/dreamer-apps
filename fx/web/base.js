// What both pages share: how a rate is written, and the live channel.
"use strict";

const $ = (sel, el) => (el || document).querySelector(sel);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const slash = pair => pair.length === 6 ? pair.slice(0, 3) + "/" + pair.slice(3) : pair;

// Decimals shown, and the size of one pip, by the size of the rate.
const places = p => p >= 500 ? 2 : p >= 20 ? 3 : 5;
const pipOf = p => p >= 20 ? 0.01 : 0.0001;

function priceText(p, d) {
  if (p == null) return "–";
  return p.toLocaleString("en-US", { minimumFractionDigits: d ?? places(p), maximumFractionDigits: d ?? places(p) });
}

// A rate with its pips set large: 1.08 63 5, 160. 74 9.
function priceHTML(p) {
  if (p == null) return '<span class="px faint">–</span>';
  const s = priceText(p);
  if (places(p) === 2) return `<span class="px">${s}</span>`;
  return `<span class="px">${s.slice(0, -3)}<span class="pp">${s.slice(-3, -1)}</span><span class="fr">${s.slice(-1)}</span></span>`;
}

const sign = x => (x > 0 ? "+" : x < 0 ? "−" : "") ;
const pct = (p, prev) => (p != null && prev ? (p / prev - 1) * 100 : null);
const pctText = x => x == null ? "–" : sign(x) + Math.abs(x).toFixed(2) + "%";
const tone = x => x == null || Math.abs(x) < 0.005 ? "flat" : x > 0 ? "up" : "down";
function pipsText(p, prev) {
  if (p == null || !prev) return "–";
  const n = (p - prev) / pipOf(p);
  return sign(n) + Math.abs(n).toFixed(1);
}

const clock = (ms, withSeconds) => new Date(ms).toLocaleTimeString([], withSeconds
  ? { hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23" }
  : { hour: "2-digit", minute: "2-digit", hourCycle: "h23" });

function span(ms) {
  const m = Math.max(0, Math.round(ms / 60000));
  if (m < 60) return m + "m";
  if (m < 48 * 60) return Math.floor(m / 60) + "h " + String(m % 60).padStart(2, "0") + "m";
  return Math.floor(m / 1440) + "d " + Math.floor((m % 1440) / 60) + "h";
}

// A small line of values; a dashed line at `base` when it is in range.
function spark(values, w, h, base) {
  if (!values || values.length < 2) return `<svg width="${w}" height="${h}"></svg>`;
  let lo = Math.min(...values), hi = Math.max(...values);
  if (base != null) { lo = Math.min(lo, base); hi = Math.max(hi, base); }
  const y = v => hi === lo ? h / 2 : 1 + (h - 2) * (1 - (v - lo) / (hi - lo));
  const x = i => i * w / (values.length - 1);
  const d = values.map((v, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1)).join("");
  const col = base != null && values[values.length - 1] < base ? "var(--down)" : "var(--up)";
  const rule = base != null ? `<line x1="0" x2="${w}" y1="${y(base).toFixed(1)}" y2="${y(base).toFixed(1)}" stroke="var(--faint)" stroke-width="1" stroke-dasharray="2 3" opacity=".7"/>` : "";
  return `<svg width="100%" height="${h}" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">${rule}<path d="${d}" fill="none" stroke="${col}" stroke-width="1.4" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>`;
}

async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.error || "That did not work");
  return d;
}

// The live channel. `on` maps a message's kind to what to do with it;
// `on.open` and `on.lost` hear the connection itself.
function follow(on) {
  const es = new EventSource("/events");
  es.onopen = () => on.open && on.open();
  es.onerror = () => on.lost && on.lost();
  es.onmessage = e => { const m = JSON.parse(e.data); if (on[m.t]) on[m.t](m); };
  return es;
}
