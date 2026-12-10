// What the training pages share: words, and the live channel.
"use strict";

const $ = (sel, el) => (el || document).querySelector(sel);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function age(s) {
  s = Math.max(0, Math.floor(s));
  if (s < 60) return s + "s";
  if (s < 3600) return Math.floor(s / 60) + "m";
  if (s < 172800) return Math.floor(s / 3600) + "h " + String(Math.floor(s % 3600 / 60)).padStart(2, "0") + "m";
  return Math.floor(s / 86400) + "d " + Math.floor(s % 86400 / 3600) + "h";
}

// A metric as a person reads it: four significant figures.
function number(v) {
  if (v == null) return "–";
  if (v === 0 || (Math.abs(v) >= 0.001 && Math.abs(v) < 100000)) return String(Number(v.toPrecision(4)));
  return v.toExponential(2);
}

const TONES = { running: "up", finished: "flat", ended: "flat", failed: "down" };
const statePill = state => `<span class="pill ${TONES[state] || "flat"}">${esc(state || "")}</span>`;
const share = run => run.step != null && run.total ? Math.min(1, run.step / run.total) : null;

function mainLoss(last) {
  for (const n of ["loss", "train_loss", "train/loss", "train_loss_step"]) if (last && n in last) return last[n];
  for (const n of Object.keys(last || {}).sort()) if (n.toLowerCase().includes("loss")) return last[n];
  return null;
}

// A run that earns rewards is read by its reward, any other by its loss.
function mainReward(last) {
  for (const n of Object.keys(last || {}).sort()) {
    const low = n.toLowerCase();
    if ((low.includes("reward") || low.includes("return") || low.includes("ep_rew")) && !low.includes("accurac")) return last[n];
  }
  return null;
}

// A count of parameters or examples: 3.2B, 16.8M, 52k.
function count(n) {
  for (const [size, unit] of [[1e9, "B"], [1e6, "M"], [1e3, "k"]])
    if (n >= size) return String(Number((n / size).toFixed(1))) + unit;
  return String(n);
}

// The live channel: `on(sample)` after every sample of the probe, and the foot says whether it is connected.
function follow(on) {
  const live = (ok, words) => { $("#live").classList.toggle("off", !ok); $("#note").textContent = words; };
  const es = new EventSource("/v1/events");
  es.addEventListener("sample", e => {
    const d = JSON.parse(e.data);
    live(true, "Live from train-probe, read " + new Date((d.gpu.at || 0) * 1000).toLocaleTimeString([], { hourCycle: "h23" }));
    on(d);
  });
  es.onerror = () => live(false, "Not connected to train-probe; what is shown is the last reading. Trying again…");
}
