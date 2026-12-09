(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const set = (id, s) => { $(id).textContent = s ?? ""; };
  const numberFormat = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 4 });
  const integerFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
  const number = (n) => !Number.isFinite(n) ? "—" : Math.abs(n) > 0 && Math.abs(n) < .001 ? n.toExponential(2) : numberFormat.format(n);
  const theme = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const tabs = [...document.querySelectorAll("[role=tab]")];
  const resets = [...document.querySelectorAll(".reset")];
  const metrics = [
    { tab: "training", name: "Training loss", color: "mint", x: "Step", wide: true },
    { tab: "training", name: "Learning rate", color: "violet", x: "Step" },
    { tab: "training", name: "Throughput", color: "gold", x: "Step", unit: "tok/s" },
    { tab: "eval", name: "Dev score", color: "blue", x: "Attempt", wide: true },
    { tab: "gpu", name: "Utilization", color: "mint", x: "Elapsed seconds", unit: "%", range: [0, 100] },
    { tab: "gpu", name: "VRAM used", color: "violet", x: "Elapsed seconds", unit: "GiB" },
    { tab: "gpu", name: "Temperature", color: "pink", x: "Elapsed seconds", unit: "°C" },
    { tab: "gpu", name: "Power", color: "gold", x: "Elapsed seconds", unit: "W" },
  ];
  let active = "training", snapshot, lastHash, scope;
  const value = (n, unit) => `${number(n)}${unit && Number.isFinite(n) ? ` ${unit}` : ""}`;
  const element = (tag, cls, caption) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (caption != null) n.textContent = caption;
    return n;
  };
  const slots = metrics.map((m, index) => {
    const card = element("article", `card${m.wide ? " wide" : ""}`);
    card.style.setProperty("--accent", `var(--${m.color})`);
    card.setAttribute("aria-label", m.name);
    const header = element("div", "card-top"), title = element("h3", "", m.name), output = element("output");
    header.append(title, output);
    const plotBox = element("div", "plot"), empty = element("p", "empty", "No samples reported.");
    const caption = element("p", "chart-caption", m.x);
    card.append(header, plotBox, caption, empty);
    $(`${m.tab}-plots`).append(card);
    return { ...m, index, card, title, output, plotBox, caption, empty, plot: null, zoom: false, signature: "" };
  });

  function select(tab) {
    active = tab;
    tabs.forEach((button) => {
      const chosen = button.dataset.tab === tab;
      button.setAttribute("aria-selected", String(chosen));
      button.tabIndex = chosen ? 0 : -1;
      $(button.dataset.tab).hidden = !chosen;
    });
    drawVisible();
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => select(tab.dataset.tab));
    tab.addEventListener("keydown", (event) => {
      const n = event.key === "ArrowRight" ? (i + 1) % tabs.length : event.key === "ArrowLeft" ? (i + tabs.length - 1) % tabs.length
        : event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : -1;
      if (n < 0) return;
      event.preventDefault();
      select(tabs[n].dataset.tab);
      tabs[n].focus();
    });
  });

  const size = (slot) => ({ width: Math.max(1, slot.plotBox.clientWidth), height: Math.max(1, slot.plotBox.clientHeight) });
  function syncReset() {
    resets.forEach((b) => { b.disabled = !slots.some((s) => s.tab === active && s.zoom); });
  }
  function reset(slot) {
    if (!slot.plot) return;
    slot.zoom = false;
    slot.plot.setData(slot.plot.data, true);
    syncReset();
  }
  resets.forEach((b) => b.addEventListener("click", () => slots.filter((s) => s.tab === active).forEach(reset)));
  function create(slot, data, target) {
    const color = theme(`--${slot.color}`);
    const axis = { stroke: theme("--muted"), grid: { stroke: theme("--grid"), width: 1 }, ticks: { show: false }, font: "10px system-ui" };
    const range = slot.range;
    return new uPlot({
      ...size(slot), scales: { x: { time: false }, ...(range ? { y: { range } } : {}) },
      padding: [9, 12, 2, 2], legend: { show: false },
      axes: [
        { ...axis, size: 24, values: (_, xs) => xs.map(number), ...(slot.x === "Elapsed seconds" ? {} : { incrs: [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000] }) },
        { ...axis, size: slot.index === 1 ? 56 : 42, values: (_, ys) => ys.map(number) },
      ],
      cursor: { y: false, drag: { x: true, y: false, dist: 5 } },
      series: [{}, { stroke: color, width: 1.8, fill: `${color}1a`, points: { show: slot.tab === "eval" || data[0].length === 1, size: 5 } },
        ...(target ? [{ stroke: theme("--gold"), width: 1.2, dash: [6, 5], points: { show: false } }] : [])],
      hooks: {
        ready: [(u) => u.over.addEventListener("dblclick", () => queueMicrotask(() => reset(slot)))],
        setSelect: [(u) => { if (u.select.width >= 5) { slot.zoom = true; syncReset(); } }],
        setCursor: [(u) => {
          const j = u.cursor.idx;
          slot.output.textContent = j == null ? value(slot.latest, slot.unit)
            : `${value(u.data[1][j], slot.unit)} · ${slot.x === "Elapsed seconds" ? `${number(u.data[0][j])}s` : `${slot.x.toLowerCase()} ${integerFormat.format(u.data[0][j])}`}`;
        }],
      },
    }, data, slot.plotBox);
  }

  function drop(slot) {
    slot.plot?.destroy();
    slot.plot = null; slot.signature = ""; slot.zoom = false;
  }
  function drawVisible() {
    const s = snapshot;
    if (!s) return;
    slots.filter((slot) => slot.tab === active).forEach((slot) => {
      const pts = s.series[slot.index];
      const points = Array.isArray(pts) ? pts.slice(0, 144).filter((p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite)) : [];
      const target = slot.index === 3 && Number.isFinite(s.train?.target) ? s.train.target : null;
      const signature = JSON.stringify([points, target]);
      if (signature === slot.signature) return;
      slot.latest = points.at(-1)?.[1];
      slot.output.textContent = value(slot.latest, slot.unit);
      slot.plotBox.hidden = slot.caption.hidden = !points.length;
      slot.empty.hidden = !!points.length;
      const targetLine = target !== null && points.length > 1;
      if (slot.plot && (!points.length || slot.single !== (points.length === 1) || slot.targetLine !== targetLine)) drop(slot);
      slot.signature = signature;
      if (!points.length) return;
      slot.single = points.length === 1;
      slot.targetLine = targetLine;
      const data = [points.map((p) => p[0]), points.map((p) => p[1])];
      if (targetLine) data.push(points.map(() => target));
      if (!slot.plot) slot.plot = create(slot, data, targetLine);
      else if (slot.zoom) {
        const { min, max } = slot.plot.scales.x;
        slot.plot.setData(data, false);
        slot.plot.setScale("x", { min, max });
      } else slot.plot.setData(data);
    });
    syncReset();
  }

  function summary(id, data, fallback) {
    const lines = Array.isArray(data?.words) ? data.words.filter((v) => typeof v === "string") : [];
    $(id).replaceChildren(...(data?.error ? [element("p", "warning", `${lines.length ? "Stale · " : ""}${data.error}`)] : []),
      ...lines.map((line) => element("p", "", line)), ...(!lines.length && !data?.error ? [element("p", "muted", fallback)] : []));
  }
  let boardSignature;
  function leaderboard(e) {
    const signature = JSON.stringify(e);
    if (signature === boardSignature) return;
    boardSignature = signature;
    set("board-meta", [e?.metric, e?.direction === "higher" ? "higher is better" : e?.direction === "lower" ? "lower is better" : "",
      Number.isFinite(e?.n) ? `${e.n} cases` : ""].filter(Boolean).join(" · "));
    summary("eval-summary", e, "No main eval has been reported.");
    const entries = Array.isArray(e?.rows) ? e.rows.filter((v) => v && typeof v === "object") : [];
    $("board-note").hidden = !(e?.count > entries.length);
    set("board-note", `Showing ${entries.length} of ${e?.count ?? 0} entries.`);
    if (!entries.length) { $("scores").replaceChildren(); return; }
    const table = element("table"), head = element("tr"), body = element("tbody");
    const cases = entries.some((v) => Number.isFinite(v.n));
    for (const title of ["System", "Score", "Interval", ...(cases ? ["Cases"] : [])]) {
      const cell = element("th", "", title);
      cell.scope = "col";
      head.append(cell);
    }
    table.append(element("thead"));
    table.tHead.append(head);
    for (const e of entries) {
      const tr = element("tr");
      const interval = Number.isFinite(e.lo) && Number.isFinite(e.hi) ? `${number(e.lo)} – ${number(e.hi)}` : "—";
      const name = e.kind === "baseline" || e.kind === "floor" ? `${e.name} · ${e.kind}` : e.name;
      for (const v of [name, number(e.value), interval, ...(cases ? [Number.isFinite(e.n) ? e.n : "—"] : [])]) tr.append(element("td", "", v));
      body.append(tr);
    }
    table.append(body);
    $("scores").replaceChildren(table);
  }

  function load() {
    if (lastHash === location.hash) return;
    lastHash = location.hash;
    let data;
    try {
      if (lastHash.length < 100_000) data = JSON.parse(decodeURIComponent(lastHash.slice(1)));
    } catch { /* An incomplete URL shows the waiting state. */ }
    snapshot = data && Array.isArray(data.series) ? data : { series: [] };
    const s = snapshot, r = s.run;
    const next = `${s.projectKey ?? ""}/${r?.key ?? ""}`;
    if (scope !== next) { slots.forEach(drop); scope = next; }
    set("project", s.project || "Training monitor");
    set("fresh", s.fresh || "Waiting for Deyta");
    $("fresh").classList.toggle("warning", !!s.stale);
    $("run").hidden = $("training-plots").hidden = $("curve-head").hidden = !r;
    $("no-run").hidden = !!r;
    if (r) {
      set("run-name", r.name);
      set("run-state", [r.phase || r.state, r.provider].filter(Boolean).join(" · "));
      $("run-state").classList.toggle("active", !!r.active);
      set("steps", Number.isFinite(r.step) ? `Step ${integerFormat.format(r.step)}${r.total ? ` / ${integerFormat.format(r.total)}` : ""}` : "Waiting for step metrics");
      set("eta", r.eta);
      $("progress").hidden = !r.total || !Number.isFinite(r.step);
      if (!$("progress").hidden) $("progress").value = Math.min(1, r.step / r.total);
      const alert = r.failure || (r.awaitingRecord ? "The provider reports an end that Deyta has not recorded yet." : "");
      set("run-alert", alert);
      $("run-alert").hidden = !alert;
      set("mode", [s.ema ? "Moving average for loss and throughput" : "Raw values", r.sampled ? "Provider sampled the metrics" : ""].filter(Boolean).join(" · "));
    }
    summary("train-summary", s.train, "No training summary reported for this project.");
    set("autopilot", s.train?.autopilot);
    $("autopilot").hidden = !s.train?.autopilot;
    set("eval-label", [s.train?.metric, Number.isFinite(s.train?.target) ? `Dashed line: target ${number(s.train.target)}` : "", "Dev, not held-out test"].filter(Boolean).join(" · "));
    leaderboard(s.evaluation);
    set("cost", r?.cost || "No run selected");
    set("ckpt", r?.ckpt || "No run selected");
    const gpu = s.series.slice(4).some((pts) => Array.isArray(pts) && pts.length);
    $("gpu-plots").hidden = !gpu;
    $("no-gpu").hidden = gpu;
    drawVisible();
  }

  const observer = new ResizeObserver(() => slots.forEach((s) => {
    if (s.tab === active && s.plot && s.plotBox.clientWidth && s.plotBox.clientHeight) s.plot.setSize(size(s));
  }));
  slots.forEach((s) => observer.observe(s.plotBox));
  matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => { slots.forEach(drop); drawVisible(); });
  window.addEventListener("hashchange", load);
  load();
})();
