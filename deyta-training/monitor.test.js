import { expect, test } from "bun:test";

const src = await Bun.file(new URL("app.ts", import.meta.url)).text();
const demo = await Bun.file(new URL("fixtures/load.json", import.meta.url)).json();
const code = new Bun.Transpiler({ loader: "ts" }).transformSync(src.replace(/^import .*\n/, ""));
const instantiate = new Function("app", "ui", "fetch", `${code}\nreturn {selected, dataFor, progress, series, sorted, ratioTps};`);

function harness(respond) {
  let def;
  const calls = [];
  const ui = new Proxy({}, { get: (_, type) => (...args) => ({ type, args }) });
  const fn = instantiate((value) => { def = value; }, ui, async (url, init) => {
    expect(init.redirect).toBe("error");
    const call = { url, method: init.method ?? "GET", body: init.body && JSON.parse(init.body) };
    calls.push(call);
    return respond(call);
  });
  const ctx = { state: { ...def.state }, set(patch) { this.state = { ...this.state, ...patch }; }, reload() { this.loading = def.load(this); } };
  return { def, fn, calls, ctx, load: () => def.load(ctx) };
}

function api({ url, method, body }, { run = demo.runs[0], live = demo.live, fail, projects = demo.projects } = {}) {
  const path = new URL(url).pathname;
  if (path === "/v1/projects" && method === "GET") return fail === "records" ? new Response(null, { status: 503 }) : Response.json({ data: projects });
  for (const [suffix, field] of [["train/summary", "train"], ["evals/summary", "eval"]]) {
    if (path.endsWith(`/${suffix}`) && method === "GET") {
      if (fail === field || path.includes("prj_router")) return new Response(null, { status: 503 });
      return Response.json(demo[field].data);
    }
  }
  if (path.endsWith("/experiments") && method === "GET") return Response.json({ data: path.includes("prj_support") ? [run, demo.runs[1]].map((experiment) => ({ experiment })) : [] });
  if (path.endsWith("/reads") && method === "POST") {
    expect(body).toEqual({ operation: "trainctl_status_live", input: { experiment: run.id } });
    return Response.json({ envelope: fail === "live" ? { ok: false, error: { message: "Provider unavailable" } } : { ok: true, result: live } });
  }
  throw new Error(`Unexpected request: ${method} ${path}`);
}

test("selects a live run by default and coalesces simultaneous refreshes", async () => {
  const h = harness(api);
  const pending = h.load();
  expect(h.load()).toBe(pending);
  const d = await pending;
  expect(h.calls.map((c) => c.method)).toEqual(["GET", "GET", "GET", "GET", "POST"]);
  expect(d.train.data.points).toEqual(demo.train.data.points);
  expect(d.eval.data.leaderboard).toEqual(demo.eval.data.leaderboard);
  expect(h.fn.selected(h.ctx.state, d).metrics.rows.at(-1).step).toBe(340);
  expect(d.live.telemetry.samples.length).toBeGreaterThan(0);
});

test("retains the last run on record or provider outages; no telemetry leaks across projects", async () => {
  let fail;
  const h = harness((c) => api(c, { fail }));
  const d1 = await h.load();
  fail = "live";
  const d2 = await h.load();
  expect(d2.liveError).toBe("Provider unavailable");
  expect(d2.observed).toBe(d1.observed);
  expect(d2.live.metrics).toEqual(d1.live.metrics);
  fail = "records";
  const d3 = await h.load();
  expect(d3.recordError).toBe("HTTP 503");
  expect(d3.runs).toEqual(d1.runs);
  expect(h.calls.at(-1).method).toBe("GET");
  h.ctx.set({ project: "prj_router" });
  expect(h.fn.dataFor(h.ctx.state, d3)).toBeUndefined();
  fail = null;
  const d4 = await h.load();
  expect(d4.runs).toEqual([]);
  expect(d4.live).toBeUndefined();
});

test("stops polling the provider after a terminal result and never settles it", async () => {
  const h = harness((c) => api(c, { live: { ...demo.live, state: "failed", refresh_due: true } }));
  const d = await h.load();
  expect(h.fn.selected(h.ctx.state, d).state).toBe("failed");
  expect((await h.load()).live.refresh_due).toBe(true);
  expect(h.calls.filter((c) => c.method === "POST")).toHaveLength(1);
});

test("reads saved GPU telemetry once for a completed local record and uses recorded metrics", async () => {
  const h = harness((c) => api(c, { run: { ...demo.runs[0], state: "succeeded" }, live: { ...demo.live, state: "succeeded" } }));
  const d = await h.load();
  const r = h.fn.selected(h.ctx.state, d);
  expect(r.state).toBe("succeeded");
  expect(r.metrics.rows.at(-1).step).toBe(290);
  expect(r.telemetry.available).toBe(true);
  await h.load();
  expect(h.calls.filter((c) => c.method === "POST")).toHaveLength(1);
});

test("remote reconnect cannot show or cache a late response from the previous server", async () => {
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const h = harness(async (c) => {
    if (c.url.startsWith("http://localhost")) await gate;
    return api(c, c.url.startsWith("https://") ? { projects: [] } : {});
  });
  const old = h.load();
  h.ctx.set({ url: "https://training.example", epoch: 1 });
  const next = await h.load();
  release();
  expect(h.fn.dataFor(h.ctx.state, await old)).toBeUndefined();
  expect(next.projects).toEqual([]);
  expect((await h.load()).projects).toEqual([]);
});

test("an eval outage keeps only the same project's last eval and leaves training live", async () => {
  let fail;
  const h = harness((c) => api(c, { fail }));
  const first = await h.load();
  fail = "eval";
  const stale = await h.load();
  expect(stale.eval).toEqual({ ...first.eval, error: "HTTP 503" });
  expect(stale.train.error).toBeUndefined();
  expect(stale.liveError).toBeUndefined();
  h.ctx.set({ project: "prj_router" });
  const switched = await h.load();
  expect(switched.eval).toEqual({ error: "HTTP 503" });
  expect(switched.train).toEqual({ error: "HTTP 503" });
});

test("lower pane offers dev trend, eval leaderboard and GPU views", () => {
  const h = harness(api);
  const serialized = JSON.stringify(h.def.view(h.ctx.state, demo));
  for (const label of ["Score by attempt · dev only", "Target 0.85", "Dev leaderboard", "Test looks", "GPU & cost", "VRAM"]) expect(serialized).toContain(label);
  expect(serialized).not.toContain('"System":"prj_support"');
});

test("project selection reloads immediately and all panels switch together", async () => {
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const h = harness(async (c) => {
    if (c.url.includes("prj_router")) {
      await gate;
      if (c.url.endsWith("/experiments")) return Response.json({ data: [{ experiment: demo.runs[1] }] });
      if (c.url.endsWith("/train/summary")) return Response.json({ object: "train_summary", sentences: ["Router training is finished."] });
      if (c.url.endsWith("/evals/summary")) return Response.json({ object: "eval_summary", sentences: ["Router eval is locked."] });
    }
    return api(c);
  });
  h.ctx.data = await h.load();
  const before = h.def.view(h.ctx.state, h.ctx.data);
  const nav = before.args[0].args[0].children[0].args[0];
  const picker = nav.children.find((v) => v?.type === "list").args[0];
  expect(picker.selected).toBe("prj_support");
  picker.onSelect(demo.projects[1], "prj_router", h.ctx);
  expect(h.ctx.state.project).toBe("prj_router");
  expect(h.calls.at(-1).url).toEndWith("/v1/projects");
  const pending = JSON.stringify(h.def.view(h.ctx.state, h.ctx.data));
  expect(pending).toContain("Opening Ticket router");
  expect(pending).not.toContain("Support reply tuning");
  expect(pending).not.toContain("Attempt 4 leads");
  release();
  h.ctx.data = await h.ctx.loading;
  const after = decodeURIComponent(JSON.stringify(h.def.view(h.ctx.state, h.ctx.data)));
  for (const label of ["Router baseline", "Router training is finished.", "Router eval is locked."]) expect(after).toContain(label);
  expect(after).not.toContain("Support reply tuning");
});

test("smoothing matches Deyta's EMA, preserves step positions, and skips missing values", () => {
  const { fn } = harness(api);
  const rows = [{ step: 4, loss: 10 }, { step: 6, loss: null }, { step: 9, loss: 0 }, { step: 12, loss: 1 }];
  const raw = fn.series(rows, "step", (r) => r.loss);
  const smooth = fn.series(rows, "step", (r) => r.loss, true);
  expect(raw).toEqual([[4, 10], [9, 0], [12, 1]]);
  expect(smooth.map(([step]) => step)).toEqual([4, 9, 12]);
  expect(smooth[0][1]).toBe(10);
  expect(smooth[1][1]).toBeCloseTo(7);
  expect(smooth[2][1]).toBeCloseTo(5.2);
});

test("the chart toggle changes loss and speed but leaves the leaderboard and dev trend alone", () => {
  const h = harness(api);
  const panels = (s) => h.def.view(s, demo).args[0].args[0].children;
  const [nav, raw] = panels(h.ctx.state);
  const toggle = nav.args[0].children.find((v) => v?.args?.[0]?.key === "smooth").args[0];
  expect(toggle.on).toBe(false);
  const [, charts] = panels({ ...h.ctx.state, ...toggle.onChange(true) });
  expect(JSON.stringify(charts)).toContain("Loss (EMA)");
  expect(JSON.stringify(charts)).toContain("Speed (EMA)");
  expect(JSON.stringify(raw)).not.toContain("(EMA)");
  expect(raw.args[0].children[1]).toEqual(charts.args[0].children[1]);
});

test("graphical charts load a bundled page with only bounded chart data", () => {
  const h = harness(api);
  const incoming = { ...demo, demo: false };
  const find = (n) => {
    if (n?.type === "web") return n.args[0].src;
    const v = n?.args?.[0];
    return (v?.children ?? (v?.type ? [v] : [])).map(find).find(Boolean);
  };
  const url = find(h.def.view(h.ctx.state, incoming));
  expect(url).toStartWith("dreamer-app://probablyrobot.deyta-training/charts.html#");
  const data = JSON.parse(decodeURIComponent(url.split("#")[1]));
  expect(Object.keys(data)).toEqual(["project", "projectKey", "fresh", "stale", "ema", "run", "train", "evaluation", "series"]);
  expect(data.ema).toBe(false);
  expect(data.series[0].at(-1)).toEqual([340, demo.live.metrics.rows.at(-1).loss]);
  expect(data.series[3].at(-1)).toEqual([4, 0.82]);
  expect(data.series[7]).not.toHaveLength(0);
  expect(data.train.target).toBe(0.85);
  expect(data.evaluation.rows.map((r) => r.name)).toContain("Starting model");
  expect(url.length).toBeLessThan(100_000);
  expect(find(h.def.view({ ...h.ctx.state, graphics: false }, incoming))).toBeUndefined();
});

test("charts order and dedupe steps; downsampling keeps endpoints and spikes", () => {
  const { fn } = harness(api);
  const rows = Array.from({ length: 1000 }, (_, step) => ({ step, loss: step === 450 ? 90 : 2 })).reverse();
  rows.push({ step: 12, loss: -10 }, { step: "15", loss: 80 });
  const data = fn.sorted(rows, "step");
  const pts = fn.series(data, "step", (r) => r.loss);
  expect(pts.length).toBeLessThanOrEqual(360);
  expect(pts[0]).toEqual([0, 2]);
  expect(pts.at(-1)).toEqual([999, 2]);
  expect(pts).toContainEqual([450, 90]);
  expect(pts).toContainEqual([12, -10]);
  expect(fn.ratioTps({ tokens: 20, secs: 0 })).toBeNull();
});
