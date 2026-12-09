import { app, ui } from "dreamer";

// configure.py builds a copy with a different default and host allowlist.
const DEFAULT_URL = "http://localhost:4780";
const EVERY_MS = 10_000;
const TERMINAL = ["succeeded", "failed", "cancelled", "lost"];

type Obj = Record<string, any>;
type Project = { id: string; name: string };
type Run = {
  id: string; name: string; state: string; provider: string; phase: string;
  metrics: Obj; telemetry: Obj; failure: Obj; checkpoints: Obj[]; pick: Obj;
  cost: Obj[]; settlement: Obj; worst_case_usd_micro?: number; refresh_due?: boolean;
};
type State = { url: string; draft: string; project: string; run: string; notice: string; epoch: number; smooth: boolean; graphics: boolean };
type Snapshot = {
  url: string; epoch: number; project: string; requestedProject: string; requested: string; projects: Project[]; runs: Run[];
  live?: Run; checked?: string; observed?: string; recordError?: string; liveError?: string;
  train?: Summary; eval?: Summary; demo?: boolean;
};
type Summary = { data?: Obj; checked?: string; error?: string };
type Context = Dreamer.Ctx<State, Snapshot>;

const obj = (v: unknown): Obj => v !== null && typeof v === "object" && !Array.isArray(v) ? v as Obj : {};
const arr = (v: unknown): unknown[] => Array.isArray(v) ? v : [];
const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const positive = (v: unknown): v is number => finite(v) && v > 0;
const text = (v: unknown, max = 160): string => typeof v === "string" ? v.replace(/[\x00-\x1f\x7f-\x9f]/g, " ").trim().slice(0, max) : "";
const id = (v: unknown): string => typeof v === "string" && /^[\w.-]{1,160}$/.test(v) && v !== "." && v !== ".." ? v : "";
const open = (r?: Run): boolean => r?.state === "running" || r?.state === "submitted";
const done = (r?: Run): boolean => !!r && TERMINAL.includes(r.state);
const at = () => new Date().toISOString().slice(11, 19) + " UTC";

function runOf(v: unknown): Run {
  const e = obj(v);
  return {
    id: id(e.id), name: text(e.name) || "Unnamed training", state: text(e.state), provider: text(e.provider),
    phase: text(e.phase ?? obj(e.provider_detail).phase), metrics: obj(e.metrics), telemetry: obj(e.telemetry),
    failure: obj(e.failure), checkpoints: arr(e.checkpoints).map(obj), pick: obj(e.pick), cost: arr(e.cost).map(obj),
    settlement: obj(e.settlement), worst_case_usd_micro: e.worst_case_usd_micro, refresh_due: e.refresh_due === true,
  };
}

function connection(raw: string): string | undefined {
  const candidate = raw.trim().replace(/\/+$/, "");
  const match = /^(https?):\/\/([a-z0-9.-]+|\[::1\])(?::(\d{1,5}))?$/i.exec(candidate);
  if (!match || (match[3] && !(Number(match[3]) >= 1 && Number(match[3]) <= 65535))) return;
  const scheme = match[1].toLowerCase();
  const host = match[2].toLowerCase();
  if (scheme !== "https" && !["localhost", "127.0.0.1", "[::1]"].includes(host)) return;
  const port = Number(match[3] ?? (scheme === "https" ? 443 : 80));
  return `${scheme}://${host}${port === (scheme === "https" ? 443 : 80) ? "" : `:${port}`}`;
}

function connect(raw: string, ctx: Context) {
  const url = connection(raw);
  if (!url) return { notice: "Use an HTTPS server origin or a loopback HTTP URL. Omit paths and credentials." };
  ctx.set({ url, draft: url, project: "", run: "", notice: "", epoch: ctx.state.epoch + 1 });
  ctx.reload();
}

async function json(url: string, read?: object): Promise<Obj> {
  const headers: Record<string, string> = { Accept: "application/json" };
  if (read) headers["Content-Type"] = "application/json";
  const response = await fetch(url, read
    ? { method: "POST", headers, body: JSON.stringify(read), redirect: "error" }
    : { headers, redirect: "error" });
  if (!response.ok) {
    const hint = response.status === 401 || response.status === 403 ? ": check access to this Deyta server" : "";
    throw new Error(`HTTP ${response.status}${hint}`);
  }
  try { return obj(await response.json()); }
  catch { throw new Error("Expected Deyta API JSON; check the server URL and sign-in requirements."); }
}

function message(e: unknown): string {
  const m = text(e instanceof Error ? e.message : e, 220);
  if (/allowlist|not (?:an? )?(?:allowed|listed)|net\.fetch/i.test(m)) return "Host not approved or network access refused. See README / configure.py.";
  if (/connect|sending request/i.test(m)) return "Cannot connect. Check the URL and that Deyta is running.";
  return m || "Request failed";
}

async function summary(url: string, kind: "train" | "evals", previous?: Summary): Promise<Summary> {
  try {
    const data = await json(`${url}/${kind}/summary`);
    if (data.object !== (kind === "train" ? "train_summary" : "eval_summary"))
      throw new Error("This server did not return a Deyta summary.");
    if (text(data.error)) throw new Error(text(data.error));
    return { data, checked: at() };
  } catch (e) {
    return { ...previous, error: message(e) };
  }
}

const chooseRun = (runs: Run[], wanted: string) =>
  runs.find((r) => r.id === wanted) ?? runs.find(open) ?? runs[0];

function sameConnection(s: State, d?: Snapshot) { return d?.url === s.url && d?.epoch === s.epoch; }

async function poll(s: State, prev?: Snapshot): Promise<Snapshot> {
  const previous = sameConnection(s, prev) ? prev : undefined;
  const d: Snapshot = { url: s.url, epoch: s.epoch, project: s.project || previous?.project || "", requestedProject: s.project,
    requested: s.run, projects: previous?.projects ?? [], runs: [] };
  let summaries: Promise<[Summary, Summary]> | undefined;
  try {
    const p = await json(`${s.url}/v1/projects`);
    if (!Array.isArray(p.data)) throw new Error("This server did not return a Deyta project list.");
    d.projects = p.data.map(obj).map((v: Obj) => ({ id: id(v.id), name: text(v.name) || "Unnamed project" })).filter((v: Project) => v.id);
    d.project = (d.projects.find((v) => v.id === s.project) ?? d.projects[0])?.id ?? "";
    if (d.project) {
      const base = `${s.url}/v1/projects/${d.project}`;
      const old = previous?.project === d.project ? previous : undefined;
      summaries = Promise.all([summary(base, "train", old?.train), summary(base, "evals", old?.eval)]);
      const r = await json(`${base}/experiments`);
      if (!Array.isArray(r.data)) throw new Error("This server did not return a Deyta experiment list.");
      d.runs = r.data.map(obj).map((v: Obj) => runOf(v.experiment)).filter((v: Run) => v.id);
    }
    d.checked = at();
  } catch (e) {
    d.recordError = message(e);
    if (d.project === previous?.project) {
      d.runs = previous?.runs ?? [];
      d.checked = previous?.checked;
    }
  }

  const r = chooseRun(d.runs, d.requested);
  const old = r && previous?.project === d.project && previous.live?.id === r.id ? previous : undefined;
  d.live = old?.live;
  d.observed = old?.observed;
  if (!summaries && d.recordError && previous?.project === d.project) {
    if (previous?.train) d.train = { ...previous.train, error: d.recordError };
    if (previous?.eval) d.eval = { ...previous.eval, error: d.recordError };
  }
  const reading = d.recordError || !r ? undefined : follow(s, d, r, old);
  if (summaries) [d.train, d.eval] = await summaries;
  await reading;
  return d;
}

async function follow(s: State, d: Snapshot, r: Run, old?: Snapshot) {
  // A selected open experiment gets one provider read at a time. For a finished local run,
  // one read also retrieves the saved GPU samples; never settle or update the record.
  const needFinalGpu = done(r) && r.provider === "local" && (!old || open(old.live));
  if ((open(r) && !done(old?.live)) || needFinalGpu) {
    try {
      const read = await json(`${s.url}/v1/projects/${d.project}/reads`, {
        operation: "trainctl_status_live", input: { experiment: r.id },
      });
      const env = obj(read.envelope);
      if (env.ok !== true) throw new Error(text(obj(env.error).message) || "Deyta refused the live read.");
      const live = runOf(env.result);
      if (live.id !== r.id || !live.state) throw new Error("Deyta returned an unexpected live run.");
      d.live = live;
      d.observed = at();
    } catch (e) { d.liveError = message(e); }
  }
}

// Coalesce periodic/manual reloads for the same selection. When a selection changes,
// only the newest request may update the cache or be displayed in the window.
let cached: Snapshot | undefined;
let pending: { key: string; result: Promise<Snapshot> } | undefined;
function load(ctx: Context): Promise<Snapshot> {
  const s = ctx.state;
  const key = JSON.stringify([s.url, s.epoch, s.project, s.run]);
  if (pending?.key === key) return pending.result;
  const result = poll(s, cached).then((d) => {
    if (pending?.result === result) { cached = d; pending = undefined; }
    return d;
  });
  pending = { key, result };
  return result;
}

function dataFor(s: State, d?: Snapshot) {
  if (!d || (!sameConnection(s, d) && !(d.demo && s.epoch === 0))) return;
  if (d.requestedProject !== s.project && d.project !== s.project) return;
  return d;
}
function selected(s: State, d?: Snapshot): Run | undefined {
  if (!d) return;
  const r = chooseRun(d.runs, s.run);
  if (!r || (s.run && s.run !== r.id && d.requested !== s.run)) return;
  const live = d.live?.id === r.id ? d.live : undefined;
  if (!live) return r;
  if (open(r)) return { ...r, ...live, metrics: arr(live.metrics.rows).length ? live.metrics : r.metrics };
  return { ...r, telemetry: live.telemetry };
}

const states: Record<string, string> = { submitted: "Queued", running: "Running", succeeded: "Finished", failed: "Failed", cancelled: "Cancelled", lost: "Lost contact" };
const phases: Record<string, string> = { downloading: "Downloading the base model", downloaded: "Starting training", loading: "Loading the base model", training: "Training" };
const providers: Record<string, string> = { local: "Local GPU", modal: "Modal", tinker: "Tinker", fake: "Stand-in provider" };
const stateOf = (r: Run) => states[r.state] ?? "State not reported";
const providerOf = (r: Run) => providers[r.provider] ?? (r.provider || "Provider not reported");
const fmt = (n: number) => (Math.abs(n) > 0 && Math.abs(n) < 0.001) ? n.toExponential(2) : Number(n.toFixed(3)).toString();
const dur = (s: number) => s < 90 ? `${Math.round(s)}s` : s < 5400 ? `${Math.round(s / 60)}m` : `${(s / 3600).toFixed(1)}h`;
const money = (v: number) => `$${(v / 1e6).toFixed(v > 0 && v < 10_000 ? 4 : 2)}`;
const gib = (x: unknown) => finite(x) ? x / (1024 ** 3) : null;
const ratioTps = (m: Obj) => finite(m.tokens) && m.tokens >= 0 && positive(m.secs) ? m.tokens / m.secs : null;

function sorted(values: unknown, key: string): Obj[] {
  const byKey = new Map<number, Obj>();
  for (const item of arr(values)) {
    const row = obj(item);
    if (finite(row[key]) && row[key] >= 0) byKey.set(row[key], row);
  }
  return [...byKey.values()].sort((a, b) => a[key] - b[key]);
}

const EMA_ALPHA = 0.3; // Match Deyta's web/src/app/chart.tsx.

function series(rows: Obj[], key: string, read: (m: Obj) => unknown, smooth = false, limit = 360): number[][] {
  const points: number[][] = [];
  let mean: number | undefined;
  for (const m of rows) {
    const y = read(m);
    if (!finite(y)) continue;
    // Smooth the reported observations before sampling for display. Missing
    // measurements are skipped, not turned into artificial zeros.
    mean = smooth && mean !== undefined ? EMA_ALPHA * y + (1 - EMA_ALPHA) * mean : y;
    points.push([m[key], mean]);
  }
  if (points.length <= limit) return points;
  // Keep the first/last points and each bucket's minimum and maximum in time order.
  const sample = [points[0]];
  const stride = Math.ceil((points.length - 2) / Math.floor((limit - 2) / 2));
  for (let i = 1; i < points.length - 1; i += stride) {
    let lo = points[i], hi = points[i];
    for (let j = i + 1; j < Math.min(i + stride, points.length - 1); j++) {
      if (points[j][1] < lo[1]) lo = points[j];
      if (points[j][1] > hi[1]) hi = points[j];
    }
    if (lo === hi) sample.push(lo);
    else sample.push(...(lo[0] < hi[0] ? [lo, hi] : [hi, lo]));
  }
  sample.push(points[points.length - 1]);
  return sample;
}

function chart(label: string, unit: string, pts: number[][], time = false, bounds: { yMin?: number; yMax?: number } = {}) {
  const last = pts[pts.length - 1];
  if (!last) return ui.text(`${label}: not reported`, { key: label });
  if (pts.length === 1) return ui.text(`${label}: ${fmt(last[1])}${unit ? ` ${unit}` : ""} (one sample)`, { key: label });
  return ui.chart({ key: label, title: `${label} · ${fmt(last[1])}${unit ? ` ${unit}` : ""}`,
    // GPU timestamps are relative offsets, not Unix timestamps.
    x: "step", xLabel: time ? "Elapsed (s)" : "Step", yLabel: unit,
    limit: 360, legend: false, series: [{ name: label, points: pts }], ...bounds });
}

function stepProgress(r: Run, rows: Obj[]) {
  const last = rows[rows.length - 1]?.step;
  const total = r.metrics.total_steps;
  const exact = finite(r.metrics.secs_total) && r.metrics.secs_total >= 0 && positive(r.metrics.steps_timed);
  const timed = rows.filter((m) => positive(m.secs));
  const mean = exact ? r.metrics.secs_total / r.metrics.steps_timed
    : timed.length ? timed.reduce((s, m) => s + m.secs, 0) / timed.length : 0;
  const eta = open(r) && positive(mean) && finite(last) && positive(total) && last < total ? `~${dur((total - last) * mean)} left` : "";
  return { step: finite(last) ? last : null, total: positive(total) ? total : null, eta };
}

function progress(r: Run, rows: Obj[]) {
  const { step, total, eta } = stepProgress(r, rows);
  if (step === null) return ui.text("Waiting for step metrics");
  if (total === null) return ui.text(`Step ${step} · total not reported`);
  return ui.progress({ ratio: Math.max(0, Math.min(1, step / total)), label: `Step ${step} / ${total}${eta ? ` · ${eta}` : ""}` });
}

function freshness(d?: Snapshot) {
  if (d?.demo) return "Example data · not connected";
  if (d?.recordError) return d.checked ? `Stale · records last read ${d.checked}` : "Not connected";
  if (d?.liveError) return d.observed ? `Live read failed · last provider read ${d.observed}` : "Live read failed · showing recorded data";
  return d?.observed ? `Provider read ${d.observed}` : d?.checked ? `Records read ${d.checked}` : "Connecting…";
}

function switchProject(_row: unknown, key: string, ctx: Context) {
  const data = sameConnection(ctx.state, ctx.data) ? ctx.data : undefined;
  if (!data?.projects.some((p) => p.id === key)) return;
  if (key === (ctx.state.project || data.project)) return;
  ctx.set({ project: key, run: "", notice: "" });
  ctx.reload();
}

function navigation(s: State, incoming: Snapshot) {
  const d = dataFor(s, incoming);
  const projects = sameConnection(s, incoming) || (incoming?.demo && s.epoch === 0) ? incoming.projects : [];
  const pendingProject = !d ? projects.find((p) => p.id === s.project) : undefined;
  const r = selected(s, d);
  const p = d?.projects.find((p) => p.id === d.project);
  const count = d?.runs.filter((e) => e.id === r?.id ? open(r) : open(e)).length ?? 0;
  const summary = pendingProject ? `Opening ${pendingProject.name}…`
    : d?.recordError ? (p ? "Showing last known records." : "Deyta is not connected.") : !p ? (d?.checked ? "No projects on this server." : "Finding your projects…")
    : count ? `${count} ${count === 1 ? "run" : "runs"} marked active.`
    : d?.runs.length ? "No training is active. Browse past runs below." : "This project has no training runs.";
  return ui.column({ key: "navigation", title: "Projects & runs", children: [
    ui.badge(summary, { tone: d?.recordError ? "warning" : count ? "accent" : "neutral" }),
    ui.input({ key: "url", label: "Deyta URL", value: s.draft, onChange: (draft) => ({ draft }), onSubmit: connect }),
    ui.row([
      ui.button({ key: "connect", label: "Connect", onPress: (ctx) => connect(ctx.state.draft, ctx) }),
      ui.button({ key: "refresh", label: "Refresh", onPress: (ctx) => ctx.reload() }),
    ]),
    ui.toggle({ key: "graphics", label: "Graphical dashboard", on: s.graphics && !d?.demo, onChange: (graphics) => ({ graphics }) }),
    ui.toggle({ key: "smooth", label: "Smooth loss & speed", on: s.smooth, onChange: (smooth) => ({ smooth }) }),
    s.notice && ui.text(s.notice),
    d?.recordError && ui.text(d.recordError),
    d?.liveError && ui.text(d.liveError),
    projects.length > 0 && ui.list({ key: "projects", title: "Projects", rows: projects,
      field: "name", rowKey: "id", selected: d?.project || s.project, onSelect: switchProject, onEnter: switchProject }),
    !!d?.runs.length && ui.table({ key: "runs", title: "Training runs", columns: ["Run", "State"],
      rows: d.runs.map((e) => ({ id: e.id, Run: e.name, State: stateOf(e.id === r?.id ? r : e) })),
      selected: r?.id, onEnter: (e, _, ctx) => { ctx.set({ run: e.id, notice: "" }); ctx.reload(); } }),
  ] });
}

function curves(s: State, incoming: Snapshot) {
  const d = dataFor(s, incoming), r = selected(s, d);
  const rows = sorted(r?.metrics.rows, "step");
  const lead = r && open(r) ? phases[r.phase] ?? stateOf(r) : r && stateOf(r);
  const loss = series(rows, "step", (m) => m.loss, s.smooth);
  const rate = series(rows, "step", (m) => m.lr);
  const speed = series(rows, "step", ratioTps, s.smooth);
  return ui.column({ key: "curves", title: "Training curves", children: r ? [
    ui.badge(`${r.name} · ${lead} · ${providerOf(r)}`, { tone: r.state === "failed" ? "danger" : open(r) ? "accent" : r.state === "succeeded" ? "success" : "neutral" }),
    progress(r, rows),
    r.refresh_due && !open(r) && ui.text("Provider reports the run ended; Deyta has not recorded the outcome yet."),
    r.metrics.truncated === true && ui.text("Provider metrics sampled"),
    ui.row([
      chart(s.smooth ? "Loss (EMA)" : "Loss", "", loss),
      chart("Learn rate", "", rate),
      chart(s.smooth ? "Speed (EMA)" : "Speed", "tok/s", speed),
    ]),
  ] : [ui.text(!d && s.project ? "Loading training runs…" : d?.recordError ? "Connect to Deyta to see training curves." : "Open a project and training run to see its curves.")] });
}

function runFacts(r?: Run) {
  const observedCost = r?.cost.filter((c) => c.basis !== "estimate" && finite(c.usd_micro)).slice(-1)[0]?.usd_micro;
  const settled = r?.settlement.usd_micro;
  const max = r?.cost.find((c) => c.basis === "estimate" && finite(c.usd_micro))?.usd_micro ?? r?.worst_case_usd_micro;
  const score = r?.pick.value;
  const picked = text(r?.pick.checkpoint);
  const cost = [finite(settled) ? `${money(settled)} settled` : finite(observedCost) ? `${money(observedCost)} reported` : "Cost not reported",
    finite(max) ? `${money(max)} reserved` : ""].filter(Boolean).join(" · ");
  const ckpt = r ? `${r.checkpoints.length} saved checkpoint${r.checkpoints.length === 1 ? "" : "s"}${picked ? ` · Picked ${picked}` : ""}${finite(score) ? ` · Dev ${text(r.pick.metric) || "score"}: ${fmt(score)}` : ""}` : "";
  return { cost, ckpt };
}

function runDetails(r?: Run) {
  const { cost, ckpt } = runFacts(r);
  const samples = r?.telemetry.available ? sorted(r.telemetry.samples, "t") : [];
  return ui.column({ key: "run-details", title: "GPU & cost", children: r ? [
    ui.text(ckpt), ui.text(cost),
    !!text(r.failure.cause) && ui.badge(text(r.failure.cause), { tone: "danger" }),
    samples.length ? ui.row([
      chart("Load", "%", series(samples, "t", (m) => m.util_pct), true, { yMin: 0, yMax: 100 }),
      chart("VRAM", "GiB", series(samples, "t", (m) => gib(m.mem_used_bytes)), true, { yMin: 0 }),
      chart("Temp", "°C", series(samples, "t", (m) => m.temp_c), true),
      chart("Power", "W", series(samples, "t", (m) => m.power_w), true, { yMin: 0 }),
    ]) : ui.text(r.provider === "local" ? "No GPU samples reported for this run." : "This run has no GPU telemetry."),
  ] : [ui.text("Run details appear here once a training run is selected.")] });
}

function summaryText(s?: Summary) {
  return arr(s?.data?.sentences).map((v) => text(v, 600)).filter(Boolean).slice(0, 2);
}

function summaryWarning(s?: Summary) {
  return s?.error && ui.badge(s.checked ? `Stale · last read ${s.checked} · ${s.error}` : s.error, { tone: "warning" });
}

function devTrend(s?: Summary) {
  const data = s?.data;
  const words = summaryText(s);
  const points = series(sorted(data?.points, "n"), "n", (p) => p.dev);
  const metric = text(data?.metric_words) || "Dev score";
  const target = obj(data?.target).value;
  const goal = finite(target) ? target : null;
  const trend: Dreamer.ChartSeries[] = [{ name: metric, points }];
  if (goal !== null && points.length > 1) trend.push({ name: `Target ${fmt(goal)}`, points: [[points[0][0], goal], [points[points.length - 1][0], goal]] });
  const auto = text(obj(data?.autopilot).sentence, 300);
  return ui.column({ key: "dev-trend", title: "Dev trend", children: [
    summaryWarning(s), ...words.map((line) => ui.text(line)),
    !words.length && !s?.error && ui.text(data ? "No training summary yet." : "Open a project to see its training summary."),
    auto && ui.text(auto),
    points.length > 1 ? ui.chart({ key: "dev-history", title: "Score by attempt · dev only", x: "step", xLabel: "Attempt", yLabel: metric,
      series: trend, limit: 360, legend: true })
      : data && ui.text(points.length ? `One scored attempt: ${fmt(points[0][1])} ${metric}${goal !== null ? ` · Target ${fmt(goal)}` : ""}` : "No attempts scored on dev yet."),
  ] });
}

function evalResults(s?: Summary) {
  const data = s?.data, words = summaryText(s), board = obj(data?.leaderboard);
  const rows = [...arr(board.attempts), ...arr(board.references)].map(obj).flatMap((r, i) => {
    const name = text(r.name);
    if (!name) return [];
    const interval = finite(r.lo) && finite(r.hi) ? `${fmt(r.lo)}–${fmt(r.hi)}` : "—";
    return [{ id: i, System: name, Score: finite(r.value) ? fmt(r.value) : "—", Interval: interval, Cases: finite(r.n) ? String(r.n) : "" }];
  });
  const metric = text(board.metric_words) || "Score";
  const direction = board.direction === "higher" ? "higher is better" : board.direction === "lower" ? "lower is better" : "";
  return ui.column({ key: "eval-results", title: "Eval results", children: [
    summaryWarning(s), ...words.map((line) => ui.text(line)),
    !words.length && !s?.error && ui.text(data ? "No main eval yet." : "Open a project to see its eval results."),
    rows.length ? ui.table({ key: "dev-leaderboard", title: ["Dev leaderboard", metric, direction, finite(board.n) ? `${board.n} cases` : ""].filter(Boolean).join(" · "),
      columns: rows.some((r) => r.Cases) ? ["System", "Score", "Interval", "Cases"] : ["System", "Score", "Interval"], rows })
      : !!words.length && ui.text("No dev leaderboard yet."),
  ] });
}

function graphicalData(s: State, d: Snapshot) {
  const r = selected(s, d);
  const t = d.train?.data;
  const board = obj(d.eval?.data?.leaderboard);
  const rows = sorted(r?.metrics.rows, "step");
  const gpu = r?.telemetry.available ? sorted(r.telemetry.samples, "t") : [];
  const plot = (source: Obj[], key: string, get: (row: Obj) => unknown, smooth = false) =>
    series(source, key, get, smooth, 144).map(([x, y]) => [Number(x.toPrecision(9)), Number(y.toPrecision(6))]);
  const score = (x: unknown) => finite(x) ? x : null;
  const entries = arr(board.attempts);
  const refs = arr(board.references);
  const entry = (value: unknown) => {
    const v = obj(value);
    return { name: text(v.name, 90), kind: text(v.kind, 14), value: score(v.value), lo: score(v.lo), hi: score(v.hi), n: score(v.n) };
  };
  return {
    project: d.projects.find((p) => p.id === d.project)?.name ?? "Deyta",
    projectKey: `${d.epoch}:${d.project}`,
    fresh: freshness(d), stale: Boolean(d.recordError || d.liveError), ema: s.smooth,
    run: r ? { key: r.id, name: r.name, state: stateOf(r), phase: open(r) ? phases[r.phase] ?? "" : "", active: open(r),
      provider: providerOf(r), failure: text(r.failure.cause), awaitingRecord: Boolean(r.refresh_due && !open(r)),
      sampled: r.metrics.truncated === true, ...stepProgress(r, rows), ...runFacts(r) } : null,
    train: { words: summaryText(d.train), error: text(d.train?.error), metric: text(t?.metric_words),
      target: score(obj(t?.target).value), autopilot: text(obj(t?.autopilot).sentence, 220) },
    evaluation: { words: summaryText(d.eval), error: text(d.eval?.error), metric: text(board.metric_words),
      direction: text(board.direction), n: score(board.n), count: entries.length + refs.length,
      rows: [...entries.slice(0, 35), ...refs.slice(0, 12)].map(entry) },
    series: [plot(rows, "step", (m) => m.loss, s.smooth), plot(rows, "step", (m) => m.lr),
      plot(rows, "step", ratioTps, s.smooth), plot(sorted(t?.points, "n"), "n", (p) => p.dev),
      plot(gpu, "t", (m) => m.util_pct), plot(gpu, "t", (m) => gib(m.mem_used_bytes)),
      plot(gpu, "t", (m) => m.temp_c), plot(gpu, "t", (m) => m.power_w)],
  };
}

function view(s: State, incoming: Snapshot) {
  const d = dataFor(s, incoming);
  const details = ui.tabs({ key: "project-views", title: "Evaluation & run details",
    children: [devTrend(d?.train), evalResults(d?.eval), runDetails(selected(s, d))] });
  // All panels are reconciled in one frame from the same snapshot. A new
  // project must never be paired with another project's curves or evals.
  return ui.screen(ui.split({ key: "dashboard", direction: "row", sizes: [33, 67], children: [
    navigation(s, incoming),
    s.graphics && d && !d.demo && d.project ? ui.web({ key: "visual-dashboard",
      // No API access in the page: bounded read-only data travels in the local URL fragment.
      src: "dreamer-app://probablyrobot.deyta-training/charts.html#" + encodeURIComponent(JSON.stringify(graphicalData(s, d))),
    }) : ui.split({ key: "analysis", direction: "column", sizes: [50, 50], children: [curves(s, incoming), details] }),
  ] }), { title: "Deyta Training", status: `${freshness(d)} · Tab: focus · Enter: open run · ←/→: tabs` });
}

app({
  state: { url: DEFAULT_URL, draft: DEFAULT_URL, project: "", run: "", notice: "", epoch: 0, smooth: false, graphics: true } as State,
  load, refresh: EVERY_MS,
  view,
});
