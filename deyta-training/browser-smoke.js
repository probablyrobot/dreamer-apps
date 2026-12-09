// Run with `bun browser-smoke.js`, or set CHROME to a Chromium executable.
import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const source = await Bun.file(new URL("app.ts", import.meta.url)).text();
const fixture = await Bun.file(new URL("fixtures/load.json", import.meta.url)).json();
const body = new Bun.Transpiler({ loader: "ts" }).transformSync(source.replace(/^import .*\n/, ""));
const data = new Function("app", `${body}; return graphicalData;`)(() => {})({ project: "", run: "", smooth: false }, fixture);
const base = new URL("web/", import.meta.url);
const server = Bun.serve({ hostname: "127.0.0.1", port: 0, async fetch(request) {
  const path = new URL(request.url).pathname.slice(1);
  if (!/^(?:vendor\/)?[\w.-]+\.(?:html|css|js)$/.test(path)) return new Response(null, { status: 404 });
  const file = Bun.file(new URL(path, base));
  return await file.exists() ? new Response(file) : new Response(null, { status: 404 });
} });
const directory = await mkdtemp(join(tmpdir(), "deyta-chromium-"));
const chrome = Bun.spawn([process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "--headless", "--no-first-run", "--remote-debugging-port=0", "--window-size=1200,960", "--force-device-scale-factor=1",
  `--user-data-dir=${directory}`, "about:blank"], { stdout: "ignore", stderr: "ignore" });
let ws;
try {
  let port;
  for (let i = 0; !port && i < 60; i++) {
    try { port = (await readFile(join(directory, "DevToolsActivePort"), "utf8")).split("\n")[0]; }
    catch { await Bun.sleep(100); }
  }
  assert.ok(port, "Chromium did not start");
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  ws = new WebSocket(targets.find((p) => p.type === "page").webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
  const pending = new Map();
  const errors = [];
  let id = 0;
  ws.onmessage = ({ data }) => {
    const m = JSON.parse(data);
    if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.text);
    else if (m.id) {
      const p = pending.get(m.id);
      pending.delete(m.id);
      if (m.error) p.reject(m.error); else p.resolve(m.result);
    }
  };
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    pending.set(++id, { resolve, reject }); ws.send(JSON.stringify({ id, method, params }));
  });
  const run = async (expression) => {
    const r = await send("Runtime.evaluate", { expression, returnByValue: true });
    assert.ok(!r.exceptionDetails, JSON.stringify(r.exceptionDetails));
    return r.result.value;
  };
  const ready = async (expression) => {
    for (let i = 0; i < 50; i++) {
      if (await run(expression)) return;
      await Bun.sleep(100);
    }
    assert.fail(expression);
  };
  await send("Runtime.enable");
  const toHash = (d) => "#" + encodeURIComponent(JSON.stringify(d));
  await send("Page.navigate", { url: `http://127.0.0.1:${server.port}/charts.html${toHash(data)}` });
  await ready('document.querySelectorAll("#training canvas").length === 3');
  assert.equal(await run('document.querySelector("#project").textContent'), "Support assistant");
  const screenshot = async (name) => {
    if (process.env.CAPTURE_DIR) await Bun.write(join(process.env.CAPTURE_DIR, `${name}.png`), Buffer.from((await send("Page.captureScreenshot", { format: "png" })).data, "base64"));
  };
  await screenshot("deyta-training-preview");
  const rect = await run('document.querySelector("#training .u-over").getBoundingClientRect().toJSON()');
  const x = Math.round(rect.x + rect.width * .2), y = Math.round(rect.y + rect.height * .5), end = Math.round(rect.x + rect.width * .65);
  await send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
  await ready('document.querySelector("#training output").textContent.includes("step")');
  await send("Input.dispatchMouseEvent", { type: "mousePressed", button: "left", buttons: 1, clickCount: 1, x, y });
  await send("Input.dispatchMouseEvent", { type: "mouseMoved", button: "left", buttons: 1, x: end, y });
  await send("Input.dispatchMouseEvent", { type: "mouseReleased", button: "left", buttons: 0, clickCount: 1, x: end, y });
  await ready('!document.querySelector("#training .reset").disabled');
  await run('document.querySelector("#training .reset").click()');
  await ready('document.querySelector("#training .reset").disabled');
  await run('document.getElementById("eval-tab").click()');
  await ready('document.querySelectorAll("#eval canvas").length === 1');
  await run('document.getElementById("leaderboard").open = true');
  assert.equal(await run('document.querySelectorAll("#scores tbody tr").length'), 3);
  assert.ok(await run('document.getElementById("eval-label").textContent.includes("0.85")'));
  await screenshot("deyta-evaluation-preview");
  await run('document.getElementById("gpu-tab").click()');
  await ready('document.querySelectorAll("#gpu canvas").length === 4');
  await screenshot("deyta-gpu-preview");
  const changed = { ...data, project: "Ticket router", projectKey: "router", run: null, series: [] };
  await run(`location.hash = ${JSON.stringify(toHash(changed))}`);
  await ready('document.querySelector("#project").textContent === "Ticket router"');
  assert.equal(await run('document.querySelectorAll("#gpu canvas").length'), 0);
  assert.deepEqual(errors, []);
  console.log("Chromium rendered all tabs; project updates, hover, zoom and reset passed.");
} finally {
  ws?.close();
  chrome.kill();
  await chrome.exited;
  server.stop(true);
  await rm(directory, { recursive: true, force: true });
}
