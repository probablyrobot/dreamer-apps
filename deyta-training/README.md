# Deyta Training Monitor for Dreamer

A Dreamer window with a project/run switcher on the left and the graphical dashboard on the right. **Training** shows run progress and live curves; **Evaluation** shows dev progress against the target and an expandable leaderboard; **GPU & cost** shows checkpoints, cost and device telemetry. The monitor refreshes every 10 seconds. It never settles, cancels, submits, changes a run, or spends a test look.

## Open and connect

Requires Dreamer 0.16.1 or later. For the graphical dashboard, use the Dreamer desktop with a matching `dream web install`. Turn off **Graphical dashboard** to use the terminal renderer (including in plain tmux). From this directory:

```sh
dream app install .
dream app launch probablyrobot.deyta-training
```

The source package defaults to `http://localhost:4780`, Deyta's default `deyta start` port. Use Tab to focus the **Projects** list, then use Up/Down or click a project to switch immediately. In **Training runs**, use Enter to open the highlighted run. Click a dashboard tab, or use Left/Right while its tab list has focus. In terminal mode, use Left/Right for the lower panel's tabs. Use **Refresh** to read immediately. With no explicit run selected, the monitor follows the newest active run, or the newest recorded run when nothing is active. A wider window gives the charts more room for axes and labels.

### Remote Deyta

```sh
python3 configure.py https://your-deyta-host.example
# Open a new window with that default:
dream app launch probablyrobot.deyta-training
```

Use the **server origin**, not a `/p/...` page URL. `configure.py` installs a copy with that origin as its default and approves it in Dreamer's `[net]` host allowlist. Use repeatable `--allow URL` to preapprove additional origins; switch between approved origins with **Deyta URL** and **Connect**. A URL typed into the app is used for that window. Rerun `configure.py` and launch a new window to change the default or allowlist. You can keep more than one monitor window open.

Remote origins must use HTTPS. Deyta's `deyta start --tailnet` URL works when this machine is on the same tailnet and your Tailscale login is allowed by the server. For a private machine reachable by SSH, forward its Deyta loopback port (e.g. `ssh -N -L 127.0.0.1:14780:127.0.0.1:4780 your-host`), then use `python3 configure.py http://127.0.0.1:14780`. A remote server behind an interactive login or a proxy requiring a browser cookie/token is not supported. Do not publish Deyta's trust-based API to the public internet just to reach it.

## What the window shows

- Training step, total, and estimated time left when timing is reported. Loss and learning rate come from per-step metrics; throughput is reported tokens divided by step duration. The training curves use bundled [uPlot 1.6.32](https://github.com/leeoniya/uPlot) (MIT) for high-DPI rendering, hover values, and drag-to-zoom. Double-click a chart or use **Reset zoom** to reset. The plots default to raw reported samples; **Smooth loss & speed** optionally applies an exponential moving average (α = 0.3, matching Deyta's web UI). Learning rate, GPU telemetry, and dev scores stay raw. The chart page uses local assets only and does not make API requests.
- GPU utilization, VRAM used, temperature, and power when the provider exposes telemetry. These charts use seconds from the start of the run. Missing metrics are not zeros. Long series are sampled while preserving local extrema.
- Saved checkpoints, the dev score of the picked checkpoint when available, and recorded or provider-reported cost. If a live read fails, the last available values stay on screen with a stale/error indicator.
- **Evaluation:** Deyta's training summary, score by attempt, target line when set, and Autopilot status when reported. These are dev scores, not held-out test verdicts.
- **Dev leaderboard** (under Evaluation): the main eval's status, remaining test looks when Deyta reports them, and the dev leaderboard: attempts and references with intervals and case counts when reported. A failed summary read retains the last successful value for the same project, marked stale, without blocking the live-run read.

Deyta API contract: `GET /v1/projects`, `GET /v1/projects/:id/{experiments,train/summary,evals/summary}`, and `POST /v1/projects/:id/reads` with only `trainctl_status_live`. These match `~/Devel/deyta/web/src/api.ts`, `web/src/app/TrainingRun.tsx`, and `server/src/app.ts`. An end reported by the provider can appear before Deyta records it; this app does not call `trainctl_status` or any actions endpoint.

## Tests and example charts

```sh
dream app check .
dream app test .
bun test
bun browser-smoke.js       # Google Chrome, or set CHROME=/path/to/chromium
dream app preview . --text --size 150x35
```

For an end-to-end test without a Deyta workspace, run `python3 smoke_server.py` in one terminal. Install with `python3 configure.py http://127.0.0.1:14780`, then launch the window. This is example data on loopback only. Stop the fixture process and reinstall the default or real origin afterwards.
