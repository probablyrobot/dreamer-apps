"""The apps that show what train-probe knows, as Dreamer process apps.

Each draws a tree of Dreamer's own components, so it reads the same in the
desktop, in a plain terminal, and in a window on another machine; `p`
swaps it for the app's web page, which train-probe serves.

    python3 probe.py app gpu
"""

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import probe

out_lock = threading.Lock()


def send(message):
    with out_lock:
        sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def port():
    return int(os.environ.get("TRAIN_PROBE_PORT", probe.PORT))


def get(path, timeout=3):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port(), path), timeout=timeout) as r:
        return json.loads(r.read())


def post(path, body, timeout=3):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port(), path), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ensure_probe():
    """Start train-probe when nothing answers on its port. It outlives the
    app, so its history has no gaps while panes come and go. Returns why
    it could not be started, or None."""
    state = probe.default_state()
    try:
        get("/v1/gpu", timeout=1)
        # Something answers. If it is an older copy of train-probe, left
        # running by an update of this app, this one takes its place; its
        # history is on disk and is kept. Which process that is comes from
        # the state folder, which only this user can write, and the process
        # is checked to be a train-probe of this user before it is
        # signalled: never from what answers on the port.
        old = probe.running(state)
        if old is None or old.get("stamp") == probe.stamp() or old.get("port") != port():
            return None
        os.kill(old["pid"], 15)
        for _ in range(30):
            time.sleep(0.1)
            if not probe.is_this_program(old["pid"]):
                break
    except (OSError, ValueError):
        pass
    os.makedirs(state, mode=0o700, exist_ok=True)
    try:
        with open(os.path.join(state, "probe.log"), "ab") as log:
            subprocess.Popen([sys.executable, os.path.abspath(probe.__file__), "--port", str(port())],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                             cwd=os.path.dirname(os.path.abspath(probe.__file__)))
    except OSError as e:
        return "train-probe could not be started: %s" % e
    for _ in range(40):
        time.sleep(0.1)
        try:
            get("/v1/gpu", timeout=1)
            return None
        except (OSError, ValueError):
            pass
    return "train-probe did not answer on port %d; see %s" % (port(), os.path.join(state, "probe.log"))


# --- words ----------------------------------------------------------------

def gb(mib):
    return "%.1f" % (mib / 1024)


def age(seconds):
    s = max(0, int(seconds))
    if s < 60:
        return "%ds" % s
    if s < 3600:
        return "%dm" % (s // 60)
    if s < 48 * 3600:
        return "%dh %02dm" % (s // 3600, s % 3600 // 60)
    return "%dd %dh" % (s // 86400, s % 86400 // 3600)


def text(key, value):
    return {"key": key, "type": "text", "text": value}


def short_command(command, width=60):
    """A command line with its program's folders left out."""
    parts = command.split(" ")
    parts[0] = os.path.basename(parts[0])
    line = " ".join(parts)
    return line if len(line) <= width else line[:width - 1] + "…"


# --- the GPU app ----------------------------------------------------------

SAMPLE_GPU = {
    "at": 1796400000.0, "error": None,
    "gpus": [{"index": 0, "uuid": "GPU-sample", "name": "NVIDIA GeForce RTX 3090 Ti", "util": 97.0,
              "mem_used": 20110.0, "mem_total": 24564.0, "temp": 71.0, "power": 348.2, "power_limit": 450.0, "fan": 62.0}],
    "processes": [
        {"pid": 4242, "gpu": 0, "mem": 19800.0, "name": "python3.12", "started": 1796392800.0, "run": "w-sample",
         "command": "/home/me/venv/bin/python3.12 train.py --output_dir out/lora-r16"},
        {"pid": 977, "gpu": 0, "mem": 228.0, "name": "chrome", "started": 1796300000.0,
         "command": "/opt/google/chrome/chrome --type=gpu-process"},
    ],
}
SAMPLE_HISTORY = {0: [[1796400000.0 - (59 - i) * 10, 60 + (i * 7) % 38, 18000 + i * 35, 24564.0] for i in range(60)]}


def gpu_tree(data, history, note, page):
    """The GPUs as components: gauges, a chart of the last minutes, and the
    processes on them."""
    status = "%s   p page   r read again   q quit" % note
    if page:
        root = {"key": "page", "type": "web", "src": "http://127.0.0.1:%d/gpu.html" % port()}
        return {"title": "GPU", "status": status, "root": root}
    children = []
    if data.get("error"):
        children.append(text("error", data["error"]))
    for g in data.get("gpus") or []:
        i = g["index"]
        children.append(text("name-%d" % i, "GPU %d   %s" % (i, g.get("name") or "")))
        if g.get("util") is not None:
            children.append({"key": "util-%d" % i, "type": "gauge", "ratio": max(0.0, min(1.0, g["util"] / 100)),
                             "label": "%d%% utilisation" % round(g["util"])})
        else:
            children.append(text("util-%d" % i, "utilisation is not reported"))
        if g.get("mem_used") is not None and g.get("mem_total"):
            children.append({"key": "mem-%d" % i, "type": "gauge", "ratio": max(0.0, min(1.0, g["mem_used"] / g["mem_total"])),
                             "label": "%s of %s GB memory" % (gb(g["mem_used"]), gb(g["mem_total"]))})
        else:
            children.append(text("mem-%d" % i, "memory is not reported"))
        facts = []
        if g.get("temp") is not None:
            facts.append("%d °C" % round(g["temp"]))
        if g.get("power") is not None:
            facts.append("%d W" % round(g["power"]) + (" of %d W" % round(g["power_limit"]) if g.get("power_limit") else ""))
        if g.get("fan") is not None:
            facts.append("fan %d%%" % round(g["fan"]))
        if facts:
            children.append(text("facts-%d" % i, "   ".join(facts)))
        rows = history.get(i) or []
        if len(rows) >= 2:
            series = [{"name": "utilisation %", "points": [[r[0] * 1000, r[1]] for r in rows if r[1] is not None]},
                      {"name": "memory %", "points": [[r[0] * 1000, 100 * r[2] / r[3]] for r in rows if r[2] is not None and r[3]]}]
            children.append({"key": "chart-%d" % i, "type": "chart", "series": [s for s in series if len(s["points"]) >= 2],
                             "title": "The last 10 minutes", "x": "time", "yLabel": "%", "yMin": 0, "yMax": 100,
                             "legend": True})
    at = data.get("at") or time.time()
    items = []
    several = len(data.get("gpus") or []) > 1
    for a in sorted(data.get("processes") or [], key=lambda a: -(a.get("mem") or 0)):
        # One line a process, in columns of its own widths: the command is
        # the long part, and a table would give every column the same.
        line = "%8s  %7s  %-7s  " % (
            "–" if a.get("mem") is None else "%s GB" % gb(a["mem"]),
            "–" if not a.get("started") else age(at - a["started"]),
            a["pid"])
        if several:
            line += "gpu %s  " % ("–" if a.get("gpu") is None else a["gpu"])
        line += ("[run] " if a.get("run") else "") + short_command(a.get("command") or a.get("name") or "")
        items.append({"key": str(a["pid"]), "type": "item", "cells": [line]})
    if items:
        children.append({"key": "processes", "type": "list", "title": "On the GPU: memory, age, pid, command",
                         "children": items})
    elif not data.get("error") and data.get("gpus"):
        children.append(text("idle", "Nothing is running on the GPU."))
    if not children:
        children.append(text("waiting", "Reading the GPUs…"))
    return {"title": "GPU", "status": status, "root": {"key": "gpu", "type": "column", "children": children}}


def settings_path():
    folder = os.environ.get("DREAMER_APP_SETTINGS")
    return os.path.join(folder, "config.json") if folder else None


def read_settings():
    path = settings_path()
    try:
        with open(path) as f:
            got = json.load(f)
            return got if isinstance(got, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def write_settings(settings):
    path = settings_path()
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(settings, f, indent=2)
        os.replace(path + ".tmp", path)
    except OSError:
        pass


class Host:
    """The app's end of the protocol: the handshake, calls, and input."""

    def __init__(self, name):
        hello = json.loads(sys.stdin.readline() or "{}")
        if hello.get("type") != "hello":
            sys.exit("expected hello first")
        self.methods = hello.get("methods") or []
        send({"type": "hello", "protocol": 1, "name": name})
        self.wake = threading.Event()
        self.keys = []
        self.clicks = []
        self.quit = False
        self.resync = False
        self.calls = {}
        self.last_id = 0
        threading.Thread(target=self.listen, daemon=True).start()

    def listen(self):
        for line in sys.stdin:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            kind = m.get("type")
            if kind == "quit":
                break
            if kind == "result":
                waiting = self.calls.get(m.get("id"))
                if waiting:
                    waiting[1] = m
                    waiting[0].set()
            if kind == "resync":
                self.resync = True
            ev = m.get("event") or {}
            if kind == "event" and ev.get("kind") == "key":
                if ev.get("key") == "q":
                    break
                self.keys.append(ev.get("key"))
            if kind == "event" and ev.get("kind") == "select" and isinstance(ev.get("index"), int):
                self.clicks.append(ev["index"])
            self.wake.set()
        self.quit = True
        self.wake.set()

    def call(self, method, params=None, timeout=5):
        """One API method's result, or None when it is refused or unanswered."""
        self.last_id += 1
        n = self.last_id
        waiting = self.calls[n] = [threading.Event(), None]
        send({"type": "call", "id": n, "method": method, "params": params or {}})
        waiting[0].wait(timeout)
        self.calls.pop(n, None)
        answer = waiting[1] or {}
        return None if answer.get("error") else answer.get("result")

    def sample(self):
        """Whether this is a preview or a test: there the version call is
        answered from the package's fixtures, which say `sample`."""
        if "daemon.version" not in self.methods:
            return False
        answer = self.call("daemon.version", timeout=2) or {}
        return answer.get("daemon_version") == "sample"


def run_gpu():
    host = Host("gpu")
    settings = read_settings()
    page = bool(settings.get("page"))
    if host.sample():
        # Sample data, drawn when asked: first, and after each key.
        tree = lambda: gpu_tree(SAMPLE_GPU, SAMPLE_HISTORY, "sample data", page)
        send({"type": "view", "tree": tree()})
        while not host.quit:
            host.wake.wait()
            host.wake.clear()
            asked = host.resync or bool(host.keys)
            for key in host.keys:
                if key == "p":
                    page = not page
            del host.keys[:]
            if asked and not host.quit:
                host.resync = False
                send({"type": "view", "tree": tree()})
        return
    data, history, note = {}, {}, "starting train-probe…"
    send({"type": "view", "tree": gpu_tree(data, history, note, page)})
    problem = ensure_probe()
    filled = False
    while not host.quit:
        try:
            data = get("/v1/gpu")
            if not filled:
                # The last ten minutes, so the chart is not empty at first.
                for g in data.get("gpus") or []:
                    got = get("/v1/gpu/history?gpu=%d&seconds=600" % g["index"])
                    history[g["index"]] = [r[:4] for r in got.get("rows") or []][-120:]
                filled = True
            elif data.get("at"):
                for g in data.get("gpus") or []:
                    rows = history.setdefault(g["index"], [])
                    if not rows or rows[-1][0] != data["at"]:
                        rows.append([data["at"], g.get("util"), g.get("mem_used"), g.get("mem_total")])
                        del rows[:-120]
            note = ("updated %s" % time.strftime("%H:%M:%S", time.localtime(data["at"])) if data.get("at")
                    else "waiting for the first reading")
            problem = None
        except (OSError, ValueError) as e:
            # What was read stays on the screen, and says it is old.
            problem = problem or ensure_probe() or "train-probe: %s" % e
            note = "stale: %s" % problem
        send({"type": "view", "tree": gpu_tree(data, history, note, page)})
        host.wake.wait(2)
        host.wake.clear()
        for key in host.keys:
            if key == "p":
                page = not page
                settings["page"] = page
                write_settings(settings)
        del host.keys[:]
        host.resync = False


def probe_tree(data, runs, note):
    """train-probe itself: where it listens and what it sees."""
    lines = ["train-probe answers on http://127.0.0.1:%d, on this machine only." % port()]
    if data.get("error"):
        lines.append("GPUs: %s" % data["error"])
    elif data:
        n = len(data.get("gpus") or [])
        lines.append("GPUs: %d   processes on them: %d" % (n, len(data.get("processes") or [])))
    if runs is not None:
        going = len([r for r in runs if r.get("state") == "running"])
        lines.append("Runs: %d running, %d known" % (going, len(runs)))
    lines.append("")
    lines.append("The GPU and training apps read from it. It keeps running when this pane closes.")
    root = {"key": "probe", "type": "column", "children": [text("line-%d" % i, l) for i, l in enumerate(lines)]}
    return {"title": "train-probe", "status": "%s   q quit" % note, "root": root}


def run_probe():
    host = Host("train-probe")
    if host.sample():
        tree = probe_tree(SAMPLE_GPU, [{"state": "running"}, {"state": "ended"}], "sample data")
        send({"type": "view", "tree": tree})
        while not host.quit:
            host.wake.wait()
            host.wake.clear()
            if host.resync and not host.quit:
                host.resync = False
                send({"type": "view", "tree": tree})
        return
    data, runs, note = {}, None, "starting…"
    send({"type": "view", "tree": probe_tree(data, runs, note)})
    problem = ensure_probe()
    while not host.quit:
        try:
            data, runs = get("/v1/gpu"), get("/v1/runs").get("runs") or []
            note, problem = "updated %s" % time.strftime("%H:%M:%S"), None
        except (OSError, ValueError) as e:
            problem = problem or ensure_probe() or "train-probe: %s" % e
            note = "stale: %s" % problem
        send({"type": "view", "tree": probe_tree(data, runs, note)})
        host.wake.wait(5)
        host.wake.clear()
        del host.keys[:]


# --- the runs -------------------------------------------------------------

def number(v):
    """A metric as a person reads it: four significant figures."""
    if v is None:
        return "–"
    if v == 0 or 0.001 <= abs(v) < 100000:
        return ("%.4g" % v)
    return "%.2e" % v


def left(seconds):
    return "–" if seconds is None else age(seconds) + " left"


def progress_words(run):
    """Step of total, the share, the rate, and the time left, as far as known."""
    step, total = run.get("step"), run.get("total")
    parts = []
    if step is not None and total:
        parts.append("step %d of %d" % (step, total))
        parts.append("%d%%" % round(100 * min(1.0, step / total)))
    elif step is not None:
        parts.append("step %d" % step)
    if run.get("rate"):
        rate = run["rate"]
        parts.append("%.2f steps/s" % rate if rate >= 1 else "%.1f s/step" % (1 / rate))
    if run.get("eta") is not None:
        parts.append(left(run["eta"]))
    return "   ".join(parts) if parts else "no progress reported yet"


def main_loss(last):
    """The loss to show in a list: the training one when there is one."""
    for name in ("loss", "train_loss", "train/loss", "train_loss_step"):
        if name in last:
            return last[name]
    for name in sorted(last):
        if "loss" in name.lower():
            return last[name]
    return None


def count(n):
    """A count of parameters or examples: 3.2B, 16.8M, 52k."""
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if n >= size:
            return ("%.1f" % (n / size)).rstrip("0").rstrip(".") + unit
    return str(n)


def trained_words(kind):
    """How much of the model is trained, and on how much, when the run said."""
    parts = []
    if kind.get("trainable") and kind.get("total"):
        share = 100.0 * kind["trainable"] / kind["total"]
        parts.append("trains %s of %s parameters (%s%%)" % (count(kind["trainable"]), count(kind["total"]),
                                                             ("%.2f" % share) if share < 10 else "%d" % round(share)))
    if kind.get("bits"):
        parts.append("base loaded in %d-bit" % kind["bits"])
    if kind.get("examples"):
        parts.append("%s examples" % count(kind["examples"]))
    return "   ".join(parts)


def main_reward(last):
    for name in sorted(last or {}):
        if probe.kind_of(name) == "reward":
            return name, last[name]
    return None


def run_line(run, now):
    share = "    "
    if run.get("step") is not None and run.get("total"):
        share = "%3d%%" % round(100 * min(1.0, run["step"] / run["total"]))
    when = run.get("ended") or now
    lasted = age(when - run["started"]) if run.get("started") else "–"
    loss = main_loss(run.get("last") or {})
    reward = main_reward(run.get("last"))
    # A run that earns rewards is read by its reward, any other by its loss.
    figure = "reward " + number(reward[1]) if reward else ("loss " + number(loss) if loss is not None else "")
    label = (run.get("kind") or {}).get("label")
    return "%-8s %s  %-14s %-11s %7s  %s%s" % (
        run.get("state") or "", share, figure,
        left(run.get("eta")) if run.get("eta") is not None else "",
        lasted, run.get("name") or run["id"], "   " + label if label else "")


def runs_tree(listed, cursor, note, page):
    status = "%s   Enter show the run   p page   q quit" % note
    if page:
        return {"title": "Training runs", "status": status,
                "root": {"key": "page", "type": "web", "src": "http://127.0.0.1:%d/runs.html" % port()}}
    runs = listed.get("runs") or []
    now = listed.get("at") or time.time()
    if not runs:
        words = ("No training runs yet. A Python process on a GPU shows up here by itself; "
                 "a run started with train-wrap reports every step.")
        return {"title": "Training runs", "status": status, "root": {"key": "none", "type": "text", "text": words}}
    items = [{"key": r["id"], "type": "item",
              "cells": [("> " if r["id"] == listed.get("selected") else "  ") + run_line(r, now)]} for r in runs]
    root = {"key": "runs", "type": "list", "title": "State, done, loss or reward, time left, running for, name, kind",
            "selected": cursor if any(r["id"] == cursor for r in runs) else runs[0]["id"], "children": items}
    return {"title": "Training runs", "status": status, "focus": "runs", "root": root}


def run_tree(run, log, note, page, tab=0):
    status = "%s   Left/Right chart   p page   q quit" % note
    if page:
        return {"title": "Training run", "status": status,
                "root": {"key": "page", "type": "web", "src": "http://127.0.0.1:%d/run.html" % port()}}
    if not run:
        return {"title": "Training run", "status": status,
                "root": {"key": "none", "type": "text", "text": "No training run to show yet."}}
    children = []
    head = [run.get("state") or ""]
    kind = run.get("kind") or {}
    if kind.get("label"):
        head.append(kind["label"])
    model = (run.get("config") or {}).get("model") or (run.get("peft") or {}).get("base_model_name_or_path")
    if model:
        head.append(str(model))
    if run.get("framework"):
        head.append(run["framework"])
    if run.get("gpu") is not None:
        head.append("GPU %s%s" % (run["gpu"], ", %s GB" % gb(run["gpu_mem"]) if run.get("gpu_mem") is not None else ""))
    children.append(text("head", "   ".join(head)))
    size = trained_words(kind)
    if size:
        children.append(text("size", size))
    if run.get("error"):
        children.append(text("error", "ended with: %s" % run["error"]))
    words = progress_words(run)
    if run.get("step") is not None and run.get("total"):
        children.append({"key": "progress", "type": "progress", "ratio": min(1.0, run["step"] / run["total"]), "label": words})
    else:
        children.append(text("progress", words))
    last = run.get("last") or {}
    shown = [(k, last[k]) for k in sorted(last) if probe.kind_of(k)][:6]
    if shown:
        children.append(text("last", "   ".join("%s %s" % (k, number(v)) for k, v in shown)))
    charts = run.get("charts") or {}
    # One chart at a time, so each has the room to be read in a small
    # pane; Left and Right turn to the next. A run that earns rewards is
    # read by them first.
    pages = []
    for which, title, label in (("reward", "Reward", "reward"), ("loss", "Loss", "loss"), ("lr", "Learning rate", "lr"),
                                ("other", "Other metrics", "")):
        lines = [l for l in charts.get(which) or [] if len(l["points"]) >= 2]
        if lines:
            pages.append({"key": "chart-" + which, "type": "chart", "title": title, "series": lines[:4],
                          "x": "step", "xLabel": "step", "yLabel": label or "value", "legend": True})
    if pages:
        children.append({"key": "charts", "type": "tabs", "active": tab % len(pages), "children": pages})
    # Where the numbers came from and what was saved, in one line: the
    # chart has the room. The output is on the page.
    foot = []
    sources = run.get("sources") or {}
    said = sorted(set(v for k, v in sources.items() if k in ("step", "points", "rate")))
    if said:
        foot.append("read from " + ", ".join(said))
    saved = run.get("checkpoints") or []
    if saved:
        foot.append("checkpoints at " + ", ".join(str(c["step"]) for c in saved[-6:]))
    last_line = [l for l in (log or "").splitlines() if l.strip()][-1:]
    if foot:
        children.append(text("foot", "   ".join(foot)))
    if last_line:
        children.append(text("output", last_line[0].strip()[:300]))
    return {"title": run.get("name") or "Training run", "status": status,
            "root": {"key": "run", "type": "column", "children": children}}


SAMPLE_RUNS = {"at": 1796400000.0, "selected": "w-sample", "runs": [
    {"id": "w-sample", "name": "lora-r16", "state": "running", "started": 1796392800.0, "ended": None,
     "step": 250, "total": 1000, "rate": 2.08, "eta": 360.6, "last": {"loss": 1.1034, "learning_rate": 0.00015},
     "kind": {"label": "tuning with QLoRA (4-bit, r=16), supervised", "bits": 4, "trainable": 9175040, "total": 3221924864,
              "examples": 51760}},
    {"id": "p-900-1", "name": "train.py", "state": "ended", "started": 1796300000.0, "ended": 1796320000.0,
     "step": 4000, "total": 4000, "rate": None, "eta": None, "last": {"rollout/ep_rew_mean": 187.4, "train/loss": 0.7412},
     "kind": {"label": "training from scratch, reinforcement learning (PPO)"}},
    {"id": "w-old", "name": "full-finetune", "state": "failed", "started": 1796200000.0, "ended": 1796203600.0,
     "step": 120, "total": None, "rate": None, "eta": None, "last": {}, "kind": {"label": ""}},
]}
SAMPLE_RUN = dict(SAMPLE_RUNS["runs"][0], framework="transformers", gpu=0, gpu_mem=19800.0,
                  config={"model": "meta-llama/Llama-3.2-3B"}, peft={"peft_type": "LORA", "r": 16},
                  sources={"step": "wrapper", "points": "wrapper", "rate": "wrapper"},
                  checkpoints=[{"step": 100}, {"step": 200}],
                  charts={"loss": [{"name": "eval_loss", "points": [[100, 1.62], [200, 1.31]]},
                                   {"name": "loss", "points": [[i * 10, 2.4 * (0.985 ** i) + 0.6] for i in range(1, 26)]}],
                          "lr": [{"name": "learning_rate", "points": [[i * 10, 2e-4 * (1 - i / 100)] for i in range(1, 26)]}]})
SAMPLE_LOG = "{'loss': 1.1034, 'grad_norm': 0.41, 'learning_rate': 0.00015, 'epoch': 0.75}\n 25%|##5       | 250/1000 [02:00<06:00,  2.08it/s]"


def toggled_page(host, settings, page, live=True):
    """`p` pressed among the keys: the other of the view and the page."""
    for key in host.keys:
        if key == "p":
            page = not page
            if live:
                settings["page"] = page
                write_settings(settings)
    return page


def step_cursor(runs, cursor, by):
    ids = [r["id"] for r in runs]
    if not ids:
        return None
    at = ids.index(cursor) if cursor in ids else 0
    return ids[max(0, min(len(ids) - 1, at + by))]


def run_runs():
    host = Host("train-runs")
    settings = read_settings()
    page = bool(settings.get("page"))
    sample = host.sample()
    listed, note = (SAMPLE_RUNS, "sample data") if sample else ({}, "starting train-probe…")
    cursor = listed.get("selected")
    send({"type": "view", "tree": runs_tree(listed, cursor, note, page)})
    problem = None if sample else ensure_probe()
    while not host.quit:
        if not sample:
            try:
                listed = get("/v1/runs")
                note, problem = "updated %s" % time.strftime("%H:%M:%S"), None
            except (OSError, ValueError) as e:
                problem = problem or ensure_probe() or "train-probe: %s" % e
                note = "stale: %s" % problem
            if cursor is None:
                cursor = listed.get("selected")
            send({"type": "view", "tree": runs_tree(listed, cursor, note, page)})
        host.wake.wait(None if sample else 2)
        host.wake.clear()
        asked = host.resync or bool(host.keys) or bool(host.clicks)
        runs = listed.get("runs") or []
        page = toggled_page(host, settings, page, live=not sample)
        chosen = None
        for key in host.keys:
            if key in ("Down", "j"):
                cursor = step_cursor(runs, cursor, 1)
            elif key in ("Up", "k"):
                cursor = step_cursor(runs, cursor, -1)
            elif key == "Enter":
                chosen = cursor
        for index in host.clicks:
            if 0 <= index < len(runs):
                cursor = chosen = runs[index]["id"]
        del host.keys[:], host.clicks[:]
        if chosen:
            if sample:
                listed = dict(listed, selected=chosen)
            else:
                try:
                    post("/v1/select", {"id": chosen})
                except (OSError, ValueError):
                    pass
        if sample and asked and not host.quit:
            host.resync = False
            send({"type": "view", "tree": runs_tree(listed, cursor, note, page)})


def run_run():
    host = Host("train-run")
    settings = read_settings()
    page = bool(settings.get("page"))
    sample = host.sample()
    run, log, note = (SAMPLE_RUN, SAMPLE_LOG, "sample data") if sample else (None, None, "starting train-probe…")
    tab = 0
    send({"type": "view", "tree": run_tree(run, log, note, page, tab)})
    problem = None if sample else ensure_probe()
    while not host.quit:
        if not sample:
            try:
                try:
                    run = get("/v1/runs/selected")
                    log = (get("/v1/runs/selected/log") or {}).get("text")
                except urllib.error.HTTPError as e:
                    if e.code != 404:
                        raise
                    run, log = None, None
                note, problem = "updated %s" % time.strftime("%H:%M:%S"), None
            except (OSError, ValueError) as e:
                problem = problem or ensure_probe() or "train-probe: %s" % e
                note = "stale: %s" % problem
            send({"type": "view", "tree": run_tree(run, log, note, page, tab)})
        # A key is answered at once; otherwise the run is read again in two seconds.
        if not host.keys:
            host.wake.wait(None if sample else 2)
        host.wake.clear()
        asked = host.resync or bool(host.keys)
        page = toggled_page(host, settings, page, live=not sample)
        for key in host.keys:
            if key in ("Right", "l", "Tab"):
                tab += 1
            elif key in ("Left", "h"):
                tab -= 1
        del host.keys[:], host.clicks[:]
        if sample and asked and not host.quit:
            host.resync = False
            send({"type": "view", "tree": run_tree(run, log, note, page, tab)})


APPS = {"gpu": run_gpu, "probe": run_probe, "runs": run_runs, "run": run_run}


def main(argv):
    if not argv or argv[0] not in APPS:
        sys.exit("usage: probe.py app %s" % "|".join(sorted(APPS)))
    APPS[argv[0]]()
    return 0
