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


def ensure_probe():
    """Start train-probe when nothing answers on its port. It outlives the
    app, so its history has no gaps while panes come and go. Returns why
    it could not be started, or None."""
    try:
        get("/v1/gpu", timeout=1)
        return None
    except (OSError, ValueError):
        pass
    state = probe.default_state()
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


APPS = {"gpu": run_gpu, "probe": run_probe}


def main(argv):
    if not argv or argv[0] not in APPS:
        sys.exit("usage: probe.py app %s" % "|".join(sorted(APPS)))
    APPS[argv[0]]()
    return 0
