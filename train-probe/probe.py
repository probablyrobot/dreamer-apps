#!/usr/bin/env python3
"""train-probe: what the GPUs of this machine are doing, and the training
runs on them.

It samples `nvidia-smi`, finds training processes, and reads what a run
writes (checkpoints' trainer_state.json, TensorBoard event files, wandb
offline summaries, Lightning metrics.csv, and the lines of train-wrap). It
only reads: it never signals, attaches to, or changes a run.

It serves JSON and a server-sent event stream on 127.0.0.1, and nothing on
any network. Python's standard library and `nvidia-smi` are all it needs.

    python3 probe.py [--port 47620] [--interval 2] [--state DIR] [--runs DIR]
    python3 probe.py app NAME     one of the apps that show it (apps.py)
"""

import argparse
import csv
import glob
import http.server
import io
import json
import os
import re
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import urllib.parse

PORT = 47620
# How long a GPU sample is kept, in seconds.
KEEP = 7 * 24 * 3600
# The most points a history answer holds; longer spans are thinned.
POINTS = 600
# The most of a log an answer holds.
LOG_TAIL = 64 * 1024


def state_home():
    return os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")


def default_state():
    return os.path.join(state_home(), "train-probe")


def default_runs():
    """Where train-wrap writes its runs."""
    return os.path.join(state_home(), "train-runs")


# --- GPUs -----------------------------------------------------------------

GPU_FIELDS = [
    ("index", int),
    ("uuid", str),
    ("name", str),
    ("utilization.gpu", float),
    ("memory.used", float),
    ("memory.total", float),
    ("temperature.gpu", float),
    ("power.draw", float),
    ("power.limit", float),
    ("fan.speed", float),
]
GPU_KEYS = ["index", "uuid", "name", "util", "mem_used", "mem_total", "temp", "power", "power_limit", "fan"]
APP_FIELDS = ["gpu_uuid", "pid", "used_memory", "process_name"]


def value(text, kind):
    """A field of nvidia-smi's CSV, or None where it reports none: missing
    is never zero."""
    text = text.strip()
    if not text or text.startswith("[") or text.lower() in ("n/a", "not supported"):
        return None
    try:
        return kind(text)
    except ValueError:
        return None


def rows(text):
    return [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]


def parse_gpus(text):
    gpus = []
    for r in rows(text):
        if len(r) < len(GPU_FIELDS):
            continue
        g = {key: value(cell, kind) for key, cell, (_, kind) in zip(GPU_KEYS, r, GPU_FIELDS)}
        if g["index"] is not None:
            gpus.append(g)
    return gpus


def parse_apps(text):
    apps = []
    for r in rows(text):
        if len(r) < 4:
            continue
        pid = value(r[1], int)
        if pid is None:
            continue
        # A process name can hold commas: it is everything after the third.
        apps.append({
            "gpu_uuid": r[0].strip(),
            "pid": pid,
            "mem": value(r[2], float),
            "name": ",".join(r[3:]).strip(),
        })
    return apps


def smi(args, program="nvidia-smi"):
    out = subprocess.run([program] + args, capture_output=True, text=True, timeout=10)
    if out.returncode != 0:
        raise OSError((out.stderr or out.stdout).strip().splitlines()[-1] if (out.stderr or out.stdout).strip() else "nvidia-smi failed")
    return out.stdout


def sample_gpus(program="nvidia-smi"):
    """The GPUs and the processes on them now. Raises OSError with why when
    there is no nvidia-smi or it fails."""
    try:
        gpus = parse_gpus(smi(["--query-gpu=" + ",".join(f for f, _ in GPU_FIELDS), "--format=csv,noheader,nounits"], program))
        apps = parse_apps(smi(["--query-compute-apps=" + ",".join(APP_FIELDS), "--format=csv,noheader,nounits"], program))
    except FileNotFoundError:
        raise OSError("nvidia-smi is not installed on this machine")
    except subprocess.TimeoutExpired:
        raise OSError("nvidia-smi did not answer")
    index = {g["uuid"]: g["index"] for g in gpus}
    for a in apps:
        a["gpu"] = index.get(a.pop("gpu_uuid"))
    return gpus, apps


# --- processes ------------------------------------------------------------

def read(path, limit=1 << 20):
    try:
        with open(path, "rb") as f:
            return f.read(limit)
    except OSError:
        return None


def boot_time(proc="/proc"):
    for line in (read(os.path.join(proc, "stat")) or b"").splitlines():
        if line.startswith(b"btime "):
            return int(line.split()[1])
    return None


def process(pid, proc="/proc"):
    """What /proc says of a process of ours: its command, directory, start,
    and where its output goes. None when it is gone or not readable."""
    base = os.path.join(proc, str(pid))
    raw = read(os.path.join(base, "cmdline"))
    if raw is None:
        return None
    argv = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
    p = {"pid": pid, "argv": argv, "cwd": None, "started": None, "out": None}
    try:
        p["cwd"] = os.readlink(os.path.join(base, "cwd"))
    except OSError:
        pass
    stat = read(os.path.join(base, "stat"))
    boot = boot_time(proc)
    if stat and boot is not None:
        # Fields after the command, which is in parentheses and may hold spaces.
        rest = stat.rsplit(b")", 1)[-1].split()
        try:
            p["started"] = boot + int(rest[19]) / os.sysconf("SC_CLK_TCK")
        except (IndexError, ValueError, OSError):
            pass
    try:
        out = os.readlink(os.path.join(base, "fd", "1"))
        # A regular file only: a terminal or a pipe has nothing to read back.
        if out.startswith("/") and not out.startswith("/dev/") and os.path.isfile(out):
            p["out"] = out
    except OSError:
        pass
    return p


def is_python(argv):
    return bool(argv) and re.search(r"python[0-9.]*$", os.path.basename(argv[0])) is not None


def option(argv, names):
    """The value of the first of `names` in argv (`--name value` or
    `--name=value`)."""
    for i, a in enumerate(argv):
        for n in names:
            if a == n and i + 1 < len(argv):
                return argv[i + 1]
            if a.startswith(n + "="):
                return a[len(n) + 1:]
    return None


def script_of(argv):
    """What a Python command runs: its script, or `-m module`."""
    it = iter(argv[1:])
    for a in it:
        if a == "-m":
            return next(it, None)
        if a == "-c":
            return "-c"
        if not a.startswith("-"):
            return os.path.basename(a)
    return None


# --- what a run writes ----------------------------------------------------

def json_file(path):
    raw = read(path, 64 << 20)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None


def checkpoint_step(path):
    m = re.search(r"checkpoint-(\d+)$", path)
    return int(m.group(1)) if m else -1


def checkpoints(out_dir):
    found = [d for d in glob.glob(os.path.join(glob.escape(out_dir), "checkpoint-*")) if os.path.isdir(d)]
    return sorted(found, key=checkpoint_step)


def from_trainer_state(state):
    """A transformers trainer_state.json as progress and metric points."""
    if not isinstance(state, dict):
        return None
    points = []
    for entry in state.get("log_history") or []:
        if not isinstance(entry, dict) or not isinstance(entry.get("step"), (int, float)):
            continue
        metrics = {k: v for k, v in entry.items()
                   if k not in ("step", "epoch") and isinstance(v, (int, float)) and not isinstance(v, bool)}
        if metrics:
            points.append({"step": int(entry["step"]), "epoch": entry.get("epoch"), "metrics": metrics})
    return {
        "step": state.get("global_step"),
        "total": state.get("max_steps") if (state.get("max_steps") or 0) > 0 else None,
        "epoch": state.get("epoch"),
        "epochs": state.get("num_train_epochs"),
        "best_metric": state.get("best_metric"),
        "best_checkpoint": state.get("best_model_checkpoint"),
        "points": points,
    }


def from_adapter_config(cfg):
    """A PEFT adapter_config.json: the method and its size."""
    if not isinstance(cfg, dict):
        return None
    keep = ["peft_type", "task_type", "base_model_name_or_path", "r", "lora_alpha", "lora_dropout", "target_modules", "use_dora", "use_rslora"]
    out = {k: cfg[k] for k in keep if cfg.get(k) is not None}
    if isinstance(out.get("target_modules"), list):
        out["target_modules"] = sorted(out["target_modules"])
    return out or None


def from_metrics_csv(text):
    """A Lightning CSVLogger metrics.csv as metric points."""
    points = []
    for row in csv.DictReader(io.StringIO(text)):
        try:
            step = int(float(row.get("step") or ""))
        except ValueError:
            continue
        metrics = {}
        for k, v in row.items():
            if k in ("step", "epoch") or v in (None, ""):
                continue
            try:
                metrics[k] = float(v)
            except ValueError:
                pass
        epoch = None
        try:
            epoch = float(row.get("epoch") or "")
        except ValueError:
            pass
        if metrics:
            points.append({"step": step, "epoch": epoch, "metrics": metrics})
    return points


def varint(buf, i):
    n = shift = 0
    while True:
        b = buf[i]
        i += 1
        n |= (b & 0x7F) << shift
        if not b & 0x80:
            return n, i
        shift += 7


def fields(buf):
    """The fields of a protobuf message: (number, wire type, value)."""
    i = 0
    while i < len(buf):
        key, i = varint(buf, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            v, i = varint(buf, i)
        elif wire == 1:
            v, i = buf[i:i + 8], i + 8
        elif wire == 2:
            n, i = varint(buf, i)
            v, i = buf[i:i + n], i + n
        elif wire == 5:
            v, i = buf[i:i + 4], i + 4
        else:
            return
        yield number, wire, v


def tensor_scalar(buf):
    """The one number of a TensorProto holding a scalar, else None."""
    dtype, content, floats, doubles = None, None, [], []
    for number, wire, v in fields(buf):
        if number == 1 and wire == 0:
            dtype = v
        elif number == 4 and wire == 2:
            content = v
        elif number == 5:
            floats.append(struct.unpack("<f", v)[0] if wire == 5 else struct.unpack("<f", v[:4])[0])
        elif number == 6:
            doubles.append(struct.unpack("<d", v)[0] if wire == 1 else struct.unpack("<d", v[:8])[0])
    if floats:
        return floats[0]
    if doubles:
        return doubles[0]
    if content and dtype == 1 and len(content) == 4:
        return struct.unpack("<f", content)[0]
    if content and dtype == 2 and len(content) == 8:
        return struct.unpack("<d", content)[0]
    return None


def tb_events(data):
    """The scalars of a TensorBoard event file: (step, tag, value). A file
    still being written may end mid-record; what is whole is returned."""
    out, i = [], 0
    while i + 12 <= len(data):
        (n,) = struct.unpack("<Q", data[i:i + 8])
        start, end = i + 12, i + 12 + n
        if end + 4 > len(data):
            break
        step = 0
        summaries = []
        try:
            for number, wire, v in fields(data[start:end]):
                if number == 2 and wire == 0:
                    step = v
                elif number == 5 and wire == 2:
                    summaries.append(v)
            for summary in summaries:
                for number, wire, v in fields(summary):
                    if number != 1 or wire != 2:
                        continue
                    tag, val = None, None
                    for fn, fw, fv in fields(v):
                        if fn == 1 and fw == 2:
                            tag = fv.decode("utf-8", "replace")
                        elif fn == 2 and fw == 5:
                            val = struct.unpack("<f", fv)[0]
                        elif fn == 8 and fw == 2:
                            val = tensor_scalar(fv)
                    if tag is not None and val is not None:
                        out.append((step, tag, val))
        except (IndexError, struct.error):
            pass
        i = end + 4
    return out


def points_of(scalars):
    by_step = {}
    for step, tag, val in scalars:
        by_step.setdefault(step, {})[tag] = val
    return [{"step": s, "epoch": None, "metrics": m} for s, m in sorted(by_step.items())]


def jsonl(path, limit=64 << 20):
    out = []
    for line in (read(path, limit) or b"").splitlines():
        try:
            v = json.loads(line)
        except ValueError:
            continue
        if isinstance(v, dict):
            out.append(v)
    return out


def tail(path, limit=LOG_TAIL):
    """The end of a file as text, from a line start."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - limit))
            data = f.read()
    except OSError:
        return None
    if size > limit:
        data = data.split(b"\n", 1)[-1]
    # A progress bar redraws its line with carriage returns: keep the last.
    lines = [l.rstrip(b"\r").rsplit(b"\r", 1)[-1] for l in data.split(b"\n")]
    return b"\n".join(lines).decode("utf-8", "replace")


# tqdm's bar, as transformers and Lightning print it: ` 12%|█▏  | 120/1000 [01:02<07:40,  1.91it/s]`
TQDM = re.compile(r"(\d+)/(\d+) \[([0-9:]+)<([0-9:?]+), *([0-9.]+)\s*(it/s|s/it)")
# The dict transformers prints at each logging step.
LOGGED = re.compile(r"\{[^{}]*'loss': *[-0-9.e]+[^{}]*\}")


def from_output(text):
    """Progress from a run's printed output: the last progress bar, and the
    logged dicts."""
    out = {"step": None, "total": None, "rate": None, "points": []}
    bars = TQDM.findall(text)
    if bars:
        step, total, _, _, rate, unit = bars[-1]
        out["step"], out["total"] = int(step), int(total)
        rate = float(rate)
        out["rate"] = rate if unit == "it/s" else (1 / rate if rate else None)
    for m in LOGGED.findall(text):
        try:
            d = json.loads(m.replace("'", '"'))
        except ValueError:
            continue
        metrics = {k: v for k, v in d.items() if k != "epoch" and isinstance(v, (int, float))}
        if metrics:
            out["points"].append({"step": None, "epoch": d.get("epoch"), "metrics": metrics})
    return out


# --- runs -----------------------------------------------------------------

def output_dir(p):
    """Where a training process writes, from its arguments."""
    d = option(p["argv"], ["--output_dir", "--output-dir", "--default_root_dir", "--save_dir", "--output"])
    if d and p.get("cwd") and not os.path.isabs(d):
        d = os.path.join(p["cwd"], d)
    return d if d and os.path.isdir(d) else None


def newest(paths):
    best, when = None, -1.0
    for path in paths:
        try:
            t = os.path.getmtime(path)
        except OSError:
            continue
        if t > when:
            best, when = path, t
    return best


def written_in(directory, since, depth=3):
    """Folders under `directory` that hold a training's files changed since
    `since`: (kind, path)."""
    found = []
    if not directory or not os.path.isdir(directory):
        return found
    base = directory.rstrip("/").count("/")
    for root, dirs, files in os.walk(directory):
        if root.count("/") - base >= depth:
            dirs[:] = []
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__", "site-packages", "venv")]
        for name in files:
            path = os.path.join(root, name)
            kind = None
            if name == "trainer_state.json":
                kind = "trainer_state"
            elif name.startswith("events.out.tfevents."):
                kind = "tensorboard"
            elif name == "metrics.csv":
                kind = "metrics_csv"
            elif name == "wandb-summary.json":
                kind = "wandb"
            if kind is None:
                continue
            try:
                if os.path.getmtime(path) >= since:
                    found.append((kind, path))
            except OSError:
                pass
    return found


def merge(run, more, source):
    """Take what `more` knows that `run` does not, and remember the source."""
    took = False
    for key in ("step", "total", "epoch", "epochs", "rate", "best_metric", "best_checkpoint"):
        if run.get(key) is None and more.get(key) is not None:
            run[key] = more[key]
            run["sources"][key] = source
            took = True
    if more.get("points") and not run.get("points"):
        run["points"] = more["points"]
        run["sources"]["points"] = source
        took = True
    return took


def blank(run_id, name):
    return {
        "id": run_id, "name": name, "state": "running", "framework": None, "pid": None,
        "command": None, "cwd": None, "out_dir": None, "started": None, "ended": None,
        "step": None, "total": None, "epoch": None, "epochs": None, "rate": None,
        "best_metric": None, "best_checkpoint": None, "config": {}, "peft": None,
        "checkpoints": [], "points": [], "log": None, "gpu": None, "gpu_mem": None,
        "sources": {},
    }


def last_step(run):
    steps = [p["step"] for p in run["points"] if p.get("step") is not None]
    return max(steps) if steps else None


def finish(run):
    """Fill what follows from the rest: the step from the points, and the
    seconds left from the rate."""
    if run["step"] is None:
        run["step"] = last_step(run)
        if run["step"] is not None:
            run["sources"]["step"] = run["sources"].get("points")
    run["eta"] = None
    if run["state"] == "running" and run["rate"] and run["total"] and run["step"] is not None:
        run["eta"] = max(0.0, (run["total"] - run["step"]) / run["rate"])
    last = {}
    for p in run["points"]:
        last.update(p["metrics"])
    run["last"] = last
    run["kind"] = describe(run)
    return run


def wrapped_run(folder, proc="/proc"):
    """A run train-wrap wrote: meta.json, metrics.jsonl, and end.json."""
    meta = json_file(os.path.join(folder, "meta.json"))
    if not isinstance(meta, dict):
        return None
    run = blank("w-" + os.path.basename(folder), meta.get("name") or os.path.basename(folder))
    for key in ("framework", "pid", "cwd", "started", "total", "epochs", "out_dir"):
        run[key] = meta.get(key)
    run["command"] = meta.get("argv")
    run["config"] = meta.get("config") or {}
    run["peft"] = meta.get("peft")
    points = []
    for line in jsonl(os.path.join(folder, "metrics.jsonl")):
        if line.get("total"):
            run["total"] = line["total"]
        if isinstance(line.get("config"), dict):
            run["config"].update(line["config"])
        if isinstance(line.get("peft"), dict):
            run["peft"] = line["peft"]
        if line.get("framework"):
            run["framework"] = line["framework"]
        # The process that trains, which may be a child of the one started.
        if isinstance(line.get("pid"), int):
            run["pid"] = line["pid"]
        if line.get("out_dir"):
            run["out_dir"] = line["out_dir"]
        if isinstance(line.get("kind"), dict):
            run.setdefault("told", {}).update(line["kind"])
        if not isinstance(line.get("step"), int):
            continue
        metrics = {k: v for k, v in (line.get("metrics") or {}).items() if isinstance(v, (int, float))}
        points.append({"step": line["step"], "epoch": line.get("epoch"), "time": line.get("time"), "metrics": metrics})
    run["points"] = [p for p in points if p["metrics"]]
    if points:
        run["step"] = points[-1]["step"]
        run["epoch"] = points[-1].get("epoch")
        timed = [p for p in points if p.get("time")]
        if len(timed) >= 2 and timed[-1]["time"] > timed[0]["time"] and timed[-1]["step"] > timed[0]["step"]:
            recent = timed[-min(len(timed), 20):]
            span = recent[-1]["time"] - recent[0]["time"]
            if span > 0:
                run["rate"] = (recent[-1]["step"] - recent[0]["step"]) / span
    run["sources"] = {k: "wrapper" for k in ("step", "total", "points", "rate") if run.get(k)}
    end = json_file(os.path.join(folder, "end.json"))
    if isinstance(end, dict):
        run["state"] = "failed" if end.get("error") else "finished"
        run["ended"] = end.get("time")
        run["error"] = end.get("error")
    elif run["pid"] and os.path.isdir(proc) and not os.path.isdir(os.path.join(proc, str(run["pid"]))):
        # It stopped without saying so.
        run["state"] = "ended"
    log = os.path.join(folder, "output.log")
    if os.path.isfile(log):
        run["log"] = log
    # What only the run's folder knows: its checkpoints, and a PEFT shape
    # the hook could not read.
    if run["out_dir"] and os.path.isdir(run["out_dir"]):
        saved = checkpoints(run["out_dir"])
        for c in saved:
            try:
                run["checkpoints"].append({"step": checkpoint_step(c), "path": c, "time": os.path.getmtime(c)})
            except OSError:
                pass
        if not run["peft"]:
            for c in reversed(saved):
                run["peft"] = from_adapter_config(json_file(os.path.join(c, "adapter_config.json")))
                if run["peft"]:
                    break
    return run


def read_files(run, since):
    """What the run's folder holds, read into the run."""
    out = run["out_dir"]
    marks = written_in(out, since) if out else []
    if not marks and run["cwd"] and run["cwd"] != os.path.expanduser("~") and run["cwd"] != "/":
        marks = written_in(run["cwd"], since)
    by_kind = {}
    for kind, path in marks:
        by_kind.setdefault(kind, []).append(path)
    states = sorted(by_kind.get("trainer_state", []), key=lambda p: checkpoint_step(os.path.dirname(p)))
    if states:
        state = from_trainer_state(json_file(states[-1]))
        if state:
            run["framework"] = run["framework"] or "transformers"
            merge(run, state, "checkpoint")
        root = os.path.dirname(os.path.dirname(states[-1]))
        run["out_dir"] = run["out_dir"] or root
        for c in checkpoints(root):
            try:
                run["checkpoints"].append({"step": checkpoint_step(c), "path": c, "time": os.path.getmtime(c)})
            except OSError:
                pass
        for c in reversed(checkpoints(root)):
            peft = from_adapter_config(json_file(os.path.join(c, "adapter_config.json")))
            if peft:
                run["peft"] = peft
                break
    events = by_kind.get("tensorboard", [])
    if events:
        path = newest(events)
        points = points_of(tb_events(read(path, 64 << 20) or b""))
        if points:
            merge(run, {"points": points}, "tensorboard")
    sheets = by_kind.get("metrics_csv", [])
    if sheets:
        points = from_metrics_csv((read(newest(sheets), 64 << 20) or b"").decode("utf-8", "replace"))
        if points:
            run["framework"] = run["framework"] or "lightning"
            merge(run, {"points": points}, "metrics.csv")
    summaries = by_kind.get("wandb", [])
    if summaries:
        summary = json_file(newest(summaries))
        if isinstance(summary, dict):
            step = summary.get("train/global_step", summary.get("_step"))
            if isinstance(step, (int, float)):
                merge(run, {"step": int(step)}, "wandb")
    return run


def discovered_run(p, gpu):
    """A training process found on a GPU, with what its files and output say."""
    started = p.get("started") or 0
    script = script_of(p["argv"]) or os.path.basename(p["argv"][0])
    run = blank("p-%d-%d" % (p["pid"], int(started)), script)
    run["pid"], run["command"], run["cwd"], run["started"] = p["pid"], p["argv"], p.get("cwd"), p.get("started")
    run["out_dir"] = output_dir(p)
    run["gpu"], run["gpu_mem"] = gpu.get("gpu"), gpu.get("mem")
    run["log"] = p.get("out")
    model = option(p["argv"], ["--model_name_or_path", "--model", "--base_model", "--model_name"])
    if model:
        run["config"]["model"] = model
    read_files(run, started - 1)
    if run["log"]:
        said = from_output(tail(run["log"]) or "")
        # A progress bar is newer than the last checkpoint: its step wins.
        if said["step"] is not None and (run["step"] is None or said["step"] > run["step"]):
            run["step"], run["sources"]["step"] = said["step"], "output"
            if said["total"]:
                run["total"], run["sources"]["total"] = said["total"], "output"
        merge(run, said, "output")
    return run


# --- what kind of run it is -------------------------------------------------

PEFT_NAMES = {"LORA": "LoRA", "ADALORA": "AdaLoRA", "IA3": "IA³", "LOHA": "LoHa", "LOKR": "LoKr", "OFT": "OFT", "BOFT": "BOFT",
              "VERA": "VeRA", "PREFIX_TUNING": "prefix tuning", "PROMPT_TUNING": "prompt tuning", "P_TUNING": "P-tuning",
              "ADAPTION_PROMPT": "adaption prompt"}
# A trainer's class, or an RL algorithm's, and what it trains for.
PREFERENCE = ("DPO", "ORPO", "KTO", "CPO", "BCO", "IPO")
RL = ("GRPO", "PPO", "A2C", "SAC", "TD3", "DQN", "DDPG", "TRPO", "REINFORCE", "IMPALA", "APPO")


def aim_of_class(name):
    """What a trainer of this class trains for, when its name says."""
    upper = (name or "").upper()
    for word in PREFERENCE:
        if upper.startswith(word):
            return "preference tuning (%s)" % word
    for word in RL:
        if upper.startswith(word) or upper == word:
            return "reinforcement learning (%s)" % word
    if upper.startswith("REWARD"):
        return "reward model"
    if upper.startswith("SFT"):
        return "supervised"
    return None


def aim_of_metrics(names):
    """What the names of a run's metrics give away."""
    low = [n.lower() for n in names]
    if any(n.startswith("rewards/chosen") or n.startswith("rewards/rejected") or "rewards/margins" in n for n in low):
        return "preference tuning"
    if any("ep_rew" in n or "episodic_return" in n or "episode_reward" in n or n.startswith("rollout/") for n in low):
        return "reinforcement learning"
    if any(n in ("reward", "train/reward", "rewards/mean") or n.endswith("/reward") or n.endswith("reward_mean") for n in low):
        return "reinforcement learning"
    return None


def words_in(argv):
    """The words of a command line, split at what separates them."""
    return set(w for a in argv or [] for w in re.split(r"[^a-z0-9]+", os.path.basename(a).lower() if "/" in a else a.lower()) if w)


def describe(run):
    """What a run is, as far as it can be told: whether a model is trained
    from scratch or an existing one tuned, how (full, LoRA, QLoRA, ...),
    and for what (supervised, preference tuning, reinforcement learning).
    What cannot be told is left out, not guessed."""
    told = run.get("told") or {}            # from train-wrap's hook: exact
    peft = run.get("peft") or {}
    cfg = run.get("config") or {}
    words = words_in(run.get("command"))
    names = set()
    for p in run.get("points") or []:
        names.update(p["metrics"])
    kind = {"stage": None, "base": None, "method": None, "bits": None, "aim": None, "trainable": None, "total": None, "examples": None}

    # How the model is changed.
    bits = told.get("bits")
    if bits is None:
        if words & {"qlora", "4bit"} or {"load", "in", "4bit"} <= words:
            bits = 4
        elif "8bit" in words or {"load", "in", "8bit"} <= words:
            bits = 8
    kind["bits"] = bits
    ptype = peft.get("peft_type")
    if ptype:
        method = "DoRA" if ptype == "LORA" and peft.get("use_dora") else PEFT_NAMES.get(ptype, str(ptype))
        if method == "LoRA" and bits:
            method = "QLoRA"
        kind["method"] = method
    elif told.get("full"):
        kind["method"] = "full fine-tuning" if told.get("pretrained") else "full"
    elif words & {"qlora"}:
        kind["method"] = "QLoRA"
    elif words & {"lora", "peft"}:
        kind["method"] = "LoRA"

    # Trained from scratch, or an existing model tuned.
    base = peft.get("base_model_name_or_path") or cfg.get("model")
    if told.get("rl_from_scratch") is not None:
        kind["stage"] = "training from scratch" if told["rl_from_scratch"] else "continuing"
    elif ptype:
        kind["stage"] = "tuning"
    elif told.get("pretrained") is not None:
        kind["stage"] = "tuning" if told["pretrained"] else "training from scratch"
    elif base and not told.get("trainer"):
        # A base model named on the command line. A hook that could not say
        # names the model's class there, which is no base.
        kind["stage"] = "tuning"
    if kind["stage"] == "tuning" and isinstance(base, str):
        kind["base"] = base
    if told.get("resumed") and kind["stage"]:
        kind["stage"] += ", resumed"

    # What for.
    aim = aim_of_class(told.get("trainer")) or aim_of_metrics(names)
    if aim is None:
        for word in PREFERENCE:
            if word.lower() in words:
                aim = "preference tuning (%s)" % word
        for word in RL:
            if word.lower() in words:
                aim = "reinforcement learning (%s)" % word
        if aim is None and words & {"rlhf", "rl"}:
            aim = "reinforcement learning"
        if aim is None and words & {"sft"}:
            aim = "supervised"
    if aim is None and told.get("trainer") and told.get("pretrained") is not None:
        aim = "supervised"                  # a plain transformers trainer minimises a loss over examples
    kind["aim"] = aim
    for key in ("trainable", "total", "examples"):
        if isinstance(told.get(key), int) and told[key] > 0:
            kind[key] = told[key]
    kind["label"] = kind_label(kind, peft)
    return kind


def kind_label(kind, peft):
    """The kind in a few words: `tuning with QLoRA (4-bit, r=16), supervised`."""
    parts = []
    how = kind["method"]
    if how:
        detail = []
        if kind["bits"] and how in ("QLoRA", "LoRA", "DoRA"):
            detail.append("%d-bit" % kind["bits"])
        if peft.get("r") is not None:
            detail.append("r=%s" % peft["r"])
        how += " (%s)" % ", ".join(detail) if detail else ""
    stage, _, resumed = (kind["stage"] or "").partition(", resumed")
    resumed = ", resumed" if _ else ""
    if how and how.startswith("full"):
        # Tuning every weight of an existing model, or training one from scratch.
        parts.append(("full fine-tuning" if stage == "tuning" else stage or how) + resumed)
    elif stage and how:
        parts.append("%s with %s%s" % (stage, how, resumed))
    elif stage or how:
        parts.append((stage or how) + resumed)
    if kind["aim"]:
        parts.append(kind["aim"])
    return ", ".join(parts)


# Numbers a trainer logs that say nothing of how the training goes.
HOUSEKEEPING = ("runtime", "per_second", "total_flos", "epoch", "step")


def kind_of(name):
    """Which chart a metric belongs on: loss, lr, or other; None for the
    numbers no chart is for."""
    low = name.lower()
    if any(word in low for word in HOUSEKEEPING):
        return None
    if "loss" in low or "perplexity" in low:
        return "loss"
    # What a policy earns: an RL run's rewards and returns, a preference
    # tuning's rewards of the chosen and the rejected answer.
    if ("reward" in low or "return" in low or "ep_rew" in low) and "accurac" not in low:
        return "reward"
    if low in ("lr", "learning_rate") or low.endswith("/lr") or low.endswith("learning_rate") or low.startswith("lr-") or low.startswith("lr/"):
        return "lr"
    return "other"


def charts_of(points, most=6):
    """A run's points as lines by chart: {chart: [{name, points: [[step, value]]}]}.
    A point with no step (read from output) has no place on a line."""
    lines = {}
    for p in points:
        if p.get("step") is None:
            continue
        for name, v in p["metrics"].items():
            kind = kind_of(name)
            if kind and isinstance(v, (int, float)) and v == v and abs(v) != float("inf"):
                lines.setdefault(kind, {}).setdefault(name, []).append([p["step"], v])
    out = {}
    for kind, named in lines.items():
        # The lines with the most points first: a chart draws a few.
        ordered = sorted(named.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:most]
        out[kind] = [{"name": n, "points": pts} for n, pts in sorted(ordered)]
    return out


class Probe:
    """The samples and runs, kept and refreshed."""

    def __init__(self, state, runs, program="nvidia-smi", proc="/proc"):
        self.state, self.runs_dir, self.program, self.proc = state, runs, program, proc
        os.makedirs(state, mode=0o700, exist_ok=True)
        self.lock = threading.Lock()
        self.changed = threading.Condition()
        self.tick = 0
        self.gpus, self.apps, self.error, self.at = [], [], None, None
        self.runs = {}
        self.db = sqlite3.connect(os.path.join(state, "history.db"), check_same_thread=False)
        self.db.execute("create table if not exists gpu (t real, gpu integer, util real, mem_used real, mem_total real, temp real, power real, fan real)")
        self.db.execute("create index if not exists gpu_t on gpu (gpu, t)")
        self.db.execute("create table if not exists run (id text primary key, t real, body text)")
        self.db.commit()
        for run_id, body in self.db.execute("select id, body from run"):
            try:
                self.runs[run_id] = json.loads(body)
            except ValueError:
                pass

    def sample(self, now=None):
        now = time.time() if now is None else now
        try:
            gpus, apps = sample_gpus(self.program)
            error = None
        except OSError as e:
            gpus, apps, error = [], [], str(e)
        found = {}
        for a in apps:
            p = process(a["pid"], self.proc)
            if p:
                a["command"] = " ".join(p["argv"])[:400]
                a["started"] = p.get("started")
                if is_python(p["argv"]):
                    run = finish(discovered_run(p, a))
                    found[run["id"]] = run
                    a["run"] = run["id"]
        if os.path.isdir(self.runs_dir):
            for folder in sorted(glob.glob(os.path.join(glob.escape(self.runs_dir), "*"))):
                run = wrapped_run(folder, self.proc) if os.path.isdir(folder) else None
                if not run:
                    continue
                # The same process found on the GPU: the wrapper's numbers
                # are exact, the GPU's are only there.
                for other in [r for r in found.values() if r["pid"] == run["pid"] and r["id"].startswith("p-")]:
                    run["gpu"], run["gpu_mem"] = other["gpu"], other["gpu_mem"]
                    run["log"] = run["log"] or other["log"]
                    for a in apps:
                        if a.get("run") == other["id"]:
                            a["run"] = run["id"]
                    del found[other["id"]]
                found[run["id"]] = finish(run)
        with self.lock:
            for g in gpus:
                self.db.execute("insert into gpu values (?,?,?,?,?,?,?,?)",
                                (now, g["index"], g["util"], g["mem_used"], g["mem_total"], g["temp"], g["power"], g["fan"]))
            self.db.execute("delete from gpu where t < ?", (now - KEEP,))
            # A discovered run that is no longer found has ended: its last
            # numbers stay.
            for run_id, run in self.runs.items():
                if run_id not in found and run["state"] == "running":
                    run["state"], run["ended"], run["eta"] = "ended", now, None
                    self.db.execute("insert or replace into run values (?,?,?)", (run_id, now, json.dumps(run)))
            for run_id, run in found.items():
                self.runs[run_id] = run
                self.db.execute("insert or replace into run values (?,?,?)", (run_id, now, json.dumps(run)))
            self.db.commit()
            self.gpus, self.apps, self.error, self.at = gpus, apps, error, now
        with self.changed:
            self.tick += 1
            self.changed.notify_all()

    def gpu(self):
        with self.lock:
            return {"at": self.at, "error": self.error, "gpus": self.gpus, "processes": self.apps}

    def history(self, gpu, seconds):
        seconds = max(10.0, min(float(seconds), KEEP))
        with self.lock:
            now = self.at or time.time()
            got = self.db.execute("select t, util, mem_used, mem_total, temp, power, fan from gpu where gpu = ? and t >= ? order by t",
                                  (gpu, now - seconds)).fetchall()
        return {"gpu": gpu, "seconds": seconds, "columns": ["t", "util", "mem_used", "mem_total", "temp", "power", "fan"], "rows": thin(got, POINTS)}

    def list(self):
        with self.lock:
            runs = [{k: v for k, v in r.items() if k not in ("points", "checkpoints", "command")} for r in self.runs.values()]
        order = {"running": 0}
        runs.sort(key=lambda r: (order.get(r["state"], 1), -(r.get("started") or 0)))
        return {"at": self.at, "runs": runs, "selected": self.selected()}

    def run(self, run_id):
        with self.lock:
            run = self.runs.get(run_id)
            return dict(run) if run else None

    def shown(self, run_id):
        """A run as its page and view want it: with its lines by chart, and
        without the raw points."""
        run = self.run(run_id)
        if run is None:
            return None
        run["charts"] = charts_of(run.get("points") or [])
        run["points"] = len(run.get("points") or [])
        return run

    def selected(self):
        """The run the one-run view shows: the one chosen, while it is
        known; else the newest running one, else the newest."""
        chosen = (read(os.path.join(self.state, "selected")) or b"").decode("utf-8", "replace").strip()
        with self.lock:
            if chosen in self.runs:
                return chosen
            runs = sorted(self.runs.values(), key=lambda r: (r["state"] != "running", -(r.get("started") or 0)))
        return runs[0]["id"] if runs else None

    def select(self, run_id):
        with self.lock:
            if run_id not in self.runs:
                return False
        path = os.path.join(self.state, "selected")
        with open(path + ".tmp", "w") as f:
            f.write(run_id)
        os.replace(path + ".tmp", path)
        with self.changed:
            self.tick += 1
            self.changed.notify_all()
        return True

    def log(self, run_id):
        run = self.run(run_id)
        if run is None:
            return None
        text = tail(run["log"]) if run.get("log") else None
        return {"id": run_id, "path": run.get("log"), "text": text}

    def wait(self, tick, timeout):
        with self.changed:
            self.changed.wait_for(lambda: self.tick != tick, timeout)
            return self.tick


def thin(rows_, most):
    """At most `most` rows, keeping each bucket's highest and lowest first
    value so short peaks survive."""
    if len(rows_) <= most:
        return [list(r) for r in rows_]
    size = len(rows_) / (most / 2)
    out, i = [], 0.0
    while int(i) < len(rows_):
        bucket = rows_[int(i):max(int(i) + 1, int(i + size))]
        key = lambda r: r[1] if r[1] is not None else float("-inf")
        lo, hi = min(bucket, key=key), max(bucket, key=key)
        for r in sorted({lo, hi}, key=lambda r: r[0]):
            out.append(list(r))
        i += size
    return out


# --- the server -----------------------------------------------------------

def stamp():
    """What tells one copy of this program from another: its files' times."""
    here = os.path.dirname(os.path.abspath(__file__))
    times = []
    for name in ("probe.py", "apps.py"):
        try:
            times.append(os.path.getmtime(os.path.join(here, name)))
        except OSError:
            pass
    return "%.3f" % max(times) if times else ""


STARTED_AS = stamp()

LOOPBACK = ("127.0.0.1", "localhost", "[::1]")


def local_name(host):
    """Whether a request's Host names this machine's loopback, on any port:
    it may arrive through a forward that listens on another port. A page
    that points a name of its own at 127.0.0.1 does not."""
    if not host:
        return False
    name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
    return name.lower() in LOOPBACK


def pages_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".json": "application/json"}


def running_path(state):
    return os.path.join(state, "running.json")


def running_write(state, port):
    """Say which copy of this program runs, where only its user can write:
    the state folder is 0700. An app that would replace this one reads the
    process from here, never from what answers on the port."""
    path = running_path(state)
    try:
        fd = os.open(path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"pid": os.getpid(), "stamp": STARTED_AS, "port": port}, f)
        os.replace(path + ".tmp", path)
    except OSError:
        pass


def is_this_program(pid):
    """Whether process `pid` is a train-probe of this user: its command
    line names probe.py and it is ours to signal."""
    if not isinstance(pid, int) or pid <= 1 or pid == os.getpid():
        return False
    try:
        if os.path.isdir("/proc/%d" % pid):
            if os.stat("/proc/%d" % pid).st_uid != os.getuid():
                return False
            argv = (read("/proc/%d/cmdline" % pid) or b"").split(b"\0")
        else:
            out = subprocess.run(["ps", "-o", "uid=,command=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
            uid, _, command = out.stdout.strip().partition(" ")
            if out.returncode != 0 or uid.strip() != str(os.getuid()):
                return False
            argv = [a.encode() for a in command.split()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return any(os.path.basename(a) == b"probe.py" for a in argv) and b"app" not in argv[:4]


def running(state):
    """The train-probe that says it runs from this state folder, if its
    process is there and is one: {pid, stamp, port}."""
    said = json_file(running_path(state))
    if isinstance(said, dict) and is_this_program(said.get("pid")):
        return said
    return None


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    probe = None

    def log_message(self, *_):
        pass

    def answer(self, status, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not local_name(self.headers.get("Host")):
            return self.answer(403, {"error": "refused"})
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query)
        parts = [urllib.parse.unquote(p) for p in url.path.split("/") if p]
        probe = self.probe
        try:
            if parts == ["v1", "gpu"]:
                return self.answer(200, probe.gpu())
            if parts == ["v1", "gpu", "history"]:
                return self.answer(200, probe.history(int(query.get("gpu", ["0"])[0]), float(query.get("seconds", ["900"])[0])))
            if parts == ["v1", "runs"]:
                return self.answer(200, probe.list())
            if len(parts) == 3 and parts[:2] == ["v1", "runs"]:
                run = probe.shown(probe.selected() if parts[2] == "selected" else parts[2])
                return self.answer(200, run) if run else self.answer(404, {"error": "no such run"})
            if len(parts) == 4 and parts[:2] == ["v1", "runs"] and parts[3] == "log":
                log = probe.log(probe.selected() if parts[2] == "selected" else parts[2])
                return self.answer(200, log) if log else self.answer(404, {"error": "no such run"})
            if parts == ["v1", "events"]:
                return self.events()
        except ValueError:
            return self.answer(400, {"error": "bad request"})
        return self.page(parts)

    def do_POST(self):
        """One thing can be changed: which run the one-run view shows. Only
        a page of this server may ask, so another site's page cannot."""
        origin = self.headers.get("Origin")
        if not local_name(self.headers.get("Host")) or (origin and not local_name(urllib.parse.urlparse(origin).netloc)):
            return self.answer(403, {"error": "refused"})
        try:
            size = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(size) if 0 < size <= 4096 else b"{}")
        except ValueError:
            return self.answer(400, {"error": "bad request"})
        if urllib.parse.urlparse(self.path).path != "/v1/select" or not isinstance(body, dict):
            return self.answer(404, {"error": "not found"})
        if not self.probe.select(str(body.get("id") or "")):
            return self.answer(404, {"error": "no such run"})
        return self.answer(200, {"selected": self.probe.selected()})

    def page(self, parts):
        name = "/".join(parts) or "index.html"
        root = os.path.realpath(pages_dir())
        path = os.path.realpath(os.path.join(root, name))
        if not path.startswith(root + os.sep) or not os.path.isfile(path):
            return self.answer(404, {"error": "not found"})
        with open(path, "rb") as f:
            self.answer(200, f.read(), TYPES.get(os.path.splitext(path)[1], "application/octet-stream"))

    def events(self):
        """A stream: one `sample` event after each sample, and a comment
        every few seconds so a broken link is noticed."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        tick = -1
        try:
            while True:
                now = self.probe.wait(tick, 10)
                if now == tick:
                    self.wfile.write(b": waiting\n\n")
                else:
                    tick = now
                    listed = self.probe.list()
                    body = json.dumps({"gpu": self.probe.gpu(), "runs": listed["runs"], "selected": listed["selected"]})
                    self.wfile.write(b"event: sample\ndata: " + body.encode() + b"\n\n")
                self.wfile.flush()
        except OSError:
            pass


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(probe, port, interval, ready=None):
    handler = type("ProbeHandler", (Handler,), {"probe": probe})
    server = Server(("127.0.0.1", port), handler)

    def loop():
        while True:
            started = time.time()
            try:
                probe.sample()
            except Exception as e:  # one bad sample is not the end of the probe
                print("train-probe: sample failed: %s" % e, file=sys.stderr, flush=True)
            time.sleep(max(0.2, interval - (time.time() - started)))

    threading.Thread(target=loop, daemon=True).start()
    running_write(probe.state, server.server_address[1])
    if ready:
        ready(server)
    server.serve_forever()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["app"]:
        import apps
        return apps.main(argv[1:])
    ap = argparse.ArgumentParser(description="GPU and training-run samples on 127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("TRAIN_PROBE_PORT", PORT)))
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between samples")
    ap.add_argument("--state", default=default_state(), help="where the history is kept")
    ap.add_argument("--runs", default=default_runs(), help="where train-wrap writes its runs")
    ap.add_argument("--nvidia-smi", default=os.environ.get("TRAIN_PROBE_NVIDIA_SMI", "nvidia-smi"))
    args = ap.parse_args(argv)
    probe = Probe(args.state, args.runs, args.nvidia_smi)
    print("train-probe: http://127.0.0.1:%d" % args.port, flush=True)
    try:
        serve(probe, args.port, max(0.5, args.interval))
    except KeyboardInterrupt:
        pass
    except OSError as e:
        print("train-probe: %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
