"""Sidebar: a Dreamer process app (docs/app-protocol.md).

Serves a page with market tickers, the weather in a few places, and
this month's Anthropic and OpenAI spend. Standard library only.
"""
import datetime
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

# Where this machine keeps what is its own: what Claude Code's status line
# saves for the limit bars, and the scripts that set that up.
LOCAL_DIR = os.path.expanduser("~/.config/dreamer-sidebar")
# The settings. Dreamer names a folder for them that it versions with the
# rest of the configuration (DREAMER_APP_SETTINGS, from Dreamer 0.20);
# before that, and outside Dreamer, they are beside the rest.
OLD_CONFIG_PATH = os.path.join(LOCAL_DIR, "config.json")
CONFIG_PATH = (os.path.join(os.environ["DREAMER_APP_SETTINGS"], "config.json")
               if os.environ.get("DREAMER_APP_SETTINGS") else OLD_CONFIG_PATH)

DEFAULTS = {
    # Yahoo Finance symbols, with the name to show for each.
    "tickers": [
        {"symbol": "^GSPC", "name": "S&P 500"},
        {"symbol": "^IXIC", "name": "Nasdaq"},
        {"symbol": "^DJI", "name": "Dow"},
        {"symbol": "GC=F", "name": "Gold"},
        {"symbol": "BTC-USD", "name": "Bitcoin"},
    ],
    "weather": {
        # The first place is always where this machine is, found from its
        # network address (ipwho.is). More places: a name as a map search would find it, or
        # {"name": ..., "latitude": ..., "longitude": ...}.
        "places": ["London", "New York", "San Francisco"],
        # "celsius" or "fahrenheit".
        "unit": "celsius",
        # Weather icons from a Nerd Font; false for words only.
        "icons": True,
    },
    "spend": {
        # Each provider: whether to show it, and the environment variable
        # (of the Dreamer daemon) that holds the key to ask with.
        "anthropic": {"show": True, "key_env": "ANTHROPIC_API_KEY"},
        "openai": {"show": True, "key_env": "OPENAI_ADMIN_KEY"},
    },
    # How large everything is drawn, in percent of the usual size.
    "text_size": 90,
    # The parts shown, top to bottom; leave one out to hide it. "machine"
    # (CPU, memory and load) is there too, and is left out to start with.
    "sections": ["agents", "markets", "weather", "spend"],
    # The parts folded to their titles (the arrow beside a title does this).
    "collapsed": [],
    # Agents that Dreamer sees: their runs, what waits for approval, and
    # the newest notifications (how many to list).
    # "accounts": this month's use of each agent's own login, counted
    # from the session logs Claude Code and Codex keep on this machine.
    "agents": {"show": True, "notifications": 6, "accounts": True},
    # How often each part is fetched again, in minutes.
    "every_minutes": {"quotes": 1, "weather": 15, "spend": 15, "agents": 0.1, "machine": 0.05, "accounts": 2},
}

# Nerd Font weather glyphs, by what the sky is doing.
ICONS = {
    "clear": "", "some cloud": "", "overcast": "",
    "fog": "", "drizzle": "", "rain": "", "snow": "",
    "showers": "", "snow showers": "", "thunderstorm": "",
}

out_lock = threading.Lock()


last_view = [None]


def send(message):
    if message.get("type") == "view":
        last_view[0] = message
    with out_lock:
        sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
        sys.stdout.flush()


# ---- Dreamer's API, through the app host ------------------------------------

calls = {}  # a call's id to [an event, its answer]
call_ids = [0]


def call(method, params=None):
    """One API method's result; raises when it is refused or unanswered."""
    with out_lock:
        call_ids[0] += 1
        n = call_ids[0]
    waiting = calls[n] = [threading.Event(), None]
    send({"type": "call", "id": n, "method": method, "params": params or {}})
    answered = waiting[0].wait(5)
    calls.pop(n, None)
    answer = waiting[1] or {}
    if not answered:
        raise RuntimeError("%s was not answered" % method)
    if answer.get("error"):
        raise RuntimeError((answer["error"] or {}).get("message") or "refused")
    return answer.get("result") or {}


def answered(message):
    waiting = calls.get(message.get("id"))
    if waiting:
        waiting[1] = message
        waiting[0].set()


IDLE_TEXT = "waiting for your input"


def run_status(run, notes):
    """What a run is doing, in words a person acts on.

    `notes` are its session's notifications, newest first. Dreamer reports
    a finished turn up to three ways (`turn_end`, then "waiting for your
    input", then `stale` ten minutes later): all of them are one fact, that
    the agent waits for the user, since its last report.
    """
    state = run.get("state")
    since = run.get("last_event_unix_ms")
    if run.get("instrumentation") != "hooks":
        return {"label": "Running", "tone": "running", "detail": "not reporting to Dreamer", "since": None}
    if state in ("working", "active"):
        return {"label": "Working", "tone": "working", "detail": "", "since": None}
    said = next((n for n in notes if n.get("kind") != "stale"), None)  # the newest real report
    kind, text = (said or {}).get("kind"), ((said or {}).get("text") or "")
    if state == "waiting_for_permission" or kind == "permission":
        return {"label": "Needs permission", "tone": "permission",
                "detail": text if kind == "permission" else "", "since": since}
    if state == "ended":
        return {"label": "Ended", "tone": "ended", "detail": "", "since": since}
    if state == "idle" or kind == "turn_end" or IDLE_TEXT in text.lower():
        return {"label": "Waiting for you", "tone": "idle", "detail": "", "since": since}
    if kind == "notification":
        return {"label": "Says", "tone": "permission", "detail": text, "since": since}
    # Stale with nothing said since it last worked: it went quiet mid-turn.
    return {"label": "Quiet", "tone": "stale", "detail": "no report since it was working", "since": since}


def agents(cfg):
    a = cfg.get("agents") or {}
    if not a.get("show"):
        return None
    now = int(time.time() * 1000)
    runs = call("agents.runs").get("runs") or []
    approvals, notes = [], []
    try:
        approvals = call("approvals.list").get("approvals") or []
    except RuntimeError:
        pass  # the runs are still worth showing
    try:
        notes = call("agents.notifications").get("notifications") or []  # newest first
    except RuntimeError:
        pass

    by_session = {}
    for n in notes:
        by_session.setdefault((n.get("harness"), n.get("session")), []).append(n)
    live = set()
    for r in runs:
        key = (r.get("provider"), r.get("session_id"))
        if r.get("session_id"):
            live.add(key)
        r["status"] = run_status(r, by_session.get(key, []))
    # Those that want the user first, the longest wait on top; then the rest.
    order = {"permission": 0, "idle": 1, "stale": 2, "working": 3, "running": 4, "ended": 5}
    runs.sort(key=lambda r: (order.get(r["status"]["tone"], 9), r["status"]["since"] or now))

    # What is left to list: the last word of each session that has no run
    # any more. A live run's notifications are already its status.
    earlier = []
    for key, said in by_session.items():
        if key in live:
            continue
        last = next((n for n in said if n.get("kind") != "stale"), None)
        # An agent that ended has nothing left to ask, and an hour-old
        # word from a session that is gone is no longer news.
        if last and last.get("kind") != "ended" and now - last.get("time_unix_ms", 0) < 3600000:
            earlier.append(last)
    earlier.sort(key=lambda n: -n.get("time_unix_ms", 0))
    return {"runs": runs, "approvals": approvals, "now": now,
            "notifications": earlier[:max(0, int(a.get("notifications", 6)))]}


# ---- Agent accounts ---------------------------------------------------------
#
# What each harness used this month under its own login, read from the
# session logs it writes on this machine (never from its credentials).

scanned = {}  # a log's path to (its time and size, what was found in it)


def month_logs(root):
    # This month's logs, and the last seven days' where the month is younger.
    start = min(month_start().timestamp(), time.time() - 8 * 86400)
    for folder, _, names in os.walk(os.path.expanduser(root)):
        for name in names:
            if name.endswith(".jsonl"):
                path = os.path.join(folder, name)
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                if st.st_mtime >= start:
                    yield path, (st.st_mtime, st.st_size)


def scan(path, stamp, read):
    """What `read` finds in a log, read again only when the log changed."""
    had = scanned.get(path)
    if not had or had[0] != stamp:
        try:
            with open(path, "rb") as f:
                scanned[path] = had = (stamp, read(f))
        except OSError:
            return None
    return had[1]


def claude_turns(f):
    """Each answer in a Claude Code log: its id, day, model and tokens."""
    turns = {}
    for line in f:
        if b'"usage"' not in line or b'"assistant"' not in line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        m = d.get("message") or {}
        u = m.get("usage")
        if not isinstance(u, dict):
            continue
        # An answer is written once per part; the last line has its totals.
        turns[(m.get("id"), d.get("requestId"))] = (
            (d.get("timestamp") or "")[:10], m.get("model") or "other",
            u.get("input_tokens") or 0, u.get("output_tokens") or 0,
            u.get("cache_read_input_tokens") or 0, u.get("cache_creation_input_tokens") or 0)
    return turns


def codex_session(f):
    """A Codex log's token totals and the newest limits it was told."""
    total, limits, day = None, None, ""
    for line in f:
        if b'"token_count"' not in line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        p = d.get("payload") or d.get("msg") or d
        info = p.get("info") or {}
        if isinstance(info.get("total_token_usage"), dict):
            total, day = info["total_token_usage"], (d.get("timestamp") or "")[:10]
        if isinstance(p.get("rate_limits"), dict):
            limits = (d.get("timestamp") or "", p["rate_limits"])
    return total, limits, day


def day_ms(day):
    try:
        at = datetime.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
        return int(at.timestamp() * 1000)
    except ValueError:
        return 0


def accounts(cfg):
    a = cfg.get("agents") or {}
    if not a.get("show") or not a.get("accounts"):
        return None
    return {"now": int(time.time() * 1000), "rows": account_rows()}


def account_rows():
    first = month_start().strftime("%Y-%m-%d")
    now = datetime.datetime.now(datetime.timezone.utc)
    today = now.strftime("%Y-%m-%d")
    week = (now - datetime.timedelta(days=6)).strftime("%Y-%m-%d")  # seven days, with today
    out = []

    def count(row, day, tokens):
        if day == today:
            row["today"] += tokens
        if day >= week:
            row["week"] += tokens
            row["by_day"][day] = row["by_day"].get(day, 0) + tokens

    turns = {}
    for path, stamp in month_logs("~/.claude/projects"):
        turns.update(scan(path, stamp, claude_turns) or {})
    row = {"id": "claude", "name": "Claude Code", "turns": 0, "input": 0, "output": 0, "cached": 0,
           "today": 0, "week": 0, "by_day": {}, "limits": [], "days": {}, "models": {}}
    for day, model, tin, tout, cache_read, cache_write in turns.values():
        count(row, day, tout)
        if day < first:
            continue
        row["turns"] += 1
        row["input"] += tin + cache_write
        row["output"] += tout
        row["cached"] += cache_read
        row["days"][day] = row["days"].get(day, 0) + tout
        row["models"][model] = row["models"].get(model, 0) + tout
    # The plan's limits, as Claude Code last told its status line
    # (~/.config/dreamer-sidebar/claude-statusline saves them).
    try:
        with open(os.path.join(LOCAL_DIR, "claude-limits.json")) as f:
            told = json.load(f)
    except (OSError, ValueError):
        told = {}
    for label, part in (("5 h", "five_hour"), ("Week", "seven_day")):
        lim = (told.get("rate_limits") or {}).get(part) or {}
        resets = lim.get("resets_at")
        if lim.get("used_percentage") is None or (resets and resets < time.time()):
            continue  # a window that has reset says nothing about now
        row["limits"].append({"label": label, "used": float(lim["used_percentage"]),
                              "resets_ms": int(resets * 1000) if resets else None})
    row["limits_at_ms"] = int(told["at"] * 1000) if told.get("at") and row["limits"] else None
    row["limits_known"] = bool(told)
    out.append(row)

    row = {"id": "codex", "name": "Codex", "turns": 0, "input": 0, "output": 0, "cached": 0,
           "today": 0, "week": 0, "by_day": {}, "limits": [], "days": {}, "models": {}}
    newest = None
    for path, stamp in month_logs("~/.codex/sessions"):
        total, limits, day = scan(path, stamp, codex_session) or (None, None, "")
        if total:
            count(row, day, total.get("output_tokens") or 0)
        if total and day >= first:
            row["turns"] += 1  # sessions, for Codex
            cached = total.get("cached_input_tokens") or 0
            row["input"] += max(0, (total.get("input_tokens") or 0) - cached)
            row["output"] += total.get("output_tokens") or 0
            row["cached"] += cached
            row["days"][day] = row["days"].get(day, 0) + (total.get("output_tokens") or 0)
        if limits and (newest is None or limits[0] > newest[0]):
            newest = limits
    for label, part in (("5 hours", "primary"), ("week", "secondary")):
        lim = (newest[1].get(part) if newest else None) or {}
        if lim.get("used_percent") is not None:
            minutes = lim.get("window_minutes")
            row["limits"].append({"label": ("%d h" % (minutes // 60) if minutes and minutes < 1440 else
                                            "%d d" % (minutes // 1440) if minutes else label),
                                  "used": float(lim["used_percent"]),
                                  "resets_ms": int(lim["resets_at"] * 1000) if isinstance(
                                      lim.get("resets_at"), (int, float)) else None})
    row["unit"] = "sessions"
    out.append(row)

    last7 = [(now - datetime.timedelta(days=n)).strftime("%Y-%m-%d") for n in range(6, -1, -1)]
    for row in out:
        by_day = row.pop("by_day")
        row["week_days"] = [by_day.get(d, 0) for d in last7]
        row["days"] = sorted((day_ms(d), n) for d, n in row["days"].items())
        row["models"] = sorted(row["models"].items(), key=lambda m: -m[1])[:3]
    return out


def machine(cfg):
    """How busy this machine is (Dreamer's `system.usage`), with two
    minutes of CPU history."""
    if "machine" not in (cfg.get("sections") or []):
        return None  # not asking lets Dreamer's sampler stop
    d = call("system.usage", {"history": 120})
    now = d.get("latest") or {}
    return {
        "cpu": now.get("cpu"),
        "cores": now.get("cores") or [],
        "memory_used": now.get("memory_used"),
        "memory_total": now.get("memory_total"),
        "load": [now.get("load1"), now.get("load5"), now.get("load15")],
        "uptime_s": now.get("uptime_s"),
        "history": [round(x.get("cpu") or 0, 4) for x in d.get("samples") or []],
    }


def merged(defaults, given):
    """`given` over `defaults`, key by key; lists and values are replaced."""
    if not isinstance(defaults, dict) or not isinstance(given, dict):
        return given
    out = dict(defaults)
    for k, v in given.items():
        out[k] = merged(defaults[k], v) if k in defaults else v
    return out


def read_config():
    """The settings, and what is wrong with the file (None when nothing)."""
    if not os.path.exists(CONFIG_PATH):
        try:
            os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
            # Settings from before Dreamer named a folder move there once.
            start = DEFAULTS
            if CONFIG_PATH != OLD_CONFIG_PATH and os.path.exists(OLD_CONFIG_PATH):
                with open(OLD_CONFIG_PATH) as f:
                    start = json.load(f)
            with open(CONFIG_PATH, "w") as f:
                json.dump(start, f, indent=2, ensure_ascii=False)
                f.write("\n")
        except (OSError, ValueError) as e:
            return DEFAULTS, "settings not written: %s" % e
    try:
        with open(CONFIG_PATH) as f:
            return merged(DEFAULTS, json.load(f)), None
    except (OSError, ValueError) as e:
        return DEFAULTS, "config.json: %s" % e


class Refused(Exception):
    pass


def get(url, headers=None):
    req = urllib.request.Request(url, headers=dict({"User-Agent": "Mozilla/5.0"}, **(headers or {})))
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            err = json.loads(body).get("error")
            why = err.get("message") if isinstance(err, dict) else err
        except ValueError:
            why = None
        raise Refused("%s: %s" % (e.code, why or e.reason))


def grouped(n, decimals):
    return "{:,.{}f}".format(n, decimals).replace("-", "−")


# ---- Markets ---------------------------------------------------------------

def quote(t):
    try:
        d = get("https://query1.finance.yahoo.com/v8/finance/chart/%s?range=1d&interval=15m"
                % urllib.parse.quote(t["symbol"], safe=""))
        r = d["chart"]["result"][0]
        m = r["meta"]
        price = m["regularMarketPrice"]
        before = m.get("chartPreviousClose") or m.get("previousClose") or price
        closes = [c for c in r["indicators"]["quote"][0].get("close", []) if c is not None]
        pct = (price - before) / before * 100 if before else 0.0
        return {
            "name": t.get("name") or t["symbol"],
            "price": grouped(price, 0 if price >= 1000 else 2),
            "change": ("+" if pct >= 0 else "−") + "%.2f%%" % abs(pct),
            "trend": closes,
            "before": before,
            "up": pct >= 0,
        }
    except Exception:
        return {"name": t.get("name") or t["symbol"], "price": "no data", "change": "", "trend": []}


def quotes(cfg):
    return [quote(t) for t in cfg["tickers"]]


# ---- Weather ---------------------------------------------------------------

def sky(code):
    for limit, word in ((0, "clear"), (2, "some cloud"), (3, "overcast"), (48, "fog"),
                        (57, "drizzle"), (67, "rain"), (77, "snow"), (82, "showers"),
                        (86, "snow showers")):
        if code <= limit:
            return word
    return "thunderstorm"


found_places = {}  # a setting (as JSON text) to the place it names


def place(setting):
    """A place's name and coordinates, or None when it cannot be found."""
    key = json.dumps(setting, sort_keys=True)
    if key in found_places:
        return found_places[key]
    p = None
    try:
        if setting == "here":
            return here()
        elif isinstance(setting, dict):
            p = setting
        else:
            d = get("https://geocoding-api.open-meteo.com/v1/search?count=1&name="
                    + urllib.parse.quote(str(setting)))
            r = (d.get("results") or [None])[0]
            if r:
                p = {"name": r["name"], "latitude": r["latitude"], "longitude": r["longitude"]}
    except Exception:
        p = None
    if p:
        found_places[key] = p
    return p


HERE_FILE = os.path.join(os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"),
                         "dreamer-sidebar", "here.json")
here_found = [0.0, None]  # when it was last asked, and what was found


def here():
    """Where this machine is, from its network address: asked again every
    half hour, since a laptop moves. When the lookup fails, the last place
    found stands, also across a restart; None only when none ever was."""
    if here_found[1] is None:
        try:
            with open(HERE_FILE) as f:
                kept = json.load(f)
            if isinstance(kept, dict) and {"name", "latitude", "longitude"} <= set(kept):
                here_found[1] = kept
        except (OSError, ValueError):
            pass
    if time.time() - here_found[0] < 1800 and here_found[1]:
        return here_found[1]
    here_found[0] = time.time()
    try:
        d = get("https://ipwho.is/?fields=success,city,latitude,longitude")
        if d.get("success") and d.get("city"):
            p = {"name": d["city"], "latitude": d["latitude"], "longitude": d["longitude"]}
            if p != here_found[1]:
                here_found[1] = p
                os.makedirs(os.path.dirname(HERE_FILE), exist_ok=True)
                with open(HERE_FILE + ".tmp", "w") as f:
                    json.dump(p, f)
                os.replace(HERE_FILE + ".tmp", HERE_FILE)
    except Exception:
        pass
    return here_found[1]


def weather(cfg):
    w = cfg["weather"]
    # Where this machine is comes first, always; a place listed again
    # below it is not shown twice.
    first = here()
    listed = [s for s in (w.get("places") or [])
              if not (first and isinstance(s, str) and s.strip().lower() == first["name"].lower())]
    settings = ["here"] + listed
    places = [(s, place(s)) for s in settings]
    found = [p for _, p in places if p]
    reports = []
    if found:
        d = get("https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s"
                "&current=temperature_2m,weather_code,wind_speed_10m,is_day"
                "&hourly=temperature_2m"
                "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max"
                "&forecast_days=1&timezone=auto"
                "&temperature_unit=%s"
                % (",".join(str(p["latitude"]) for p in found),
                   ",".join(str(p["longitude"]) for p in found),
                   "fahrenheit" if w.get("unit") == "fahrenheit" else "celsius"))
        reports = d if isinstance(d, list) else [d]
    rows = []
    for (setting, p), n in zip(places, _counted(places)):
        if not p:
            rows.append({"place": "here" if setting == "here" else str(setting), "sky": "", "now": "not found"})
            continue
        r = reports[n]
        rows.append({
            "place": p["name"],
            "sky": sky(r["current"]["weather_code"]),
            "night": not r["current"].get("is_day", 1),
            # The hour there, which is where "now" is among the hours.
            "hour": int((r["current"].get("time") or "T12")[11:13] or 12),
            "now": "%d°" % round(r["current"]["temperature_2m"]),
            "low": round(r["daily"]["temperature_2m_min"][0]),
            "high": round(r["daily"]["temperature_2m_max"][0]),
            "hours": (r.get("hourly") or {}).get("temperature_2m") or [],
            "rain": (r["daily"].get("precipitation_probability_max") or [None])[0],
            "wind": r["current"].get("wind_speed_10m"),
        })
    return rows


def _counted(places):
    """For each place, its index among the found ones."""
    n, out = 0, []
    for _, p in places:
        out.append(n)
        n += 1 if p else 0
    return out


# ---- Spend -----------------------------------------------------------------

def month_start():
    now = datetime.datetime.now(datetime.timezone.utc)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def anthropic_days(key):
    """This month's cost per UTC day, in dollars: [(ms, dollars)]."""
    days, page = [], None
    for _ in range(5):
        url = ("https://api.anthropic.com/v1/organizations/cost_report?bucket_width=1d&limit=31&starting_at="
               + urllib.parse.quote(month_start().strftime("%Y-%m-%dT%H:%M:%SZ")))
        if page:
            url += "&page=" + urllib.parse.quote(page)
        d = get(url, {"x-api-key": key, "anthropic-version": "2023-06-01"})
        for b in d.get("data") or []:
            at = datetime.datetime.strptime(b["starting_at"][:19], "%Y-%m-%dT%H:%M:%S")
            at = at.replace(tzinfo=datetime.timezone.utc)
            # Amounts are in cents, as text.
            cost = sum(float(r.get("amount") or 0) for r in b.get("results") or []) / 100
            days.append((int(at.timestamp() * 1000), cost))
        page = d.get("next_page")
        if not d.get("has_more") or not page:
            break
    return days


def openai_days(key):
    days, page = [], None
    for _ in range(5):
        url = ("https://api.openai.com/v1/organization/costs?bucket_width=1d&limit=31&start_time=%d"
               % int(month_start().timestamp()))
        if page:
            url += "&page=" + urllib.parse.quote(page)
        d = get(url, {"Authorization": "Bearer " + key})
        for b in d.get("data") or []:
            cost = sum(float((r.get("amount") or {}).get("value") or 0) for r in b.get("results") or [])
            days.append((int(b["start_time"]) * 1000, cost))
        page = d.get("next_page")
        if not d.get("has_more") or not page:
            break
    return days


def key_named(var):
    """The key in an environment variable, as the user's login shell has it.

    The Dreamer daemon's own environment is whatever it was started with,
    which may be older than the shell profile, or lack the variable. So the
    shell is asked first, and the daemon's environment is the fallback.
    """
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", var or ""):
        return ""
    try:
        shell = os.environ.get("SHELL") or "/bin/zsh"
        out = subprocess.run([shell, "-ilc", 'printf "\\001%s\\002" "${' + var + '}"'],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             timeout=15).stdout.decode("utf-8", "replace")
        found = re.search("\x01(.*?)\x02", out, re.S)
        if found and found.group(1):
            return found.group(1)
    except (OSError, subprocess.SubprocessError):
        pass
    return os.environ.get(var, "")


def paged(url, headers):
    """The buckets of a report, over its pages."""
    page = None
    for _ in range(5):
        d = get(url + ("&page=" + urllib.parse.quote(page) if page else ""), headers)
        for b in d.get("data") or []:
            yield b
        page = d.get("next_page")
        if not d.get("has_more") or not page:
            return


def tally(rows):
    """Usage rows (day in ms, model, tokens in, tokens out, requests or
    None) as this month's totals, per day and per model."""
    days, models = {}, {}
    out = {"input": 0, "output": 0, "requests": None}
    for at, model, tin, tout, requests in rows:
        out["input"] += tin
        out["output"] += tout
        if requests is not None:
            out["requests"] = (out["requests"] or 0) + requests
        days[at] = days.get(at, 0) + tin + tout
        models[model] = models.get(model, 0) + tin + tout
    out["days"] = sorted(days.items())
    out["models"] = sorted(models.items(), key=lambda m: -m[1])[:6]
    return out


def anthropic_usage(key):
    url = ("https://api.anthropic.com/v1/organizations/usage_report/messages?bucket_width=1d&limit=31"
           "&group_by[]=model&starting_at=" + urllib.parse.quote(month_start().strftime("%Y-%m-%dT%H:%M:%SZ")))
    rows = []
    for b in paged(url, {"x-api-key": key, "anthropic-version": "2023-06-01"}):
        at = datetime.datetime.strptime(b["starting_at"][:19], "%Y-%m-%dT%H:%M:%S")
        at = int(at.replace(tzinfo=datetime.timezone.utc).timestamp() * 1000)
        for r in b.get("results") or []:
            tin = ((r.get("uncached_input_tokens") or 0) + (r.get("cache_read_input_tokens") or 0)
                   + sum(v or 0 for v in (r.get("cache_creation") or {}).values()))
            rows.append((at, r.get("model") or "other", tin, r.get("output_tokens") or 0, None))
    return tally(rows)


def openai_usage(key):
    url = ("https://api.openai.com/v1/organization/usage/completions?bucket_width=1d&limit=31&group_by=model"
           "&start_time=%d" % int(month_start().timestamp()))
    rows = []
    for b in paged(url, {"Authorization": "Bearer " + key}):
        for r in b.get("results") or []:
            rows.append((int(b["start_time"]) * 1000, r.get("model") or "other", r.get("input_tokens") or 0,
                         r.get("output_tokens") or 0, r.get("num_model_requests") or 0))
    return tally(rows)


PROVIDERS = (("anthropic", "Anthropic", anthropic_days, anthropic_usage),
             ("openai", "OpenAI", openai_days, openai_usage))


def spend(cfg):
    out = []
    for pid, name, read, read_usage in PROVIDERS:
        s = cfg["spend"].get(pid) or {}
        if not s.get("show"):
            continue
        var = s.get("key_env") or ""
        key = key_named(var)
        row = {"id": pid, "name": name, "days": None, "why": None, "usage": None}
        if not key:
            row["why"] = "$%s is not set in your shell profile" % var
        else:
            try:
                row["days"] = read(key)
            except Refused as e:
                text = str(e)
                if "Admin API" in text:
                    row["why"] = "$%s is not an admin key" % var
                elif "api.usage.read" in text:
                    row["why"] = "$%s lacks the api.usage.read scope" % var
                else:
                    row["why"] = text[:120]
            except Exception as e:
                row["why"] = str(e)[:120]
            try:
                row["usage"] = read_usage(key)
            except Exception:
                pass  # the cost is still worth showing
        out.append(row)
    return out


# ---- The page --------------------------------------------------------------

# The desktop draws the app as a web page, which this program serves on the
# loopback address only. The port is also `web.url` in app.toml.
PORT = 47613
HERE = os.path.dirname(os.path.abspath(__file__))
shown = {"json": b"{}", "cfg": DEFAULTS}  # what the page reads, and the settings
SECTIONS = ("agents", "machine", "markets", "weather", "spend")


def save_config(given):
    """Write settings the page sent; returns what is wrong with them."""
    if not isinstance(given, dict):
        return "the settings are not an object"
    cfg = merged(DEFAULTS, given)
    if not isinstance(cfg["tickers"], list) or not all(
            isinstance(t, dict) and isinstance(t.get("symbol"), str) and t["symbol"] for t in cfg["tickers"]):
        return "each ticker needs a symbol"
    if not isinstance(cfg["sections"], list) or not all(x in SECTIONS for x in cfg["sections"]):
        return "sections are any of: " + ", ".join(SECTIONS)
    if not isinstance(cfg["weather"].get("places"), list):
        return "places is a list"
    try:
        with open(CONFIG_PATH + ".new", "w") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(CONFIG_PATH + ".new", CONFIG_PATH)
    except OSError as e:
        return str(e)
    return None


def publish(cfg, data, note):
    month = datetime.datetime.now(datetime.timezone.utc)
    today = int(month.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
    shown["cfg"] = cfg
    shown["json"] = json.dumps({
        "sections": [x for x in cfg.get("sections") or [] if x in SECTIONS],
        "collapsed": [x for x in cfg.get("collapsed") or [] if x in SECTIONS],
        "text_size": cfg.get("text_size"),
        "agents": data.get("agents"),
        "machine": data.get("machine"),
        "accounts": data.get("accounts"),
        "machine_error": data.get("machine_error"),
        "agents_error": data.get("agents_error"),
        "quotes": data.get("quotes"),
        "weather": data.get("weather"),
        "weather_error": data.get("weather_error"),
        "spend": data.get("spend"),
        "unit": "°F" if cfg["weather"].get("unit") == "fahrenheit" else "°C",
        "month": month.strftime("%B"),
        "today": today,
        "note": note,
    }).encode()


class Page(http.server.BaseHTTPRequestHandler):
    def ours(self):
        """Whether the request names this machine's loopback, on any port: the
        page may be reached from another machine through a forward, which
        listens on a port of its own. A page elsewhere that points a name of
        its own at 127.0.0.1 does not."""
        host = self.headers.get("Host") or ""
        name = host if host.endswith("]") else host.rsplit(":", 1)[0]
        return name.lower() in ("127.0.0.1", "localhost", "[::1]")

    def do_GET(self):
        if not self.ours():
            self.send_error(403)
            return
        path = self.path.split("?")[0]
        if path == "/data.json":
            body, kind = shown["json"], "application/json"
        elif path == "/config.json":
            body, kind = json.dumps(shown["cfg"]).encode(), "application/json"
        elif path in ("/", "/index.html"):
            with open(os.path.join(HERE, "web", "index.html"), "rb") as f:
                body, kind = f.read(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        # Only the app's own page may change the settings.
        ours = "http://127.0.0.1:%d" % PORT
        if (not self.ours() or self.path not in ("/config", "/collapse") or self.headers.get("Origin") != ours
                or self.headers.get("Content-Type", "").split(";")[0] != "application/json"):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length") or 0)
            given = json.loads(self.rfile.read(min(size, 1 << 20)) or b"null")
            if self.path == "/collapse":
                # Fold or unfold one part: the settings as they are, but for that.
                cfg = json.loads(json.dumps(shown["cfg"]))
                folded = [x for x in cfg.get("collapsed") or [] if x != given.get("name")]
                if given.get("collapsed") and given.get("name") in SECTIONS:
                    folded.append(given["name"])
                cfg["collapsed"] = folded
                given = cfg
            wrong = save_config(given)
        except (ValueError, AttributeError) as e:
            wrong = str(e)
        body = json.dumps({"ok": wrong is None, "error": wrong}).encode()
        self.send_response(200 if wrong is None else 400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # standard error is the app's failure line
        pass


def serve():
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()


# ---- The view --------------------------------------------------------------

def text(key, value):
    return {"key": key, "type": "text", "text": value}


def view(cfg, data, note):
    """The tree: one web page. What it shows is in `shown`."""
    publish(cfg, data, note)
    root = {"key": "page", "type": "web", "src": "http://127.0.0.1:%d/" % PORT}
    # No title or status line of the pane's own: the page has its own.
    return {"type": "view", "tree": {"title": "", "status": "", "root": root}}


DEMO = {
    "agents": {"now": 1796400000000, "approvals": [], "runs": [
        {"provider": "claude", "pane": 0, "cwd": "/home/me/project", "state": "working",
         "instrumentation": "hooks", "age_ms": 3600000, "cpu_permille": 300,
         "status": {"label": "Working", "tone": "working", "detail": "", "since": None}},
    ], "notifications": [
        {"id": 1, "time_unix_ms": 1796399900000, "harness": "claude", "pane": 0, "kind": "permission",
         "text": "May I run make?", "summary": "claude %0: May I run make?"},
    ]},
    "quotes": [
        {"name": "S&P 500", "price": "7,406", "change": "+0.06%", "trend": [3, 4, 4, 5, 4, 6, 7, 6, 8], "before": 5, "up": True},
        {"name": "Bitcoin", "price": "50,827", "change": "−3.67%", "trend": [9, 8, 8, 6, 7, 5, 4, 4, 3], "before": 8, "up": False},
    ],
    "weather": [
        {"place": "Belgrade", "sky": "overcast", "night": False, "now": "-3°", "low": -5, "high": -2,
         "hours": [-5, -5, -4, -4, -3, -2, -2, -3, -4], "rain": 10, "wind": 9},
        {"place": "San Francisco", "sky": "rain", "night": True, "now": "9°", "low": 8, "high": 14,
         "hours": [8, 8, 9, 11, 13, 14, 12, 10, 9], "rain": 80, "wind": 22},
    ],
    "spend": [
        {"id": "anthropic", "name": "Anthropic", "why": None, "usage": None,
         "days": [(1796083200000 + d * 86400000, c) for d, c in enumerate([41.2, 58.9, 12.4, 77.0])]},
        {"id": "openai", "name": "OpenAI", "days": None, "usage": None, "why": "$OPENAI_API_KEY lacks the api.usage.read scope"},
    ],
}


def main():
    hello = json.loads(sys.stdin.readline() or "{}")
    if hello.get("type") != "hello":
        sys.exit("expected hello first")
    send({"type": "hello", "protocol": 1, "name": "sidebar"})

    cfg, problem = read_config()
    def serve_when_free():
        # A copy of the app that is being replaced may still hold the port.
        while True:
            try:
                serve()
                return
            except OSError:
                time.sleep(0.5)

    threading.Thread(target=serve_when_free, daemon=True).start()
    if os.environ.get("SIDEBAR_DEMO"):
        # Sample data, for `dream app preview` and `dream app test`.
        send(view(DEFAULTS, DEMO, "sample data"))
        for line in sys.stdin:
            if '"quit"' in line:
                break
            if '"resync"' in line:
                send(last_view[0])
        return

    data = {}
    due = {"agents": 0.0, "accounts": 0.0, "machine": 0.0, "quotes": 0.0, "weather": 0.0, "spend": 0.0}
    readers = {"agents": agents, "accounts": accounts, "machine": machine, "quotes": quotes, "weather": weather, "spend": spend}
    wake = threading.Event()
    state = {"quit": False, "refresh": False}

    def listen():
        for line in sys.stdin:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get("type") == "quit":
                break
            if m.get("type") == "result":
                answered(m)
            if m.get("type") == "resync" and last_view[0]:
                send(last_view[0])
            ev = m.get("event") or {}
            if m.get("type") == "event" and ev.get("kind") == "key":
                if ev.get("key") == "q":
                    break
                if ev.get("key") == "r":
                    state["refresh"] = True
                    wake.set()
        state["quit"] = True
        wake.set()

    threading.Thread(target=listen, daemon=True).start()

    def note():
        at = time.strftime("%H:%M")
        return problem or ("Updated %s" % at)

    send(view(cfg, data, problem or "reading…"))
    seen = os.path.getmtime(CONFIG_PATH) if os.path.exists(CONFIG_PATH) else 0
    while not state["quit"]:
        # The settings file changed: read it, and fetch everything again.
        now_seen = os.path.getmtime(CONFIG_PATH) if os.path.exists(CONFIG_PATH) else 0
        if now_seen != seen or state["refresh"]:
            seen, state["refresh"] = now_seen, False
            cfg, problem = read_config()
            due = dict.fromkeys(due, 0.0)
        changed = False
        for part, read in readers.items():
            if time.time() < due[part]:
                continue
            try:
                data[part] = read(cfg)
                data.pop(part + "_error", None)
            except Exception as e:  # keep the last good value
                data[part + "_error"] = str(e)[:80]
            due[part] = time.time() + 60 * max(0.05, float(cfg["every_minutes"].get(part, 15)))
            changed = True
            send(view(cfg, data, note()))
        if not changed:
            wake.wait(1)
            wake.clear()


if __name__ == "__main__":
    main()
