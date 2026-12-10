#!/usr/bin/env python3
"""A currency desk for Dreamer: live rates in one pane, news in another.

The program speaks the app process protocol on its standard input and
output, and draws one web page that it serves itself on the loopback
address. Which page depends on how it is started:

  fx.py        the rate board, a chart of the selected pair, and the majors
  fx.py news   headlines and the economic calendar for the selected pair

Rates come from Yahoo Finance: a streaming connection for the ticks, and
a request every half minute for the day's figures. Headlines come from
public RSS feeds, the calendar from Forex Factory's weekly file. Only the
Python standard library is used.
"""

import base64
import datetime
import email.utils
import html
import http.server
import json
import os
import queue
import re
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

# One port a page: the rates on the first, the news on the second. The two
# apps (probablyrobot.fx and probablyrobot.fx-news) run this same program; whichever starts
# first serves both pages and reads the data, and the other waits its turn.
PORTS = {"rates": 47614, "news": 47615}
ORIGINS = {"http://127.0.0.1:%d" % p for p in PORTS.values()}
HERE = os.path.dirname(os.path.abspath(__file__))
# The pairs are settings: Dreamer names a folder for them that it versions
# with the rest of the configuration (DREAMER_APP_SETTINGS, from Dreamer
# 0.20). Before that, and outside Dreamer, they are where they always were.
OLD_CONFIG_PATH = os.path.expanduser("~/.config/dreamer-fx/config.json")
CONFIG_PATH = (os.path.join(os.environ["DREAMER_APP_SETTINGS"], "config.json")
               if os.environ.get("DREAMER_APP_SETTINGS") else OLD_CONFIG_PATH)
# Which pair is selected changes with every click: this machine's, not a setting.
STATE_PATH = os.path.expanduser("~/.local/state/dreamer-fx/selected")

DEFAULTS = {
    "selected": "EURUSD",
    "groups": [
        {"name": "Majors", "pairs": ["EURUSD", "USDJPY", "GBPUSD", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD"]},
        {"name": "Crosses", "pairs": ["EURGBP", "EURJPY", "GBPJPY", "EURCHF", "AUDJPY", "AUDNZD"]},
        {"name": "Europe", "pairs": ["EURRSD", "USDRSD", "USDPLN", "USDHUF", "USDCZK", "USDSEK", "USDNOK", "USDTRY"]},
        {"name": "Asia and Americas", "pairs": ["USDCNH", "USDSGD", "USDINR", "USDKRW", "USDMXN", "USDBRL", "USDZAR"]},
    ],
}

MAJORS = ["EURUSD", "USDJPY", "GBPUSD", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD"]
# What a currency desk watches beside the rates.
BENCH = [("DXY", "Dollar index", "DX-Y.NYB"), ("GOLD", "Gold", "GC=F"),
         ("US10Y", "US 10-year", "^TNX"), ("BRENT", "Brent", "BZ=F")]
BENCH_SYMBOL = {key: sym for key, _, sym in BENCH}

lock = threading.RLock()
config = {}
quotes = {}       # a pair or benchmark key to its figures
extra = set()     # pairs followed for the selection only, not on the board
news = {"items": [], "calendar": [], "feeds": {}, "calendar_error": None}
status = {"stream": "connecting", "last_tick": 0, "polled": 0, "error": None}


# ---- Settings ---------------------------------------------------------------

def clean_config(raw):
    groups = []
    seen = set()
    for g in (raw.get("groups") or []):
        name = str(g.get("name") or "").strip()[:40]
        pairs = []
        for p in (g.get("pairs") or []):
            p = str(p).upper().replace("/", "")
            if re.fullmatch(r"[A-Z]{6}", p) and p not in seen:
                seen.add(p)
                pairs.append(p)
        if name:
            groups.append({"name": name, "pairs": pairs})
    selected = str(raw.get("selected") or "").upper()
    if not re.fullmatch(r"[A-Z]{6}", selected):
        selected = groups[0]["pairs"][0] if groups and groups[0]["pairs"] else "EURUSD"
    return {"selected": selected, "groups": groups or json.loads(json.dumps(DEFAULTS["groups"]))}


def read_config():
    # Settings kept where they were before Dreamer named a folder move there once.
    path = CONFIG_PATH if os.path.exists(CONFIG_PATH) else OLD_CONFIG_PATH
    try:
        with open(path) as f:
            raw = json.load(f)
        try:
            with open(STATE_PATH) as f:
                raw["selected"] = f.read().strip() or raw.get("selected")
        except OSError:
            pass
        cfg = clean_config(raw)
        if path != CONFIG_PATH:
            write_config(cfg)
        return cfg
    except FileNotFoundError:
        cfg = clean_config(DEFAULTS)
        write_config(cfg)
        return cfg
    except (ValueError, OSError, AttributeError, TypeError):
        return clean_config(DEFAULTS)


def write_file(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path) as f:
            if f.read() == text:
                return
    except OSError:
        pass
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def write_config(cfg):
    # The groups are the settings; the selection is kept apart, so choosing
    # a pair does not change a file the environment versions.
    write_file(CONFIG_PATH, json.dumps({"groups": cfg["groups"]}, indent=2) + "\n")
    write_file(STATE_PATH, cfg["selected"] + "\n")


def board_pairs():
    return [p for g in config.get("groups", []) for p in g["pairs"]]


def symbol(key):
    return BENCH_SYMBOL.get(key) or key + "=X"


def followed():
    """Every key whose rate is kept: the board, the majors, the selection."""
    with lock:
        keys = list(dict.fromkeys(board_pairs() + MAJORS + sorted(extra) + [config.get("selected", "EURUSD")]))
    return keys + [k for k, _, _ in BENCH]


# ---- The pages' live channel -------------------------------------------------

listeners = set()


def broadcast(message):
    line = json.dumps(message, separators=(",", ":"))
    with lock:
        for q in list(listeners):
            try:
                q.put_nowait(line)
            except queue.Full:
                listeners.discard(q)


# ---- Rates -------------------------------------------------------------------

def get(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def tidy(x):
    return float("%.7g" % x) if x is not None else None


def thin(values, limit=72):
    values = [v for v in values if v is not None]
    if len(values) <= limit:
        return [tidy(v) for v in values]
    step = len(values) / float(limit)
    out = [values[int(i * step)] for i in range(limit)]
    out[-1] = values[-1]
    return [tidy(v) for v in out]


def poll_once():
    keys = followed()
    by_symbol = {symbol(k): k for k in keys}
    symbols = list(by_symbol)
    for i in range(0, len(symbols), 10):
        part = ",".join(urllib.parse.quote(s) for s in symbols[i:i + 10])
        data = json.loads(get("https://query1.finance.yahoo.com/v7/finance/spark?symbols=%s&range=1d&interval=5m" % part))
        for row in (data.get("spark") or {}).get("result") or []:
            key = by_symbol.get(row.get("symbol"))
            resp = (row.get("response") or [{}])[0]
            meta = resp.get("meta") or {}
            price = meta.get("regularMarketPrice")
            if key is None or price is None:
                continue
            closes = ((resp.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
            at = int(meta.get("regularMarketTime") or 0) * 1000
            with lock:
                q = quotes.setdefault(key, {})
                q["prev"] = meta.get("previousClose") or meta.get("chartPreviousClose")
                q["sp"] = thin(closes)
                q["w52"] = [meta.get("fiftyTwoWeekLow"), meta.get("fiftyTwoWeekHigh")]
                # The stream is ahead of this answer whenever it has ticked.
                if at >= q.get("ts", 0) and time.time() - q.get("ticked", 0) > 90:
                    # This answer is rounded; a tick that rounds to it is the finer figure.
                    near = 0.6 * 10 ** -int(meta.get("priceHint") or 4)
                    if q.get("p") is None or abs(price - q["p"]) > near:
                        q["p"] = tidy(price)
                    q["ts"] = at
                hi, lo = meta.get("regularMarketDayHigh"), meta.get("regularMarketDayLow")
                q["hi"] = max(x for x in (hi, q["p"]) if x is not None)
                q["lo"] = min(x for x in (lo, q["p"]) if x is not None)
    status["polled"] = int(time.time() * 1000)
    broadcast({"t": "quotes"})


def poll():
    while True:
        try:
            poll_once()
            status["error"] = None
        except Exception as e:  # keep what is shown; say why it is old
            status["error"] = "Rates: %s" % str(e)[:80]
        wake_poll.wait(30)
        wake_poll.clear()


wake_poll = threading.Event()


def on_tick(sym, price, at):
    key = SYMBOL_KEY.get(sym) or (sym[:-2] if sym.endswith("=X") else None)
    if key is None or not price:
        return
    price = tidy(price)
    with lock:
        q = quotes.setdefault(key, {})
        if at < q.get("ts", 0):
            return
        q["p"], q["ts"], q["ticked"] = price, at, time.time()
        if q.get("hi") is not None:
            q["hi"] = max(q["hi"], price)
        if q.get("lo") is not None:
            q["lo"] = min(q["lo"], price)
    status["last_tick"] = int(time.time() * 1000)
    broadcast({"t": "tick", "s": key, "p": price, "ts": at})


SYMBOL_KEY = {sym: key for key, _, sym in BENCH}


def varint(b, i):
    v = s = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return v, i


def decode_tick(b):
    """Yahoo's PricingData message: the id (1), price (2), and time (3)."""
    i, out = 0, {}
    while i < len(b):
        k, i = varint(b, i)
        field, wire = k >> 3, k & 7
        if wire == 0:
            out[field], i = varint(b, i)
        elif wire == 5:
            out[field] = struct.unpack("<f", b[i:i + 4])[0]
            i += 4
        elif wire == 1:
            i += 8
        elif wire == 2:
            n, i = varint(b, i)
            out[field] = b[i:i + n]
            i += n
        else:
            break
    at = out.get(3, 0)
    at = (at >> 1) ^ -(at & 1)  # zigzag
    return out.get(1, b"").decode("ascii", "replace"), out.get(2), at


def stream_once():
    host = "streamer.finance.yahoo.com"
    raw = socket.create_connection((host, 443), timeout=15)
    s = ssl.create_default_context().wrap_socket(raw, server_hostname=host)
    try:
        key = base64.b64encode(os.urandom(16)).decode()
        s.sendall(("GET /?version=2 HTTP/1.1\r\nHost: %s\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                   "Sec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\nOrigin: https://finance.yahoo.com\r\n"
                   "User-Agent: Mozilla/5.0\r\n\r\n" % (host, key)).encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            more = s.recv(4096)
            if not more:
                raise OSError("closed while connecting")
            buf += more
        head, buf = buf.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise OSError("refused: %s" % head.split(b"\r\n", 1)[0].decode("latin1")[:60])

        def frame(opcode, payload):
            mask = os.urandom(4)
            n = len(payload)
            size = bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack(">H", n) \
                if n < 65536 else bytes([0x80 | 127]) + struct.pack(">Q", n)
            s.sendall(bytes([0x80 | opcode]) + size + mask + bytes(c ^ mask[i % 4] for i, c in enumerate(payload)))

        subscribed = set()
        s.settimeout(5)
        quiet_since = time.time()
        text = b""
        while True:
            want = {symbol(k) for k in followed()} - subscribed
            if want:
                frame(1, json.dumps({"subscribe": sorted(want)}).encode())
                subscribed |= want
            try:
                more = s.recv(65536)
                if not more:
                    raise OSError("closed")
                buf += more
            except socket.timeout:
                if time.time() - quiet_since > 180:
                    raise OSError("silent")
                continue
            while True:  # every whole frame in the buffer
                if len(buf) < 2:
                    break
                n, at = buf[1] & 0x7F, 2
                if n == 126:
                    if len(buf) < 4:
                        break
                    n, at = struct.unpack(">H", buf[2:4])[0], 4
                elif n == 127:
                    if len(buf) < 10:
                        break
                    n, at = struct.unpack(">Q", buf[2:10])[0], 10
                if len(buf) < at + n:
                    break
                fin, opcode, payload = buf[0] & 0x80, buf[0] & 0x0F, buf[at:at + n]
                buf = buf[at + n:]
                if opcode == 9:
                    frame(10, payload)
                elif opcode == 8:
                    raise OSError("closed by the server")
                elif opcode in (0, 1):
                    text += payload
                    if fin:
                        message, text = text, b""
                        try:
                            m = json.loads(message)
                            if m.get("type") == "pricing":
                                on_tick(*decode_tick(base64.b64decode(m["message"])))
                                quiet_since = time.time()
                                status["stream"] = "live"
                        except (ValueError, KeyError, IndexError, struct.error):
                            pass
    finally:
        try:
            s.close()
        except OSError:
            pass


def stream():
    while True:
        try:
            stream_once()
        except Exception:
            pass
        status["stream"] = "reconnecting"
        time.sleep(4)


CHART = {"1d": ("1d", "5m"), "5d": ("5d", "30m"), "1m": ("1mo", "1d"), "3m": ("3mo", "1d"),
         "1y": ("1y", "1d"), "5y": ("5y", "1wk")}
chart_cache = {}


def chart(key, span):
    rng, step = CHART.get(span, CHART["1d"])
    now = time.time()
    hit = chart_cache.get((key, span))
    if hit and now - hit[0] < (45 if span == "1d" else 900):
        return hit[1]
    data = json.loads(get("https://query1.finance.yahoo.com/v8/finance/chart/%s?range=%s&interval=%s"
                          % (urllib.parse.quote(symbol(key)), rng, step)))
    res = ((data.get("chart") or {}).get("result") or [None])[0]
    if not res:
        raise ValueError("no chart for %s" % key)
    stamps = res.get("timestamp") or []
    closes = ((res.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
    points = [[t * 1000, tidy(c)] for t, c in zip(stamps, closes) if c is not None]
    meta = res.get("meta") or {}
    out = {"pair": key, "span": span, "points": points,
           "prev": meta.get("chartPreviousClose") if span == "1d" else None}
    chart_cache[(key, span)] = (now, out)
    return out


def known_pair(pair):
    """Whether Yahoo quotes the pair."""
    try:
        data = json.loads(get("https://query1.finance.yahoo.com/v7/finance/spark?symbols=%s=X&range=1d&interval=5m" % pair))
        row = ((data.get("spark") or {}).get("result") or [{}])[0]
        return ((row.get("response") or [{}])[0].get("meta") or {}).get("regularMarketPrice") is not None
    except Exception:
        return False


# ---- News ---------------------------------------------------------------------

# Each feed: its name, its address, and how often it is read, in seconds.
FEEDS = [
    ("FXStreet", "https://www.fxstreet.com/rss/news", 60),
    ("Investing.com", "https://www.investing.com/rss/news_1.rss", 60),
    ("ActionForex", "https://www.actionforex.com/feed/", 60),
    ("MarketPulse", "https://www.marketpulse.com/feed/", 60),
    ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_all.xml", 120),
]

# Words that put a headline under a currency. Codes match as written,
# words in any case.
WORDS = {
    "USD": r"dollar|greenback|fed|fomc|federal reserve|powell|treasur(?:y|ies)|nonfarm|payrolls|us cpi|u\.s\.|dxy|wall street",
    "EUR": r"euro|ecb|lagarde|eurozone|euro area|german[y]?|bund|france|french|italy|italian",
    "GBP": r"pound|sterling|boe|bank of england|bailey|uk|britain|british|gilts?|cable",
    "JPY": r"yen|boj|bank of japan|ueda|japan(?:ese)?|tokyo",
    "CHF": r"franc|snb|swiss|switzerland",
    "AUD": r"aussie|rba|australia[n]?",
    "NZD": r"kiwi|rbnz|new zealand",
    "CAD": r"loonie|boc|bank of canada|canad(?:a|ian)",
    "CNH": r"yuan|renminbi|pboc|china|chinese|cny",
    "MXN": r"peso|banxico|mexic(?:o|an)",
    "TRY": r"lira|turk(?:ey|ish)|cbrt",
    "INR": r"rupee|rbi|india[n]?",
    "ZAR": r"rand|south africa[n]?|sarb",
    "BRL": r"real|brazil(?:ian)?|copom",
    "SEK": r"krona|riksbank|swed(?:en|ish)",
    "NOK": r"krone|norges|norw(?:ay|egian)",
    "PLN": r"zloty|poland|polish|nbp",
    "HUF": r"forint|hungar(?:y|ian)",
    "CZK": r"koruna|czech",
    "RSD": r"dinar|serbia[n]?",
    "KRW": r"won|korea[n]?",
    "SGD": r"singapore|mas",
    "XAU": r"gold|bullion",
}
WORD_RE = {c: re.compile(r"\b(?:%s)\b" % w, re.I) for c, w in WORDS.items()}
CODES = set(WORDS) | {"CNY", "HKD"}
PAIR_RE = re.compile(r"\b([A-Z]{3})/?([A-Z]{3})\b")
CODE_RE = re.compile(r"\b([A-Z]{3})\b")


def tags_of(text):
    found = []
    for a, b in PAIR_RE.findall(text):
        if a in CODES and b in CODES:
            found += [a, b]
    found += [c for c in CODE_RE.findall(text) if c in CODES]
    found += [c for c, rx in WORD_RE.items() if rx.search(text)]
    out = []
    for c in found:
        c = "CNH" if c == "CNY" else c
        if c not in out:
            out.append(c)
    return out[:6]


def plain(markup, limit=420):
    text = re.sub(r"<[^>]+>", " ", markup or "")
    text = re.sub(r"\s+", " ", html.unescape(text)).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def stamp(text):
    """A feed's date, in milliseconds; now when it cannot be read."""
    text = text.strip()
    try:
        return int(email.utils.parsedate_to_datetime(text).timestamp() * 1000)
    except (TypeError, ValueError):
        pass
    try:  # Investing.com writes a bare date and time, in GMT
        when = datetime.datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=datetime.timezone.utc)
        return int(when.timestamp() * 1000)
    except ValueError:
        return int(time.time() * 1000)


def read_feed(source, url):
    body = get(url, timeout=20).lstrip(b"\xef\xbb\xbf")
    # A feed has no use for a document type; one that declares entities is refused.
    if b"<!DOCTYPE" in body or b"<!ENTITY" in body:
        raise ValueError("the feed declares a document type")
    root = ET.fromstring(body)
    items = []
    for it in root.iter("item"):
        title = plain(it.findtext("title") or "", 240)
        link = (it.findtext("link") or "").strip()
        if not title or not web_link(link):
            continue
        at = stamp(it.findtext("pubDate") or "")
        summary = plain(it.findtext("description") or "")
        tags = tags_of(title) or tags_of(summary[:200])
        if source == "Federal Reserve" and "USD" not in tags:
            tags.insert(0, "USD")
        items.append({"id": link, "title": title, "link": link, "ts": min(at, int(time.time() * 1000)),
                      "source": source, "summary": "" if summary == title else summary, "tags": tags})
    return items


def web_link(link):
    """Whether `link` is a plain web address, the only kind handed to the browser."""
    try:
        url = urllib.parse.urlsplit(link)
    except ValueError:
        return False
    return url.scheme in ("http", "https") and bool(url.hostname) and not link.startswith("-")


IMPACTS = ("High", "Medium", "Low", "Holiday")


def read_calendar():
    rows = json.loads(get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", timeout=20))
    out = []
    for r in rows:
        try:
            at = int(datetime.datetime.fromisoformat(r["date"]).timestamp() * 1000)
        except (KeyError, ValueError, TypeError):
            continue
        cur = "CNH" if r.get("country") == "CNY" else str(r.get("country") or "")
        # The page shows these as they are: only a currency code and a known impact pass.
        if not re.fullmatch(r"[A-Z]{3}", cur):
            continue
        impact = r.get("impact") if r.get("impact") in IMPACTS else "Low"
        out.append({"ts": at, "title": str(r.get("title") or ""), "cur": cur,
                    "impact": impact, "forecast": str(r.get("forecast") or ""),
                    "previous": str(r.get("previous") or "")})
    out.sort(key=lambda e: e["ts"])
    return out


def follow_news():
    due = {name: 0.0 for name, _, _ in FEEDS}
    calendar_due = 0.0
    while True:
        now = time.time()
        fresh, checked = 0, False
        for name, url, every in FEEDS:
            if now < due[name]:
                continue
            due[name] = now + every
            checked = True
            try:
                items = read_feed(name, url)
                with lock:
                    have = {i["id"] for i in news["items"]}
                    new = [i for i in items if i["id"] not in have]
                    news["items"] = sorted(news["items"] + new, key=lambda i: -i["ts"])[:300]
                    news["feeds"][name] = {"ok": True, "at": int(now * 1000)}
                fresh += len(new)
            except Exception as e:
                with lock:
                    news["feeds"][name] = {"ok": False, "at": int(now * 1000), "why": str(e)[:80]}
        if now >= calendar_due:
            try:
                rows = read_calendar()
                with lock:
                    news["calendar"], news["calendar_error"] = rows, None
                calendar_due = now + 1800
                fresh += 1
            except Exception as e:
                with lock:
                    news["calendar_error"] = str(e)[:80]
                calendar_due = now + 300
        # Tell the pages after every round, so they show when it was read.
        if fresh or checked:
            broadcast({"t": "news"})
        time.sleep(10)


# ---- The pages ----------------------------------------------------------------

PAGES = {"/": ("index.html", "text/html; charset=utf-8"), "/news": ("news.html", "text/html; charset=utf-8"),
         "/base.css": ("base.css", "text/css; charset=utf-8"), "/base.js": ("base.js", "text/javascript; charset=utf-8")}


def state():
    with lock:
        keys = followed()
        return {"now": int(time.time() * 1000), "selected": config["selected"], "groups": config["groups"],
                "majors": MAJORS, "bench": [{"key": k, "name": n} for k, n, _ in BENCH],
                "quotes": {k: quotes[k] for k in keys if k in quotes and quotes[k].get("p") is not None},
                "status": dict(status)}


def select(pair):
    with lock:
        if pair not in board_pairs() and pair not in MAJORS:
            extra.clear()
            extra.add(pair)
        config["selected"] = pair
        write_config(config)
    broadcast({"t": "select", "pair": pair})
    if pair not in quotes:
        wake_poll.set()


def change_pairs(body):
    op, pair = body.get("op"), str(body.get("pair") or "").upper().replace("/", "").replace(" ", "")
    if not re.fullmatch(r"[A-Z]{6}", pair):
        return "A pair is two currency codes, such as EURNOK"
    with lock:
        if op == "remove":
            for g in config["groups"]:
                g["pairs"] = [p for p in g["pairs"] if p != pair]
        elif op == "add":
            if pair in board_pairs():
                return "%s/%s is already on the board" % (pair[:3], pair[3:])
        else:
            return "Unknown change"
    if op == "add":
        if not known_pair(pair):
            return "No rate found for %s/%s" % (pair[:3], pair[3:])
        with lock:
            name = str(body.get("group") or "")
            group = next((g for g in config["groups"] if g["name"] == name), config["groups"][-1])
            group["pairs"].append(pair)
    with lock:
        write_config(config)
    wake_poll.set()
    broadcast({"t": "config"})
    return None


class Page(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def answer(self, code, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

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
            return self.answer(403, {"error": "refused"})
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query)
        if url.path in PAGES:
            name, kind = PAGES[url.path]
            if url.path == "/" and self.server.server_address[1] == PORTS["news"]:
                name = "news.html"
            with open(os.path.join(HERE, "web", name), "rb") as f:
                return self.answer(200, f.read(), kind)
        if url.path == "/state.json":
            return self.answer(200, state())
        if url.path == "/news.json":
            with lock:
                return self.answer(200, {"now": int(time.time() * 1000), "selected": config["selected"],
                                         "items": news["items"], "calendar": news["calendar"],
                                         "feeds": news["feeds"], "calendar_error": news["calendar_error"]})
        if url.path == "/chart.json":
            pair = (query.get("pair") or [""])[0].upper()
            if not (re.fullmatch(r"[A-Z]{6}", pair) or pair in BENCH_SYMBOL):
                return self.answer(400, {"error": "no such pair"})
            try:
                return self.answer(200, chart(pair, (query.get("span") or ["1d"])[0]))
            except Exception as e:
                return self.answer(502, {"error": str(e)[:120]})
        if url.path == "/events":
            return self.events()
        self.answer(404, {"error": "not found"})

    def events(self):
        q = queue.Queue(maxsize=2000)
        with lock:
            listeners.add(q)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"retry: 1500\n\n")
            self.wfile.flush()
            while q in listeners:
                try:
                    line = q.get(timeout=10)
                    self.wfile.write(b"data: " + line.encode() + b"\n\n")
                except queue.Empty:
                    self.wfile.write(b": still here\n\n")
                self.wfile.flush()
        except OSError:
            pass
        finally:
            with lock:
                listeners.discard(q)
            self.close_connection = True

    def do_POST(self):
        # Only the app's own pages may change anything.
        if (not self.ours() or self.headers.get("Origin") not in ORIGINS
                or "json" not in (self.headers.get("Content-Type") or "")):
            return self.answer(403, {"error": "refused"})
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 65536)) or b"{}")
        except ValueError:
            return self.answer(400, {"error": "not JSON"})
        if self.path == "/select":
            pair = str(body.get("pair") or "").upper()
            if not re.fullmatch(r"[A-Z]{6}", pair) or pair[:3] == pair[3:]:
                return self.answer(400, {"error": "no such pair"})
            select(pair)
            return self.answer(200, {"ok": True})
        if self.path == "/pairs":
            why = change_pairs(body)
            return self.answer(400 if why else 200, {"error": why} if why else {"ok": True})
        if self.path == "/open":
            link = str(body.get("link") or "")
            with lock:
                known = any(i["link"] == link for i in news["items"])
            if not known or not web_link(link):
                return self.answer(400, {"error": "not a headline's link"})
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", link],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return self.answer(200, {"ok": True})
        self.answer(404, {"error": "not found"})


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve_when_free():
    # A copy of the app that is being replaced, or the other app, may hold
    # the ports. The data is read only by the copy that serves.
    while True:
        servers = []
        try:
            for port in PORTS.values():
                servers.append(Server(("127.0.0.1", port), Page))
            break
        except OSError:
            for srv in servers:
                srv.server_close()
            time.sleep(0.5)
    for work in [srv.serve_forever for srv in servers] + [poll, stream, follow_news]:
        threading.Thread(target=work, daemon=True).start()


# ---- The app process protocol --------------------------------------------------

out_lock = threading.Lock()


def send(message):
    with out_lock:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()


def view(page):
    src = "http://127.0.0.1:%d/" % PORTS[page]
    return {"type": "view", "tree": {"title": "", "status": "", "root": {"key": page, "type": "web", "src": src}}}


def main():
    page = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in PORTS else "rates"
    hello = json.loads(sys.stdin.readline() or "{}")
    if hello.get("type") != "hello":
        sys.exit("expected hello first")
    send({"type": "hello", "protocol": 1, "name": "fx"})
    config.update(read_config())
    send(view(page))
    threading.Thread(target=serve_when_free, daemon=True).start()
    for line in sys.stdin:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("type") == "quit":
            break
        if m.get("type") == "resync":
            send(view(page))


if __name__ == "__main__":
    main()
