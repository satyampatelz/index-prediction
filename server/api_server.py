#!/usr/bin/env python3
"""Own-server API for Index Prediction (stdlib only, no dependencies).

Runs on 127.0.0.1:18093 behind Caddy. Caddy decides what is public:

  Public (no auth):
    GET /api/nifty   Yahoo ^NSEI 5m/1d chart JSON, 10s in-memory cache,
                     query1 -> query2 fallback, stale cache on error.
    GET /api/daily   Latest daily prediction + recent checked history
                     from data/daily_predictions.json.
    GET /api/health  Server time, last intraday poll, last recorder
                     run, daily file date, paper log row count.

    GET /api/signal  Latest intraday signal parsed from
                     data/intraday.log + last 10 paper log rows.
                     Public by the owner's choice: the dashboard
                     shows the signal and he notes it himself.
    GET /api/robot   Paper-trading robot state (IDLE / IN_TRADE
                     HOLD, entry/target/stoploss/minutes left),
                     last 10 completed robot trades + summary.
                     Public, same reason as /api/signal.

Paper only. No broker, no orders, no invented prices or signals:
when data is missing, the reply says so.
"""

import csv
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
PORT = 18093
CACHE_TTL_SECONDS = 10

YAHOO_HOSTS = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]


def yahoo_url(host):
    # %5E is the URL-encoded ^ in ^NSEI. Sending a raw ^ makes Yahoo
    # answer "symbol may be delisted", so always quote the symbol.
    symbol = urllib.parse.quote("^NSEI", safe="")
    return (f"https://{host}/v8/finance/chart/{symbol}"
            "?interval=5m&range=1d&includePrePost=false")


def fetch_yahoo(host):
    """One Yahoo fetch. Raises unless the reply has a real price."""
    req = urllib.request.Request(
        yahoo_url(host),
        headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=8) as resp:
        body = resp.read()
    data = json.loads(body)
    result = data["chart"]["result"][0]
    price = result["meta"]["regularMarketPrice"]
    if (price is None or not isinstance(price, (int, float))
            or price != price or price <= 0):  # None/NaN/0/negative reject
        raise ValueError("Yahoo reply has no valid regularMarketPrice")
    return body


class YahooCache:
    """10-second cache with host fallback and stale-on-error.

    fetch_fn(host) -> bytes and clock() -> float are injectable so
    tests can run without network or real waiting.
    """

    def __init__(self, fetch_fn=fetch_yahoo, clock=time.monotonic,
                 ttl=CACHE_TTL_SECONDS):
        self.fetch_fn = fetch_fn
        self.clock = clock
        self.ttl = ttl
        self._body = None
        self._fetched_at = None
        self._lock = threading.Lock()

    def get(self):
        """Return (body_bytes, status) where status is one of
        'fresh' (just fetched), 'cache' (within TTL), 'stale'
        (upstream failed, serving old copy). Raises if upstream
        fails and there is no cached copy at all."""
        with self._lock:
            now = self.clock()
            if (self._body is not None and self._fetched_at is not None
                    and now - self._fetched_at < self.ttl):
                return self._body, "cache"
            last_error = None
            for host in YAHOO_HOSTS:
                try:
                    body = self.fetch_fn(host)
                except Exception as exc:  # try next host, then stale
                    last_error = exc
                    continue
                self._body = body
                self._fetched_at = self.clock()
                return body, "fresh"
            if self._body is not None:
                return self._body, "stale"
            raise last_error or RuntimeError("Yahoo fetch failed")


CACHE = YahooCache()


def now_ist():
    return datetime.now(IST)


def iso_ist(ts):
    return datetime.fromtimestamp(ts, IST).isoformat(timespec="seconds")


def read_tail(path, max_bytes=262144):
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


POLL_RE = re.compile(
    r"^--- (?:(\d{4}-\d{2}-\d{2}) )?(\d{2}:\d{2}:\d{2}) IST poll ---$", re.M)


def last_poll_time(log_text):
    matches = POLL_RE.findall(log_text or "")
    return matches[-1][1] if matches else None


def parse_signal_log(log_text):
    """Latest NIFTY signal from intraday.log text.

    The live loop prints blocks like:
        --- 13:35:45 IST poll ---
        NIFTY: LO (upar) - CALL lo: 25350 CE
          Entry: 25334.90 (13:30 par)
          Target: 25378.90 (+44 points direction me)
          Stoploss: 25312.90 (22 points ulta gaya to band)
          Exit by: 15:30 ...
          Chance: 65% (upar jaane ka model andaaz, ...)
          Kyun: ...
        SENSEX: MAT LO
        ...
    MAT LO / RUKO blocks have fewer lines; missing fields stay None
    instead of being invented.
    """
    text = log_text or ""
    polls = list(POLL_RE.finditer(text))
    if not polls:
        return {"available": False,
                "reason": "intraday.log me abhi koi poll nahi mila"}
    last = polls[-1]
    block = text[last.end():]
    # NIFTY section ends where the next index section starts.
    nifty = re.search(r"^NIFTY:.*?(?=^SENSEX:|^BANKNIFTY:|\Z)",
                      block, re.M | re.S)
    if not nifty:
        return {"available": False, "poll_date": last.group(1),
                "poll_time": last.group(2),
                "reason": "last poll me NIFTY signal nahi mila"}
    section = nifty.group(0).strip()
    lines = [ln.rstrip() for ln in section.splitlines() if ln.strip()]

    def grab(pattern, cast=float):
        m = re.search(pattern, section)
        if not m:
            return None
        try:
            return cast(m.group(1).replace(",", ""))
        except (ValueError, AttributeError):
            return m.group(1)

    head = lines[0] if lines else ""
    decision = None
    for word in ("MAT LO", "RUKO", "LO"):
        if re.search(rf"^NIFTY: {word}\b", head):
            decision = word
            break
    direction = None
    m = re.search(r"^NIFTY: LO \((upar|neeche)\)", head)
    if m:
        direction = m.group(1)
    else:
        m = re.search(r"Chance: [\d.]+% \((upar|neeche) jaane", section)
        if m:
            direction = m.group(1)
    option = None
    m = re.search(r"- ((?:CALL|PUT) lo: \d+ (?:CE|PE))", head)
    if m:
        option = m.group(1)

    entry = grab(r"Entry: ([\d,]+\.\d+)")
    if entry is None:
        entry = grab(r"Entry price \(last close\): ([\d,]+\.\d+)")
    if entry is None:
        entry = grab(r"purana close: ([\d,]+\.\d+)")
    entry_time = grab(r"Entry: [\d,]+\.\d+ \((\d{2}:\d{2}) par\)", str)
    if entry_time is None:
        entry_time = grab(r"entry time: \d{4}-\d{2}-\d{2} (\d{2}:\d{2})", str)

    reason = None
    m = re.search(r"^\s*Kyun: (.+)$", section, re.M)
    if m:
        reason = m.group(1).strip()

    poll_date, poll_time = last.group(1), last.group(2)
    return {
        "available": True,
        "poll_date": poll_date,
        "poll_time": poll_time,
        "poll_datetime": (f"{poll_date}T{poll_time}+05:30"
                          if poll_date else None),
        "decision": decision,
        "direction": direction,
        "option": option,
        "entry": entry,
        "entry_time": entry_time,
        "target": grab(r"Target: ([\d,]+\.\d+)"),
        "stoploss": grab(r"Stoploss: ([\d,]+\.\d+)"),
        "exit_by": grab(r"Exit by: (\d{2}:\d{2})", str),
        "chance_pct": grab(r"Chance: ([\d.]+)%"),
        "reason": reason,
        "stale": bool(decision == "RUKO" and reason
                      and "purana" in reason),
        "raw_lines": lines,
    }


def paper_log_rows(data_dir=DATA, limit=10):
    path = os.path.join(data_dir, "paper_signals.csv")
    try:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return []
    return rows[-limit:] if limit else rows


def paper_log_count(data_dir=DATA):
    path = os.path.join(data_dir, "paper_signals.csv")
    try:
        with open(path, newline="") as f:
            return max(0, sum(1 for _ in f) - 1)  # minus header
    except OSError:
        return 0


def daily_payload(data_dir=DATA):
    path = os.path.join(data_dir, "daily_predictions.json")
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {"available": False}
    if not isinstance(data, dict) or not data.get("indices"):
        return {"available": False}
    data.setdefault("available", True)
    return data


def health_payload(data_dir=DATA):
    log_path = os.path.join(data_dir, "intraday.log")
    log_text = read_tail(log_path)
    recorder = None
    recorded_dir = os.path.join(data_dir, "recorded")
    try:
        summaries = []
        for day in os.listdir(recorded_dir):
            p = os.path.join(recorded_dir, day, "run_summary.json")
            if os.path.isfile(p):
                summaries.append((os.path.getmtime(p), day))
        if summaries:
            mtime, day = max(summaries)
            recorder = {"date": day, "run_summary_mtime": iso_ist(mtime)}
    except OSError:
        recorder = None

    daily = daily_payload(data_dir)
    daily_date = None
    if daily.get("available"):
        daily_date = daily.get("generated_at")
        if not daily_date and daily.get("indices"):
            dates = [v.get("close_date") for v in daily["indices"].values()
                     if isinstance(v, dict) and v.get("close_date")]
            daily_date = max(dates) if dates else None

    poll_matches = POLL_RE.findall(log_text or "")
    return {
        "ok": bool(poll_matches),
        "server_time_ist": now_ist().isoformat(timespec="seconds"),
        "last_intraday_poll_date": poll_matches[-1][0] if poll_matches else None,
        "last_intraday_poll_time": last_poll_time(log_text),
        "intraday_log_mtime": (iso_ist(os.path.getmtime(log_path))
                               if os.path.exists(log_path) else None),
        "last_recorder_run": recorder,
        "daily_predictions_date": daily_date,
        "paper_log_rows": paper_log_count(data_dir),
    }


def signal_payload(data_dir=DATA):
    log_text = read_tail(os.path.join(data_dir, "intraday.log"))
    signal = parse_signal_log(log_text)
    now = now_ist()
    # Age/staleness sach: kal ka ya dateless signal live nahi hai.
    age_seconds = None
    is_today = False
    if signal.get("poll_datetime"):
        try:
            poll_dt = datetime.fromisoformat(signal["poll_datetime"])
            age_seconds = round((now - poll_dt).total_seconds())
            is_today = poll_dt.date() == now.date()
        except ValueError:
            pass
    signal["age_seconds"] = age_seconds
    signal["is_today"] = is_today
    signal["stale_signal"] = bool(
        signal.get("available") and (not is_today
                                     or age_seconds is None
                                     or age_seconds > 600
                                     or signal.get("stale")))
    return {
        "server_time_ist": now.isoformat(timespec="seconds"),
        "signal": signal,
        "paper_log_last10": paper_log_rows(data_dir, limit=10),
        "paper_only": True,
    }


def _float_or_none(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def robot_payload(data_dir=DATA):
    """Robot state + last 10 trades + summary. Honest empty state
    when the robot has not run yet - nothing invented."""
    state = None
    try:
        with open(os.path.join(data_dir, "robot_state.json")) as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            state = loaded
    except (OSError, ValueError):
        state = None

    trades = []
    try:
        with open(os.path.join(data_dir, "robot_trades.csv"),
                  newline="") as f:
            trades = list(csv.DictReader(f))
    except OSError:
        trades = []

    today = now_ist().date().isoformat()
    net_total = 0.0
    wins = losses = 0
    trades_today_csv = 0
    for row in trades:
        net = _float_or_none(row.get("net_points_after_cost"))
        if net is not None:
            net_total += net
            if net > 0:
                wins += 1
            elif net < 0:
                losses += 1
        if str(row.get("entry_time") or "").startswith(today):
            trades_today_csv += 1

    # State count includes a trade still open today; CSV only has
    # completed ones. Prefer the state count when it is today's.
    trades_today = trades_today_csv
    if state and state.get("trades_today_date") == today:
        try:
            trades_today = int(state.get("trades_today") or 0)
        except (TypeError, ValueError):
            pass

    state_age = None
    if state and state.get("updated_at"):
        try:
            state_age = round((now_ist() - datetime.fromisoformat(
                state["updated_at"])).total_seconds())
        except ValueError:
            state_age = None
    return {
        "available": state is not None,
        "state_age_seconds": state_age,
        "state_stale": bool(state is not None
                            and (state_age is None or state_age > 120)),
        "server_time_ist": now_ist().isoformat(timespec="seconds"),
        "state": state or {
            "status": "IDLE",
            "trade": None,
            "last_exit": None,
            "message": "Robot abhi chala nahi hai - pehle trading "
                       "day par LO signal ka intezaar karega",
            "paper_only": True,
        },
        "trades_last10": trades[-10:],
        "summary": {
            "trades_today": trades_today,
            "total_trades": len(trades),
            "net_points_after_cost": round(net_total, 2),
            "wins": wins,
            "losses": losses,
        },
        "paper_only": True,
    }




class Handler(BaseHTTPRequestHandler):
    server_version = "IndexPredictionAPI/1.0"

    def _send(self, status, body, content_type):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, payload):
        self._send(status, json.dumps(payload, allow_nan=False), "application/json")

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        try:
            if path == "/api/nifty":
                try:
                    body, cache_status = CACHE.get()
                except Exception as exc:
                    self._json(502, {"error": "Yahoo feed unavailable",
                                     "detail": type(exc).__name__})
                    return
                # Cache status is for our own debugging; the body is
                # Yahoo's JSON unchanged so the website can read it.
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Cache", cache_status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/daily":
                self._json(200, daily_payload())
            elif path == "/api/health":
                self._json(200, health_payload())
            elif path == "/api/signal":
                self._json(200, signal_payload())
            elif path == "/api/robot":
                self._json(200, robot_payload())
            else:
                self._json(404, {"error": "not found"})
        except BrokenPipeError:
            pass
        except Exception as exc:  # never leak a stack trace publicly
            try:
                self._json(500, {"error": "server error",
                                 "detail": type(exc).__name__})
            except Exception:
                pass

    def log_message(self, *args):
        pass


def main():
    os.makedirs(DATA, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"index-prediction api on 127.0.0.1:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
