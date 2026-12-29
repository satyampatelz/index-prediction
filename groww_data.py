"""Groww public chart data layer (bina login, bina API key).

Verified 2026-12-29: GET groww.in/v1/api/charting_service/v2/chart/
exchange/{exch}/segment/CASH/{symbol} returns candles
[epoch_seconds, open, high, low, close, volume|null].

History limits measured 2026-12-29:
- Ek request me max ~3140 five-minute candles / ~2741 one-minute.
- Chunking (purane end-time windows) se 5m history 2025-12-22 tak
  milti hai (~1 saal). Usse pehle empty.
- Symbols verified: NIFTY, BANKNIFTY, INDIAVIX, NIFTYIT (NSE),
  SENSEX (BSE). Baaki sector symbols (CNXIT/CNXFMCG/CNXAUTO/
  CNXPHARMA/CNXMETAL/CNXENERGY/CNXPSUBANK/CNXREALTY) empty ya
  unreliable aaye - verified nahi maane.
- Option chain public endpoint 404 hai - premium yahan se nahi milega.
- stocks_data latest_prices_ohlc endpoint NIFTY par GALAT purana
  price deta hai - kabhi use mat karna.

Ye unofficial endpoint hai: Groww kabhi bhi badal/block kar sakta hai.
Isliye cache + Yahoo backup design me rakho. Polite rate: requests
ke beech pacing, cache-first.
"""
import argparse
import csv
import json
import math
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
BASE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE, "data", "groww_cache")
ENDPOINT = ("https://groww.in/v1/api/charting_service/v2/chart/"
            "exchange/{exch}/segment/CASH/{symbol}")
# name -> (exchange, groww symbol); sirf verified symbols
SYMBOLS = {
    "NIFTY": ("NSE", "NIFTY"),
    "BANKNIFTY": ("NSE", "BANKNIFTY"),
    "SENSEX": ("BSE", "SENSEX"),
    "VIX": ("NSE", "INDIAVIX"),
    "IT": ("NSE", "NIFTYIT"),
}
PACE_SECONDS = 1.2          # requests ke beech gap (polite)
CHUNK_DAYS = {1: 6, 5: 40}  # per-request candle cap ke andar raho
HISTORY_START = datetime(2025, 12, 22, tzinfo=IST)  # measured limit


class GrowwError(Exception):
    pass


def valid_candle(ts, o, h, l, c, now=None):
    """Reject 0/negative/NaN/future/ulta OHLC. Returns bool."""
    now = now or datetime.now(IST)
    try:
        vals = [float(o), float(h), float(l), float(c)]
    except (TypeError, ValueError):
        return False
    if any(not math.isfinite(v) or v <= 0 for v in vals):
        return False
    if not (vals[1] >= max(vals[0], vals[3]) and vals[2] <= min(vals[0], vals[3])):
        return False
    if ts > now + timedelta(minutes=2):  # future timestamp = kharab data
        return False
    return True


def parse_candles(raw, now=None):
    """Raw API candle list -> sorted list of dicts, invalid dropped."""
    out = {}
    for row in raw or []:
        if not row or len(row) < 5:
            continue
        try:
            ts = datetime.fromtimestamp(float(row[0]), IST)
        except (TypeError, ValueError, OSError):
            continue
        if not valid_candle(ts, row[1], row[2], row[3], row[4], now=now):
            continue
        out[ts] = {"time": ts, "open": float(row[1]), "high": float(row[2]),
                   "low": float(row[3]), "close": float(row[4]),
                   "volume": row[5] if len(row) > 5 else None}
    return [out[k] for k in sorted(out)]


def fetch_window(name, start, end, interval=5, opener=None, retries=3):
    """Ek window fetch. Returns list of candle dicts."""
    exch, symbol = SYMBOLS[name]
    url = (ENDPOINT.format(exch=exch, symbol=symbol)
           + f"?startTimeInMillis={int(start.timestamp() * 1000)}"
           + f"&endTimeInMillis={int(end.timestamp() * 1000)}"
           + f"&intervalInMinutes={interval}")
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0",
                      "Accept": "application/json"})
    open_fn = opener or urllib.request.urlopen
    last_err = None
    for attempt in range(retries + 1):
        try:
            with open_fn(req, timeout=15) as r:
                data = json.load(r)
            return parse_candles(data.get("candles"))
        except Exception as e:  # network/HTTP/JSON - backoff karke retry
            last_err = e
            if attempt < retries:
                time.sleep(2 ** attempt * 3)
    raise GrowwError(f"{name} fetch fail: {type(last_err).__name__}: {last_err}")


def cache_path(name, interval):
    return os.path.join(CACHE_DIR, f"{name}_{interval}m.csv")


def read_cache(name, interval=5):
    path = cache_path(name, interval)
    if not os.path.exists(path):
        return []
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                ts = datetime.fromisoformat(row["time"])
            except (KeyError, ValueError):
                continue
            if valid_candle(ts, row["open"], row["high"], row["low"],
                            row["close"]):
                out.append({"time": ts, "open": float(row["open"]),
                            "high": float(row["high"]),
                            "low": float(row["low"]),
                            "close": float(row["close"]),
                            "volume": row.get("volume") or None})
    return sorted(out, key=lambda x: x["time"])


def write_cache(name, interval, candles):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = cache_path(name, interval)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "open", "high", "low", "close", "volume"])
        for c in candles:
            w.writerow([c["time"].isoformat(), c["open"], c["high"],
                        c["low"], c["close"],
                        "" if c["volume"] is None else c["volume"]])
    os.replace(tmp, path)  # atomic


def merge(*lists):
    by_ts = {}
    for lst in lists:
        for c in lst:
            by_ts[c["time"]] = c
    return [by_ts[k] for k in sorted(by_ts)]


def build_dataset(name, interval=5, start=None, end=None, pace=PACE_SECONDS,
                  log=print):
    """Chunked fetch + cache merge. Returns merged candle list."""
    end = end or datetime.now(IST)
    start = max(start or HISTORY_START, HISTORY_START)
    chunk = timedelta(days=CHUNK_DAYS.get(interval, 40))
    fetched, win_end, empty_streak = [], end, 0
    while win_end > start:
        win_start = max(start, win_end - chunk)
        candles = fetch_window(name, win_start, win_end, interval)
        log(f"  {name} {interval}m {win_start.date()}..{win_end.date()}: "
            f"{len(candles)} candles")
        if not candles:
            empty_streak += 1
            if empty_streak >= 2:
                break  # history khatam
        else:
            empty_streak = 0
        fetched = merge(fetched, candles)
        win_end = win_start
        if pace:
            time.sleep(pace)
    merged = merge(read_cache(name, interval), fetched)
    if merged:
        write_cache(name, interval, merged)
    return merged


def coverage(candles):
    if not candles:
        return {"candles": 0, "days": 0, "first": None, "last": None,
                "last_close": None, "thin_days": []}
    days = sorted({c["time"].date() for c in candles})
    per_day = {}
    for c in candles:
        per_day[c["time"].date()] = per_day.get(c["time"].date(), 0) + 1
    # 5m full day = 75 candles (09:15-15:25 starts); kam wale din note karo
    thin = [str(d) for d in days if per_day[d] < 60]
    return {"candles": len(candles), "days": len(days),
            "first": candles[0]["time"].isoformat(),
            "last": candles[-1]["time"].isoformat(),
            "last_close": candles[-1]["close"], "thin_days": thin}


def to_dataframe(candles):
    """Pandas DataFrame, intraday_signal bars format (IST index)."""
    import pandas as pd
    if not candles:
        return None
    df = pd.DataFrame(
        {"open": [c["open"] for c in candles],
         "high": [c["high"] for c in candles],
         "low": [c["low"] for c in candles],
         "close": [c["close"] for c in candles],
         "volume": [c["volume"] for c in candles]},
        index=pd.DatetimeIndex([c["time"] for c in candles]))
    df.index.name = "date"
    return df.sort_index()


def latest_price(name="NIFTY", interval=1):
    """Aakhri candle close + uska time. Live delay caller napta hai."""
    end = datetime.now(IST)
    candles = fetch_window(name, end - timedelta(days=2), end, interval)
    if not candles:
        raise GrowwError(f"{name}: koi candle nahi mili")
    last = candles[-1]
    return last["close"], last["time"]


def main():
    ap = argparse.ArgumentParser(description="Groww public data dataset")
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--interval", type=int, default=5)
    ap.add_argument("--days", type=int, default=None,
                    help="sirf itne din peeche (default: poori history)")
    ap.add_argument("--coverage-only", action="store_true")
    args = ap.parse_args()
    start = None
    if args.days:
        start = datetime.now(IST) - timedelta(days=args.days)
    for name in [s.strip().upper() for s in args.symbols.split(",") if s.strip()]:
        if name not in SYMBOLS:
            print(f"{name}: verified symbol nahi hai, skip")
            continue
        candles = (read_cache(name, args.interval) if args.coverage_only
                   else build_dataset(name, args.interval, start=start))
        cov = coverage(candles)
        print(f"{name} {args.interval}m: {cov['candles']} candles, "
              f"{cov['days']} din, {cov['first']} -> {cov['last']}, "
              f"last close {cov.get('last_close')}, "
              f"thin days {len(cov['thin_days'])}")


if __name__ == "__main__":
    main()
