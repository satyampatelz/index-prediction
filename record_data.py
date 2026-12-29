# Daily data recorder for the index-prediction project.
#
# Paper only. Public data only. No login, no broker, no orders.
#
# What one run saves, under data/recorded/YYYY-MM-DD/ :
#   1. 1-minute and 5-minute bars (Yahoo Finance chart API) for
#      NIFTY, BANKNIFTY, SENSEX, INDIA VIX, USDINR and 8 sectors.
#   2. NIFTY option-chain snapshot attempt (NSE public API):
#      raw JSON + a small summary (PCR, ATM IV, max pain),
#      or a failure note with the HTTP status if NSE blocks us.
#   3. Pre-open attempt (NSE public API), or a failure note.
#      GIFT NIFTY: no verified free public endpoint was found,
#      so it is NOT fetched. See RECORDER_NOTES.md.
#   4. Latest bulk deals and block deals CSVs (NSE archives),
#      or a failure note.
#
# Idempotent: running again on the same day merges bars by
# timestamp, so no bar is ever duplicated. A later run the same
# day simply adds the newer bars.
#
# Usage:
#   python record_data.py                  # today (IST)
#   python record_data.py --date 2026-12-28
#
# Best run time: about 15:40 IST, after market close.
# See RECORDER_NOTES.md for the full suggested schedule.

import argparse
import csv
import http.cookiejar
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, time as day_time, timedelta, timezone
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
    IST = ZoneInfo("Asia/Kolkata")
except Exception:  # very small fallback, IST is always UTC+5:30
    IST = timezone(timedelta(hours=5, minutes=30), "IST")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "recorded"

# name we save -> Yahoo ticker
SYMBOLS = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
    "INDIAVIX": "^INDIAVIX",
    "USDINR": "USDINR=X",
    "CNXIT": "^CNXIT",
    "CNXFMCG": "^CNXFMCG",
    "CNXAUTO": "^CNXAUTO",
    "CNXPHARMA": "^CNXPHARMA",
    "CNXMETAL": "^CNXMETAL",
    "CNXENERGY": "^CNXENERGY",
    "CNXPSUBANK": "^CNXPSUBANK",
    "CNXREALTY": "^CNXREALTY",
}

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"),
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
}

# Yahoo only keeps 1m bars for about 7 days and 5m bars for
# about 60 days. That is why this recorder must run every day.
YAHOO_LIMIT_DAYS = {"1m": 7, "5m": 60}


def now_ist():
    return datetime.now(IST)


def fetch(url, opener=None, extra_headers=None, timeout=20,
          attempts=3, retry_statuses=(429, 500, 502, 503, 504)):
    """One bounded GET with backoff. Returns (status, body, error).

    status is None when the request never got an HTTP answer
    (timeout, DNS, connection reset...). We never hammer:
    at most `attempts` tries, waiting 2s then 5s between them.
    """
    headers = dict(HEADERS)
    if extra_headers:
        headers.update(extra_headers)
    last_status, last_body, last_error = None, b"", ""
    for attempt in range(1, attempts + 1):
        if attempt > 1:
            time.sleep(2 if attempt == 2 else 5)  # simple backoff
        request = urllib.request.Request(url, headers=headers)
        try:
            if opener is not None:
                response = opener.open(request, timeout=timeout)
            else:
                response = urllib.request.urlopen(request, timeout=timeout)
            with response:
                return response.status, response.read(), ""
        except urllib.error.HTTPError as error:
            last_status = error.code
            try:
                last_body = error.read()[:2000]
            except Exception:
                last_body = b""
            last_error = f"HTTP {error.code}"
            if error.code not in retry_statuses:
                break
        except Exception as error:  # timeout, DNS, reset, ...
            last_status, last_body = None, b""
            last_error = f"{type(error).__name__}: {error}"
    return last_status, last_body, last_error


# ---------------------------------------------------------------- bars

def yahoo_bars(ticker, interval, start, end):
    """Fetch bars in [start, end) from the Yahoo chart API.

    Returns (rows, error). Each row is a dict with timestamp_ist,
    open, high, low, close, volume.
    """
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/"
           + urllib.parse.quote(ticker, safe="")
           + f"?period1={int(start.timestamp())}"
           + f"&period2={int(end.timestamp())}"
           + f"&interval={interval}")
    status, body, error = fetch(url, timeout=20, attempts=3)
    if status != 200:
        return [], error or f"HTTP {status}"
    try:
        chart = json.loads(body)["chart"]
        if chart.get("error"):
            return [], f"Yahoo error: {chart['error']}"
        result = chart["result"][0]
        stamps = result.get("timestamp") or []
        quote = result["indicators"]["quote"][0]
    except Exception as error:
        return [], f"could not parse Yahoo reply: {error}"

    rows = {}
    for i, stamp in enumerate(stamps):
        moment = datetime.fromtimestamp(stamp, IST)
        if not (start <= moment < end):
            continue  # Yahoo sometimes sends a stray bar outside
        close = quote["close"][i]
        if close is None:
            continue
        volume = (quote.get("volume") or [None] * len(stamps))[i]
        rows[moment] = {
            "timestamp_ist": moment.strftime("%Y-%m-%d %H:%M:%S+05:30"),
            "open": quote["open"][i],
            "high": quote["high"][i],
            "low": quote["low"][i],
            "close": close,
            "volume": "" if volume is None else volume,
        }
    return [rows[key] for key in sorted(rows)], ""


def pick_day(rows, target):
    """Keep the target day's bars.

    If the target day has no bars yet (run before market open,
    or a holiday), keep the latest available day instead, so an
    early-morning run still records yesterday. The summary
    always shows the real date that was saved.
    Returns (rows, actual_date or None).
    """
    by_day = {}
    for row in rows:
        by_day.setdefault(row["timestamp_ist"][:10], []).append(row)
    if not by_day:
        return [], None
    wanted = target.isoformat()
    if wanted in by_day:
        return by_day[wanted], wanted
    # Kal ke bars aaj ki folder me NAHI: contamination hota hai.
    return [], None


def merge_bars_csv(path, new_rows):
    """Merge new bars into a CSV by timestamp. No duplicates.

    Returns (total_rows, added_rows, first_time, last_time).
    """
    merged = {}
    if path.exists():
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                merged[row["timestamp_ist"]] = row
    before = len(merged)
    for row in new_rows:
        merged[row["timestamp_ist"]] = row
    ordered = [merged[key] for key in sorted(merged)]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["timestamp_ist", "open", "high", "low",
                        "close", "volume"])
        writer.writeheader()
        writer.writerows(ordered)
    first = ordered[0]["timestamp_ist"] if ordered else ""
    last = ordered[-1]["timestamp_ist"] if ordered else ""
    return len(ordered), len(merged) - before, first, last


def record_bars(out_dir, target, results):
    start = datetime.combine(target - timedelta(days=7),
                             day_time.min, IST)
    end = datetime.combine(target + timedelta(days=1),
                           day_time.min, IST)
    now = now_ist()
    for name, ticker in SYMBOLS.items():
        for interval in ("1m", "5m"):
            label = f"{name} {interval}"
            # Do not ask Yahoo for bars it has already deleted.
            earliest = now - timedelta(
                days=YAHOO_LIMIT_DAYS[interval] - 1)
            window_start = max(start, earliest)
            if window_start >= end:
                results.append((label, "FAILED", 0,
                                f"{target} is outside Yahoo's "
                                f"{YAHOO_LIMIT_DAYS[interval]}-day "
                                f"window for {interval} bars"))
                continue
            rows, error = yahoo_bars(ticker, interval,
                                     window_start, end)
            time.sleep(0.4)  # be polite, one request at a time
            if error:
                results.append((label, "FAILED", 0, error))
                continue
            day_rows, actual_day = pick_day(rows, target)
            if not day_rows:
                results.append((label, "FAILED", 0,
                                f"{target} ke bars nahi mile "
                                "(holiday ya data missing); purane din "
                                "ke bars is folder me nahi daale"))
                continue
            expected = 375 if interval == "1m" else 75
            completeness = len(day_rows) / expected
            path = out_dir / f"{name}_{interval}.csv"
            total, added, first, last = merge_bars_csv(path, day_rows)
            note = f"{first} to {last}"
            if actual_day != target.isoformat():
                note += (f"  (no {target} bars yet, saved latest "
                         f"day {actual_day})")
            note += f"  (+{added} new)"
            note += f"  completeness {len(day_rows)}/{expected}"
            status = "saved" if completeness >= 0.9 else "partial"
            results.append((label, status, total, note))


# ------------------------------------------------------------- NSE APIs

def nse_session():
    """A cookie session for nseindia.com, warmed up once.

    NSE's home page often answers 403 to scripts, but the
    option-chain page sets the cookies the API expects.
    Total NSE website requests per run stay small:
    1 warm-up + 1 contract-info + up to 2 option-chain
    + 1 pre-open = max 5.
    """
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(jar))
    fetch("https://www.nseindia.com/option-chain",
          opener=opener, timeout=15, attempts=1,
          extra_headers={"Referer": "https://www.nseindia.com/"})
    time.sleep(1)
    return opener


def write_failure_note(path, title, url, status, error, body):
    lines = [
        title,
        f"attempted_at_ist: {now_ist().isoformat()}",
        f"url: {url}",
        f"http_status: {status if status is not None else 'none'}",
        f"error: {error}",
        "",
        "This is a bounded attempt: the recorder does not keep",
        "retrying a blocked endpoint. See RECORDER_NOTES.md.",
    ]
    if body:
        snippet = body[:500].decode("utf-8", "replace")
        lines += ["", "response_snippet:", snippet]
    path.write_text("\n".join(lines) + "\n")


def option_chain_summary(payload):
    """PCR, ATM IV and max pain for the nearest expiry."""
    records = payload["records"]
    expiry = records["expiryDates"][0]
    underlying = records.get("underlyingValue")
    # The v3 API returns one expiry only; its rows may call the
    # field expiryDate or expiryDates, or omit it completely.
    rows = [row for row in records.get("data", [])
            if row.get("expiryDate", row.get("expiryDates", expiry))
            == expiry]
    ce_oi = sum((row.get("CE") or {}).get("openInterest") or 0
                for row in rows)
    pe_oi = sum((row.get("PE") or {}).get("openInterest") or 0
                for row in rows)
    summary = {
        "fetched_at_ist": now_ist().isoformat(),
        "underlying": underlying,
        "expiry": expiry,
        "nse_timestamp": records.get("timestamp"),
        "strikes": len(rows),
        "total_ce_oi": round(ce_oi, 2),
        "total_pe_oi": round(pe_oi, 2),
        "pcr_oi": round(pe_oi / ce_oi, 4) if ce_oi else None,
        "atm_strike": None,
        "atm_ce_iv": None,
        "atm_pe_iv": None,
        "atm_iv_avg": None,
        "max_pain_strike": None,
    }
    if rows and underlying:
        atm = min(rows, key=lambda row:
                  abs(row["strikePrice"] - underlying))
        summary["atm_strike"] = atm["strikePrice"]
        summary["atm_ce_iv"] = (atm.get("CE") or {}).get(
            "impliedVolatility")
        summary["atm_pe_iv"] = (atm.get("PE") or {}).get(
            "impliedVolatility")
        ivs = [iv for iv in (summary["atm_ce_iv"],
                             summary["atm_pe_iv"]) if iv]
        if ivs:
            summary["atm_iv_avg"] = round(sum(ivs) / len(ivs), 4)
        # Max pain: the expiry price where option buyers, in
        # total, get paid the least.
        best_strike, best_payout = None, None
        for candidate in rows:
            price = candidate["strikePrice"]
            payout = 0
            for row in rows:
                strike = row["strikePrice"]
                payout += ((row.get("CE") or {}).get("openInterest")
                           or 0) * max(0, price - strike)
                payout += ((row.get("PE") or {}).get("openInterest")
                           or 0) * max(0, strike - price)
            if best_payout is None or payout < best_payout:
                best_strike, best_payout = price, payout
        summary["max_pain_strike"] = best_strike
    return summary


def record_option_chain(out_dir, opener, results):
    # NSE retired the old endpoint
    # /api/option-chain-indices?symbol=NIFTY (verified
    # 2026-12-29: HTTP 404 "Page Not Found"). The current
    # public route is two bounded steps:
    #   1. option-chain-contract-info -> list of expiries
    #   2. option-chain-v3 for the nearest expiry
    referer = {"Referer": "https://www.nseindia.com/option-chain"}
    info_url = ("https://www.nseindia.com/api/"
                "option-chain-contract-info?symbol=NIFTY")
    status, body, error = fetch(info_url, opener=opener, timeout=12,
                                attempts=1, extra_headers=referer)
    expiry = None
    if status == 200:
        try:
            info = json.loads(body)
            dates = (info.get("expiryDates")
                     or info.get("records", {}).get("expiryDates")
                     or [])
            expiry = dates[0] if dates else None
        except Exception:
            expiry = None
    if not expiry:
        detail = error or "no expiry dates in contract-info reply"
        write_failure_note(
            out_dir / "option_chain_nifty_failure.txt",
            "NIFTY option-chain snapshot failed at contract-info",
            info_url, status, detail, body)
        results.append(("NIFTY option chain", "FAILED", 0,
                        f"{detail} (see "
                        f"option_chain_nifty_failure.txt)"))
        return
    time.sleep(1)
    url = ("https://www.nseindia.com/api/option-chain-v3"
           "?type=Indices&symbol=NIFTY&expiry="
           + urllib.parse.quote(expiry))
    status, body, error = fetch(
        url, opener=opener, timeout=12, attempts=2,
        retry_statuses=(403, 429, 500, 502, 503, 504),
        extra_headers=referer)
    raw_path = out_dir / "option_chain_nifty_raw.json"
    if status != 200:
        if raw_path.exists():
            results.append(("NIFTY option chain", "FAILED", 0,
                            f"{error}; kept earlier snapshot "
                            f"from today"))
        else:
            write_failure_note(
                out_dir / "option_chain_nifty_failure.txt",
                "NIFTY option-chain snapshot failed",
                url, status, error, body)
            results.append(("NIFTY option chain", "FAILED", 0,
                            f"{error} (see "
                            f"option_chain_nifty_failure.txt)"))
        return
    try:
        payload = json.loads(body)
        summary = option_chain_summary(payload)
        summary["source_url"] = url
    except Exception as error:
        write_failure_note(
            out_dir / "option_chain_nifty_failure.txt",
            "NIFTY option-chain reply could not be parsed",
            url, status, str(error), body)
        results.append(("NIFTY option chain", "FAILED", 0,
                        f"parse error: {error}"))
        return
    # Latest snapshot, plus a time-stamped copy so an evening
    # re-run never destroys the closing snapshot.
    stamp = now_ist().strftime("%H%M")
    (out_dir / "option_chain_nifty_failure.txt").unlink(
        missing_ok=True)
    raw_path.write_bytes(body)
    (out_dir / f"option_chain_nifty_raw_{stamp}.json").write_bytes(body)
    summary_text = json.dumps(summary, indent=2) + "\n"
    (out_dir / "option_chain_nifty_summary.json").write_text(
        summary_text)
    (out_dir / f"option_chain_nifty_summary_{stamp}.json").write_text(
        summary_text)
    results.append((
        "NIFTY option chain", "saved", summary["strikes"],
        f"expiry {summary['expiry']}, underlying "
        f"{summary['underlying']}, PCR {summary['pcr_oi']}, "
        f"ATM {summary['atm_strike']} IV {summary['atm_iv_avg']}, "
        f"max pain {summary['max_pain_strike']}"))


def record_pre_open(out_dir, opener, results):
    # Pre-open data only exists around 09:00-09:08 IST. At any
    # other time this attempt records whatever NSE answers, or
    # an honest failure note. GIFT NIFTY has no verified free
    # public endpoint, so we do not guess one.
    url = "https://www.nseindia.com/api/market-data-pre-open?key=NIFTY"
    status, body, error = fetch(
        url, opener=opener, timeout=12, attempts=1,
        extra_headers={"Referer": "https://www.nseindia.com/"
                                 "market-data/pre-open-market-cm-"
                                 "and-emerge-market"})
    if status == 200:
        try:
            payload = json.loads(body)
            count = len(payload.get("data", []))
        except Exception:
            count = 0
        stamp = now_ist().strftime("%H%M")
        (out_dir / "pre_open_nifty_raw.json").write_bytes(body)
        (out_dir / f"pre_open_nifty_raw_{stamp}.json").write_bytes(body)
        results.append(("Pre-open NIFTY", "saved", count,
                        f"fetched {now_ist():%H:%M} IST; only "
                        f"meaningful 09:00-09:08 IST"))
    else:
        write_failure_note(out_dir / "pre_open_nifty_failure.txt",
                           "Pre-open snapshot failed",
                           url, status, error, body)
        results.append(("Pre-open NIFTY", "FAILED", 0,
                        f"{error} (see pre_open_nifty_failure.txt)"))
    (out_dir / "gift_nifty_not_recorded.txt").write_text(
        "GIFT NIFTY was not recorded.\n"
        "No verified free public endpoint was found for it:\n"
        "it trades on NSE IX (GIFT City), whose website is a\n"
        "JavaScript app with no public JSON API we could verify.\n"
        "We do not scrape guessed endpoints. See\n"
        "RECORDER_NOTES.md for details and alternatives.\n")
    results.append(("GIFT NIFTY", "skipped", 0,
                    "no verified public endpoint "
                    "(see RECORDER_NOTES.md)"))


# --------------------------------------------------------- bulk / block

def record_deals(out_dir, results):
    # These two archive files hold only the latest session and
    # are replaced every day, which is exactly why we copy them.
    for label, filename in (("Bulk deals", "bulk"),
                            ("Block deals", "block")):
        url = (f"https://nsearchives.nseindia.com/content/"
               f"equities/{filename}.csv")
        status, body, error = fetch(
            url, timeout=15, attempts=2,
            extra_headers={"Referer": "https://www.nseindia.com/"})
        text = body.decode("utf-8", "replace") if body else ""
        if status != 200 or "Date,Symbol" not in text[:200]:
            write_failure_note(
                out_dir / f"{filename}_deals_failure.txt",
                f"{label} download failed", url,
                status, error or "reply was not the expected CSV",
                body)
            results.append((label, "FAILED", 0,
                            f"{error or 'unexpected reply'} (see "
                            f"{filename}_deals_failure.txt)"))
            continue
        (out_dir / f"{filename}_deals_failure.txt").unlink(
            missing_ok=True)
        (out_dir / f"{filename}_deals.csv").write_text(text)
        rows = list(csv.DictReader(io.StringIO(text)))
        real = [row for row in rows
                if row.get("Date") and row["Date"] != "NO RECORDS"]
        dates = sorted({row["Date"] for row in real})
        detail = ("deal date(s): " + ", ".join(dates)) if dates \
            else "file says NO RECORDS for the latest session"
        results.append((label, "saved", len(real), detail))
        time.sleep(0.5)


# ----------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(
        description="Record one day of public market data.")
    parser.add_argument("--date", default=None,
                        help="day to record, YYYY-MM-DD "
                             "(default: today, IST)")
    args = parser.parse_args()
    if args.date:
        try:
            target = date.fromisoformat(args.date)
        except ValueError:
            parser.error("--date must look like YYYY-MM-DD")
    else:
        target = now_ist().date()

    out_dir = DATA_DIR / target.isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Recording {target} into {out_dir}")
    print(f"Run started {now_ist():%Y-%m-%d %H:%M:%S} IST. "
          f"Paper only, public data.\n")

    results = []  # (item, status, rows, detail)
    today = now_ist().date()
    if target == today:
        # Pre-open window chhota hai (09:00-09:08): sabse pehle wahi,
        # bars ke 26 requests ke baad window nikal jata tha.
        opener = nse_session()
        record_pre_open(out_dir, opener, results)
        record_bars(out_dir, target, results)
        record_option_chain(out_dir, opener, results)
        record_deals(out_dir, results)
    else:
        # Backfill: option chain/pre-open/deals sirf CURRENT data
        # dete hain - purani folder me aaj ka data bharna galat hai.
        record_bars(out_dir, target, results)
        for label in ("option chain", "pre-open", "deals"):
            results.append((label, "skipped", 0,
                            f"--date {target} backfill hai; {label} "
                            "sirf aaj ka data deta hai, purani folder "
                            "me nahi daala"))

    print(f"{'Item':<24} {'Status':<8} {'Rows':>6}  Detail")
    print("-" * 100)
    for item, status, rows, detail in results:
        print(f"{item:<24} {status:<8} {rows:>6}  {detail}")
    saved = sum(1 for row in results if row[1] == "saved")
    failed = [row for row in results if row[1] in ("FAILED", "partial")]
    print("-" * 100)
    print(f"Saved {saved} item(s), failed {len(failed)}, "
          f"skipped {len(results) - saved - len(failed)}.")
    if failed:
        print("Failed: " + ", ".join(row[0] for row in failed))

    # Summary append hota hai, purani failure mitti nahi.
    summary_path = out_dir / "run_summary.json"
    runs = []
    if summary_path.exists():
        try:
            old = json.loads(summary_path.read_text())
            runs = old.get("runs") or [old]
        except ValueError:
            runs = []
    runs.append({
        "target_date": target.isoformat(),
        "run_finished_at_ist": now_ist().isoformat(),
        "items": [{"item": item, "status": status, "rows": rows,
                   "detail": detail}
                  for item, status, rows, detail in results],
    })
    summary_path.write_text(json.dumps(
        {"target_date": target.isoformat(), "runs": runs[-20:]},
        indent=2) + "\n")
    # Partial failure bhi failure hai: exit non-zero, alert milega.
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
