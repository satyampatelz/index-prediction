#!/usr/bin/env python3
"""Daily paper prediction automation (Mon-Fri 16:05 IST on server).

1. Runs `model_v3.py --today-only --json-out data/daily_predictions.json`
   (today's tomorrow / 5-day chances, no walk-forward test years).
2. Appends the prediction to data/daily_log.json — one entry per
   close_date. A past entry's prediction is NEVER overwritten, even
   if the model is re-run the same day.
3. Checks the previous entry's "tomorrow" prediction against today's
   actual close and fills result fields: correct / wrong / no-signal.
4. Rewrites data/daily_predictions.json with the latest prediction
   plus recent history, which the website reads via /api/daily.

Paper only. Honest record: wrong predictions stay in the log.
"""

import json
import os
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
PREDICTIONS_PATH = os.path.join(DATA, "daily_predictions.json")
LOG_PATH = os.path.join(DATA, "daily_log.json")
HISTORY_IN_API = 10


def load_log(path=LOG_PATH):
    """Corrupt log = quarantine + error, history kabhi wipe nahi.

    File missing ho to naya log theek hai. File hai par kharab hai
    to use .corrupt-<time> naam se bacha kar RuntimeError uthao -
    khaali log se purani history overwrite karna mana hai.
    """
    if not os.path.exists(path):
        return {"entries": []}
    try:
        with open(path) as f:
            log = json.load(f)
        if isinstance(log, dict) and isinstance(log.get("entries"), list):
            return log
        raise ValueError("daily_log.json ka format galat hai")
    except (OSError, ValueError) as e:
        stamp = datetime.now(IST).strftime("%Y%m%d%H%M%S")
        quarantine = f"{path}.corrupt-{stamp}"
        try:
            os.replace(path, quarantine)
        except OSError:
            quarantine = "(quarantine bhi fail)"
        raise RuntimeError(
            f"daily_log.json kharab hai ({e}); {quarantine} me bacha "
            "diya hai, history wipe nahi ki. Pehle use theek karo.")


def save_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def entry_from_prediction(prediction):
    """One log entry from a model_v3 today-only JSON payload."""
    indices = {}
    close_date = None
    for name, info in (prediction.get("indices") or {}).items():
        close_date = close_date or info.get("close_date")
        indices[name] = {
            "display": info.get("display", name),
            "close": info.get("close"),
            "close_date": info.get("close_date"),
            "tomorrow": info.get("tomorrow"),
            "five_days": info.get("five_days"),
            "tomorrow_range": info.get("tomorrow_range"),
            "result": None,
        }
    return {
        "close_date": close_date,
        "generated_at": prediction.get("generated_at"),
        "indices": indices,
    }


def append_prediction(log, prediction):
    """Append today's entry unless that close_date already exists.

    Returns (log, added_bool). Existing entries are never modified
    here — that is the whole point of a paper record.
    """
    entry = entry_from_prediction(prediction)
    if not entry["close_date"] or not entry["indices"]:
        raise ValueError("prediction JSON has no close_date/indices")
    for existing in log["entries"]:
        if existing.get("close_date") == entry["close_date"]:
            return log, False
    log["entries"].append(entry)
    log["entries"].sort(key=lambda e: e.get("close_date") or "")
    return log, True


def check_previous(log):
    """Fill result fields for entries checked by the next entry.

    Entry i's "tomorrow" prediction is checked against entry i+1's
    actual close (the next trading day we have a prediction for).
    Only result fields are written; predictions stay untouched.
    Returns the number of index results filled.
    """
    filled = 0
    entries = log["entries"]
    for prev, nxt in zip(entries, entries[1:]):
        for name, info in (prev.get("indices") or {}).items():
            if info.get("result") is not None:
                continue
            next_info = (nxt.get("indices") or {}).get(name)
            if not next_info:
                continue
            actual_close = next_info.get("close")
            prev_close = info.get("close")
            tomorrow = info.get("tomorrow") or {}
            if actual_close is None or prev_close is None:
                continue
            actual_up = actual_close > prev_close
            if not tomorrow.get("signal"):
                verdict = "no-signal"
            else:
                predicted_up = (tomorrow.get("up_pct") or 50) >= 50
                verdict = "correct" if predicted_up == actual_up else "wrong"
            info["result"] = {
                "checked_date": nxt.get("close_date"),
                "actual_close": actual_close,
                "actual_up": actual_up,
                "verdict": verdict,
            }
            filled += 1
    return filled


def api_payload(log, prediction):
    """What /api/daily serves: LOGGED latest prediction + history.

    Website wahi dikhaye jo record me hai: duplicate rerun par naya
    prediction payload purane logged numbers ko nahi badlega.
    """
    payload = dict(prediction)
    if log["entries"]:
        latest = log["entries"][-1]
        payload["indices"] = {
            name: {**info,
                   "tomorrow": info.get("tomorrow"),
                   "five_days": info.get("five_days")}
            for name, info in (latest.get("indices") or {}).items()}
        payload["generated_at"] = latest.get("generated_at")
        payload["close_date"] = latest.get("close_date")
    payload["available"] = True
    payload["history"] = log["entries"][-HISTORY_IN_API:]
    return payload


def run_model(python=None):
    python = python or sys.executable
    cmd = [python, os.path.join(BASE, "model_v3.py"),
           "--today-only", "--json-out", PREDICTIONS_PATH]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=BASE, check=True)


def main():
    os.makedirs(DATA, exist_ok=True)
    run_model()
    with open(PREDICTIONS_PATH) as f:
        prediction = json.load(f)

    log = load_log()
    log, added = append_prediction(log, prediction)
    filled = check_previous(log)
    save_json(LOG_PATH, log)
    save_json(PREDICTIONS_PATH, api_payload(log, prediction))

    latest = log["entries"][-1] if log["entries"] else {}
    print(f"Daily prediction for close_date={latest.get('close_date')} "
          f"({'added to' if added else 'already in'} daily_log.json, "
          f"{len(log['entries'])} entries total, "
          f"{filled} result(s) checked, "
          f"{datetime.now(IST).isoformat(timespec='seconds')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
