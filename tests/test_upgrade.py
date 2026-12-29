#!/usr/bin/env python3
"""Lightweight tests: no network, no model training.

Run: python3 -m unittest discover -s tests -v
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


api = load_module("api_server", os.path.join(ROOT, "server", "api_server.py"))
daily = load_module("daily_prediction",
                    os.path.join(ROOT, "daily_prediction.py"))


class YahooCacheTest(unittest.TestCase):
    def test_cache_within_ttl_fetches_once(self):
        calls = []
        clock = [1000.0]

        def fetch(host):
            calls.append(host)
            return b'{"ok": true}'

        cache = api.YahooCache(fetch_fn=fetch, clock=lambda: clock[0])
        body, status = cache.get()
        self.assertEqual((body, status), (b'{"ok": true}', "fresh"))
        clock[0] += 30  # within 45s TTL
        body, status = cache.get()
        self.assertEqual(status, "cache")
        self.assertEqual(len(calls), 1)
        clock[0] += 30  # now past TTL
        body, status = cache.get()
        self.assertEqual(status, "fresh")
        self.assertEqual(len(calls), 2)

    def test_query2_fallback(self):
        def fetch(host):
            if host.startswith("query1"):
                raise OSError("query1 down")
            return b'{"from": "query2"}'

        cache = api.YahooCache(fetch_fn=fetch, clock=lambda: 0.0)
        body, status = cache.get()
        self.assertEqual(body, b'{"from": "query2"}')
        self.assertEqual(status, "fresh")

    def test_stale_cache_on_upstream_error(self):
        clock = [0.0]
        state = {"fail": False}

        def fetch(host):
            if state["fail"]:
                raise OSError("yahoo down")
            return b'{"price": 1}'

        cache = api.YahooCache(fetch_fn=fetch, clock=lambda: clock[0])
        cache.get()
        state["fail"] = True
        clock[0] += 3600
        body, status = cache.get()
        self.assertEqual((body, status), (b'{"price": 1}', "stale"))

    def test_no_cache_and_upstream_down_raises(self):
        def fetch(host):
            raise OSError("down")

        cache = api.YahooCache(fetch_fn=fetch, clock=lambda: 0.0)
        with self.assertRaises(OSError):
            cache.get()

    def test_yahoo_url_encoding(self):
        url = api.yahoo_url("query1.finance.yahoo.com")
        self.assertIn("%5ENSEI", url)
        self.assertNotIn("^NSEI", url)


SAMPLE_LOG = """=== Live Intraday Signal (paper only) ===
Time: 2026-12-29 13:20 IST

--- 13:25:45 IST poll ---
NIFTY: MAT LO
  Entry: 25199.70 (13:20 par)
  Target: 25243.70 (+44 points direction me)
  Stoploss: 25177.70 (22 points ulta gaya to band)
  Exit by: 13:45 (max 20 min, iske baad band kar do)
  Chance: 54% (upar jaane ka model andaaz, guarantee nahi)
  Predicted move: ~22 points (8.7bp, move model se; target = 2x, stoploss = 1x)
  Kyun: 13:30 se pehle hai aur chance bhi kam hai (54%)
SENSEX: MAT LO
  Entry: 81964.02 (13:20 par)
  Kyun: sirf jaankari, signal band hai

--- 13:35:45 IST poll ---
NIFTY: LO (upar) - CALL lo: 25250 CE
  Entry: 25234.90 (13:30 par)
  Target: 25278.90 (+44 points direction me)
  Stoploss: 25212.90 (22 points ulta gaya to band)
  Exit by: 13:55 (max 20 min, iske baad band kar do)
  Chance: 61% (upar jaane ka model andaaz, guarantee nahi)
  Predicted move: ~22 points (8.7bp, move model se; target = 2x, stoploss = 1x)
  Kyun: 13:30 ke baad hai aur chance 61% >= 55%
SENSEX: RUKO (data purana hai)
  Last candle entry time: 2026-12-29 13:20 IST, purana close: 81964.02
  Kyun: data purana hai
"""

STALE_LOG = """--- 14:05:45 IST poll ---
NIFTY: RUKO (data purana hai)
  Last candle entry time: 2026-12-29 13:50 IST, purana close: 25200.10
  Kyun: data purana hai - last candle ka entry time 13:50 tha, ab 14:05 hai (15 minute purana, limit 7 minute). Purane data par LO nahi dete
SENSEX: MAT LO
  Kyun: sirf jaankari
"""


class SignalParserTest(unittest.TestCase):
    def test_latest_poll_lo(self):
        sig = api.parse_signal_log(SAMPLE_LOG)
        self.assertTrue(sig["available"])
        self.assertEqual(sig["poll_time"], "13:35:45")
        self.assertEqual(sig["decision"], "LO")
        self.assertEqual(sig["direction"], "upar")
        self.assertEqual(sig["option"], "CALL lo: 25250 CE")
        self.assertEqual(sig["entry"], 25234.90)
        self.assertEqual(sig["target"], 25278.90)
        self.assertEqual(sig["stoploss"], 25212.90)
        self.assertEqual(sig["chance_pct"], 61.0)
        self.assertEqual(sig["exit_by"], "13:55")
        self.assertFalse(sig["stale"])
        self.assertIn("13:30 ke baad", sig["reason"])

    def test_stale_ruko(self):
        sig = api.parse_signal_log(STALE_LOG)
        self.assertEqual(sig["decision"], "RUKO")
        self.assertTrue(sig["stale"])
        self.assertEqual(sig["entry"], 25200.10)
        self.assertEqual(sig["entry_time"], "13:50")
        self.assertIsNone(sig["target"])

    def test_empty_log(self):
        sig = api.parse_signal_log("")
        self.assertFalse(sig["available"])


def fake_prediction(close_date, nifty_close, up_pct, signal=True):
    return {
        "available": True,
        "generated_at": close_date + "T16:05:00+05:30",
        "indices": {
            "NIFTY": {
                "display": "NIFTY 50", "close": nifty_close,
                "close_date": close_date,
                "tomorrow": {"up_pct": up_pct, "signal": signal},
                "five_days": {"up_pct": 52.0, "signal": False},
                "tomorrow_range": [nifty_close - 100, nifty_close + 100],
            },
        },
    }


class DailyLogTest(unittest.TestCase):
    def test_append_and_never_overwrite(self):
        log = {"entries": []}
        log, added = daily.append_prediction(
            log, fake_prediction("2026-12-28", 25390.0, 58.0))
        self.assertTrue(added)
        # Same day re-run with different numbers must not overwrite.
        log, added = daily.append_prediction(
            log, fake_prediction("2026-12-28", 99999.0, 10.0))
        self.assertFalse(added)
        self.assertEqual(len(log["entries"]), 1)
        self.assertEqual(
            log["entries"][0]["indices"]["NIFTY"]["close"], 25390.0)

    def test_check_correct_wrong_no_signal(self):
        log = {"entries": []}
        log, _ = daily.append_prediction(
            log, fake_prediction("2026-12-28", 100.0, 58.0, signal=True))
        log, _ = daily.append_prediction(
            log, fake_prediction("2026-12-29", 101.0, 42.0, signal=True))
        filled = daily.check_previous(log)
        self.assertEqual(filled, 1)
        result = log["entries"][0]["indices"]["NIFTY"]["result"]
        self.assertEqual(result["verdict"], "correct")  # said up, went up
        self.assertEqual(result["actual_close"], 101.0)
        # Checking again fills nothing new.
        self.assertEqual(daily.check_previous(log), 0)

        log2 = {"entries": []}
        log2, _ = daily.append_prediction(
            log2, fake_prediction("2026-12-28", 100.0, 58.0, signal=True))
        log2, _ = daily.append_prediction(
            log2, fake_prediction("2026-12-29", 99.0, 50.0, signal=False))
        daily.check_previous(log2)
        self.assertEqual(
            log2["entries"][0]["indices"]["NIFTY"]["result"]["verdict"],
            "wrong")  # said up, went down

        log3 = {"entries": []}
        log3, _ = daily.append_prediction(
            log3, fake_prediction("2026-12-28", 100.0, 52.0, signal=False))
        log3, _ = daily.append_prediction(
            log3, fake_prediction("2026-12-29", 101.0, 50.0, signal=False))
        daily.check_previous(log3)
        self.assertEqual(
            log3["entries"][0]["indices"]["NIFTY"]["result"]["verdict"],
            "no-signal")

    def test_api_payload_history(self):
        log = {"entries": []}
        pred = fake_prediction("2026-12-29", 101.0, 55.0)
        log, _ = daily.append_prediction(log, pred)
        payload = daily.api_payload(log, pred)
        self.assertTrue(payload["available"])
        self.assertEqual(len(payload["history"]), 1)


class ApiPayloadTest(unittest.TestCase):
    def test_daily_missing_file(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(api.daily_payload(td), {"available": False})

    def test_health_and_signal_with_fake_data(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "intraday.log"), "w") as f:
                f.write(SAMPLE_LOG)
            with open(os.path.join(td, "paper_signals.csv"), "w") as f:
                f.write("timestamp,index,signal,entry\n")
                f.write("2026-12-29T13:35:00+05:30,NIFTY,LO_UPAR,25234.9\n")
            os.makedirs(os.path.join(td, "recorded", "2026-12-29"))
            with open(os.path.join(td, "recorded", "2026-12-29",
                                   "run_summary.json"), "w") as f:
                json.dump({"ok": True}, f)
            health = api.health_payload(td)
            self.assertTrue(health["ok"])
            self.assertEqual(health["last_intraday_poll_time"], "13:35:45")
            self.assertEqual(health["last_recorder_run"]["date"],
                             "2026-12-29")
            self.assertEqual(health["paper_log_rows"], 1)
            payload = api.signal_payload(td)
            self.assertEqual(payload["signal"]["decision"], "LO")
            self.assertEqual(len(payload["paper_log_last10"]), 1)


class ModelArgTest(unittest.TestCase):
    def test_help_exits_without_data_or_training(self):
        result = subprocess.run(
            [sys.executable, os.path.join(ROOT, "model_v3.py"), "--help"],
            capture_output=True, text=True, timeout=60, cwd=ROOT)
        self.assertEqual(result.returncode, 0)
        self.assertIn("--today-only", result.stdout)
        self.assertIn("--json-out", result.stdout)


if __name__ == "__main__":
    unittest.main()
