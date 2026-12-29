#!/usr/bin/env python3
"""Audit-fix tests (2026-12-29): dateless signal, live entry, price
validation, kill switch, expiry/event block, corrupt quarantine,
recorder contamination, Groww parsing, API staleness. No network.
"""
import importlib.util
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IST = ZoneInfo("Asia/Kolkata")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


robot = load_module("robot_trader_fx", os.path.join(ROOT, "robot_trader.py"))
api = load_module("api_server_fx", os.path.join(ROOT, "server", "api_server.py"))
daily = load_module("daily_prediction_fx",
                    os.path.join(ROOT, "daily_prediction.py"))
groww = load_module("groww_data_fx", os.path.join(ROOT, "groww_data.py"))
recorder = load_module("record_data_fx", os.path.join(ROOT, "record_data.py"))


def at(day, hour, minute):
    return datetime(2026, 12, day, hour, minute, tzinfo=IST)


def lo(poll_date="2026-12-30", poll="13:35:45"):
    return {"available": True, "poll_date": poll_date, "poll_time": poll,
            "decision": "LO", "direction": "upar",
            "option": "CALL lo: 25300 CE", "entry": 25300.0,
            "entry_time": "13:30", "target": 25344.0, "stoploss": 25278.0,
            "exit_by": "15:30", "chance_pct": 60.0, "reason": "t",
            "stale": False, "raw_lines": []}


class SignalDateTest(unittest.TestCase):
    def test_yesterday_signal_not_fresh(self):
        now = at(30, 13, 36)
        self.assertFalse(robot.signal_is_fresh(now, lo("2026-12-29")))
        state, _, _ = robot.tick(robot.default_state(), now,
                                 lo("2026-12-29"), 25302.0, now)
        self.assertEqual(state["status"], "IDLE")

    def test_dateless_signal_not_fresh(self):
        now = at(30, 13, 36)
        sig = lo()
        sig["poll_date"] = None
        self.assertFalse(robot.signal_is_fresh(now, sig))

    def test_parser_reads_date(self):
        log = ("--- 2026-12-30 13:35:45 IST poll ---\n"
               "NIFTY: LO (upar) - CALL lo: 25300 CE\n"
               "  Entry: 25300.00 (13:30 par)\n"
               "  Target: 25344.00 (+44 points direction me)\n"
               "  Stoploss: 25278.00 (22 points ulta gaya to band)\n"
               "  Chance: 61% (upar jaane ka model andaaz)\n"
               "SENSEX: MAT LO\n")
        sig = api.parse_signal_log(log)
        self.assertEqual(sig["poll_date"], "2026-12-30")
        self.assertEqual(sig["poll_time"], "13:35:45")
        self.assertEqual(sig["poll_datetime"], "2026-12-30T13:35:45+05:30")

    def test_api_marks_old_signal_stale(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "intraday.log"), "w") as f:
                f.write("--- 2020-01-01 13:35:45 IST poll ---\n"
                        "NIFTY: LO (upar) - CALL lo: 25300 CE\n"
                        "  Entry: 25300.00 (13:30 par)\nSENSEX: MAT LO\n")
            payload = api.signal_payload(td)
            self.assertTrue(payload["signal"]["stale_signal"])
            self.assertFalse(payload["signal"]["is_today"])


class EntryGuardTest(unittest.TestCase):
    def test_entry_at_live_price_with_slippage(self):
        now = at(30, 13, 36)
        state, _, _ = robot.tick(robot.default_state(), now, lo(),
                                 25310.0, now)
        self.assertEqual(state["trade"]["entry_price"], 25310.0)
        self.assertEqual(state["trade"]["entry_slippage_pts"], 10.0)
        self.assertEqual(state["trade"]["target"], 25354.0)

    def test_no_entry_beyond_target_or_stale_feed(self):
        now = at(30, 13, 36)
        state, _, _ = robot.tick(robot.default_state(), now, lo(),
                                 25350.0, now)
        self.assertEqual(state["status"], "IDLE")
        self.assertIn("target ke paar", state["message"])
        state, _, _ = robot.tick(robot.default_state(), now, lo(),
                                 25302.0, now - timedelta(minutes=10))
        self.assertEqual(state["status"], "IDLE")

    def test_zero_and_nan_price_rejected(self):
        now = at(30, 13, 36)
        for bad in (0.0, -5.0, float("nan"), float("inf")):
            state, _, _ = robot.tick(robot.default_state(), now, lo(),
                                     bad, now)
            self.assertEqual(state["status"], "IDLE", bad)
            self.assertFalse(robot.valid_price(bad, now, now=now))

    def test_expiry_day_block(self):
        now = at(29, 13, 36)  # Tuesday
        state, _, _ = robot.tick(robot.default_state(), now,
                                 lo("2026-12-29"), 25302.0, now)
        self.assertEqual(state["status"], "IDLE")
        self.assertIn("expiry", state["message"])

    def test_event_day_and_kill_switch_block(self):
        now = at(30, 13, 36)
        state, _, _ = robot.tick(robot.default_state(), now, lo(),
                                 25302.0, now,
                                 blocked_dates={"2026-12-30"})
        self.assertEqual(state["status"], "IDLE")
        self.assertIn("event day", state["message"])
        st = robot.default_state()
        st["trades_today_date"] = "2026-12-30"
        st["day_net_points"] = -61.0
        state, _, _ = robot.tick(st, now, lo(), 25302.0, now)
        self.assertEqual(state["status"], "IDLE")
        self.assertTrue(state["kill_switch"])


class CorruptTest(unittest.TestCase):
    def test_corrupt_state_quarantined(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "robot_state.json")
            with open(path, "w") as f:
                f.write("{kharab json")
            state = robot.load_state(path)
            self.assertIn("WARNING", state["message"])
            self.assertTrue(os.path.exists(
                state["corrupt_state_quarantined"]))

    def test_corrupt_daily_log_quarantined_not_wiped(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "daily_log.json")
            with open(path, "w") as f:
                f.write("not json at all")
            with self.assertRaises(RuntimeError):
                daily.load_log(path)
            self.assertFalse(os.path.exists(path))
            self.assertTrue(any("corrupt" in n for n in os.listdir(td)))

    def test_daily_payload_matches_logged(self):
        log = {"entries": []}
        pred = {"generated_at": "2026-12-30T16:05:00+05:30",
                "indices": {"NIFTY": {"display": "NIFTY 50",
                                      "close": 100.0,
                                      "close_date": "2026-12-30",
                                      "tomorrow": {"up_pct": 58.0,
                                                   "signal": True},
                                      "five_days": {"up_pct": 52.0,
                                                    "signal": False},
                                      "tomorrow_range": [90, 110]}}}
        log, _ = daily.append_prediction(log, pred)
        rerun = json.loads(json.dumps(pred))
        rerun["indices"]["NIFTY"]["close"] = 99999.0
        payload = daily.api_payload(log, rerun)
        self.assertEqual(payload["indices"]["NIFTY"]["close"], 100.0)


class RecorderTest(unittest.TestCase):
    def test_pick_day_never_contaminates(self):
        from datetime import date
        rows = [{"timestamp_ist": "2026-12-29T09:15:00+05:30"}]
        picked, actual = recorder.pick_day(rows, date(2026, 12, 30))
        self.assertEqual(picked, [])
        self.assertIsNone(actual)


class GrowwParseTest(unittest.TestCase):
    def test_parse_rejects_bad_candles(self):
        now = at(30, 16, 0)
        ts = int(at(30, 15, 25).timestamp())
        raw = [[ts, 100, 110, 95, 105, None],
               [ts + 300, 0, 0, 0, 0, None],            # zero
               [ts + 600, 100, 90, 95, 105, None],      # ulta OHLC
               [ts + 90000, 100, 110, 95, 105, None]]   # future
        candles = groww.parse_candles(raw, now=now)
        self.assertEqual(len(candles), 1)
        self.assertEqual(candles[0]["close"], 105.0)

    def test_tick_seconds_15(self):
        self.assertEqual(robot.TICK_SECONDS, 15)


if __name__ == "__main__":
    unittest.main()
