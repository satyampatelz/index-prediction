#!/usr/bin/env python3
"""Robot paper-trader tests: no network, no model training.

Run: python3 -m unittest discover -s tests -v
"""

import csv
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


robot = load_module("robot_trader", os.path.join(ROOT, "robot_trader.py"))
api = load_module("api_server_robot",
                  os.path.join(ROOT, "server", "api_server.py"))


def at(hour, minute, second=0):
    # 2026-12-30 is a Wednesday (expiry Tuesday par entry band hai).
    return datetime(2026, 12, 30, hour, minute, second, tzinfo=IST)


def lo_signal(poll="13:35:45", direction="upar", chance=60.0,
              entry=25300.0):
    if direction == "upar":
        option, target, stoploss = "CALL lo: 25300 CE", entry + 44, entry - 22
    else:
        option, target, stoploss = "PUT lo: 25300 PE", entry - 44, entry + 22
    return {
        "available": True, "poll_date": "2026-12-30",
        "poll_time": poll, "decision": "LO",
        "direction": direction, "option": option, "entry": entry,
        "entry_time": "13:30", "target": target, "stoploss": stoploss,
        "exit_by": "15:30", "chance_pct": chance, "reason": "test",
        "stale": False, "raw_lines": [],
    }


def matlo_signal(poll, direction, chance):
    return {
        "available": True, "poll_date": "2026-12-30",
        "poll_time": poll, "decision": "MAT LO",
        "direction": direction, "option": None, "entry": 25310.0,
        "entry_time": "13:40", "target": None, "stoploss": None,
        "exit_by": None, "chance_pct": chance, "reason": "test",
        "stale": False, "raw_lines": [],
    }


class RobotTickTest(unittest.TestCase):
    def enter(self, now=None, signal=None):
        now = now or at(13, 36)
        state = robot.default_state()
        state, events, done = robot.tick(
            state, now, signal or lo_signal(), 25302.0, now)
        self.assertEqual(state["status"], "IN_TRADE")
        self.assertIsNone(done)
        self.assertTrue(any("paper trade liya" in e for e in events))
        return state

    def test_entry_on_fresh_lo(self):
        state = self.enter()
        trade = state["trade"]
        self.assertEqual(trade["option_label"], "CALL lo: 25300 CE")
        self.assertEqual(trade["strike"], 25300)
        self.assertEqual(trade["entry_price"], 25302.0)  # live price
        self.assertEqual(trade["signal_entry_price"], 25300.0)
        self.assertEqual(trade["entry_slippage_pts"], 2.0)
        self.assertEqual(state["trades_today"], 1)
        self.assertEqual(state["minutes_left"], 60.0)

    def test_hold_when_chance_stays_above_45(self):
        state = self.enter()
        now = at(13, 46)
        sig = matlo_signal("13:45:45", "upar", 50.0)
        state, events, done = robot.tick(state, now, sig, 25310.0, now)
        self.assertEqual(state["status"], "IN_TRADE")
        self.assertIsNone(done)
        self.assertEqual(state["model_chance_pct"], 50.0)
        self.assertFalse(state["model_stale"])
        self.assertIn("HOLD", state["hold_reason"])
        self.assertIn("model chance upar 50%", state["hold_reason"])

    def test_target_exit(self):
        state = self.enter()
        now = at(13, 50)
        sig = matlo_signal("13:50:45", "upar", 58.0)
        state, _, done = robot.tick(state, now, sig, 25350.0, now)
        self.assertEqual(state["status"], "IDLE")
        self.assertEqual(done["exit_reason"], "target")
        self.assertEqual(done["points"], 48.0)  # entry live 25302
        # cost andaaz 2 spot points (~Rs63/lot); premium est 0.5x
        self.assertEqual(done["net_points_after_cost"], 46.0)
        self.assertEqual(done["premium_est_points"], 24.0)

    def test_stoploss_exit(self):
        state = self.enter()
        now = at(13, 50)
        sig = matlo_signal("13:50:45", "upar", 58.0)
        state, _, done = robot.tick(state, now, sig, 25270.0, now)
        self.assertEqual(done["exit_reason"], "stoploss")
        self.assertEqual(done["points"], -32.0)
        self.assertEqual(done["net_points_after_cost"], -34.0)

    def test_60_minute_time_exit(self):
        state = self.enter()
        now = at(14, 36)  # exactly 60 min after 13:36 entry
        sig = matlo_signal("14:35:45", "upar", 58.0)
        state, _, done = robot.tick(state, now, sig, 25310.0, now)
        self.assertEqual(done["exit_reason"], "max-hold-60min")
        self.assertEqual(done["hold_minutes"], 60.0)

    def test_forced_exit_1525(self):
        state = self.enter(now=at(14, 29),
                           signal=lo_signal(poll="14:25:45"))
        now = at(15, 25)
        sig = matlo_signal("15:25:45", "upar", 58.0)
        state, _, done = robot.tick(state, now, sig, 25310.0, now)
        self.assertEqual(done["exit_reason"], "forced-15:25")

    def test_model_exit_opposite_lo(self):
        state = self.enter()
        now = at(13, 46)
        sig = lo_signal(poll="13:45:45", direction="neeche", chance=60.0)
        state, _, done = robot.tick(state, now, sig, 25305.0, now)
        self.assertEqual(state["status"], "IDLE")
        self.assertEqual(done["exit_reason"], "model-exit")

    def test_model_exit_chance_below_45(self):
        # Hysteresis: ek kamzor poll par exit nahi, lagatar 2 par exit.
        state = self.enter()
        now = at(13, 46)
        sig = matlo_signal("13:45:45", "neeche", 58.0)  # upar 42%
        state, _, done = robot.tick(state, now, sig, 25305.0, now)
        self.assertIsNone(done)
        self.assertEqual(state["status"], "IN_TRADE")
        now = at(13, 51)
        sig = matlo_signal("13:50:45", "neeche", 58.0)
        state, _, done = robot.tick(state, now, sig, 25305.0, now)
        self.assertEqual(done["exit_reason"], "model-exit")
        self.assertEqual(state["model_chance_pct"], 42.0)

    def test_stale_model_reading_does_not_exit(self):
        state = self.enter()
        now = at(13, 56)
        # Opposite LO but poll is 21 minutes old: stale, no model-exit
        sig = lo_signal(poll="13:35:45", direction="neeche", chance=65.0)
        sig["entry"] = 25305.0  # different key, still stale by poll time
        state, _, done = robot.tick(state, now, sig, 25305.0, now)
        self.assertEqual(state["status"], "IN_TRADE")
        self.assertIsNone(done)
        self.assertTrue(state["model_stale"])

    def test_missing_model_reading_does_not_exit(self):
        state = self.enter()
        now = at(13, 46)
        state, _, done = robot.tick(
            state, now, {"available": False}, 25305.0, now)
        self.assertEqual(state["status"], "IN_TRADE")
        self.assertIsNone(done)
        self.assertTrue(state["model_stale"])

    def test_stale_price_no_target_stoploss_exit(self):
        state = self.enter()
        now = at(13, 50)
        sig = matlo_signal("13:50:45", "upar", 58.0)
        # Price below stoploss but 10 minutes old: no exit on stale
        state, _, done = robot.tick(
            state, now, sig, 25260.0, now - timedelta(minutes=10))
        self.assertEqual(state["status"], "IN_TRADE")
        self.assertIsNone(done)
        self.assertTrue(state["price_stale"])

    def test_no_entry_after_1430(self):
        now = at(14, 31)
        state, _, done = robot.tick(
            robot.default_state(), now,
            lo_signal(poll="14:30:45"), 25302.0, now)
        self.assertEqual(state["status"], "IDLE")
        self.assertIn("14:30", state["message"])

    def test_max_3_trades_per_day(self):
        now = at(13, 36)
        state = robot.default_state()
        state["trades_today"] = 3
        state["trades_today_date"] = "2026-12-30"
        state, _, _ = robot.tick(state, now, lo_signal(), 25302.0, now)
        self.assertEqual(state["status"], "IDLE")
        self.assertIn("3 paper trade", state["message"])

    def test_cooldown_after_exit(self):
        now = at(13, 56)
        state = robot.default_state()
        state["trades_today"] = 1
        state["trades_today_date"] = "2026-12-30"
        state["last_exit_at"] = at(13, 51).isoformat(timespec="seconds")
        state, _, _ = robot.tick(
            state, now, lo_signal(poll="13:55:45"), 25302.0, now)
        self.assertEqual(state["status"], "IDLE")
        self.assertIn("Cooldown", state["message"])

    def test_stale_signal_no_entry(self):
        now = at(13, 56)
        state, _, _ = robot.tick(
            robot.default_state(), now,
            lo_signal(poll="13:35:45"), 25302.0, now)
        self.assertEqual(state["status"], "IDLE")
        self.assertIn("purana/stale", state["message"])

    def test_mat_lo_no_entry(self):
        now = at(13, 46)
        state, _, _ = robot.tick(
            robot.default_state(), now,
            matlo_signal("13:45:45", "upar", 52.0), 25302.0, now)
        self.assertEqual(state["status"], "IDLE")

    def test_stuck_exit_after_25min_low_progress_low_chance(self):
        state = self.enter()
        now = at(14, 2)  # 26 min in trade, progress 5/44 = 11%
        sig = matlo_signal("14:00:45", "upar", 50.0)
        state, events, done = robot.tick(state, now, sig, 25305.0, now)
        self.assertEqual(state["status"], "IDLE")
        self.assertEqual(done["exit_reason"], "stuck")
        self.assertTrue(any("market stuck hai, time waste" in e
                            for e in events))

    def test_stuck_no_exit_if_progress_enough(self):
        state = self.enter()
        now = at(14, 2)  # progress 15/44 = 34% >= 25%
        sig = matlo_signal("14:00:45", "upar", 50.0)
        state, _, done = robot.tick(state, now, sig, 25315.0, now)
        self.assertEqual(state["status"], "IN_TRADE")
        self.assertIsNone(done)
        self.assertFalse(state["stuck_warning"])

    def test_stuck_no_exit_if_chance_55_or_above(self):
        state = self.enter()
        now = at(14, 2)  # low progress but chance 58% keeps holding
        sig = matlo_signal("14:00:45", "upar", 58.0)
        state, _, done = robot.tick(state, now, sig, 25305.0, now)
        self.assertEqual(state["status"], "IN_TRADE")
        self.assertIsNone(done)
        self.assertTrue(state["stuck_warning"])
        self.assertIn("market stuck lag raha hai", state["hold_reason"])

    def test_stuck_no_exit_before_25min(self):
        state = self.enter()
        now = at(13, 56)  # only 20 min in trade
        sig = matlo_signal("13:55:45", "upar", 50.0)
        state, _, done = robot.tick(state, now, sig, 25305.0, now)
        self.assertEqual(state["status"], "IN_TRADE")
        self.assertIsNone(done)
        self.assertFalse(state["stuck_warning"])

    def test_stuck_stale_model_reading_does_not_exit(self):
        state = self.enter()
        now = at(14, 2)
        # Poll 27 minutes old: stale model reading, no stuck-exit
        sig = matlo_signal("13:35:45", "upar", 50.0)
        state, _, done = robot.tick(state, now, sig, 25305.0, now)
        self.assertEqual(state["status"], "IN_TRADE")
        self.assertIsNone(done)
        self.assertTrue(state["model_stale"])
        self.assertTrue(state["stuck_warning"])

    def test_model_chance_helper(self):
        sig = {"direction": "neeche", "chance_pct": 58.0}
        self.assertEqual(
            robot.model_chance_for_direction(sig, "upar"), 42.0)
        self.assertEqual(
            robot.model_chance_for_direction(sig, "neeche"), 58.0)
        self.assertIsNone(
            robot.model_chance_for_direction({"direction": "upar"},
                                             "upar"))


class RobotPersistenceTest(unittest.TestCase):
    def test_state_resume_and_csv_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, "robot_state.json")
            trades_path = os.path.join(tmp, "robot_trades.csv")
            now = at(13, 36)
            state, _, _ = robot.run_tick(
                now=now, state_path=state_path, trades_path=trades_path,
                price_fn=lambda: (25302.0, now),
                signal_fn=lambda: lo_signal())
            self.assertEqual(state["status"], "IN_TRADE")

            # Restart: state file alone must resume the same trade.
            loaded = robot.load_state(state_path)
            self.assertEqual(loaded["status"], "IN_TRADE")
            self.assertEqual(loaded["trade"]["entry_price"], 25302.0)

            later = at(13, 50)
            state, _, done = robot.run_tick(
                now=later, state_path=state_path,
                trades_path=trades_path,
                price_fn=lambda: (25350.0, later),
                signal_fn=lambda: matlo_signal("13:50:45", "upar", 58.0))
            self.assertEqual(state["status"], "IDLE")
            self.assertEqual(done["exit_reason"], "target")

            with open(trades_path, newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["option_label"], "CALL lo: 25300 CE")
            self.assertEqual(float(rows[0]["net_points_after_cost"]), 46.0)

            # Duplicate append (crash ke baad dobara exit) reject hota hai.
            self.assertFalse(robot.append_trade(done, trades_path))
            with open(trades_path, newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)


class RobotApiTest(unittest.TestCase):
    def test_robot_payload_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = api.robot_payload(tmp)
            self.assertFalse(payload["available"])
            self.assertEqual(payload["state"]["status"], "IDLE")
            self.assertEqual(payload["summary"]["total_trades"], 0)
            self.assertEqual(payload["trades_last10"], [])

    def test_robot_payload_with_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            today = api.now_ist().date().isoformat()
            state = {
                "status": "IN_TRADE",
                "trade": {"direction": "upar", "entry_price": 25300.0},
                "trades_today": 2,
                "trades_today_date": today,
                "message": "HOLD",
            }
            with open(os.path.join(tmp, "robot_state.json"), "w") as f:
                json.dump(state, f)
            with open(os.path.join(tmp, "robot_trades.csv"), "w",
                      newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["entry_time", "exit_reason",
                                   "net_points_after_cost"])
                writer.writeheader()
                writer.writerow({
                    "entry_time": today + "T13:36:00+05:30",
                    "exit_reason": "target",
                    "net_points_after_cost": "37.35"})
                writer.writerow({
                    "entry_time": "2026-12-28T13:36:00+05:30",
                    "exit_reason": "stoploss",
                    "net_points_after_cost": "-42.65"})
            payload = api.robot_payload(tmp)
            self.assertTrue(payload["available"])
            self.assertEqual(payload["state"]["status"], "IN_TRADE")
            self.assertEqual(payload["summary"]["trades_today"], 2)
            self.assertEqual(payload["summary"]["total_trades"], 2)
            self.assertEqual(
                payload["summary"]["net_points_after_cost"], -5.3)
            self.assertEqual(payload["summary"]["wins"], 1)
            self.assertEqual(payload["summary"]["losses"], 1)
            self.assertEqual(len(payload["trades_last10"]), 2)


if __name__ == "__main__":
    unittest.main()
