#!/usr/bin/env python3
"""Paper-trading robot (PAPER only - no broker, no real money, kabhi nahi).

User ka idea simple hai: model bole "yaha LO" to robot paper trade
le leta hai, phir HOLD bolta hai, phir EXIT bolta hai - target laga,
stoploss laga, ya time khatam. Website ye sab dikhati hai, user khud
note kar leta hai. Koi password/private page nahi hai.

Signal kahan se aata hai?
  intraday_signal.py har 5 minute me model chala kar data/intraday.log
  me LO / MAT LO / RUKO likhta hai. Robot wahi log padhta hai
  (server/api_server.py ka parse_signal_log reuse karke), taaki model
  dobara train na ho aur website + robot ek hi signal dekhein.
  intraday_signal import karna saaf nahi hota: wo pandas/sklearn
  load karta hai aur uske andar ke function live loop ke liye bane
  hain, alag se bulane ke liye nahi.

Rules (constants neeche, sab paper):
  - Ek time par sirf EK trade. IDLE -> IN_TRADE -> IDLE.
  - Entry sirf fresh NIFTY LO par (poll 6 minute se purana nahi,
    stale signal par kabhi nahi).
  - Exit: target, stoploss, max 60 minute (1 ghanta) hold,
    15:25 IST forced, ya beech me model exit bole to turant:
    ulta LO aaye, ya trade ki direction ka chance 45% se neeche
    gir jaye (model-exit). Model reading stale/missing ho to
    us par exit nahi hota.
  - Stuck exit: 25 minute baad bhi price target ki taraf 25% se
    kam badha ho (market ek jagah atka hai, sideways) aur model
    chance 55% se neeche ho, to exit - market stuck hai, time
    waste ho raha hai aur option premium time se ghatta hai
    (theta). Chance 55% ya upar ho to HOLD jaari rehta hai.
  - Din me max 3 trade, exit ke baad 10 minute cooldown,
    14:30 IST ke baad nayi entry nahi (poora 1 ghanta hold
    15:30 se pehle mumkin hona chahiye).
  - Price 3 minute se purana (stale) ho to target/stoploss/flip par
    exit NAHI hota - sirf time wale exit (60 min / 15:25) aur
    fresh model-exit hote hain.

Honest note: purana backtest 20-minute hold par tha. 60-minute hold
+ beech me model-exit ek NAYA rule hai jo ab paper par test ho
raha hai - purane number is par lagu nahi hote.

State data/robot_state.json me rehta hai (atomic write), taaki
restart ke beech trade kho na jaye. Khatam hue trade
data/robot_trades.csv me append hote hain, purani row kabhi nahi
badalti.

Usage:
  .venv/bin/python robot_trader.py --live    # market hours loop
  .venv/bin/python robot_trader.py --once    # ek tick (testing/cron)
  .venv/bin/python robot_trader.py --status  # state JSON print
"""

import argparse
import csv
import fcntl
import hashlib
import math
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, time as dtime, timedelta
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
STATE_PATH = os.path.join(DATA, "robot_state.json")
TRADES_PATH = os.path.join(DATA, "robot_trades.csv")
LOG_PATH = os.path.join(DATA, "intraday.log")

# --- rules (paper; badalna ho to yahi badlo, history me likho) ---
MAX_HOLD_MINUTES = 60        # max trade hold: 1 ghanta, bas
MAX_TRADES_PER_DAY = 3       # din me zyada se zyada 3 paper trade
COOLDOWN_MINUTES = 10        # exit ke baad 10 minute rukna hai
NO_ENTRY_AFTER = dtime(14, 30)  # 14:30 ke baad nayi entry nahi
FORCED_EXIT_AT = dtime(15, 25)  # 15:25 par zabardasti exit
MARKET_OPEN = dtime(9, 15)
MARKET_CLOSE = dtime(15, 30)
SIGNAL_FRESH_MINUTES = 6     # poll isse purana -> entry nahi
MODEL_EXIT_CHANCE = 45.0     # direction chance isse neeche -> model-exit
STUCK_AFTER_MIN = 25         # itne minute baad stuck check shuru
STUCK_PROGRESS_FRAC = 0.25   # target ki taraf isse kam progress = stuck
STUCK_CHANCE_BELOW = 55.0    # aur chance isse neeche ho tabhi stuck-exit
PRICE_STALE_MINUTES = 3      # price isse purana -> stale, exit nahi
TICK_SECONDS = 15            # har 15 second price check (user rule)
COST_POINTS = 2.0            # round-trip kharcha andaaz: ~Rs63/lot
                             # (brokerage+STT+tax) ~ 2 spot points
CHARGES_RUPEES_PER_LOT = 63  # andaaz, premium Rs100 ke aas-paas par
LOT_SIZE = 65
DAILY_MAX_LOSS_POINTS = 60.0  # kill switch: din ka net isse neeche
                              # gaya to nayi entry band (paper rule)
EXPIRY_WEEKDAY = 1           # Tuesday expiry: nayi entry nahi
MODEL_EXIT_WEAK_POLLS = 2    # chance<45 lagatar itne poll tab exit
EVENT_BLOCKLIST_PATHS = [os.path.join(BASE, "config", "event_blocklist.txt"),
                         os.path.join(DATA, "event_blocklist.txt")]
PREMIUM_DELTA = 0.5          # premium andaaz = 0.5 x index points

YAHOO_HOSTS = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]

TRADE_COLS = ["entry_time", "exit_time", "direction", "option_label",
              "option_type", "strike", "entry_price", "exit_price",
              "target", "stoploss", "chance_pct", "exit_reason",
              "hold_minutes", "points", "net_points_after_cost",
              "premium_est_points", "trade_id", "signal_entry_price",
              "entry_slippage_pts", "charges_est_rupees",
              "premium_est_net_points", "theta_est_points",
              "price_stale"]


def _load_signal_parser():
    """server/api_server.py ka parse_signal_log reuse karo.

    Ek hi parser website aur robot dono ke liye, taaki dono hamesha
    ek hi signal samjhein. api_server import par koi network/model
    kaam nahi karta, sirf ek cache object banta hai.
    """
    server_dir = os.path.join(BASE, "server")
    if server_dir not in sys.path:
        sys.path.insert(0, server_dir)
    import api_server
    return api_server.parse_signal_log, api_server.read_tail


parse_signal_log, read_tail = _load_signal_parser()


def now_ist():
    return datetime.now(IST)


def iso(dt):
    return dt.isoformat(timespec="seconds") if dt else None


def parse_iso(text):
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=IST)


# ---------------------------------------------------------------- price

def fetch_price(host):
    """Ek Yahoo fetch: (price, price_time_ist). Galti par raise."""
    symbol = urllib.parse.quote("^NSEI", safe="")  # %5ENSEI
    url = (f"https://{host}/v8/finance/chart/{symbol}"
           "?interval=1m&range=1d&includePrePost=false")
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0",
                      "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.load(resp)
    result = data["chart"]["result"][0]
    meta = result["meta"]
    price = meta.get("regularMarketPrice")
    ts = meta.get("regularMarketTime")
    if price is None:
        # Aakhri candle ka close, uske time ke saath. Invent nahi karte.
        closes = result["indicators"]["quote"][0]["close"]
        stamps = result.get("timestamp") or []
        for stamp, close in zip(reversed(stamps), reversed(closes)):
            if close is not None:
                price, ts = close, stamp
                break
    if price is None or ts is None:
        raise ValueError("Yahoo reply me price/time nahi hai")
    return float(price), datetime.fromtimestamp(ts, IST)


def valid_price(price, price_time, now=None):
    """0/negative/NaN/future price kabhi accept nahi."""
    if price is None or price_time is None:
        return False
    try:
        price = float(price)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(price) or price <= 0:
        return False
    now = now or now_ist()
    return price_time <= now + timedelta(minutes=2)


_groww_cache = {"at": 0.0, "value": (None, None)}


def fetch_price_groww():
    """Groww public 1m candle close (10s cache, polite rate)."""
    if time.monotonic() - _groww_cache["at"] < 10:
        return _groww_cache["value"]
    import groww_data
    value = groww_data.latest_price("NIFTY", interval=1)
    _groww_cache.update(at=time.monotonic(), value=value)
    return value


def fetch_price_any(fetch_fn=fetch_price):
    """Groww pehle, phir Yahoo query1 -> query2. Sab fail (None,None).

    Har source ka price validate hota hai; kharab price agle
    source par bhej deta hai, robot tak nahi pahunchta.
    """
    try:
        price, price_time = fetch_price_groww()
        if valid_price(price, price_time):
            return float(price), price_time
    except Exception:
        pass
    for host in YAHOO_HOSTS:
        try:
            price, price_time = fetch_fn(host)
            if valid_price(price, price_time):
                return float(price), price_time
        except Exception:
            continue
    return None, None


def load_blocked_dates(paths=EVENT_BLOCKLIST_PATHS):
    """Event-day blocklist: ek line me ek date YYYY-MM-DD (# comment)."""
    blocked = set()
    for path in paths:
        try:
            with open(path) as f:
                for line in f:
                    line = line.split("#")[0].strip()
                    if line:
                        blocked.add(line)
        except OSError:
            continue
    return blocked


def latest_signal(log_path=LOG_PATH):
    return parse_signal_log(read_tail(log_path))


# ---------------------------------------------------------------- state

def default_state():
    return {
        "status": "IDLE",
        "updated_at": None,
        "trade": None,
        "last_exit": None,
        "trades_today": 0,
        "trades_today_date": None,
        "last_exit_at": None,
        "last_signal_key": None,
        "message": "Robot LO signal ka intezaar kar raha hai",
        "hold_reason": None,
        "current_price": None,
        "price_time": None,
        "price_stale": False,
        "minutes_left": None,
        "model_chance_pct": None,
        "model_decision": None,
        "model_poll_time": None,
        "model_stale": False,
        "progress_frac": None,
        "stuck_warning": False,
        "day_net_points": 0.0,
        "kill_switch": False,
        "paper_only": True,
    }


def load_state(path=STATE_PATH):
    """Corrupt state chup-chaap bhoolna mana hai: quarantine + warning.

    Khula trade gayab karne ke bajaye file bacha kar state me saaf
    warning likhte hain; trades_today/cooldown CSV se phir bante
    hain (run_tick me), isliye count galat nahi hota.
    """
    if not os.path.exists(path):
        return default_state()
    try:
        with open(path) as f:
            state = json.load(f)
        if not isinstance(state, dict):
            raise ValueError("state dict nahi hai")
    except (OSError, ValueError) as e:
        stamp = now_ist().strftime("%Y%m%d%H%M%S")
        quarantine = f"{path}.corrupt-{stamp}"
        try:
            os.replace(path, quarantine)
        except OSError:
            quarantine = "(quarantine fail)"
        state = default_state()
        state["message"] = (
            f"WARNING: robot state file kharab thi ({e}), "
            f"{quarantine} me bacha di hai. CSV record surakshit hai.")
        state["corrupt_state_quarantined"] = quarantine
        return state
    merged = default_state()
    merged.update(state)
    return merged


def save_state(state, path=STATE_PATH):
    """Atomic write: aadha likha state kabhi nahi dikhega."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_trades(path=TRADES_PATH):
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def append_trade(row, path=TRADES_PATH):
    """Ek khatam hua trade append karo, idempotent (trade_id).

    Crash ke baad dobara exit ho to duplicate row nahi banti.
    Purani row ke values kabhi nahi badalte; sirf naye column
    judne par header migrate hota hai, purane values waise ke waise.
    Returns True agar row judi, False agar duplicate thi.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    existing = read_trades(path)
    trade_id = row.get("trade_id")
    if trade_id and any(r.get("trade_id") == trade_id for r in existing):
        return False
    if existing and list(existing[0].keys()) != TRADE_COLS:
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=TRADE_COLS)
            writer.writeheader()
            for r in existing:
                writer.writerow({c: r.get(c, "") for c in TRADE_COLS})
        os.replace(tmp, path)
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRADE_COLS)
        if new_file:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in TRADE_COLS})
        f.flush()
        os.fsync(f.fileno())
    return True


def csv_day_stats(path, today_iso):
    """CSV source-of-truth: aaj ke trades, net points, last exit."""
    rows = [r for r in read_trades(path)
            if str(r.get("entry_time") or "").startswith(today_iso)]
    net = 0.0
    for r in rows:
        try:
            net += float(r.get("net_points_after_cost") or 0)
        except ValueError:
            pass
    last_exit = max((r.get("exit_time") or "" for r in rows), default=None)
    return len(rows), round(net, 2), last_exit or None


# ------------------------------------------------------------- signal age

def _today_at(now, hhmmss):
    """'13:35:45' ya '13:35' ko aaj ke IST datetime me badlo."""
    if not hhmmss:
        return None
    parts = str(hhmmss).split(":")
    try:
        hour, minute = int(parts[0]), int(parts[1])
        second = int(parts[2]) if len(parts) > 2 else 0
    except (ValueError, IndexError):
        return None
    return now.replace(hour=hour, minute=minute, second=second,
                       microsecond=0)


def signal_key(now, signal):
    return "|".join([
        now.date().isoformat(),
        str(signal.get("poll_time")),
        str(signal.get("entry_time")),
        str(signal.get("direction")),
        str(signal.get("entry")),
    ])


def signal_is_fresh(now, signal):
    if not signal or not signal.get("available"):
        return False
    if signal.get("stale"):
        return False
    # Date bina signal fresh nahi: kal ka LO aaj fresh lag sakta tha.
    if signal.get("poll_date") != now.date().isoformat():
        return False
    poll_at = _today_at(now, signal.get("poll_time"))
    if poll_at is None:
        return False
    age_min = (now - poll_at).total_seconds() / 60.0
    # Poll thoda aage ka ho sakta hai clock fark se; 1 min ki chhoot.
    return -1.0 <= age_min <= SIGNAL_FRESH_MINUTES


# ------------------------------------------------------------------ tick

def _direction_sign(direction):
    return 1 if direction == "upar" else -1


def _option_parts(signal):
    """'CALL lo: 25350 CE' -> ('CALL lo: 25350 CE', 'CE', 25350)."""
    label = signal.get("option")
    if not label:
        return None, None, None
    parts = label.replace(":", " ").split()
    option_type = parts[-1] if parts and parts[-1] in ("CE", "PE") else None
    strike = None
    for part in parts:
        if part.isdigit():
            strike = int(part)
    return label, option_type, strike


def _exit_trade(state, now, exit_price, reason, price_stale=False):
    trade = state["trade"]
    entry_at = parse_iso(trade["entry_time"])
    sign = _direction_sign(trade["direction"])
    points = sign * (exit_price - trade["entry_price"])
    net = points - COST_POINTS
    # Premium andaaz: delta 0.5, theta din-ke-hisab se, charges alag.
    # Asal premium nahi hai - website/record me estimate likha hai.
    dte = (EXPIRY_WEEKDAY - entry_at.weekday()) % 7
    theta_per_hour = {0: 6.0, 1: 2.5, 2: 1.8}.get(dte, 1.2)
    hold_hours = max(0.0, (now - entry_at).total_seconds() / 3600.0)
    theta_est = round(theta_per_hour * hold_hours, 2)
    premium_net = round(PREMIUM_DELTA * points - theta_est
                        - CHARGES_RUPEES_PER_LOT / LOT_SIZE, 2)
    hold_minutes = round((now - entry_at).total_seconds() / 60.0, 1)
    row = {
        "entry_time": trade["entry_time"],
        "exit_time": iso(now),
        "direction": trade["direction"],
        "option_label": trade.get("option_label") or "",
        "option_type": trade.get("option_type") or "",
        "strike": trade.get("strike") if trade.get("strike") is not None else "",
        "entry_price": round(trade["entry_price"], 2),
        "exit_price": round(exit_price, 2),
        "target": trade["target"],
        "stoploss": trade["stoploss"],
        "chance_pct": trade.get("chance_pct"),
        "exit_reason": reason,
        "hold_minutes": hold_minutes,
        "points": round(points, 2),
        "net_points_after_cost": round(net, 2),
        # Premium sirf andaaz hai (delta ~0.5), asal premium nahi.
        "premium_est_points": round(PREMIUM_DELTA * points, 2),
        "trade_id": trade.get("trade_id") or "",
        "signal_entry_price": trade.get("signal_entry_price", ""),
        "entry_slippage_pts": trade.get("entry_slippage_pts", ""),
        "charges_est_rupees": CHARGES_RUPEES_PER_LOT,
        "premium_est_net_points": premium_net,
        "theta_est_points": theta_est,
        "price_stale": bool(price_stale),
    }
    state["day_net_points"] = round(
        float(state.get("day_net_points") or 0) + net, 2)
    state["kill_switch"] = state["day_net_points"] <= -DAILY_MAX_LOSS_POINTS
    state["status"] = "IDLE"
    state["trade"] = None
    state["last_exit"] = dict(row)
    state["last_exit_at"] = iso(now)
    state["hold_reason"] = None
    state["minutes_left"] = None
    state["progress_frac"] = None
    state["stuck_warning"] = False
    state["price_stale"] = bool(price_stale)
    state["message"] = (
        f"EXIT ({reason}) {exit_price:,.2f} par, "
        f"{points:+.2f} points (cost ke baad {net:+.2f})")
    event = (f"ROBOT: EXIT ({reason}) - {trade.get('option_label') or trade['direction']} "
             f"entry {trade['entry_price']:,.2f} exit {exit_price:,.2f}, "
             f"{points:+.2f} points, cost ke baad {net:+.2f} points, "
             f"hold {hold_minutes:.0f} min. Paper only.")
    return row, event


def model_chance_for_direction(signal, direction):
    """Trade ki direction ka model chance %.

    Signal ka chance uski apni direction ke liye hota hai: signal
    direction trade se ulta ho to trade-direction chance = 100 - wo.
    Chance ya direction missing ho to None (invent nahi karte).
    """
    if not signal:
        return None
    chance = signal.get("chance_pct")
    sig_direction = signal.get("direction")
    if chance is None or sig_direction not in ("upar", "neeche"):
        return None
    chance = float(chance)
    return chance if sig_direction == direction else 100.0 - chance


def tick(state, now, signal, price, price_time, blocked_dates=None):
    """Ek robot tick. (state, events, completed_row_or_None) return.

    now/signal/price bahar se aate hain taaki test bina network aur
    bina asli clock ke chalein. price None ho sakta hai (feed down).
    """
    events = []
    completed = None
    today = now.date().isoformat()

    # Naya din: aaj ka count reset (purana trade neeche band hoga).
    if state.get("trades_today_date") != today:
        state["trades_today"] = 0
        state["trades_today_date"] = today
        state["day_net_points"] = 0.0
        state["kill_switch"] = False
    if not valid_price(price, price_time, now=now):
        price, price_time = None, None  # kharab price = feed down

    price_stale = True
    if price is not None and price_time is not None:
        age_min = (now - price_time).total_seconds() / 60.0
        price_stale = age_min > PRICE_STALE_MINUTES
        state["current_price"] = price
        state["price_time"] = iso(price_time)
    state["price_stale"] = bool(price_stale)
    state["updated_at"] = iso(now)

    # ---------------- IN_TRADE: HOLD ya EXIT ----------------
    if state.get("status") == "IN_TRADE" and state.get("trade"):
        trade = state["trade"]
        entry_at = parse_iso(trade["entry_time"])
        held_min = (now - entry_at).total_seconds() / 60.0
        state["minutes_left"] = max(
            0, round(MAX_HOLD_MINUTES - held_min, 1))
        # Exit price: fresh price, warna aakhri dekha hua price.
        # Dono na hon to entry price (points 0) - invent nahi karte,
        # aur price_stale flag sach bata deta hai.
        exit_price = price if price is not None else (
            state.get("current_price") or trade["entry_price"])

        # Model reading: har naya poll (5 min) fresh mana jata hai.
        # Stale/missing reading par model-exit NAHI hota, sirf
        # state me model_stale sach likha jata hai.
        model_fresh = signal_is_fresh(now, signal)
        model_chance = model_chance_for_direction(
            signal, trade["direction"]) if model_fresh else None
        state["model_stale"] = not model_fresh
        if model_fresh:
            state["model_decision"] = signal.get("decision")
            state["model_poll_time"] = signal.get("poll_time")
            if model_chance is not None:
                state["model_chance_pct"] = round(model_chance, 1)

        reason = None
        if entry_at.date() < now.date():
            reason = "day-end"          # kal ka trade aaj band
        elif now.time() >= FORCED_EXIT_AT:
            reason = "forced-15:25"     # market band hone wala hai
        elif held_min >= MAX_HOLD_MINUTES:
            reason = "max-hold-60min"   # 1 ghanta poora
        elif not price_stale and price is not None:
            sign = _direction_sign(trade["direction"])
            # Stoploss pehle check (conservative), phir target.
            if sign * (price - trade["stoploss"]) <= 0:
                reason = "stoploss"
            elif sign * (price - trade["target"]) >= 0:
                reason = "target"
        if reason is None and model_fresh:
            # Model beech me exit bole to ghanta poora hone ka
            # intezaar nahi: ulta LO, ya direction chance 45% se
            # neeche. Entry wala hi poll dobara exit nahi karega.
            poll_key = signal_key(now, signal)
            is_new_poll = poll_key != trade.get("signal_key")
            opposite_lo = (
                signal.get("decision") == "LO"
                and signal.get("direction")
                and signal["direction"] != trade["direction"])
            # Hysteresis: chance<45 ek poll par noise ho sakta hai;
            # lagatar MODEL_EXIT_WEAK_POLLS alag poll par hi exit.
            # Ulta LO pakki candle ka faisla hai, wo turant exit hai.
            if is_new_poll and poll_key != trade.get("last_model_poll_key"):
                trade["last_model_poll_key"] = poll_key
                if model_chance is not None and model_chance < MODEL_EXIT_CHANCE:
                    trade["weak_polls"] = int(trade.get("weak_polls") or 0) + 1
                else:
                    trade["weak_polls"] = 0
            chance_fell = int(trade.get("weak_polls") or 0) >= MODEL_EXIT_WEAK_POLLS
            if is_new_poll and (opposite_lo or chance_fell):
                reason = "model-exit"

        # Stuck check: market ek jagah atka hai to premium time se
        # ghatta hai (theta), time waste hai. 25 min baad progress
        # target ki taraf 25% se kam + chance 55% se neeche = exit.
        # Chance 55%+ ho to HOLD; stale model/price par exit nahi.
        progress_frac = None
        if price is not None and not price_stale:
            sign = _direction_sign(trade["direction"])
            distance = abs(trade["target"] - trade["entry_price"])
            if distance > 0:
                progress_frac = (sign * (price - trade["entry_price"])
                                 / distance)
        state["progress_frac"] = (round(progress_frac, 3)
                                  if progress_frac is not None else None)
        state["stuck_warning"] = bool(
            held_min >= STUCK_AFTER_MIN
            and progress_frac is not None
            and progress_frac < STUCK_PROGRESS_FRAC)
        if (reason is None and state["stuck_warning"] and model_fresh
                and model_chance is not None
                and model_chance < STUCK_CHANCE_BELOW):
            reason = "stuck"

        if reason:
            completed, event = _exit_trade(
                state, now, exit_price, reason, price_stale=price_stale)
            events.append(event)
            if reason == "stuck":
                events.append(
                    "ROBOT: market stuck hai, time waste ho raha tha - "
                    "premium time se ghatta hai, isliye bahar aa gaye.")
            return state, events, completed

        # HOLD: wajah saaf likho taaki website par dikhe.
        if state.get("stuck_warning"):
            model_text = ("market stuck lag raha hai (progress kam hai), "
                          + (f"model chance {trade['direction']} "
                             f"{state['model_chance_pct']:.0f}% hai isliye HOLD"
                             if state.get("model_chance_pct") is not None
                             and not state.get("model_stale")
                             else "model reading purani hai, us par exit nahi"))
        elif state.get("model_stale"):
            model_text = "model reading purani hai, us par exit nahi"
        elif state.get("model_chance_pct") is not None:
            model_text = (f"model chance {trade['direction']} "
                          f"{state['model_chance_pct']:.0f}%")
        else:
            model_text = "model chance abhi nahi mila"
        if price is not None:
            sign = _direction_sign(trade["direction"])
            pnl = sign * (price - trade["entry_price"])
            stale_text = " (price purana hai, exit nahi karenge)" \
                if price_stale else ""
            state["hold_reason"] = (
                f"HOLD - price {price:,.2f}, entry se {pnl:+.2f} points, "
                f"target {trade['target']:,.2f}, "
                f"stoploss {trade['stoploss']:,.2f}, {model_text}, "
                f"{state['minutes_left']:.0f} min bache{stale_text}")
        else:
            state["hold_reason"] = (
                f"HOLD - price feed nahi mil raha, {model_text}, "
                "time exit "
                f"({state['minutes_left']:.0f} min) par band hoga")
        state["message"] = state["hold_reason"]
        events.append(f"ROBOT: {state['hold_reason']}")
        return state, events, None

    # ---------------- IDLE: entry mile to lo ----------------
    state["status"] = "IDLE"
    state["trade"] = None
    state["minutes_left"] = None
    state["hold_reason"] = None
    state["progress_frac"] = None
    state["stuck_warning"] = False

    def wait(message):
        state["message"] = message
        return state, events, None

    if now.weekday() >= 5 or not (MARKET_OPEN <= now.time() < MARKET_CLOSE):
        return wait("Market band hai, robot agle trading day chalega")
    if not signal or not signal.get("available"):
        return wait("Robot LO signal ka intezaar kar raha hai")
    if signal.get("decision") != "LO":
        decision = signal.get("decision") or "WAIT"
        return wait(f"Robot intezaar kar raha hai - model abhi {decision} "
                    "bol raha hai, LO aane par paper trade lega")
    if not signal_is_fresh(now, signal):
        return wait("LO signal purana/stale hai, robot entry nahi lega")
    if now.weekday() == EXPIRY_WEEKDAY:
        return wait("Aaj expiry day (Tuesday) hai - premium sabse tez "
                    "ghatta hai, robot nayi entry nahi lega")
    if blocked_dates and today in blocked_dates:
        return wait("Aaj event day blocklist me hai (Budget/RBI jaisi "
                    "badi khabar), robot nayi entry nahi lega")
    if state.get("kill_switch") or float(
            state.get("day_net_points") or 0) <= -DAILY_MAX_LOSS_POINTS:
        state["kill_switch"] = True
        return wait(f"Daily loss limit lag gaya (aaj net "
                    f"{state.get('day_net_points')} points, limit "
                    f"-{DAILY_MAX_LOSS_POINTS:.0f}) - robot band hai")
    if now.time() >= NO_ENTRY_AFTER:
        return wait("14:30 ke baad nayi entry nahi (poora 1 ghanta "
                    "hold 15:30 se pehle mumkin hona chahiye)")
    if state["trades_today"] >= MAX_TRADES_PER_DAY:
        return wait(f"Aaj ke {MAX_TRADES_PER_DAY} paper trade ho gaye, "
                    "robot ruk gaya hai")
    last_exit_at = parse_iso(state.get("last_exit_at"))
    if last_exit_at and (now - last_exit_at) < timedelta(
            minutes=COOLDOWN_MINUTES):
        left = COOLDOWN_MINUTES - (now - last_exit_at).total_seconds() / 60
        return wait(f"Cooldown chal raha hai, {left:.0f} min baad "
                    "nayi entry milegi")
    key = signal_key(now, signal)
    if key == state.get("last_signal_key"):
        return wait("Ye LO signal pehle use ho chuka hai, naye poll "
                    "ka intezaar hai")
    if (signal.get("direction") not in ("upar", "neeche")
            or signal.get("entry") is None
            or signal.get("target") is None
            or signal.get("stoploss") is None):
        return wait("LO signal adhoora hai (entry/target/stoploss "
                    "missing), robot entry nahi lega")

    # Entry LIVE price par, signal ke purane price par nahi.
    # Feed down/stale ho, ya price target/stoploss ke paar nikal
    # gaya ho, to entry skip - jhootha record nahi banega.
    if price is None or price_stale:
        return wait("LO mila par live price fresh nahi hai, robot "
                    "entry nahi lega (purane price par record jhootha hoga)")
    sign = _direction_sign(signal["direction"])
    if sign * (price - float(signal["target"])) >= 0:
        return wait("LO mila par price target ke paar nikal gaya, "
                    "entry skip (chase nahi karenge)")
    if sign * (price - float(signal["stoploss"])) <= 0:
        return wait("LO mila par price stoploss ke paar hai, entry skip")
    slip = round(price - float(signal["entry"]), 2)
    label, option_type, strike = _option_parts(signal)
    trade = {
        "entry_time": iso(now),
        "direction": signal["direction"],
        "option_label": label,
        "option_type": option_type,
        "strike": strike,
        "entry_price": float(price),
        "signal_entry_price": float(signal["entry"]),
        "entry_slippage_pts": slip,
        "target": float(signal["target"]) + slip,
        "stoploss": float(signal["stoploss"]) + slip,
        "trade_id": hashlib.sha1(
            f"{iso(now)}|{key}".encode()).hexdigest()[:16],
        "weak_polls": 0,
        "last_model_poll_key": key,
        "chance_pct": signal.get("chance_pct"),
        "signal_poll_time": signal.get("poll_time"),
        "signal_entry_time": signal.get("entry_time"),
        "signal_key": key,
        "max_exit_time": iso(now + timedelta(minutes=MAX_HOLD_MINUTES)),
    }
    state["status"] = "IN_TRADE"
    state["trade"] = trade
    state["trades_today"] += 1
    state["last_signal_key"] = key
    state["minutes_left"] = float(MAX_HOLD_MINUTES)
    state["model_chance_pct"] = signal.get("chance_pct")
    state["model_decision"] = signal.get("decision")
    state["model_poll_time"] = signal.get("poll_time")
    state["model_stale"] = False
    state["message"] = (
        f"Paper trade liya: {label or signal['direction']} "
        f"entry {trade['entry_price']:,.2f}, "
        f"target {trade['target']:,.2f}, "
        f"stoploss {trade['stoploss']:,.2f}, max hold 60 min")
    state["hold_reason"] = state["message"]
    events.append(
        f"ROBOT: LO mila, paper trade liya - {label or signal['direction']} "
        f"entry {trade['entry_price']:,.2f} target {trade['target']:,.2f} "
        f"stoploss {trade['stoploss']:,.2f} "
        f"chance {signal.get('chance_pct')}%. "
        "Ab HOLD, max 60 min, model exit bole to turant bahar. Paper only.")
    return state, events, None


def run_tick(now=None, state_path=STATE_PATH, trades_path=TRADES_PATH,
             log_path=LOG_PATH, price_fn=fetch_price_any,
             signal_fn=None):
    """Asli ek tick: lock, state load, CSV se count, tick, save.

    Do process ek saath tick nahi kar sakte (flock). trades_today /
    day net / cooldown CSV se bante hain, state corrupt ho tab bhi
    count sach rehta hai.
    """
    now = now or now_ist()
    os.makedirs(DATA, exist_ok=True)
    lock_path = os.path.join(os.path.dirname(state_path) or DATA,
                             "robot.lock")
    lock_f = open(lock_path, "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("ROBOT: dusra robot process chal raha hai, tick skip.",
              flush=True)
        return load_state(state_path), [], None
    try:
        state = load_state(state_path)
        today = now.date().isoformat()
        csv_count, csv_net, csv_last_exit = csv_day_stats(trades_path, today)
        if state.get("status") != "IN_TRADE":
            # CSV sach hai; khula trade state me hai to uska count
            # state wala hi rahega (CSV me wo abhi hai nahi).
            state["trades_today"] = max(csv_count,
                                        int(state.get("trades_today") or 0)
                                        if state.get("trades_today_date") == today
                                        else csv_count)
            state["trades_today_date"] = today
            state["day_net_points"] = csv_net
            state["kill_switch"] = csv_net <= -DAILY_MAX_LOSS_POINTS
            if csv_last_exit and not state.get("last_exit_at"):
                state["last_exit_at"] = csv_last_exit
        signal = signal_fn() if signal_fn else latest_signal(log_path)
        price, price_time = price_fn()
        state, events, completed = tick(
            state, now, signal, price, price_time,
            blocked_dates=load_blocked_dates())
        if completed:
            append_trade(completed, trades_path)
        save_state(state, state_path)
        for event in events:
            print(event, flush=True)
        return state, events, completed
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()


def mode_live():
    print("=== Robot paper trader (paper only, no real money) ===",
          flush=True)
    while True:
        now = now_ist()
        if now.weekday() >= 5:
            print("ROBOT: weekend hai, market band. Ruk raha hu.",
                  flush=True)
            return 0
        if now.time() < MARKET_OPEN:
            wait_s = (datetime.combine(now.date(), MARKET_OPEN, IST)
                      - now).total_seconds()
            print(f"ROBOT: market {MARKET_OPEN} par khulega, "
                  f"{wait_s / 60:.0f} min intezaar.", flush=True)
            time.sleep(min(wait_s, 300))
            continue
        if now.time() >= MARKET_CLOSE:
            # Aakhri tick taaki khula trade band ho jaye, phir ruk jao.
            run_tick(now)
            print("ROBOT: market band, din ka kaam khatam.", flush=True)
            return 0
        try:
            run_tick(now)
        except Exception as exc:  # ek kharab tick par robot nahi marna chahiye
            print(f"ROBOT: tick me gadbad ({type(exc).__name__}: {exc}), "
                  "agle minute phir try karunga.", flush=True)
        time.sleep(TICK_SECONDS)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Paper-trading robot: LO par entry, HOLD, "
                    "target/stoploss/60-min/model-exit par EXIT (paper only)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true",
                       help="market hours me har 15s tick")
    group.add_argument("--once", action="store_true",
                       help="sirf ek tick")
    group.add_argument("--status", action="store_true",
                       help="robot state JSON print karo")
    args = parser.parse_args(argv)
    os.makedirs(DATA, exist_ok=True)
    if args.status:
        print(json.dumps(load_state(), indent=2))
        return 0
    if args.once:
        state, _, _ = run_tick()
        print(json.dumps(state, indent=2))
        return 0
    return mode_live()


if __name__ == "__main__":
    sys.exit(main())
