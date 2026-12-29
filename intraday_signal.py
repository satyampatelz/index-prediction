"""Live intraday indicator (PAPER only - no real money, no login).

What it does, in simple words:
  Every 5 minutes it looks at the last completed 5-minute candle,
  trains a small model on the last ~55 trading days, and says one of
  three things for NIFTY for the next 20 minutes:
      LO (upar / neeche)  = paper trade lene layak signal
      RUKO                = abhi time jaldi hai, 13:30 ke baad dekho
      MAT LO              = signal kamzor hai, mat lo
  With entry price, target, stoploss, exit-by time and chance %.
  LO upar = CALL (CE), LO neeche = PUT (PE), strike = ATM (spot ke
  sabse paas wala 50-point strike). Premium move sirf delta ~0.5 ka
  ANDAAZ (estimate) hai - live premium price kabhi invent nahi karte;
  recorded option-chain snapshot usi din ka ho to wahi dikhate hain,
  source/time ke saath. Expiry day (NIFTY weekly expiry Tuesday;
  holiday par shift ho sakta hai, wo yahan pata nahi chalta) dopahar
  me premium theta se bahut tez pighalta hai - strong warning aati
  hai. MAT LO / RUKO par koi CALL/PUT nahi dikhta.

Why only NIFTY, only afternoon? (7 improvement rounds, 2026-12-28/29;
  log: index-prediction-experiments/intraday_rounds_log.txt)
  Final config = NIFTY, 61 features (53 rich + 8 move-size), ExtraTrees
  averaged over 5 seeds (42/7/123/2024/99), signal candle at/after
  13:30, chance >= 55%, target/SL = 2.0x/1.0x predicted |move|.
  Test (26 days, 19 Nov-28 Dec 2026, purged walk-forward): 306 signals,
  confident direction 61.4% correct, gross +2.12bp/signal with barrier
  exits, net +0.12bp after 2bp cost, -2.88bp after 5bp cost. So even
  the best config is about break-even after tiny costs and negative
  after realistic costs - a paper-trading learning tool, NOT a money
  guarantee.
  SENSEX is shown for information only ("sirf jaankari, signal band"):
  same config gave 55.2% confident, gross +0.23bp, net -1.77bp after
  2bp - weaker and net negative, so it never says LO. BANKNIFTY gets
  NO signal (anti-predictive, confident ~44-47% correct); it is only
  an input feature. Morning signals were anti-predictive in the
  rounds (Round 6), so before 13:30 it NEVER says LO. Expiry/day-of-
  week features and top-k feature pruning were tested and rejected.

Rules / thresholds (documented, fixed - not tuned on live data):
  - LO only for NIFTY, signal candle start at/after 13:30 IST,
    exit-by <= 15:30, model chance >= 55%.
  - Before 13:30: NEVER LO. RUKO if chance >= 55%, else MAT LO.
  - SENSEX: always MAT LO (information only, see above).
  - Predicted |move| for next 20m comes from an ExtraTrees regressor
    (same 61 features, trained on |next-20m return| in bp, seed 42),
    exactly as in the rounds. It is clipped to 5-15bp so one wild
    prediction cannot make a silly target (rounds median was 10bp;
    the clip only trims tails). If the raw predicted move is tiny
    (< 4.5bp), MAT LO - costs would eat the whole move.
  - Target = 2.0 x predicted |move|, stoploss = 1.0 x predicted
    |move| (Round 4 winner on validation). Hold max 20 minutes.
    Honest note: target rarely hits - in the test, of 306 signals
    only 20 hit target, 78 hit stoploss, 208 exited on time. The
    20-minute time exit is the normal exit.
  - Displayed chance is capped at 65%: calibration (Round 7) showed
    stated 65-70% was right only ~54% of the time, so treat anything
    at the cap as about 60%, not 65%+. Paper log me chance_pct capped
    hai aur chance_raw_pct uncapped (asal model chance) - calibration
    baad me raw se check hogi.
  - STALENESS: market hours me last candle ka entry_time ab se
    7 minute se zyada purana ho to RUKO ("data purana hai") - purane
    data par LO kabhi nahi, paper log me kabhi nahi jata. Market
    band hone par --once sirf HYPOTHETICAL/PAST signal dikhata hai
    (last din ki last candle), wo bhi paper log me nahi jata.
  - Exit at target, stoploss, or exit-by time, whichever first. If
    target and stoploss both hit in the same 5-min candle, we count
    STOPLOSS first (conservative).
  - Paper cost estimate: 5 bp (0.05%) round trip on index price,
    deducted in net_points_after_cost. On NIFTY ~25,350 that is
    ~12.7 points per trade. Real option/future costs differ.

No-lookahead rule:
  Features at candle t use only data up to candle t. Entry time is the
  close of candle t (t + 5 min), entry price is that close, exit-by is
  entry + 20 min. Training uses only days BEFORE the signal day.
  check_no_lookahead() proves it: rebuild features on data truncated
  at time T and compare with the full-data features at T.
  (One fix vs the v2 experiment: opening-range features there used the
  full first 15/30 min even for the first candles. Here the opening
  range only uses candles up to t, so morning rows are clean too.)

Data: public Yahoo Finance 5m bars, no login. Fresh fetch each run;
if fetch fails, the cached CSV in data/ is used and a warning is shown.

Usage:
  .venv/bin/python intraday_signal.py --once
  .venv/bin/python intraday_signal.py --live
  .venv/bin/python intraday_signal.py --replay 2026-12-28
  .venv/bin/python intraday_signal.py --backtest
  .venv/bin/python intraday_signal.py --check
  .venv/bin/python intraday_signal.py --selftest
"""

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, time as dtime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

IST = ZoneInfo("Asia/Kolkata")

import functools
print = functools.partial(print, flush=True)  # live mode me turant dikhe
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
LOG_PATH = os.path.join(DATA, "paper_signals.csv")
LOG_COLS = ["timestamp", "index", "signal", "entry", "target", "stoploss",
            "exit_by", "chance_pct", "chance_raw_pct", "outcome",
            "exit_price", "points",
            "net_points_after_cost", "option_type", "strike",
            "premium_est_points"]

# Symbols: NIFTY is the only tradable signal. SENSEX is shown for
# information only (always MAT LO). BANKNIFTY is feature-only.
INDICES = {"NIFTY": "^NSEI", "SENSEX": "^BSESN"}
FEATURE_ONLY = {"BANKNIFTY": "^NSEBANK", "VIX": "^INDIAVIX"}
SECTORS = {"IT": "^CNXIT", "FMCG": "^CNXFMCG", "AUTO": "^CNXAUTO",
           "PHARMA": "^CNXPHARMA", "METAL": "^CNXMETAL",
           "ENERGY": "^CNXENERGY", "PSUBANK": "^CNXPSUBANK",
           "REALTY": "^CNXREALTY"}
USDINR_SYMBOLS = ["USDINR=X", "INR=X"]  # try first, fall back to second

TRAIN_DAYS = 55          # live / once / replay training window (days)
BACKTEST_TRAIN_DAYS = 40  # backtest needs test days left from ~60d history
AFTERNOON_MIN = 13 * 60 + 30   # signal candle start >= 13:30
CHANCE_LO = 55.0         # afternoon LO threshold (%)
CHANCE_RUKO = 55.0       # before 13:30, RUKO if chance at least this
CHANCE_DISPLAY_CAP = 65.0  # calibration: above this, model overconfident
STALE_MAX_MINUTES = 7.0  # entry_time isse purana (market hours) -> RUKO
SEEDS = [42, 7, 123, 2024, 99]  # 5-seed ExtraTrees average (Round 1)
MIN_MOVE_BP = 4.5        # raw predicted |move| below this -> MAT LO
PRED_MOVE_CLIP_BP = (5.0, 15.0)  # clip predicted |move| (median ~10bp)
TARGET_MULT = 2.0        # target = 2.0 x predicted |move| (Round 4)
SL_MULT = 1.0            # stoploss = 1.0 x predicted |move|
COST_BP = 5.0            # paper round-trip cost, basis points of price
HOLD_MIN = 20            # max hold minutes
STRIKE_STEP = 50         # NIFTY strikes har 50 points par
DELTA_EST = 0.5          # ATM delta ka andaaz (estimate, asal alag hoga)
# NIFTY lot size 65 - Dec 2026 ke NSE market-lot file se kai sources
# me confirm (checked 2026-12-29). Lot size badalta rehta hai, isliye
# ye sirf paper andaaz ke liye hai; asal trade se pehle phir check karo.
LOT_SIZE = 65
EXPIRY_WEEKDAY = 1       # Tuesday (Mon=0); holiday shift yahan unknown


# ---------------------------------------------------------------- data
def now_ist():
    return datetime.now(IST)


def cache_path(symbol):
    name = symbol.replace("^", "").replace("=", "_")
    return os.path.join(DATA, f"{name}_5m_60d.csv")


def read_cache(symbol):
    path = cache_path(symbol)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("Asia/Kolkata")
    return df.set_index("date").sort_index()


def fetch_yahoo(symbol, range_="60d"):
    """One fresh Yahoo chart fetch of 5m bars. Raises on failure."""
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/"
           + urllib.parse.quote(symbol)
           + f"?range={range_}&interval=5m&includePrePost=false")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as r:
        data = json.load(r)
    res = data["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame(
        {"open": q["open"], "high": q["high"], "low": q["low"],
         "close": q["close"], "volume": q.get("volume")},
        index=pd.to_datetime(res["timestamp"], unit="s", utc=True)
        .tz_convert("Asia/Kolkata"))
    df.index.name = "date"
    return df.dropna(subset=["close"]).sort_index()


def fetch_symbol(symbol, fresh=True):
    """Fresh fetch with 2 tries; fall back to cache with a warning.
    Returns (df, warnings)."""
    warnings = []
    cached = read_cache(symbol)
    if fresh:
        # Cache hai to sirf last 5 din fresh lao aur merge karo (fast,
        # Yahoo par load kam). Cache nahi hai to pura 60d lao.
        span_days = (cached.index.max() - cached.index.min()).days if cached is not None and len(cached) else 0
        range_ = "5d" if span_days >= 80 else "60d"
        for attempt in range(2):
            try:
                df = fetch_yahoo(symbol, range_=range_)
                if cached is not None and range_ == "5d":
                    df = pd.concat([cached, df])
                    df = df[~df.index.duplicated(keep="last")].sort_index()
                    df = df[df.index >= df.index.max() - pd.Timedelta(days=100)]
                if len(df) > 500:
                    df.to_csv(cache_path(symbol))  # keep cache current
                return df, warnings
            except Exception as e:
                if attempt == 0:
                    time.sleep(2)
                else:
                    if cached is not None:
                        warnings.append(
                            f"{symbol} fresh fetch fail "
                            f"({type(e).__name__}: {e}) - cache use kar "
                            "raha hu, data purana ho sakta hai")
                    else:
                        warnings.append(
                            f"{symbol} fresh fetch fail "
                            f"({type(e).__name__}: {e}) - cache bhi "
                            "nahi hai")
    if cached is None and not fresh:
        warnings.append(f"{symbol}: cache nahi mila")
    return cached, warnings


def session(df):
    """Keep only market hours 9:15-15:25 candle starts, Mon-Fri."""
    if df is None:
        return None
    mins = df.index.hour * 60 + df.index.minute
    return df[(mins >= 555) & (mins < 930) & (df.index.day_of_week < 5)].copy()


def load_all(fresh=True):
    """Fetch every symbol we need (parallel, fast).
    Returns (bars dict, warnings list)."""
    from concurrent.futures import ThreadPoolExecutor
    warnings = []
    bars = {}
    symbols = {**INDICES, **FEATURE_ONLY, **SECTORS}
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(zip(symbols,
                           pool.map(lambda s: fetch_symbol(s, fresh),
                                    symbols.values())))
    for name, (df, w) in results.items():
        bars[name] = session(df)
        warnings.extend(w)
    # USDINR: try USDINR=X first, then INR=X (warning sirf dono fail par)
    usdinr = None
    for sym in USDINR_SYMBOLS:
        df, tmp_warnings = fetch_symbol(sym, fresh=fresh)
        usdinr = session(df)
        if usdinr is not None and len(usdinr) > 100:
            warnings.extend(w for w in tmp_warnings if "cache use" in w)
            break
    else:
        warnings.append("USDINR: dono symbol fail, feature missing rahega")
    bars["USDINR"] = usdinr
    return bars, warnings


def print_warnings(warnings):
    for w in warnings:
        print(f"  [warning] {w}")


# ------------------------------------------------------------ features
def logret(s):
    """5m log return, NaN on the first candle of each day."""
    r = np.log(s / s.shift(1))
    same_day = s.index.date == np.roll(s.index.date, 1)
    return r.where(same_day)


def aligned_close(df, index, limit):
    """Close series put on the index timestamps, forward-filled a few
    candles only (past values only, so no lookahead)."""
    if df is None:
        return pd.Series(np.nan, index=index)
    return df["close"].reindex(index, method="ffill", limit=limit)


def build_features(name, bars):
    """Rich features matching experiment_intraday_v2.py build().

    Returns (df, feature_names). df also has close, mins_open,
    ret_20 / y_20 (next-20m target, training only).
    """
    df = bars[name].copy()
    c = df["close"]
    dates = df.index.date
    day = df.groupby(dates)
    df["ret1"] = logret(c)
    mins = (df.index.hour * 60 + df.index.minute) - 555
    df["mins_open"] = mins

    # ---- baseline features (b_*) ----
    for k in [1, 2, 3, 6]:
        df[f"b_ret{k}"] = day["ret1"].transform(
            lambda s: s.rolling(k, min_periods=1).sum())
    df["b_range"] = (df["high"] - df["low"]) / c
    df["b_atr"] = day["b_range"].transform(
        lambda s: s.rolling(14, min_periods=3).mean())
    tp = (df["high"] + df["low"] + c) / 3
    vwap = tp.groupby(dates).transform(lambda s: s.expanding().mean())
    df["b_vwap_dev"] = tp / vwap - 1
    df["b_from_open"] = c / day["open"].transform("first") - 1
    df["b_from_high"] = c / day["high"].transform(
        lambda s: s.expanding().max()) - 1
    df["b_from_low"] = c / day["low"].transform(
        lambda s: s.expanding().min()) - 1
    df["b_tod_sin"] = np.sin(2 * np.pi * mins / 375)
    df["b_tod_cos"] = np.cos(2 * np.pi * mins / 375)

    def rsi(s):
        d = s.diff()
        up = d.clip(lower=0).rolling(14, min_periods=3).mean()
        dn = (-d.clip(upper=0)).rolling(14, min_periods=3).mean()
        return 100 - 100 / (1 + up / dn.replace(0, np.nan))
    df["b_rsi"] = day["close"].transform(rsi)
    ema_f = day["close"].transform(lambda s: s.ewm(span=6, adjust=False).mean())
    ema_s = day["close"].transform(lambda s: s.ewm(span=13, adjust=False).mean())
    df["b_ema_diff"] = ema_f / ema_s - 1
    # previous day close from our own 5m bars (last candle of prev day)
    prev_close = day["close"].last().shift(1)
    pc = pd.Series(dates, index=df.index).map(prev_close).values
    df["b_gap"] = day["open"].transform("first").values / pc - 1

    # opening range, NO-LOOKAHEAD version: range uses candles up to t only
    or_hi, or_lo = {}, {}
    for om in [15, 30]:
        hi = df["high"].where(mins < om).groupby(dates).transform(
            lambda s: s.expanding().max().ffill())
        lo = df["low"].where(mins < om).groupby(dates).transform(
            lambda s: s.expanding().min().ffill())
        or_hi[om], or_lo[om] = hi, lo
    df["b_breakout15"] = ((c > or_hi[15]).astype(float)
                          - (c < or_lo[15]).astype(float))

    others = [n for n in ["NIFTY", "SENSEX", "BANKNIFTY"] if n != name]
    other_ret = {}
    for oname in others:
        oret = logret(aligned_close(bars.get(oname), df.index, limit=2))
        other_ret[oname] = oret
        df[f"b_ret_{oname}"] = oret
    vix_close = aligned_close(bars.get("VIX"), df.index, limit=3)
    df["b_vix"] = vix_close
    df["b_vix_chg"] = logret(vix_close)
    base_feats = [x for x in df.columns if x.startswith("b_")]

    # ---- rich features (r_*) ----
    for k, lab in [(1, "5m"), (3, "15m"), (6, "30m"), (12, "60m")]:
        df[f"r_ret_{lab}"] = day["ret1"].transform(
            lambda s: s.rolling(k, min_periods=1).sum())
    df["r_vwap_slope"] = vwap / vwap.groupby(dates).shift(3) - 1
    df["r_vwap_dev_atr"] = df["b_vwap_dev"] / df["b_atr"].replace(0, np.nan)
    first_close = day["close"].transform("first")
    for om in [15, 30]:
        df[f"r_or{om}_pos"] = (c - or_lo[om]) / (or_hi[om] - or_lo[om]).replace(0, np.nan)
        df[f"r_or{om}_width"] = (or_hi[om] - or_lo[om]) / first_close
    df["r_rv_30m"] = day["ret1"].transform(
        lambda s: s.rolling(6, min_periods=3).std())
    df["r_rv_60m"] = day["ret1"].transform(
        lambda s: s.rolling(12, min_periods=4).std())
    df["r_rv_ratio"] = df["r_rv_30m"] / df["r_rv_60m"].replace(0, np.nan)
    df["r_range_ratio"] = df["b_range"] / df["b_atr"].replace(0, np.nan)
    df["r_range_3"] = (day["b_range"].transform(
        lambda s: s.rolling(3, min_periods=1).mean())
        / df["b_atr"].replace(0, np.nan))

    def runlen(s):
        out, cur = [], 0
        for v in s:
            if pd.isna(v) or v == 0:
                cur = 0
            elif cur != 0 and (v > 0) == (cur > 0):
                cur += 1 if v > 0 else -1
            else:
                cur = 1 if v > 0 else -1
            out.append(max(-6, min(6, cur)))
        return pd.Series(out, index=s.index)
    df["r_run"] = day["ret1"].transform(runlen)
    df["r_ema_state"] = np.sign(df["b_ema_diff"])
    df["r_ema_slope"] = df["b_ema_diff"] - df.groupby(dates)["b_ema_diff"].shift(3)
    df["r_body"] = (c - df["open"]) / c
    df["r_upper_wick"] = (df["high"] - np.maximum(c, df["open"])) / c
    df["r_lower_wick"] = (np.minimum(c, df["open"]) - df["low"]) / c
    df["r_close_pos"] = (c - df["low"]) / (df["high"] - df["low"]).replace(0, np.nan)
    for oname in others:
        oret = other_ret[oname]
        df[f"r_lag_{oname}"] = oret.groupby(dates).shift(1)
        df[f"r_rs_{oname}"] = df["b_ret3"] - oret.groupby(dates).transform(
            lambda s: s.rolling(3, min_periods=1).sum())
    sec_rets = []
    for sname in SECTORS:
        sr = logret(aligned_close(bars.get(sname), df.index, limit=3))
        sec_rets.append(sr.rename(sname))
    S = pd.concat(sec_rets, axis=1)
    df["r_sec_mean"] = S.mean(axis=1)
    df["r_sec_breadth"] = (S > 0).mean(axis=1)
    df["r_sec_disp"] = S.std(axis=1)
    df["r_sec_lag_mean"] = df["r_sec_mean"].groupby(dates).shift(1)
    usdinr_chg = logret(aligned_close(bars.get("USDINR"), df.index, limit=6))
    df["r_usdinr_chg"] = usdinr_chg
    df["r_usdinr_30m"] = usdinr_chg.groupby(dates).transform(
        lambda s: s.rolling(6, min_periods=1).sum())
    df["r_vix_30m"] = df["b_vix_chg"].groupby(dates).transform(
        lambda s: s.rolling(6, min_periods=1).sum())

    # ---- move-size features (m_*, 8) - same as rounds experiment
    # experiment_intraday_move.add_move_features; all use candles up to t
    df["m_rv_15m"] = day["ret1"].transform(
        lambda s: s.rolling(3, min_periods=2).std())
    df["m_rv_120m"] = day["ret1"].transform(
        lambda s: s.rolling(24, min_periods=6).std())
    df["m_day_range"] = (day["high"].transform(lambda s: s.expanding().max())
                         / day["low"].transform(lambda s: s.expanding().min())
                         - 1)
    df["m_range_compress"] = (
        day["b_range"].transform(lambda s: s.rolling(3, min_periods=1).mean())
        / day["b_range"].transform(
            lambda s: s.rolling(12, min_periods=4).mean()).replace(0, np.nan))
    df["m_atr_chg"] = df["b_atr"] / day["b_atr"].shift(6) - 1
    df["m_absret_15m"] = day["ret1"].transform(
        lambda s: s.abs().rolling(3, min_periods=1).sum())
    df["m_absret_60m"] = day["ret1"].transform(
        lambda s: s.abs().rolling(12, min_periods=1).sum())
    df["m_mins"] = df["mins_open"] / 375.0

    feats = (base_feats + [x for x in df.columns if x.startswith("r_")]
             + [x for x in df.columns if x.startswith("m_")])  # 61 total
    # target: next 20m (4 candles), must complete same day (training only)
    fut = c.shift(-4)
    ok = np.roll(dates, -4) == dates
    df["ret_20"] = np.where(ok, np.log(fut / c), np.nan)
    df["y_20"] = np.where(df["ret_20"].notna(),
                          (df["ret_20"] > 0).astype(float), np.nan)
    return df, feats


def check_no_lookahead(bars, name="NIFTY"):
    """Rebuild features with data truncated at T; features at/before T
    must be identical. Returns (ok, message)."""
    df_full, feats = build_features(name, bars)
    days = sorted(set(df_full.index.date))
    if len(days) < 3:
        return False, "data bahut kam hai self-check ke liye"
    test_day = days[-2]
    rows = df_full[df_full.index.date == test_day]
    cutoff = rows.index[len(rows) // 2]  # a mid-day candle
    truncated = {k: (v[v.index <= cutoff] if v is not None else None)
                 for k, v in bars.items()}
    df_trunc, _ = build_features(name, truncated)
    check_rows = [cutoff] + list(rows.index[:3])
    for t in check_rows:
        a = df_full.loc[t, feats].astype(float).values
        b = df_trunc.loc[t, feats].astype(float).values
        same = np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True)
        if not same:
            bad = [feats[i] for i in range(len(feats))
                   if not (np.isnan(a[i]) and np.isnan(b[i]))
                   and abs(a[i] - b[i]) > 1e-9]
            return False, f"LOOKAHEAD mila {name} {t}: {bad}"
    return True, (f"{name}: {len(feats)} features, cutoff {cutoff} tak "
                  "truncate karke bhi same values - no lookahead OK")


# --------------------------------------------------------------- model
def train_model(name, df, feats, before_date, train_days=TRAIN_DAYS):
    """Train on the last `train_days` trading days strictly before
    before_date (purge: no same-day training, targets complete same day).
    Returns (direction_models, move_regressor): ExtraTrees averaged
    over 5 seeds + ExtraTrees regressor for predicted |move| in bp.
    Same config for NIFTY and SENSEX (SENSEX is information-only)."""
    d = df[df.index.date < before_date].dropna(subset=feats + ["y_20"])
    days = sorted(set(d.index.date))[-train_days:]
    d = d[np.isin(d.index.date, days)]
    if len(d) < 500:
        raise ValueError(f"{name}: training data kam hai ({len(d)} rows)")
    X, y = d[feats].values, d["y_20"].values.astype(int)
    models = []
    for seed in SEEDS:
        m = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=20,
                                 max_features=0.6, n_jobs=-1,
                                 random_state=seed)
        m.fit(X, y)
        models.append(m)
    reg = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=20,
                              max_features=0.6, n_jobs=-1, random_state=42)
    reg.fit(X, d["ret_20"].abs().values * 1e4)  # |move| in bp
    return models, reg


def predict_p(models, row, feats):
    """Average P(up in next 20m) over the model(s)."""
    x = row[feats].values.astype(float).reshape(1, -1)
    return float(np.mean([m.predict_proba(x)[0, 1] for m in models]))


# -------------------------------------------------------------- signal
def make_signal(name, df, feats, models, bar_time, move_reg=None):
    """Build one signal dict from the candle starting at bar_time."""
    row = df.loc[bar_time]
    entry_time = bar_time + timedelta(minutes=5)   # candle close
    exit_by = entry_time + timedelta(minutes=HOLD_MIN)
    entry = float(row["close"])
    sig = {"index": name, "bar_time": bar_time, "entry_time": entry_time,
           "exit_by": exit_by, "entry": entry}

    if row[feats].isna().any():
        sig.update(decision="MAT LO", chance=None, direction=None,
                   reason="data adhoora hai (kuch features missing)")
        return sig

    p_up = predict_p(models, row, feats)
    direction = "upar" if p_up >= 0.5 else "neeche"
    chance = max(p_up, 1 - p_up) * 100

    # predicted |move| next 20m (bp) from the move regressor, as in
    # the rounds; fall back to recent realised vol if no regressor
    if move_reg is not None:
        x = row[feats].values.astype(float).reshape(1, -1)
        pred_move_bp_raw = float(move_reg.predict(x)[0])
    else:
        rv = row["r_rv_60m"]
        pred_move_bp_raw = (0.7 * float(row["b_atr"]) if pd.isna(rv) or rv <= 0
                            else 1.6 * float(rv)) * 1e4
    pred_move_bp = min(max(pred_move_bp_raw, PRED_MOVE_CLIP_BP[0]),
                       PRED_MOVE_CLIP_BP[1])
    exp_move_pts = entry * pred_move_bp / 1e4
    target_pts = max(5, round(entry * TARGET_MULT * pred_move_bp / 1e4))
    sl_pts = max(4, round(entry * SL_MULT * pred_move_bp / 1e4))
    sign = 1 if direction == "upar" else -1
    chance_disp = min(chance, CHANCE_DISPLAY_CAP)

    sig.update(p_up=p_up, direction=direction, chance=chance,
               chance_disp=chance_disp, pred_move_bp=pred_move_bp,
               pred_move_bp_raw=pred_move_bp_raw,
               exp_move_pts=exp_move_pts, target_pts=target_pts,
               sl_pts=sl_pts, target=entry + sign * target_pts,
               stoploss=entry - sign * sl_pts)
    if name == "NIFTY":
        # upar = CALL (CE), neeche = PUT (PE), strike = ATM.
        # Ye fields sirf LO par dikhte/log hote hain; MAT LO / RUKO
        # par CALL/PUT nahi dikhate.
        opt = option_for(direction, entry)
        sig.update(option_type=opt["option_type"], strike=opt["strike"],
                   option_label=opt["label"])

    afternoon = (bar_time.hour * 60 + bar_time.minute) >= AFTERNOON_MIN
    if name != "NIFTY":
        sig.update(decision="MAT LO",
                   reason="sirf jaankari, signal band hai - rounds me "
                          "SENSEX kamzor aur net negative nikla "
                          "(confident ~55% sahi, cost ke baad minus), "
                          "isliye SENSEX par LO nahi dete")
    elif exit_by.time() > dtime(15, 30):
        sig.update(decision="MAT LO",
                   reason="din khatam hone wala hai, 20 min nahi bache")
    elif pred_move_bp_raw < MIN_MOVE_BP:
        sig.update(decision="MAT LO",
                   reason=f"predicted move bahut chhota hai "
                          f"(~{entry * pred_move_bp_raw / 1e4:.0f} points), "
                          "cost kha jayega")
    elif afternoon and chance >= CHANCE_LO:
        sig.update(decision="LO",
                   reason=f"13:30 ke baad hai aur chance {chance_disp:.0f}% "
                          f">= {CHANCE_LO:.0f}%")
    elif not afternoon and chance >= CHANCE_RUKO:
        sig.update(decision="RUKO",
                   reason="abhi 13:30 se pehle hai - subah ke signals "
                          "experiments me ulta padte the, isliye subah "
                          "LO kabhi nahi; 13:30 ke baad dekho")
    elif afternoon:
        sig.update(decision="MAT LO",
                   reason=f"chance kam hai ({chance_disp:.0f}% < "
                          f"{CHANCE_LO:.0f}%)")
    else:
        sig.update(decision="MAT LO",
                   reason=f"13:30 se pehle hai aur chance bhi kam hai "
                          f"({chance_disp:.0f}%)")
    return sig


def signal_age_minutes(sig, now):
    """Entry time ab se kitne minute purana hai (negative = future)."""
    return (now - sig["entry_time"]).total_seconds() / 60.0


def is_stale(sig, now):
    """Market-hours live signal ke liye: entry_time 7 minute se
    zyada purana hai to data stale hai."""
    return signal_age_minutes(sig, now) > STALE_MAX_MINUTES


def apply_staleness(sig, now):
    """Stale live signal ko RUKO bana do (copy par, asal sig nahi
    badalta). Market band hypothetical par ye NAHI lagana hai - wo
    pehle se past/hypothetical label ke saath dikhta hai aur log me
    nahi jata. Stale sig kabhi LO nahi rehta, isliye append bhi
    nahi hota (append_signal me dusri safety bhi hai)."""
    age = signal_age_minutes(sig, now)
    if age <= STALE_MAX_MINUTES:
        return sig
    stale = dict(sig)
    stale.update(
        decision="RUKO", stale=True,
        reason=f"data purana hai - last candle ka entry time "
               f"{sig['entry_time'].strftime('%H:%M')} tha, ab "
               f"{now.strftime('%H:%M')} hai ({age:.0f} minute purana, "
               f"limit {STALE_MAX_MINUTES:.0f} minute). Purane data "
               f"par LO nahi dete aur paper log me nahi gaya. Data "
               f"fresh aane par phir dekho.")
    return stale


def missing_index_data(bars):
    """INDICES me se jinka data None/khaali hai unke naam. No-cache +
    no-network par ye khaali nahi hoga - wahan crash ki jagah saaf
    Hinglish error dena hai."""
    return [name for name in INDICES
            if bars.get(name) is None or len(bars[name]) == 0]


def print_no_data_error(missing):
    print(f"ERROR: data nahi mila ({', '.join(missing)}) - internet "
          "se fresh data bhi nahi aaya aur cache bhi nahi hai. "
          "Signal nahi de sakta, paper log me kuch nahi gaya. "
          "Internet check karke phir chalao.")


def atm_strike(spot):
    """Spot ke sabse paas wala 50-point strike (ATM)."""
    import math
    return int(math.floor(spot / STRIKE_STEP + 0.5) * STRIKE_STEP)


def option_for(direction, spot):
    """Upar = CALL (CE), neeche = PUT (PE), strike = ATM."""
    strike = atm_strike(spot)
    if direction == "upar":
        return {"option_type": "CE", "strike": strike,
                "label": f"CALL lo: {strike} CE"}
    return {"option_type": "PE", "strike": strike,
            "label": f"PUT lo: {strike} PE"}


def is_expiry_day(day):
    """NIFTY weekly expiry Tuesday. Holiday par expiry shift ho sakti
    hai - wo yahan pata nahi chalta, isliye ye sirf weekday andaaz hai."""
    return day.weekday() == EXPIRY_WEEKDAY


_premium_cache = {}


def recorded_atm_premium(day, strike, option_type):
    """record_data.py ke option-chain snapshot se ATM premium, sirf
    jab snapshot ka NSE timestamp usi din ka ho. Purana snapshot ya
    file na ho to None - premium price kabhi invent nahi karte.
    Returns (premium, nse_timestamp_text, expiry_text) ya None."""
    key = (str(day), strike, option_type)
    if key in _premium_cache:
        return _premium_cache[key]
    result = None
    path = os.path.join(DATA, "recorded", str(day),
                        "option_chain_nifty_raw.json")
    try:
        with open(path) as f:
            payload = json.load(f)
        records = payload.get("records", {})
        ts_text = records.get("timestamp", "")
        ts_day = datetime.strptime(ts_text, "%d-%b-%Y %H:%M:%S").date()
        if ts_day == day:
            for row in records.get("data", []):
                if row.get("strikePrice") == strike:
                    leg = row.get(option_type) or {}
                    premium = leg.get("lastPrice")
                    if premium:
                        result = (float(premium), ts_text,
                                  leg.get("expiryDate", ""))
                    break
    except Exception:
        result = None
    _premium_cache[key] = result
    return result


def option_lines(sig):
    """LO signal ke CALL/PUT + premium andaaz + theta lines.
    Sirf NIFTY LO ke liye bulaya jata hai."""
    opt = option_for(sig["direction"], sig["entry"])
    prem_target = DELTA_EST * sig["target_pts"]
    prem_sl = DELTA_EST * sig["sl_pts"]
    lines = [
        f"  Option (paper): {opt['label']} "
        f"(ATM strike - spot {sig['entry']:.2f} ke sabse paas wala "
        f"{STRIKE_STEP}-point strike)",
        f"  Premium andaaz (ESTIMATE, delta ~{DELTA_EST} maan kar): "
        f"target laga to premium ~+{prem_target:.0f} points "
        f"(~Rs {prem_target * LOT_SIZE:,.0f} per lot), "
        f"SL laga to premium ~-{prem_sl:.0f} points "
        f"(~Rs {prem_sl * LOT_SIZE:,.0f} per lot); "
        f"lot size {LOT_SIZE} (Dec 2026 NSE lot file se, badal sakta "
        f"hai). Ye andaaz hai - asal premium IV/theta se alag hoga.",
    ]
    snap = recorded_atm_premium(sig["entry_time"].date(), opt["strike"],
                                opt["option_type"])
    if snap:
        premium, ts_text, expiry = snap
        lines.append(
            f"  ATM premium (recorded option chain snapshot, "
            f"NSE time {ts_text}, expiry {expiry}): {premium:.2f} - "
            f"ye snapshot ka price hai, live price nahi.")
    else:
        lines.append(
            "  Live premium price nahi hai (live option chain nahi "
            "hai), isliye premium ka price nahi dikha raha - sirf "
            "upar wala andaaz move hai.")
    if is_expiry_day(sig["entry_time"].date()):
        lines.append(
            "  WARNING - AAJ EXPIRY DAY hai (NIFTY weekly expiry "
            "Tuesday; holiday shift ho to ye andaaz galat ho sakta "
            "hai): dopahar me premium theta se bahut tez pighalta "
            "hai, index sahi direction me gaya phir bhi premium gir "
            "sakta hai. Paper only, asli paisa bilkul nahi.")
    else:
        lines.append(
            "  Theta note: aaj expiry nahi hai (weekly expiry "
            "Tuesday), phir bhi time beetne se premium dheere-dheere "
            "ghatta hai - 20 min me band karna yaad rakho.")
    return lines


def format_signal(sig):
    if sig.get("stale"):
        # Purane data par target/SL/chance dikhana galat hoga - sirf
        # RUKO, purana close aur wajah.
        return "\n".join([
            f"{sig['index']}: RUKO (data purana hai)",
            f"  Last candle entry time: "
            f"{sig['entry_time'].strftime('%Y-%m-%d %H:%M')} IST, "
            f"purana close: {sig['entry']:.2f}",
            f"  Kyun: {sig['reason']}",
        ])
    lines = []
    if sig["decision"] == "LO" and sig["index"] == "NIFTY":
        opt = option_for(sig["direction"], sig["entry"])
        lines.append(f"{sig['index']}: LO ({sig['direction']}) - "
                     f"{opt['label']}")
    elif sig["decision"] == "LO":
        lines.append(f"{sig['index']}: LO ({sig['direction']})")
    else:
        lines.append(f"{sig['index']}: {sig['decision']}")
    if sig.get("chance") is None:
        lines.append(f"  Entry price (last close): {sig['entry']:.2f}")
        lines.append(f"  Kyun: {sig['reason']}")
        return "\n".join(lines)
    lines.append(f"  Entry: {sig['entry']:.2f} "
                 f"({sig['entry_time'].strftime('%H:%M')} par)")
    if sig["index"] == "NIFTY":
        lines.append(f"  Target: {sig['target']:.2f} "
                     f"({sig['target_pts']:+.0f} points direction me)")
        lines.append(f"  Stoploss: {sig['stoploss']:.2f} "
                     f"({sig['sl_pts']:.0f} points ulta gaya to band)")
        lines.append(f"  Exit by: {sig['exit_by'].strftime('%H:%M')} "
                     f"(max {HOLD_MIN} min, iske baad band kar do)")
        if sig["decision"] == "LO":
            lines.extend(option_lines(sig))
    cap_note = (" (65% par cap hai - isse upar model zyada confident "
                "bolta hai, asal me ~60% jaisa samjho)"
                if sig["chance"] > CHANCE_DISPLAY_CAP else "")
    lines.append(f"  Chance: {sig['chance_disp']:.0f}% "
                 f"({sig['direction']} jaane ka model andaaz, "
                 f"guarantee nahi){cap_note}")
    mult_note = ("; target = 2x, stoploss = 1x"
                 if sig["index"] == "NIFTY" else "")
    lines.append(f"  Predicted move: ~{sig['exp_move_pts']:.0f} points "
                 f"({sig['pred_move_bp']:.1f}bp, move model se{mult_note})")
    if sig["decision"] == "LO":
        lines.append("  Sach ye hai: target aksar nahi lagta (test me "
                     "306 signals me 20 target, 208 time-exit) - "
                     "20 min par band karna hi aam hai.")
    lines.append(f"  Kyun: {sig['reason']}")
    return "\n".join(lines)


def simulate_outcome(bars_df, entry_time, exit_by, direction, entry,
                     target, stoploss):
    """Walk candles after entry: target / stoploss / time-exit.
    Same-candle both-hit counts as STOPLOSS (conservative).
    Returns (outcome, exit_price, points, net_points) or None if the
    needed candles are not available yet."""
    fut = bars_df[(bars_df.index >= entry_time) & (bars_df.index < exit_by)]
    if len(fut) == 0:
        return None
    # need candles covering up to exit_by - 5min to call time-exit
    last_needed = exit_by - timedelta(minutes=5)
    sign = 1 if direction == "upar" else -1
    for _, bar in fut.iterrows():
        if sign > 0:
            hit_target = bar["high"] >= target
            hit_sl = bar["low"] <= stoploss
        else:
            hit_target = bar["low"] <= target
            hit_sl = bar["high"] >= stoploss
        if hit_sl:  # checked first: conservative
            points = sign * (stoploss - entry)
            return "STOPLOSS", stoploss, points, points - entry * COST_BP / 1e4
        if hit_target:
            points = sign * (target - entry)
            return "TARGET", target, points, points - entry * COST_BP / 1e4
    if fut.index.max() < last_needed:
        return None  # exit time abhi aaya nahi / data adhoora
    exit_price = float(fut["close"].iloc[-1])
    points = sign * (exit_price - entry)
    return "TIME_EXIT", exit_price, points, points - entry * COST_BP / 1e4


# ----------------------------------------------------------- paper log
def log_fieldnames():
    """Paper log ke current columns (file na ho to LOG_COLS)."""
    if not os.path.exists(LOG_PATH):
        return list(LOG_COLS)
    with open(LOG_PATH, newline="") as f:
        header = next(csv.reader(f), [])
    return header or list(LOG_COLS)


def ensure_log():
    """Log file banao, ya purane header me naye columns (option_type,
    strike, premium_est_points, chance_raw_pct) jodo. Purani rows
    waise ki waisi rehti hain, naye columns unke liye khaali rehte
    hain (backward-compatible migration)."""
    os.makedirs(DATA, exist_ok=True)
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", newline="") as f:
            csv.writer(f).writerow(LOG_COLS)
        return
    header = log_fieldnames()
    missing = [c for c in LOG_COLS if c not in header]
    if not missing:
        return
    with open(LOG_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    fieldnames = header + missing
    with open(LOG_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({c: (row.get(c) or "") for c in fieldnames})


def append_signal(sig, now=None):
    """Append one LO signal. Append-only; same timestamp+index skipped.

    Safety: LO na ho, ya entry_time stale ho (7 minute se purana),
    to paper log ko haath bhi nahi lagta aur False milta hai - purana
    / hypothetical signal galti se bhi log me nahi ja sakta."""
    if sig.get("decision") != "LO":
        return False
    if is_stale(sig, now or now_ist()):
        print("  Paper log me nahi gaya: data purana hai (stale "
              "signal log nahi hota).")
        return False
    ensure_log()
    ts = sig["entry_time"].isoformat()
    with open(LOG_PATH, newline="") as f:
        for row in csv.DictReader(f):
            if row["timestamp"] == ts and row["index"] == sig["index"]:
                return False
    opt = option_for(sig["direction"], sig["entry"])
    row = {"timestamp": ts, "index": sig["index"],
           "signal": ("LO_UPAR" if sig["direction"] == "upar"
                      else "LO_NEECHE"),
           "entry": f"{sig['entry']:.2f}",
           "target": f"{sig['target']:.2f}",
           "stoploss": f"{sig['stoploss']:.2f}",
           "exit_by": sig["exit_by"].isoformat(),
           "chance_pct": f"{sig['chance_disp']:.1f}",
           # uncapped asal model chance (calibration ke liye);
           # chance_pct upar capped 65% wala hai
           "chance_raw_pct": (f"{sig['chance']:.1f}"
                              if sig.get("chance") is not None else ""),
           "outcome": "", "exit_price": "", "points": "",
           "net_points_after_cost": "",
           "option_type": opt["option_type"], "strike": opt["strike"],
           "premium_est_points": ""}
    with open(LOG_PATH, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=log_fieldnames(),
                       extrasaction="ignore").writerow(row)
    return True


def check_log(bars):
    """Fill outcome columns for signals whose exit time has passed.
    Signal columns are never changed. Returns number filled."""
    ensure_log()
    with open(LOG_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    filled = 0
    now = now_ist()
    for row in rows:
        if row["outcome"]:
            continue
        exit_by = datetime.fromisoformat(row["exit_by"])
        if exit_by > now:
            continue
        entry_time = datetime.fromisoformat(row["timestamp"])
        direction = "upar" if row["signal"] == "LO_UPAR" else "neeche"
        if bars.get(row["index"]) is None or len(bars[row["index"]]) == 0:
            continue  # is index ka data hi nahi hai, outcome baad me
        result = simulate_outcome(
            bars[row["index"]], entry_time, exit_by, direction,
            float(row["entry"]), float(row["target"]),
            float(row["stoploss"]))
        if result is None:
            continue
        outcome, exit_price, points, net = result
        row["outcome"] = outcome
        row["exit_price"] = f"{exit_price:.2f}"
        row["points"] = f"{points:.2f}"
        row["net_points_after_cost"] = f"{net:.2f}"
        # premium ka andaaz outcome: delta ~0.5 x index points.
        # Ye ESTIMATE hai, asal premium theta/IV se alag hoga.
        row["premium_est_points"] = f"{DELTA_EST * points:.2f}"
        filled += 1
    if filled:
        with open(LOG_PATH, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=log_fieldnames(),
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    return filled


def day_summary(date):
    ensure_log()
    with open(LOG_PATH, newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["timestamp"][:10] == str(date)]
    if not rows:
        return f"Aaj ({date}) paper log me koi LO signal nahi gaya."
    lines = [f"Aaj ({date}) ke paper signals: {len(rows)} LO"]
    for r in rows:
        out = r["outcome"] or "pending"
        net = r["net_points_after_cost"] or "-"
        opt = ""
        if r.get("option_type") and r.get("strike"):
            name = "CALL" if r["option_type"] == "CE" else "PUT"
            opt = f" {name} {r['strike']} {r['option_type']}"
        prem = ""
        if r.get("premium_est_points"):
            prem = (f", premium andaaz "
                    f"{float(r['premium_est_points']):+.1f} points")
        lines.append(f"  {r['timestamp'][11:16]} {r['index']} {r['signal']}"
                     f"{opt} entry {r['entry']} -> {out} net {net} "
                     f"points{prem}")
    done = [float(r["net_points_after_cost"]) for r in rows
            if r["net_points_after_cost"]]
    if done:
        lines.append(f"  Total net (cost ke baad): {sum(done):+.1f} points"
                     f" ({len(done)} complete)")
    return "\n".join(lines)


# --------------------------------------------------------------- modes
def market_open(now):
    return now.weekday() < 5 and dtime(9, 15) <= now.time() < dtime(15, 30)


def signals_at(bars, bar_times, train_before, model_cache=None):
    """Signals for both indices at given candle times.
    bar_times: dict index -> bar_time. Trains (or reuses cache)."""
    out = {}
    for name in INDICES:
        df, feats = build_features(name, bars)
        key = (name, str(train_before))
        if model_cache is not None and key in model_cache:
            models, move_reg = model_cache[key]
        else:
            models, move_reg = train_model(name, df, feats, train_before)
            if model_cache is not None:
                model_cache[key] = (models, move_reg)
        out[name] = make_signal(name, df, feats, models, bar_times[name],
                                move_reg)
    return out


def print_banknifty_note():
    print("BANKNIFTY: signal nahi dete - experiments me intraday "
          "anti-predictive nikla (confident signals ~44-47% sahi), "
          "isliye band rakha hai.")


def mode_once():
    now = now_ist()
    bars, warnings = load_all(fresh=True)
    print("=== Intraday Signal (paper only, asli paisa nahi) ===")
    print(f"Time: {now.strftime('%Y-%m-%d %H:%M')} IST")
    print_warnings(warnings)
    missing = missing_index_data(bars)
    if missing:
        # No-cache + no-network: traceback nahi, saaf error + exit 1.
        print_no_data_error(missing)
        return 1
    ensure_log()
    filled = check_log(bars)
    if filled:
        print(f"Paper log: {filled} purane signal ka outcome bhar diya.")

    if market_open(now):
        # last completed candle: start + 5min <= now
        bar_times = {}
        for name in INDICES:
            done = bars[name].index[bars[name].index + timedelta(minutes=5) <= now]
            today_done = [t for t in done if t.date() == now.date()]
            if not today_done:
                print("Market khula hai par aaj ki pehli candle complete "
                      "nahi hui - RUKO, 9:20 ke baad dekho.")
                return 0
            bar_times[name] = today_done[-1]
        sigs = signals_at(bars, bar_times, now.date())
        for name in INDICES:
            # Stale data (entry_time 7 min se purana) -> RUKO, aur
            # LO na rehne se paper log me kabhi nahi jayega.
            sigs[name] = apply_staleness(sigs[name], now)
            print(format_signal(sigs[name]))
            if sigs[name]["decision"] == "LO":
                added = append_signal(sigs[name], now=now)
                print("  Paper log me gaya." if added
                      else "  Paper log me pehle se hai (duplicate skip).")
        print_banknifty_note()
        return 0

    # market closed: show last bar + what signal would have been
    print("Market BAND hai (9:15-15:30, Mon-Fri).")
    last_day = bars["NIFTY"].index.max().date()
    for name in INDICES:
        last_bar = bars[name].index.max()
        last_close = bars[name]["close"].iloc[-1]
        print(f"Last bar {name}: {last_bar.strftime('%Y-%m-%d %H:%M')} "
              f"close {last_close:.2f}")
    # last valid signal candle that day: exit-by <= 15:30
    bar_times = {}
    for name in INDICES:
        day_bars = bars[name][bars[name].index.date == last_day]
        valid = [t for t in day_bars.index
                 if (t + timedelta(minutes=25)).time() <= dtime(15, 30)]
        if not valid:
            print_no_data_error([name])
            return 1
        bar_times[name] = valid[-1]
    print(f"\nNeeche wala HYPOTHETICAL / PAST signal hai - "
          f"{last_day} ki last valid candle "
          f"({bar_times['NIFTY'].strftime('%H:%M')} candle) par hota. "
          "Ye asal live signal NAHI hai, is par kuch mat lo - sirf "
          "jaankari ke liye hai, paper log me NAHI gaya aur nahi "
          "jayega:")
    sigs = signals_at(bars, bar_times, last_day)
    for name in INDICES:
        print(format_signal(sigs[name]))
        sig = sigs[name]
        if name == "NIFTY" and sig.get("chance") is not None:
            result = simulate_outcome(bars[name], sig["entry_time"],
                                      sig["exit_by"], sig["direction"],
                                      sig["entry"], sig["target"],
                                      sig["stoploss"])
            if result:
                outcome, exit_price, points, net = result
                print(f"  Us din asal me hota: {outcome}, exit "
                      f"{exit_price:.2f}, {points:+.1f} points "
                      f"(cost ke baad {net:+.1f})")
    print_banknifty_note()
    return 0


def mode_live(max_polls=None):
    # Ek hi live process: dusra start ho to ruk jao (duplicate poll/log).
    import fcntl
    os.makedirs(DATA, exist_ok=True)
    lock_f = open(os.path.join(DATA, "intraday.lock"), "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("Intraday signal pehle se chal raha hai (lock hai), ruk raha hu.")
        return
    now = now_ist()
    print("=== Live Intraday Signal (paper only) ===")
    print(f"Time: {now.strftime('%Y-%m-%d %H:%M')} IST")
    ensure_log()
    if not market_open(now):
        print("Market BAND hai. Live mode market hours (9:15-15:30, "
              "Mon-Fri) me chalao - 9:15 ke baad phir chalana.")
        bars, warnings = load_all(fresh=True)
        print_warnings(warnings)
        filled = check_log(bars)
        if filled:
            print(f"Paper log: {filled} signal ka outcome bhar diya.")
        print(day_summary(now.date()))
        return

    model_cache = {}
    polls, failures = 0, 0
    while True:
        now = now_ist()
        if now.time() >= dtime(15, 30):
            break
        bars, warnings = load_all(fresh=True)
        if missing_index_data(bars):
            failures += 1
            backoff = min(60 * 2 ** failures, 300)
            print(f"[{now.strftime('%H:%M')}] data nahi mila, "
                  f"{backoff}s baad phir try karunga.")
            print_warnings(warnings)
            time.sleep(backoff)
            continue
        failures = 0
        bar_times = {}
        for name in INDICES:
            done = [t for t in bars[name].index
                    if t + timedelta(minutes=5) <= now and t.date() == now.date()]
            if done:
                bar_times[name] = done[-1]
        print(f"\n--- {now.strftime('%Y-%m-%d %H:%M:%S')} IST poll ---")
        print_warnings(warnings)
        if len(bar_times) == len(INDICES):
            try:
                sigs = signals_at(bars, bar_times, now.date(), model_cache)
                for name in INDICES:
                    # Stale -> RUKO (data purana hai), log me nahi.
                    sigs[name] = apply_staleness(sigs[name], now)
                    print(format_signal(sigs[name]))
                    if sigs[name]["decision"] == "LO":
                        added = append_signal(sigs[name], now=now)
                        print("  Paper log me gaya." if added
                              else "  Paper log me pehle se hai "
                                   "(duplicate skip).")
                print_banknifty_note()
                filled = check_log(bars)
                if filled:
                    print(f"Paper log: {filled} signal ka outcome "
                          "bhar diya.")
            except Exception as e:
                # Ek kharab poll par live loop nahi marna chahiye -
                # warning do, ye poll skip karo, agle poll me phir
                # try hoga. (KeyboardInterrupt yahan nahi phansta.)
                print(f"  [warning] is poll me gadbad hui "
                      f"({type(e).__name__}: {e}) - ye poll skip, "
                      "agle poll me phir try karunga.")
        else:
            print("Aaj ki complete candle abhi nahi mili - RUKO.")
        polls += 1
        if max_polls and polls >= max_polls:
            print(f"(--max-polls {max_polls} ho gaya, ruk raha hu)")
            return
        # sleep till next 5-min boundary + 45s (Yahoo bar settle hone do)
        nxt = now.replace(second=0, microsecond=0) + timedelta(
            minutes=5 - now.minute % 5, seconds=45)
        time.sleep(max(5, (nxt - now_ist()).total_seconds()))

    print("\nMarket band (15:30). Din ka summary:")
    bars, warnings = load_all(fresh=True)
    print_warnings(warnings)
    check_log(bars)
    print(day_summary(now_ist().date()))


def mode_replay(date_str):
    replay_date = datetime.strptime(date_str, "%Y-%m-%d").date()
    bars, warnings = load_all(fresh=True)
    print(f"=== Replay {replay_date} (paper simulation, log me nahi jayega) ===")
    print_warnings(warnings)
    missing = missing_index_data(bars)
    if missing:
        print_no_data_error(missing)
        return 1
    available = sorted(set(bars["NIFTY"].index.date))
    if replay_date not in available:
        print(f"{replay_date} ka data nahi hai (chhutti ya 60d se purana).")
        print(f"Available range: {available[0]} se {available[-1]} tak.")
        return
    # truncate at replay day end: future data haath bhi nahi lagega
    cutoff = datetime.combine(replay_date, dtime(23, 59), IST)
    bars = {k: (v[v.index <= cutoff] if v is not None else None)
            for k, v in bars.items()}
    ok, msg = check_no_lookahead(bars)
    print(f"Self-check: {'PASS' if ok else 'FAIL'} - {msg}")
    assert ok, msg

    for name in INDICES:
        df, feats = build_features(name, bars)
        models, move_reg = train_model(name, df, feats, replay_date)
        day_bars = [t for t in df.index if t.date() == replay_date
                    and (t.hour * 60 + t.minute) >= AFTERNOON_MIN
                    and (t + timedelta(minutes=25)).time() <= dtime(15, 30)]
        print(f"\n--- {name} {replay_date} dopahar ke signals "
              f"(train: {replay_date} se pehle ke {TRAIN_DAYS} din) ---")
        trades, busy_until = [], None
        for t in day_bars:
            sig = make_signal(name, df, feats, models, t, move_reg)
            if sig.get("chance") is None:
                print(f"{t.strftime('%H:%M')} candle: MAT LO ({sig['reason']})")
                continue
            result = simulate_outcome(bars[name], sig["entry_time"],
                                      sig["exit_by"], sig["direction"],
                                      sig["entry"], sig["target"],
                                      sig["stoploss"])
            outcome_txt = ""
            if result and name == "NIFTY":
                outcome, exit_price, points, net = result
                outcome_txt = (f" -> {outcome} exit {exit_price:.2f} "
                               f"{points:+.1f} pts (net {net:+.1f})")
            why = "" if sig["decision"] == "LO" else f" [{sig['reason']}]"
            if name != "NIFTY":
                print(f"{t.strftime('%H:%M')} candle | MAT LO "
                      f"(sirf jaankari, signal band) "
                      f"({sig['direction']}) chance "
                      f"{sig['chance_disp']:.1f}% | entry "
                      f"{sig['entry']:.2f}{outcome_txt}")
            else:
                opt_txt = ""
                if sig["decision"] == "LO":
                    opt = option_for(sig["direction"], sig["entry"])
                    opt_txt = (f" | {opt['label']} premium andaaz "
                               f"target ~+{DELTA_EST * sig['target_pts']:.0f}pts "
                               f"SL ~-{DELTA_EST * sig['sl_pts']:.0f}pts")
                    if is_expiry_day(replay_date):
                        opt_txt += " [EXPIRY DAY - theta warning]"
                print(f"{t.strftime('%H:%M')} candle | {sig['decision']} "
                      f"({sig['direction']}) chance "
                      f"{sig['chance_disp']:.1f}%{why} | "
                      f"entry {sig['entry']:.2f} target {sig['target']:.2f} "
                      f"({sig['target_pts']:+.0f}) SL {sig['stoploss']:.2f} "
                      f"(-{sig['sl_pts']:.0f}) exit-by "
                      f"{sig['exit_by'].strftime('%H:%M')}"
                      f"{opt_txt}{outcome_txt}")
            # non-overlapping paper trades: ek time par ek hi trade
            if sig["decision"] == "LO" and result and (
                    busy_until is None or sig["entry_time"] >= busy_until):
                trades.append((sig, result))
                busy_until = sig["exit_by"]
        if trades:
            total = sum(r[2] for _, r in trades)
            net = sum(r[3] for _, r in trades)
            wins = sum(1 for _, r in trades if r[2] > 0)
            print(f"{name} summary: {len(trades)} non-overlap LO trades, "
                  f"{wins} jeete, total {total:+.1f} points, "
                  f"cost ke baad {net:+.1f} points")
        elif name != "NIFTY":
            print(f"{name} summary: signal band hai (sirf jaankari), "
                  "koi trade nahi.")
        else:
            print(f"{name} summary: koi LO trade nahi bana is din.")
    print_banknifty_note()


def mode_backtest():
    bars, warnings = load_all(fresh=True)
    print("=== Backtest: purged walk-forward (paper) ===")
    print_warnings(warnings)
    missing = missing_index_data(bars)
    if missing:
        print_no_data_error(missing)
        return 1
    ok, msg = check_no_lookahead(bars)
    print(f"Self-check: {'PASS' if ok else 'FAIL'} - {msg}")
    assert ok, msg
    print(f"Train: pichle {BACKTEST_TRAIN_DAYS} din (live me {TRAIN_DAYS} "
          "hota hai; backtest me test din bachane ke liye 40), "
          "test: 5-5 din ke block, sirf 13:30 ke baad ke LO signals, "
          f"cost {COST_BP:.0f}bp round trip.")
    print("SENSEX: backtest nahi - signal band hai (sirf jaankari; "
          "rounds me net negative). BANKNIFTY: signal band hai.")
    for name in ["NIFTY"]:
        df, feats = build_features(name, bars)
        days = sorted(set(df.index.date))
        test_days = days[BACKTEST_TRAIN_DAYS:]
        trades, lo_signals, dir_correct = [], 0, 0
        for i in range(0, len(test_days), 5):
            block = test_days[i:i + 5]
            models, move_reg = train_model(name, df, feats, block[0],
                                           train_days=BACKTEST_TRAIN_DAYS)
            busy_until = None
            block_bars = [t for t in df.index if t.date() in block
                          and (t.hour * 60 + t.minute) >= AFTERNOON_MIN
                          and (t + timedelta(minutes=25)).time() <= dtime(15, 30)]
            for t in block_bars:
                if busy_until is not None and t + timedelta(minutes=5) < busy_until:
                    continue
                sig = make_signal(name, df, feats, models, t, move_reg)
                if sig["decision"] != "LO":
                    continue
                lo_signals += 1
                row = df.loc[t]
                if not pd.isna(row["ret_20"]):
                    correct = (row["ret_20"] > 0) == (sig["direction"] == "upar")
                    dir_correct += int(correct)
                result = simulate_outcome(bars[name], sig["entry_time"],
                                          sig["exit_by"], sig["direction"],
                                          sig["entry"], sig["target"],
                                          sig["stoploss"])
                if result:
                    trades.append(result)
                    busy_until = sig["exit_by"]
        if not trades:
            print(f"{name}: koi LO trade nahi bana.")
            continue
        pts = np.array([r[2] for r in trades])
        net = np.array([r[3] for r in trades])
        outcomes = pd.Series([r[0] for r in trades]).value_counts().to_dict()
        print(f"\n{name}: test din {test_days[0]} se {test_days[-1]} "
              f"({len(test_days)} din)")
        print(f"  LO trades (non-overlap): {len(trades)} "
              f"({len(trades) / len(test_days):.1f}/din), "
              f"direction sahi: {dir_correct}/{lo_signals} "
              f"({dir_correct / max(lo_signals, 1) * 100:.1f}%)")
        print(f"  Outcomes: {outcomes}")
        print(f"  Points: total {pts.sum():+.1f}, avg {pts.mean():+.2f}/trade, "
              f"jeet {(pts > 0).mean() * 100:.1f}%")
        print(f"  Cost ke baad: total {net.sum():+.1f}, "
              f"avg {net.mean():+.2f}/trade, jeet {(net > 0).mean() * 100:.1f}%")
    print("\nYaad rakho: ye sirf ~60 din ka data hai, result badal sakta "
          "hai. Paper log hi asal saboot hoga.")


def mode_check():
    bars, warnings = load_all(fresh=True)
    print_warnings(warnings)
    missing = missing_index_data(bars)
    if missing:
        print_no_data_error(missing)
        return 1
    filled = check_log(bars)
    print(f"Paper log check: {filled} signal ka outcome bhar diya.")
    print(day_summary(now_ist().date()))
    return 0


def mode_selftest():
    global LOG_PATH  # temp-log test ke liye, finally me wapas asal
    bars, warnings = load_all(fresh=False)  # cache se, fast
    print_warnings(warnings)
    missing = missing_index_data(bars)
    if missing:
        print_no_data_error(missing)
        return 1
    for name in INDICES:
        ok, msg = check_no_lookahead(bars, name)
        print(f"{'PASS' if ok else 'FAIL'} - {msg}")
        assert ok, msg
    # outcome simulation sanity: target hit, SL-first on both-hit
    idx = pd.date_range("2026-12-28 13:35", periods=4, freq="5min",
                        tz="Asia/Kolkata")
    fake = pd.DataFrame({"open": [100, 100, 100, 100],
                         "high": [101, 100, 100, 100],
                         "low": [99, 99, 99, 99],
                         "close": [100, 100, 100, 100]}, index=idx)
    r = simulate_outcome(fake, idx[0].to_pydatetime(),
                         idx[0].to_pydatetime() + timedelta(minutes=20),
                         "upar", 100.0, 101.0, 99.0)
    assert r[0] == "STOPLOSS", r  # both hit same candle -> SL first
    print("PASS - outcome simulation: same candle me target+SL dono "
          "lage to STOPLOSS count hota hai (conservative)")
    # CALL/PUT format: upar = CALL CE, neeche = PUT PE, ATM strike,
    # expiry-day (Tuesday) strong warning, MAT LO par koi CALL/PUT nahi
    assert atm_strike(25334.90) == 25350
    assert atm_strike(25324.90) == 25300
    assert atm_strike(25325.00) == 25350  # beech me ho to upar wala

    def fake_sig(direction, entry, day, decision="LO"):
        sign = 1 if direction == "upar" else -1
        entry_time = datetime.combine(day, dtime(14, 0), IST)
        return {"index": "NIFTY", "decision": decision,
                "direction": direction, "entry": entry,
                "entry_time": entry_time,
                "exit_by": entry_time + timedelta(minutes=HOLD_MIN),
                "target": entry + sign * 44, "target_pts": 44,
                "stoploss": entry - sign * 22, "sl_pts": 22,
                "chance": 60.0, "chance_disp": 60.0,
                "exp_move_pts": 22.0, "pred_move_bp": 8.7,
                "reason": "selftest"}

    from datetime import date as _date
    up_txt = format_signal(fake_sig("upar", 25334.90, _date(2026, 12, 28)))
    assert "CALL lo: 25350 CE" in up_txt, up_txt
    assert "Premium andaaz (ESTIMATE" in up_txt, up_txt
    assert "Theta note" in up_txt and "WARNING" not in up_txt, up_txt
    # 2026-12-29 Tuesday = expiry day
    down_txt = format_signal(fake_sig("neeche", 25340.0, _date(2026, 12, 29)))
    assert "PUT lo: 25350 PE" in down_txt, down_txt
    assert "WARNING - AAJ EXPIRY DAY" in down_txt, down_txt
    mat_txt = format_signal(fake_sig("upar", 25334.90, _date(2026, 12, 28),
                                     decision="MAT LO"))
    assert "CALL" not in mat_txt and "PUT" not in mat_txt, mat_txt
    print("PASS - CALL/PUT format: upar CALL CE, neeche PUT PE, ATM "
          "strike sahi, expiry Tuesday par strong theta warning, "
          "MAT LO par koi CALL/PUT nahi")
    # staleness: fake now entry ke 65 minute baad -> RUKO
    # ("data purana hai"), paper log me bilkul nahi jayega
    fresh_sig = fake_sig("upar", 25334.90, _date(2026, 12, 28))
    entry_time = fresh_sig["entry_time"]
    assert apply_staleness(
        fresh_sig, entry_time + timedelta(minutes=3))["decision"] == "LO"
    assert apply_staleness(
        fresh_sig, entry_time + timedelta(minutes=7))["decision"] == "LO"
    fake_now = entry_time + timedelta(minutes=65)
    stale_sig = apply_staleness(fresh_sig, fake_now)
    assert stale_sig["decision"] == "RUKO", stale_sig
    assert "data purana hai" in stale_sig["reason"], stale_sig
    stale_txt = format_signal(stale_sig)
    assert "RUKO" in stale_txt and "data purana hai" in stale_txt
    assert "CALL" not in stale_txt and "Target" not in stale_txt
    log_before = (open(LOG_PATH, "rb").read()
                  if os.path.exists(LOG_PATH) else None)
    assert append_signal(stale_sig, now=fake_now) is False
    # dusri safety: asal LO sig bhi stale now par append nahi hoga
    assert append_signal(fresh_sig, now=fake_now) is False
    log_after = (open(LOG_PATH, "rb").read()
                 if os.path.exists(LOG_PATH) else None)
    assert log_before == log_after, "stale signal paper log me gaya!"
    print("PASS - staleness: entry ke 65 minute baad fake now par "
          "RUKO (data purana hai), paper log me append nahi hua; "
          "3/7 minute par LO rehta hai")
    # paper log: chance_raw_pct (uncapped) + purane header ki
    # migration, temp file par - asal paper log safe rehta hai
    import tempfile
    old_header = [c for c in LOG_COLS if c != "chance_raw_pct"]
    with tempfile.TemporaryDirectory() as td:
        tmp_log = os.path.join(td, "paper_signals.csv")
        old_row = {c: "" for c in old_header}
        old_row.update(timestamp="2026-12-24T14:00:00+05:30",
                       index="NIFTY", signal="LO_UPAR", entry="25000.00",
                       chance_pct="60.0")
        with open(tmp_log, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=old_header)
            w.writeheader()
            w.writerow(old_row)
        real_log = LOG_PATH
        LOG_PATH = tmp_log
        try:
            raw_sig = fake_sig("upar", 25334.90, _date(2026, 12, 28))
            raw_sig.update(chance=71.3, chance_disp=65.0)
            assert append_signal(
                raw_sig,
                now=raw_sig["entry_time"] + timedelta(minutes=2)) is True
            with open(tmp_log, newline="") as f:
                rows = list(csv.DictReader(f))
        finally:
            LOG_PATH = real_log
    assert len(rows) == 2, rows
    assert rows[0]["timestamp"] == "2026-12-24T14:00:00+05:30"
    assert rows[0]["entry"] == "25000.00"
    assert rows[0]["chance_raw_pct"] == ""  # purani row waise ki waisi
    assert rows[1]["chance_pct"] == "65.0"        # capped
    assert rows[1]["chance_raw_pct"] == "71.3"    # uncapped raw
    print("PASS - paper log: chance_raw_pct uncapped (71.3) capped "
          "chance_pct (65.0) ke saath gaya, purani row migration me "
          "waise ki waisi bachi")
    print("Self-test complete.")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Intraday paper signal (NIFTY only; SENSEX info-only, next 20 min)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--once", action="store_true", help="ek signal abhi")
    group.add_argument("--live", action="store_true",
                       help="market hours me har 5 min poll")
    group.add_argument("--replay", metavar="YYYY-MM-DD",
                       help="purane din ka bar-by-bar simulation")
    group.add_argument("--backtest", action="store_true",
                       help="purged walk-forward summary")
    group.add_argument("--check", action="store_true",
                       help="paper log ke outcome bharo")
    group.add_argument("--selftest", action="store_true",
                       help="no-lookahead self-check")
    parser.add_argument("--max-polls", type=int, default=None,
                        help="live mode testing ke liye poll limit")
    args = parser.parse_args()
    ensure_log()
    if args.live:
        return mode_live(max_polls=args.max_polls) or 0
    elif args.replay:
        return mode_replay(args.replay) or 0
    elif args.backtest:
        return mode_backtest() or 0
    elif args.check:
        return mode_check() or 0
    elif args.selftest:
        return mode_selftest() or 0
    else:
        return mode_once() or 0


if __name__ == "__main__":
    sys.exit(main())
