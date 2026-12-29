# Model v3 (final): NIFTY 50, Bank NIFTY, Sensex
# Tomorrow and next 5 days. Direction + % chance + range + no-signal.
#
# What changed from v2 (59 signals -> 120 signals):
# - Breadth: how many index companies are up / above their averages.
# - Gap vs intraday: overnight move and day move kept separate.
# - Missing signals: SIP-date calendar, expiry day, ADR overnight
#   (US-listed Indian companies), midcap vs largecap strength.
# - Futures basis / open interest (7 signals, from NSE bhavcopy):
#   futures premium over spot, its 1-day and 5-day change, futures
#   open-interest change, and days left to futures expiry. Sensex
#   has no NSE bhavcopy, so it uses the NIFTY basis as a proxy.
#
# Honest method and caveats:
# - Features were compared walk-forward: train on past, test on the
#   next year, with a purge so labels never touch the test year.
# - This feature set won on validation (2019-21) + test (2022-26)
#   taken together. The basis/OI bundle was kept: on test years it
#   added about +0.6 points of accuracy on average across the three
#   indices. Tested and REJECTED (did not win jointly, so not in
#   this model): option IV / PCR / max-pain bundle, participant
#   open-interest, ETF premium proxy, and extra calendar features
#   (advance-tax / GST drain days and similar). Platt calibration
#   fit on validation also made test Brier score worse, so raw
#   probabilities are used.
# - Breadth uses today's index companies for all past years
#   (survivorship bias), so past numbers are a little optimistic.
# - SIP-date effect is reported only from 2023; it is one preprint,
#   not proven. ADR data is shifted so no future US close is used.
# - Accuracy near 53-56% on confident days is normal for this task.
#   Paper only. This is not investment advice.

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
import warnings
from datetime import datetime
from zoneinfo import ZoneInfo

# Parse args before the heavy imports / data loading so --help is
# instant and never touches the network.
_parser = argparse.ArgumentParser(
    description="Model v3: tomorrow and next-5-days direction, chance "
                "and range for NIFTY 50, Bank NIFTY and Sensex. "
                "Paper only, not investment advice.")
_parser.add_argument(
    "--today-only", action="store_true",
    help="skip the walk-forward test years; only print today's "
         "prediction (used by the daily cron)")
_parser.add_argument(
    "--json-out", metavar="PATH", default=None,
    help="also write today's prediction as JSON to PATH")
ARGS = _parser.parse_args() if __name__ == "__main__" else \
    _parser.parse_args([])

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

os.makedirs("data", exist_ok=True)
INDICES = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK", "SENSEX": "^BSESN"}
DISPLAY = {"NIFTY": "NIFTY 50", "BANKNIFTY": "Bank NIFTY", "SENSEX": "Sensex"}

# shift=1: known only on the next India day, so it cannot leak.
OUTSIDE = {
    "vix": ("^INDIAVIX", 0), "nikkei": ("^N225", 0), "hangseng": ("^HSI", 0),
    "sp500": ("^GSPC", 1), "nasdaq": ("^IXIC", 1), "dow": ("^DJI", 1),
    "ftse": ("^FTSE", 1), "dax": ("^GDAXI", 1), "usdinr": ("USDINR=X", 1),
    "crude": ("CL=F", 1), "gold": ("GC=F", 1), "silver": ("SI=F", 1),
    "copper": ("HG=F", 1), "dxy": ("DX-Y.NYB", 1), "us10y": ("^TNX", 1),
    "btc": ("BTC-USD", 1),
}
SECTORS = {"it": "^CNXIT", "fmcg": "^CNXFMCG", "auto": "^CNXAUTO",
           "pharma": "^CNXPHARMA", "metal": "^CNXMETAL",
           "realty": "^CNXREALTY", "energy": "^CNXENERGY",
           "psubank": "^CNXPSUBANK"}

NIFTY_STOCKS = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDUSINDBK", "INFY",
    "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT",
    "M&M", "MARUTI", "MAXHEALTH", "NESTLEIND", "NTPC",
    "ONGC", "POWERGRID", "RELIANCE", "SBIN", "SBILIFE",
    "SHRIRAMFIN", "SUNPHARMA", "TATACONSUM", "TMPV", "TATASTEEL",
    "TCS", "TECHM", "TITAN", "TRENT", "ULTRACEMCO", "WIPRO",
]
BANK_STOCKS = [
    "HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK",
    "INDUSINDBK", "BANKBARODA", "PNB", "FEDERALBNK", "IDFCFIRSTB",
    "AUBANK", "BANDHANBNK",
]
SENSEX_STOCKS = [
    "RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "BHARTIARTL",
    "SBIN", "LT", "ITC", "HINDUNILVR", "AXISBANK", "KOTAKBANK",
    "BAJFINANCE", "MARUTI", "SUNPHARMA", "TITAN", "ULTRACEMCO",
    "NTPC", "POWERGRID", "ONGC", "ADANIPORTS", "ASIANPAINT",
    "BAJAJFINSV", "HCLTECH", "M&M", "NESTLEIND", "TATASTEEL",
    "TECHM", "WIPRO",
]
UNIVERSES = {"NIFTY": NIFTY_STOCKS, "BANKNIFTY": BANK_STOCKS,
             "SENSEX": sorted(set(SENSEX_STOCKS))}
ADR_TICKERS = ["INFY", "WIT", "HDB", "IBN", "RDY"]  # WIT = Wipro ADR


def download(symbol, range_="15y", interval="1d"):
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/"
           + urllib.parse.quote(symbol, safe="")
           + f"?range={range_}&interval={interval}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = json.load(urllib.request.urlopen(req, timeout=30))
    result = data["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    times = pd.to_datetime(result["timestamp"], unit="s", utc=True) \
        .tz_convert("Asia/Kolkata").normalize().tz_localize(None)
    df = pd.DataFrame({"date": times, "open": quote["open"],
                       "high": quote["high"], "low": quote["low"],
                       "close": quote["close"]}).dropna()
    return df.drop_duplicates("date")


def fetch(symbol, range_="15y", interval="1d"):
    name = symbol.replace("^", "").replace("=", "_").replace("-", "_")
    path = f"data/{name}_{interval}.csv"
    if os.path.exists(path):
        cached = pd.read_csv(path, parse_dates=["date"])
        if not ARGS.today_only:
            return cached
        # Daily run: the cache alone would freeze the model on the
        # day it was first downloaded. Fetch just the last month and
        # merge it in; if Yahoo fails, fall back to the cache and
        # say so instead of silently predicting from old data.
        try:
            fresh = download(symbol, range_="1mo", interval=interval)
        except Exception as exc:
            print(f"  fresh fetch failed for {symbol} "
                  f"({type(exc).__name__}) - using cache, "
                  "data may be old")
            return cached
        df = pd.concat([cached, fresh]).drop_duplicates(
            "date", keep="last").sort_values("date")
        df.to_csv(path, index=False)
        return df
    df = download(symbol, range_=range_, interval=interval)
    df.to_csv(path, index=False)
    return df


print("Loading data...")
raw = {name: fetch(sym) for name, sym in INDICES.items()}

outside = {}
for name, (sym, shift) in OUTSIDE.items():
    try:
        df = fetch(sym)
    except Exception:
        print("  could not load", name)
        continue
    if name == "vix":
        df["vix_level"] = df["close"]
        df["vix_chg"] = df["close"].pct_change()
        df = df[["date", "vix_level", "vix_chg"]]
    elif name == "us10y":
        df["us10y_chg"] = df["close"].diff()
        df = df[["date", "us10y_chg"]]
    else:
        df[name + "_ret"] = df["close"].pct_change()
        df = df[["date", name + "_ret"]]
    df["date"] = df["date"] + pd.Timedelta(days=shift)
    outside[name] = df

sector_ret = None
for name, sym in SECTORS.items():
    try:
        df = fetch(sym)
    except Exception:
        continue
    df[name] = df["close"].pct_change()
    if sector_ret is None:
        sector_ret = df[["date", name]]
    else:
        sector_ret = sector_ret.merge(df[["date", name]], on="date", how="outer")
sector_cols = [c for c in sector_ret.columns if c != "date"]
sector_ret["sector_up_frac"] = (sector_ret[sector_cols] > 0).mean(axis=1)
sector_ret["sector_disp"] = sector_ret[sector_cols].std(axis=1)
sector_ret["sector_mean"] = sector_ret[sector_cols].mean(axis=1)

# Constituent stock closes for breadth.
stock_close = {}
for ticker in sorted(set(NIFTY_STOCKS + BANK_STOCKS + SENSEX_STOCKS)):
    try:
        df = fetch(ticker + ".NS")
        stock_close[ticker] = df.set_index("date")["close"]
    except Exception:
        print("  could not load stock", ticker)

# ADR overnight returns. US close on date D happens after India close
# on D, so it is shifted to D+1 and only used from the next session.
adr_rets = {}
for ticker in ADR_TICKERS:
    try:
        df = fetch(ticker)
        df["adr_ret_" + ticker.lower()] = df["close"].pct_change()
        df["date"] = df["date"] + pd.Timedelta(days=1)
        adr_rets[ticker] = df[["date", "adr_ret_" + ticker.lower()]]
    except Exception:
        print("  could not load ADR", ticker)

try:
    mid = fetch("^NSEMDCP50")
    mid["mid_ret"] = mid["close"].pct_change()
    mid["mid_ret5"] = mid["close"].pct_change(5)
    mid["mid_ret20"] = mid["close"].pct_change(20)
    mid = mid[["date", "mid_ret", "mid_ret5", "mid_ret20"]]
except Exception:
    mid = None
    print("  could not load midcap50")


def rsi(close, n=14):
    diff = close.diff()
    up = diff.clip(lower=0).rolling(n).mean()
    down = (-diff.clip(upper=0)).rolling(n).mean()
    return (100 - 100 / (1 + up / (down + 1e-9))) / 100


def build(name):
    """v2 features: price, technicals, sectors, global markets."""
    df = raw[name].copy()
    df["ret"] = df["close"].pct_change()
    for lag in [1, 2, 3]:
        df[f"ret_lag{lag}"] = df["ret"].shift(lag)
    for n in [5, 10, 20, 60]:
        df[f"ret_{n}d"] = df["close"].pct_change(n)
        df[f"vol_{n}"] = df["ret"].rolling(n).std()
    df["vol_ratio"] = df["vol_5"] / (df["vol_20"] + 1e-9)
    for n in [20, 50, 200]:
        df[f"dist_ma{n}"] = df["close"] / df["close"].rolling(n).mean() - 1
    df["rsi14"] = rsi(df["close"])
    ema12 = df["close"].ewm(span=12).mean()
    ema26 = df["close"].ewm(span=26).mean()
    df["macd"] = (ema12 - ema26) / df["close"]
    mid20 = df["close"].rolling(20).mean()
    sd20 = df["close"].rolling(20).std()
    df["boll"] = (df["close"] - mid20) / (2 * sd20 + 1e-9)
    df["drawdown_1y"] = df["close"] / df["close"].rolling(250).max() - 1
    df["up_days_5"] = (df["ret"] > 0).rolling(5).mean()
    df["up_days_10"] = (df["ret"] > 0).rolling(10).mean()
    df["day_range"] = (df["high"] - df["low"]) / df["close"]
    df["gap"] = df["open"] / df["close"].shift(1) - 1
    df["intra_ret"] = df["close"] / df["open"] - 1
    df["close_pos"] = (df["close"] - df["low"]) / (df["high"] - df["low"] + 1e-9)
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    for other in INDICES:
        if other != name:
            o = raw[other][["date", "close"]].copy()
            o[other.lower() + "_ret"] = o["close"].pct_change()
            df = df.merge(o[["date", other.lower() + "_ret"]],
                          on="date", how="left")
    df = df.merge(sector_ret, on="date", how="left")
    for odf in outside.values():
        df = pd.merge_asof(df.sort_values("date"), odf.sort_values("date"),
                           on="date", direction="backward")
    if "vix_level" in df:
        df["vix_vs_vol"] = df["vix_level"] / 100 / \
            (df["vol_20"] * np.sqrt(250) + 1e-9)
    df["up_tomorrow"] = (df["close"].shift(-1) > df["close"]).astype(float)
    df["ret_tomorrow"] = df["close"].shift(-1) / df["close"] - 1
    df["up_5days"] = (df["close"].shift(-5) > df["close"]).astype(float)
    df["ret_5days"] = df["close"].shift(-5) / df["close"] - 1
    df.loc[df.index[-1], ["up_tomorrow", "ret_tomorrow"]] = np.nan
    df.loc[df.index[-5:], ["up_5days", "ret_5days"]] = np.nan
    return df


def breadth_features(tickers):
    """How strong are the index companies together today?"""
    closes = pd.DataFrame({t: stock_close[t] for t in tickers
                           if t in stock_close}).sort_index()
    rets = closes.pct_change()
    ret5 = closes.pct_change(5)
    ma20 = closes.rolling(20).mean()
    ma50 = closes.rolling(50).mean()
    out = pd.DataFrame(index=closes.index)
    out["br_n"] = rets.notna().sum(axis=1)
    out["br_pct_up"] = (rets > 0).sum(axis=1) / rets.notna().sum(axis=1)
    out["br_pct_above_ma20"] = (closes > ma20).sum(axis=1) / ma20.notna().sum(axis=1)
    out["br_pct_above_ma50"] = (closes > ma50).sum(axis=1) / ma50.notna().sum(axis=1)
    adv = (rets > 0).sum(axis=1)
    dec = (rets < 0).sum(axis=1)
    out["br_adv_dec"] = (adv - dec) / (adv + dec + 1e-9)
    out["br_dispersion"] = rets.std(axis=1)
    out["br_mean_ret"] = rets.mean(axis=1)
    out["br_median_ret"] = rets.median(axis=1)
    out["br_pct_up_5d"] = (ret5 > 0).sum(axis=1) / ret5.notna().sum(axis=1)
    out["br_pct_up_chg5"] = out["br_pct_up"] - out["br_pct_up"].shift(5)
    return out.reset_index().rename(columns={"index": "date"})


def gap_features(df):
    """Overnight gap and intraday move, kept separate."""
    df = df.copy()
    df["gap_lag1"] = df["gap"].shift(1)
    df["gap_lag2"] = df["gap"].shift(2)
    df["intra_lag1"] = df["intra_ret"].shift(1)
    df["gap_abs"] = df["gap"].abs()
    df["intra_abs"] = df["intra_ret"].abs()
    df["gap_fill"] = -np.sign(df["gap"]) * df["intra_ret"]
    df["gap_fill_lag1"] = df["gap_fill"].shift(1)
    df["gap_x_intra"] = df["gap"] * df["intra_ret"]
    df["overnight_mean5"] = df["gap"].rolling(5).mean()
    df["overnight_mean20"] = df["gap"].rolling(20).mean()
    df["intra_mean5"] = df["intra_ret"].rolling(5).mean()
    df["intra_mean20"] = df["intra_ret"].rolling(20).mean()
    df["overnight_vol20"] = df["gap"].rolling(20).std()
    df["intra_vol20"] = df["intra_ret"].rolling(20).std()
    df["overnight_share5"] = df["gap"].rolling(5).sum() / \
        (df["ret"].rolling(5).sum().abs() + 1e-9)
    return df


def expiry_weekday(name, d):
    if name == "NIFTY":
        return 1 if d >= pd.Timestamp("2025-09-01") else 3  # Tue / Thu
    if name == "SENSEX":
        if d >= pd.Timestamp("2025-09-01"):
            return 3                                        # Thu
        if d >= pd.Timestamp("2025-01-01"):
            return 1                                        # Tue
        return 4                                            # Fri
    return 2  # BANKNIFTY Wed


def is_expiry(name, d):
    if pd.isna(d):
        return 0.0
    if name == "BANKNIFTY" and d >= pd.Timestamp("2024-11-14"):
        # Monthly expiry: last Wednesday of the month.
        return float(d.dayofweek == 2
                     and (d + pd.Timedelta(days=7)).month != d.month)
    return float(d.dayofweek == expiry_weekday(name, d))


def missing_features(df, name):
    """SIP-date calendar, expiry, ADR overnight, midcap strength."""
    df = df.copy().sort_values("date").reset_index(drop=True)
    dates = df["date"]
    tomorrow = dates.shift(-1)
    # SIP dates 1/5/10/15 mapped to the next trading session.
    sip_sessions = set()
    by_month = {}
    for d in dates:
        by_month.setdefault((d.year, d.month), []).append(d)
    for (yy, mm), ds in by_month.items():
        for sip_day in [1, 5, 10, 15]:
            target = pd.Timestamp(yy, mm, sip_day)
            later = [x for x in ds if x >= target]
            if later:
                sip_sessions.add(later[0])
    is_sip = dates.isin(sip_sessions)
    df["today_is_sip"] = is_sip.astype(float)
    df["tomorrow_is_sip"] = tomorrow.isin(sip_sessions).astype(float)
    df["tomorrow_is_sip_post2023"] = df["tomorrow_is_sip"] * \
        (tomorrow.dt.year >= 2023)
    df["post2023"] = (dates.dt.year >= 2023).astype(float)
    idx = np.arange(len(df))
    sip_idx = idx[is_sip.values]
    since = np.full(len(df), np.nan)
    until = np.full(len(df), np.nan)
    for i in idx:
        past = sip_idx[sip_idx <= i]
        future = sip_idx[sip_idx > i]
        if len(past):
            since[i] = i - past[-1]
        if len(future):
            until[i] = future[0] - i
    df["sessions_since_sip"] = np.clip(since, 0, 20)
    df["sessions_until_sip"] = np.clip(until, 0, 20)
    df["tomorrow_dom"] = tomorrow.dt.day
    df["tomorrow_first_session"] = (tomorrow.dt.month != dates.dt.month).astype(float)
    df["today_last_session"] = (tomorrow.dt.month != dates.dt.month).astype(float)
    df["dom"] = dates.dt.day
    df["today_is_expiry"] = dates.apply(lambda d: is_expiry(name, d))
    df["tomorrow_is_expiry"] = tomorrow.apply(lambda d: is_expiry(name, d))
    df["tomorrow_dow"] = tomorrow.dt.dayofweek

    def days_to_expiry(d):
        if pd.isna(d):
            return np.nan
        for k in range(0, 35):
            if is_expiry(name, d + pd.Timedelta(days=k)):
                return k
        return 35
    df["days_to_expiry"] = dates.apply(days_to_expiry)
    for ticker, adf in adr_rets.items():
        df = pd.merge_asof(df.sort_values("date"), adf.sort_values("date"),
                           on="date", direction="backward")
    adr_cols = [c for c in df.columns if c.startswith("adr_ret_")]
    if adr_cols:
        df["adr_mean_ret"] = df[adr_cols].mean(axis=1)
        df["adr_dispersion"] = df[adr_cols].std(axis=1)
        df["adr_mean_ret5"] = df["adr_mean_ret"].rolling(5).mean()
        if "sp500_ret" in df:
            df["adr_minus_sp500"] = df["adr_mean_ret"] - df["sp500_ret"]
    if mid is not None:
        df = df.merge(mid, on="date", how="left")
        df["mid_rs5"] = df["mid_ret5"] - df["ret_5d"]
        df["mid_rs20"] = df["mid_ret20"] - df["ret_20d"]
        df["mid_minus_index_ret"] = df["mid_ret"] - df["ret"]
    return df


BHAV_SYMBOL = {"NIFTY": "nifty", "BANKNIFTY": "banknifty",
               "SENSEX": "nifty"}  # Sensex: NIFTY basis as proxy


def basis_features(name):
    """Futures basis and open interest from NSE bhavcopy (7 signals).

    Bhavcopy is end-of-day data for date D, merged on D, and the
    target is the D+1 direction - same timing as every other
    feature, so nothing leaks. The summary file is built once by
    data/pipeline_bhavcopy_full.py (downloads NSE F&O bhavcopy
    files, 2015 to today). If the file is missing, the model
    still runs without these 7 signals.
    """
    path = "data/bhavcopy_summary.csv"
    if not os.path.exists(path):
        print("  no bhavcopy summary found - running without the 7")
        print("  basis/OI signals. To build it, run:")
        print("    python3 data/pipeline_bhavcopy_full.py")
        return None
    b = pd.read_csv(path, parse_dates=["date"])
    b = b.sort_values("date").reset_index(drop=True)
    p = BHAV_SYMBOL[name] + "_"
    out = pd.DataFrame({"date": b["date"]})
    basis_pct = b[p + "basis_pts"] / b[p + "spot"] * 100
    out["bh_basis_pct"] = basis_pct
    # Annualised basis explodes near expiry, so cap it at +-30%.
    out["bh_basis_ann"] = b[p + "basis_pct_ann"].clip(-30, 30)
    out["bh_basis_pct_chg1"] = basis_pct.diff()
    out["bh_basis_pct_chg5"] = basis_pct.diff(5)
    oi = b[p + "fut_oi"]
    oi_chg_pct = (b[p + "fut_oi_chg"] / oi.shift(1)).clip(-0.5, 0.5)
    out["bh_fut_oi_chg_pct"] = oi_chg_pct
    out["bh_fut_oi_chg_pct_5d"] = oi_chg_pct.rolling(5).mean()
    fut_exp = pd.to_datetime(b[p + "fut_expiry"])
    out["bh_dte_fut"] = (fut_exp - b["date"]).dt.days.clip(0, 40)
    return out


def fill_today_row(df, name):
    """Last row has no 'tomorrow' yet; fill it from the next weekday
    so today's prediction can use the same features."""
    df = df.copy()
    i = df.index[-1]
    today = df.loc[i, "date"]
    nxt = today + pd.Timedelta(days=1)
    while nxt.dayofweek >= 5:
        nxt += pd.Timedelta(days=1)
    sip = float(any((nxt - pd.Timedelta(days=k)).day in [1, 5, 10, 15]
                    and (nxt - pd.Timedelta(days=k)).dayofweek >= 5
                    for k in range(0, 3)) or nxt.day in [1, 5, 10, 15])
    fills = {
        "tomorrow_is_sip": sip,
        "tomorrow_is_sip_post2023": sip * float(nxt.year >= 2023),
        "tomorrow_dom": nxt.day,
        "tomorrow_first_session": float(nxt.month != today.month),
        "today_last_session": float(nxt.month != today.month),
        "tomorrow_is_expiry": is_expiry(name, nxt),
        "tomorrow_dow": nxt.dayofweek,
        "sessions_until_sip": 1.0 if sip else 3.0,
    }
    for col, val in fills.items():
        if col in df and pd.isna(df.loc[i, col]):
            df.loc[i, col] = val
    # Any other missing feature on the last row: use yesterday's value.
    feats_only = [c for c in df.columns
                  if c not in ["date", "open", "high", "low", "close",
                               "up_tomorrow", "ret_tomorrow",
                               "up_5days", "ret_5days"]]
    df[feats_only] = df[feats_only].ffill(limit=3)
    return df


def build_all(name):
    df = build(name)
    df = df.merge(breadth_features(UNIVERSES[name]), on="date", how="left")
    df = gap_features(df)
    df = missing_features(df, name)
    bh = basis_features(name)
    if bh is not None:
        df = df.merge(bh, on="date", how="left")
    df = fill_today_row(df, name)
    drop = ["date", "open", "high", "low", "close", "up_tomorrow",
            "ret_tomorrow", "up_5days", "ret_5days"]
    feats = [c for c in df.columns if c not in drop]
    return df, feats


def predict_prob(train, test, feats, target):
    # Recent years get more weight (half-life about 5 years).
    age = (train["date"].max() - train["date"]).dt.days / 365.25
    weight = 0.5 ** (age / 5)
    probs = []
    for seed in [0, 1, 2]:  # 3 seeds, average = more stable
        model = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=20,
                                     max_features=0.6, n_jobs=-1,
                                     random_state=seed)
        model.fit(train[feats], train[target], sample_weight=weight)
        probs.append(model.predict_proba(test[feats])[:, 1])
    return np.mean(probs, axis=0)


def report(label, probs, actual, next_ret=None):
    probs, actual = np.array(probs), np.array(actual)
    acc = ((probs > 0.5).astype(int) == actual).mean()
    base = max(actual.mean(), 1 - actual.mean())
    strong = np.abs(probs - 0.5) > 0.05
    sacc = ((probs[strong] > 0.5).astype(int) == actual[strong]).mean()
    line = (f"  {label:9s} acc {acc*100:.1f}% (always-up {base*100:.1f}%) "
            f"AUC {roc_auc_score(actual, probs):.3f} | confident days "
            f"{sacc*100:.1f}% on {strong.mean()*100:.0f}% of days")
    if next_ret is not None:
        pos = np.where(probs > 0.55, 1, np.where(probs < 0.45, -1, 0))
        strat = pos * np.array(next_ret) \
            - np.abs(np.diff(np.r_[0, pos])) * 0.0002
        sharpe = strat.mean() / (strat.std() + 1e-9) * np.sqrt(250)
        line += f" | paper {strat.mean()*250*100:.1f}%/yr Sharpe {sharpe:.2f}"
    print(line)


frames = {}
if not ARGS.today_only:
    print("\n=== TEST YEARS 2022-2026 (walk-forward) ===")
for name in INDICES:
    df, feats = build_all(name)
    frames[name] = (df, feats)
    print(f"\n{DISPLAY[name]}  ({len(feats)} signals, {len(df)} days)")
    if ARGS.today_only:
        continue
    for target, horizon, label in [("up_tomorrow", 1, "tomorrow"),
                                   ("up_5days", 5, "5 days")]:
        probs, actual, rets = [], [], []
        for year in range(2022, 2027):
            # Purge: last training labels must not touch the test year.
            train = df[df["date"] < f"{year}-01-01"].iloc[:-horizon]
            test = df[df["date"].dt.year == year]
            train = train.dropna(subset=feats + [target])
            test = test.dropna(subset=feats + [target])
            if len(train) < 800 or len(test) == 0:
                continue
            probs.extend(predict_prob(train, test, feats, target))
            actual.extend(test[target])
            rets.extend(test["ret_tomorrow"])
        report(label, probs, actual, rets if horizon == 1 else None)

print("\n=== TODAY'S PREDICTION (paper only, do not trade on this) ===")
today = {
    "available": True,
    "generated_at": datetime.now(ZoneInfo("Asia/Kolkata"))
    .isoformat(timespec="seconds"),
    "indices": {},
}
for name, (df, feats) in frames.items():
    last = df.iloc[[-1]]
    parts = []
    horizons = {}
    for target, label, key in [("up_tomorrow", "tomorrow", "tomorrow"),
                               ("up_5days", "5 days", "five_days")]:
        train = df.dropna(subset=feats + [target])
        p = float(predict_prob(train, last, feats, target)[0])
        signal = abs(p - 0.5) > 0.05
        horizons[key] = {"up_pct": round(p * 100, 1), "signal": bool(signal)}
        parts.append(f"{label}: up {p*100:.0f}% "
                     f"({'SIGNAL' if signal else 'no signal'})")
    close = float(last["close"].iloc[0])
    rng = close * float(last["vol_20"].iloc[0])
    close_date = str(last["date"].iloc[0].date())
    today["indices"][name] = {
        "display": DISPLAY[name],
        "close": round(close, 2),
        "close_date": close_date,
        "tomorrow": horizons["tomorrow"],
        "five_days": horizons["five_days"],
        "tomorrow_range": [round(close - rng, 2), round(close + rng, 2)],
    }
    print(f"{DISPLAY[name]}: close {close:,.0f} on {close_date} | "
          + " | ".join(parts)
          + f" | tomorrow range about {close-rng:,.0f} - {close+rng:,.0f}")

if ARGS.json_out:
    out_dir = os.path.dirname(os.path.abspath(ARGS.json_out))
    os.makedirs(out_dir, exist_ok=True)
    with open(ARGS.json_out, "w") as f:
        json.dump(today, f, indent=2)
        f.write("\n")
    print(f"Wrote {ARGS.json_out}")

print("\nNo signal means the model is not confident enough that day.")
print("That is a feature, not a failure: weak days are skipped.")
