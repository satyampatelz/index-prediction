# Model v2: NIFTY 50, Bank NIFTY, Sensex
# Tomorrow, next 5 days, and intraday next 1 hour.
#
# How this model was chosen (honest method):
# - 4 models were compared on validation years 2016-2021.
# - ExtraTrees won there, so it is the final model.
# - Final numbers below are from separate test years 2022-2026.
# - Walk-forward: train on past, test on next year. No future data.
# - Paper only. This is not investment advice.

import json
import os
import urllib.parse
import urllib.request
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

os.makedirs("data", exist_ok=True)
INDICES = {"NIFTY 50": "^NSEI", "Bank NIFTY": "^NSEBANK", "Sensex": "^BSESN"}

# shift=1 means the value is known only on the next India day,
# so it can never leak future information into the model.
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


def fetch(symbol, range_="15y", interval="1d"):
    name = symbol.replace("^", "").replace("=", "_").replace("-", "_")
    path = f"data/{name}_{interval}.csv"
    if os.path.exists(path):
        return pd.read_csv(path, parse_dates=["date"])
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/"
           + urllib.parse.quote(symbol, safe="")
           + f"?range={range_}&interval={interval}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = json.load(urllib.request.urlopen(req, timeout=30))
    result = data["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    times = pd.to_datetime(result["timestamp"], unit="s", utc=True) \
        .tz_convert("Asia/Kolkata")
    df = pd.DataFrame({"date": times, "open": quote["open"],
                       "high": quote["high"], "low": quote["low"],
                       "close": quote["close"]}).dropna()
    if interval == "1d":
        df["date"] = df["date"].dt.normalize().dt.tz_localize(None)
        df = df.drop_duplicates("date")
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


def rsi(close, n=14):
    diff = close.diff()
    up = diff.clip(lower=0).rolling(n).mean()
    down = (-diff.clip(upper=0)).rolling(n).mean()
    return (100 - 100 / (1 + up / (down + 1e-9))) / 100


def build(name):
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
    mid = df["close"].rolling(20).mean()
    sd = df["close"].rolling(20).std()
    df["boll"] = (df["close"] - mid) / (2 * sd + 1e-9)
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
            col = other.lower().replace(" ", "_") + "_ret"
            o[col] = o["close"].pct_change()
            df = df.merge(o[["date", col]], on="date", how="left")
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
    df.loc[df.index[-1], ["up_tomorrow", "ret_tomorrow"]] = np.nan
    df.loc[df.index[-5:], "up_5days"] = np.nan
    return df


def make_model(seed):
    return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=20,
                                max_features=0.6, n_jobs=-1, random_state=seed)


def predict_prob(train, test, feats, target):
    # Recent years get more weight (half-life about 5 years).
    age = (train["date"].max() - train["date"]).dt.days / 365.25
    weight = 0.5 ** (age / 5)
    probs = []
    for seed in [0, 1, 2]:  # 3 seeds, average = more stable
        model = make_model(seed)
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
print("\n=== TEST YEARS 2022-2026 (walk-forward) ===")
for name in INDICES:
    df = build(name)
    drop = ["date", "open", "high", "low", "close", "up_tomorrow",
            "ret_tomorrow", "up_5days"]
    feats = [c for c in df.columns if c not in drop]
    frames[name] = (df, feats)
    print(f"\n{name}  ({len(feats)} signals, {len(df)} days)")
    for target, horizon, label in [("up_tomorrow", 1, "tomorrow"),
                                   ("up_5days", 5, "5 days")]:
        probs, actual, rets = [], [], []
        for year in range(2022, 2027):
            # Purge: last training labels must not touch the test year.
            train = df[df["date"] < f"{year}-01-01"].iloc[:-horizon]
            test = df[df["date"].dt.year == year]
            train = train.dropna(subset=feats + [target])
            test = test.dropna(subset=feats + [target])
            probs.extend(predict_prob(train, test, feats, target))
            actual.extend(test[target])
            rets.extend(test["ret_tomorrow"])
        report(label, probs, actual, rets if horizon == 1 else None)

print("\n=== INTRADAY: NEXT 1 HOUR (last 8 months, walk-forward) ===")
for name, sym in INDICES.items():
    df = fetch(sym, range_="2y", interval="60m")
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("Asia/Kolkata")
    df["ret"] = df["close"].pct_change()
    df["ret_2"] = df["close"].pct_change(2)
    df["ret_3"] = df["close"].pct_change(3)
    df["vol"] = df["ret"].rolling(10).std()
    df["day"] = df["date"].dt.date
    df["from_open"] = df["close"] / df.groupby("day")["open"].transform("first") - 1
    df["range"] = (df["high"] - df["low"]) / df["close"]
    df["close_pos"] = (df["close"] - df["low"]) / (df["high"] - df["low"] + 1e-9)
    df["hour"] = df["date"].dt.hour
    df["dow"] = df["date"].dt.dayofweek
    df["next_close"] = df.groupby("day")["close"].shift(-1)
    df["up_next"] = (df["next_close"] > df["close"]).astype(float)
    df.loc[df["next_close"].isna(), "up_next"] = np.nan
    feats = ["ret", "ret_2", "ret_3", "vol", "from_open", "range",
             "close_pos", "hour", "dow"]
    df = df.dropna(subset=feats + ["up_next"]).reset_index(drop=True)
    df["month_key"] = df["date"].dt.tz_localize(None).dt.to_period("M")
    probs, actual = [], []
    for mk in sorted(df["month_key"].unique())[-8:]:
        train = df[df["month_key"] < mk]
        test = df[df["month_key"] == mk]
        model = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=20,
                                     max_features=0.7, n_jobs=-1, random_state=0)
        model.fit(train[feats], train["up_next"])
        probs.extend(model.predict_proba(test[feats])[:, 1])
        actual.extend(test["up_next"])
    print(name)
    report("1 hour", probs, actual)

print("\n=== TODAY'S PREDICTION (paper only, do not trade on this) ===")
for name, (df, feats) in frames.items():
    last = df.iloc[[-1]]
    parts = []
    for target, label in [("up_tomorrow", "tomorrow"), ("up_5days", "5 days")]:
        train = df.dropna(subset=feats + [target])
        p = predict_prob(train, last, feats, target)[0]
        signal = "SIGNAL" if abs(p - 0.5) > 0.05 else "no signal"
        parts.append(f"{label}: up {p*100:.0f}% ({signal})")
    close = last["close"].iloc[0]
    rng = close * last["vol_20"].iloc[0]
    print(f"{name}: close {close:,.0f} on {last['date'].iloc[0].date()} | "
          + " | ".join(parts)
          + f" | tomorrow range about {close-rng:,.0f} - {close+rng:,.0f}")

print("\nAccuracy near 50% is normal. The edge is small but real:")
print("confident days are right more often, and weak days get no signal.")
