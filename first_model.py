# First honest model: NIFTY 50, Bank NIFTY, Sensex
# Daily (tomorrow), weekly (5 trading days), intraday (next 30 minutes)
# Rule: no future data. Test is always after train.

import json
import urllib.request
import urllib.parse
import numpy as np
import pandas as pd

HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch(symbol, range_, interval):
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/"
           + urllib.parse.quote(symbol, safe="")
           + f"?range={range_}&interval={interval}")
    req = urllib.request.Request(url, headers=HEADERS)
    data = json.load(urllib.request.urlopen(req, timeout=30))
    result = data["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    df = pd.DataFrame({
        "time": pd.to_datetime(result["timestamp"], unit="s", utc=True)
                  .tz_convert("Asia/Kolkata"),
        "open": quote["open"], "high": quote["high"],
        "low": quote["low"], "close": quote["close"],
    }).dropna()
    return df


def logistic_fit(X, y, lr=0.1, steps=800, l2=0.01):
    Xb = np.c_[np.ones(len(X)), X]
    w = np.zeros(Xb.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Xb @ w))
        grad = Xb.T @ (p - y) / len(y) + l2 * np.r_[0, w[1:]]
        w -= lr * grad
    return w


def logistic_prob(w, X):
    return 1 / (1 + np.exp(-(np.c_[np.ones(len(X)), X] @ w)))


def walk_forward(df, feature_cols, target_col):
    """Train on past, test next year, move forward. Last 5 test years."""
    df = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
    years = sorted(df["date"].dt.year.unique())
    test_years = years[-5:]
    probs, actual = [], []
    for year in test_years:
        train = df[df["date"].dt.year < year]
        test = df[df["date"].dt.year == year]
        if len(train) < 500 or len(test) == 0:
            continue
        mu, sd = train[feature_cols].mean(), train[feature_cols].std() + 1e-9
        w = logistic_fit(((train[feature_cols] - mu) / sd).values,
                         train[target_col].values.astype(float))
        probs.extend(logistic_prob(w, ((test[feature_cols] - mu) / sd).values))
        actual.extend(test[target_col].values)
    probs, actual = np.array(probs), np.array(actual)
    acc = ((probs > 0.5).astype(int) == actual).mean()
    base = max(actual.mean(), 1 - actual.mean())  # always-up baseline
    strong = np.abs(probs - 0.5) > 0.05          # only confident days
    strong_acc = ((probs[strong] > 0.5).astype(int) == actual[strong]).mean() \
        if strong.sum() else np.nan
    return acc, base, strong_acc, int(strong.sum()), len(actual)


# ---------- daily data ----------
print("Loading data...")
indices = {"NIFTY 50": "^NSEI", "Bank NIFTY": "^NSEBANK", "Sensex": "^BSESN"}
daily = {}
for name, sym in indices.items():
    df = fetch(sym, "15y", "1d")
    df["date"] = df["time"].dt.normalize().dt.tz_localize(None)
    daily[name] = df[["date", "open", "high", "low", "close"]]
    print(name, len(df), "days, last:", df["date"].iloc[-1].date(),
          round(df["close"].iloc[-1], 2))

# outside signals, shifted 1 day so no future data leaks in
outside = {}
for name, sym in {"vix": "^INDIAVIX", "usdinr": "USDINR=X",
                  "crude": "CL=F", "sp500": "^GSPC"}.items():
    df = fetch(sym, "15y", "1d")
    df["date"] = df["time"].dt.normalize().dt.tz_localize(None)
    df[name + "_ret"] = df["close"].pct_change()
    if name == "vix":
        outside[name] = df[["date", "close"]].rename(columns={"close": "vix"})
    else:
        df["date"] = df["date"] + pd.Timedelta(days=1)  # known next India day
        outside[name] = df[["date", name + "_ret"]]

results = {}
frames = {}
for name, df in daily.items():
    df = df.copy()
    df["ret"] = df["close"].pct_change()
    for lag in [1, 2, 3, 5, 10]:
        df[f"ret_{lag}"] = df["ret"].shift(lag - 1) if lag > 1 else df["ret"]
    df["ret_5d"] = df["close"].pct_change(5)
    df["ret_20d"] = df["close"].pct_change(20)
    df["vol_20"] = df["ret"].rolling(20).std()
    df["dist_ma20"] = df["close"] / df["close"].rolling(20).mean() - 1
    df["dist_ma50"] = df["close"] / df["close"].rolling(50).mean() - 1
    df["day_range"] = (df["high"] - df["low"]) / df["close"]
    df["gap"] = df["open"] / df["close"].shift(1) - 1
    for key in outside:
        df = pd.merge_asof(df.sort_values("date"), outside[key].sort_values("date"),
                           on="date", direction="backward")
    df["up_tomorrow"] = (df["close"].shift(-1) > df["close"]).astype(float)
    df["up_5days"] = (df["close"].shift(-5) > df["close"]).astype(float)
    df.loc[df.index[-1], "up_tomorrow"] = np.nan
    df.loc[df.index[-5:], "up_5days"] = np.nan

    feats = ["ret", "ret_2", "ret_3", "ret_5d", "ret_20d", "vol_20",
             "dist_ma20", "dist_ma50", "day_range", "gap",
             "vix", "usdinr_ret", "crude_ret", "sp500_ret"]
    feats = [f for f in feats if f in df.columns]

    acc, base, sacc, sn, n = walk_forward(df, feats, "up_tomorrow")
    acc5, base5, sacc5, sn5, n5 = walk_forward(df, feats, "up_5days")
    # range check: tomorrow move inside +- vol_20 ?
    chk = df.dropna(subset=["vol_20"]).copy()
    chk["next_abs"] = chk["ret"].shift(-1).abs()
    chk = chk.dropna(subset=["next_abs"]).tail(5 * 250)
    cover = (chk["next_abs"] <= chk["vol_20"]).mean()
    results[name] = dict(daily_acc=acc, daily_base=base, daily_strong=sacc,
                         daily_strong_n=sn, weekly_acc=acc5, weekly_base=base5,
                         range_cover=cover, test_days=n)
    print(f"\n{name}")
    print(f"  Tomorrow (daily)   : model {acc*100:.1f}%  | always-up {base*100:.1f}%"
          f"  | confident days {sacc*100:.1f}% ({sn} days)")
    print(f"  5 days (weekly): model {acc5*100:.1f}%  | always-up {base5*100:.1f}%")
    print(f"  Range         : tomorrow's move inside our range {cover*100:.0f}% times")
    frames[name] = (df, feats)

# ---------- intraday: next 30 minutes from 5-minute bars ----------
print("\nChecking intraday (next 30 minutes)...")
for name, sym in indices.items():
    df = fetch(sym, "60d", "5m")
    df["ret"] = df["close"].pct_change()
    df["ret_3"] = df["close"].pct_change(3)
    df["ret_6"] = df["close"].pct_change(6)
    df["vol"] = df["ret"].rolling(12).std()
    df["day"] = df["time"].dt.date
    df["from_open"] = df["close"] / df.groupby("day")["open"].transform("first") - 1
    df["mins"] = df["time"].dt.hour * 60 + df["time"].dt.minute
    df["up_30m"] = (df.groupby("day")["close"].shift(-6) > df["close"]).astype(float)
    feats = ["ret", "ret_3", "ret_6", "vol", "from_open", "mins"]
    clean = df.dropna(subset=feats + ["up_30m"]).reset_index(drop=True)
    cut = int(len(clean) * 0.7)
    train, test = clean.iloc[:cut], clean.iloc[cut:]
    mu, sd = train[feats].mean(), train[feats].std() + 1e-9
    w = logistic_fit(((train[feats] - mu) / sd).values,
                     train["up_30m"].values.astype(float))
    p = logistic_prob(w, ((test[feats] - mu) / sd).values)
    acc = ((p > 0.5).astype(int) == test["up_30m"].values).mean()
    base = max(test["up_30m"].mean(), 1 - test["up_30m"].mean())
    print(f"  {name}: model {acc*100:.1f}% | always-up {base*100:.1f}%"
          f" | test bars {len(test)}")

# ---------- today's prediction, written before the result ----------
print("\n=== TODAY'S PREDICTION (paper only, do not trade on this) ===")
for name, (df, feats) in frames.items():
    last = df.iloc[[-1]]
    out = []
    for target, label in [("up_tomorrow", "tomorrow"), ("up_5days", "5 days")]:
        train = df.dropna(subset=feats + [target])
        mu, sd = train[feats].mean(), train[feats].std() + 1e-9
        w = logistic_fit(((train[feats] - mu) / sd).values,
                         train[target].values.astype(float))
        p = logistic_prob(w, ((last[feats] - mu) / sd).values)[0]
        out.append(f"{label}: up {p*100:.0f}% chance")
    close = last["close"].iloc[0]
    rng = close * last["vol_20"].iloc[0]
    print(f"{name}: close {close:,.0f} | " + " | ".join(out)
          + f" | tomorrow range about {close-rng:,.0f} - {close+rng:,.0f}")

print("\nNote: accuracy near 50% is normal. Markets are hard.")
print("Asli kaam: baseline se better + confident days pe zyada sahi + range sahi.")
