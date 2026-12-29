"""Groww data par walk-forward accuracy evaluation (honest, no tuning).

Rules (robot wale, pehle se tay - test data par koi tuning nahi):
- Train sirf pichhle dinon par, har 5 trading din me retrain.
- Signal candle start >= 13:30, chance >= 55%, predicted move >= 4.5bp.
- Entry agli candle ke OPEN par (signal candle close achievable nahi).
- Target 2x / SL 1x predicted move; ek candle me dono lage to SL pehle
  (conservative). Model-exit: direction chance <45% lagatar 2 candle
  -> agli candle open par exit. Stuck: 25 min baad progress <25% aur
  chance <55% -> agli open exit. Max hold 60 min, 15:25 forced.
- Ek time par ek trade, max 3/day, 10-min cooldown, expiry (Tuesday)
  din entry nahi, entry 14:30 ke baad nahi.
- Costs: gross / minus 2 spot pts (lagbhag Rs63/lot round trip) /
  minus 4 / minus 6 pts (spread+slippage sensitivity).

Output: console summary + docs/accuracy-groww.md
"""
import json
import math
import os
from datetime import timedelta

import numpy as np
import pandas as pd

import groww_data
import intraday_signal as sig

BASE = os.path.dirname(os.path.abspath(__file__))
TRAIN_DAYS = 55
RETRAIN_EVERY = 5
COST_SCENARIOS = [0, 2, 4, 6]  # spot points round trip


def load_bars():
    bars = {}
    for name in ["NIFTY", "BANKNIFTY", "SENSEX", "VIX", "IT"]:
        candles = groww_data.read_cache(name, 5)
        df = groww_data.to_dataframe(candles)
        bars[name] = sig.session(df) if df is not None else None
    # Groww par baaki sectors/USDINR verified nahi - missing rakho,
    # unke features all-NaN honge aur drop ho jayenge.
    for name in list(sig.SECTORS) + ["USDINR"]:
        bars.setdefault(name, None)
    return bars


def usable_feats(df, feats):
    """All-NaN / constant-missing feature columns hatao."""
    keep = [f for f in feats if df[f].notna().mean() > 0.5]
    return keep


def simulate_day(day_df, feats, models, move_reg):
    """Ek din ke robot-rule trades + saare afternoon predictions."""
    trades, preds = [], []
    rows = list(day_df.iterrows())
    # Batch predict: poore din ka p_up ek saath (result wahi, tez bahut)
    valid = day_df[feats].notna().all(axis=1).values
    p_all = [None] * len(rows)
    move_all = [None] * len(rows)
    if valid.any():
        X = day_df.loc[valid, feats].values.astype(float)
        p_batch = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
        move_batch = move_reg.predict(X)
        for k, idx in enumerate(np.where(valid)[0]):
            p_all[idx] = float(p_batch[k])
            move_all[idx] = float(move_batch[k])
    i = 0
    cooldown_until = None
    while i < len(rows):
        t, row = rows[i]
        mins = t.hour * 60 + t.minute
        p_up = p_all[i]
        if p_up is not None:
            direction = "upar" if p_up >= 0.5 else "neeche"
            chance = max(p_up, 1 - p_up) * 100
            if mins >= sig.AFTERNOON_MIN and not pd.isna(row.get("ret_20")):
                preds.append({"time": t, "chance": chance,
                              "correct": (row["ret_20"] > 0) == (p_up >= 0.5)})
        # entry check
        if (p_up is None or mins < sig.AFTERNOON_MIN or mins >= 14 * 60 + 30
                or len(trades) >= 3 or t.weekday() == sig.EXPIRY_WEEKDAY
                or (cooldown_until and t < cooldown_until)
                or chance < sig.CHANCE_LO):
            i += 1
            continue
        pred_bp_raw = move_all[i]
        if pred_bp_raw < sig.MIN_MOVE_BP:
            i += 1
            continue
        pred_bp = min(max(pred_bp_raw, sig.PRED_MOVE_CLIP_BP[0]),
                      sig.PRED_MOVE_CLIP_BP[1])
        if i + 1 >= len(rows):
            break
        entry_t, entry_row = rows[i + 1]
        entry = float(entry_row["open"])  # agli candle open = achievable
        sign = 1 if direction == "upar" else -1
        target = entry + sign * max(5, round(entry * sig.TARGET_MULT * pred_bp / 1e4))
        stoploss = entry - sign * max(4, round(entry * sig.SL_MULT * pred_bp / 1e4))
        exit_price, exit_t, reason = None, None, None
        weak_streak = 0
        j = i + 1
        while j < len(rows):
            ct, crow = rows[j]
            held_min = (ct - entry_t).total_seconds() / 60 + 5
            hi, lo = float(crow["high"]), float(crow["low"])
            hit_sl = lo <= stoploss if sign > 0 else hi >= stoploss
            hit_tg = hi >= target if sign > 0 else lo <= target
            if hit_sl:  # dono ek candle me to SL pehle (conservative)
                exit_price, exit_t, reason = stoploss, ct, "stoploss"
                break
            if hit_tg:
                exit_price, exit_t, reason = target, ct, "target"
                break
            if ct.hour * 60 + ct.minute >= 15 * 60 + 20:
                exit_price, exit_t, reason = float(crow["close"]), ct, "day-end"
                break
            if held_min >= 60:
                exit_price, exit_t, reason = float(crow["close"]), ct, "60-min"
                break
            # model reading is candle par (provisional nahi, pakki candle)
            if p_all[j] is not None:
                p2 = p_all[j]
                dir_chance = (p2 if sign > 0 else 1 - p2) * 100
                weak_streak = weak_streak + 1 if dir_chance < 45 else 0
                progress = sign * (float(crow["close"]) - entry) / abs(target - entry)
                nxt = rows[j + 1][1]["open"] if j + 1 < len(rows) else crow["close"]
                if weak_streak >= 2:
                    exit_price, exit_t, reason = float(nxt), ct, "model-exit"
                    break
                if held_min >= 25 and progress < 0.25 and dir_chance < 55:
                    exit_price, exit_t, reason = float(nxt), ct, "stuck"
                    break
            j += 1
        if exit_price is None:
            exit_price = float(rows[-1][1]["close"])
            exit_t, reason = rows[-1][0], "day-end"
        points = sign * (exit_price - entry)
        trades.append({"date": str(t.date()), "signal_time": str(t),
                       "entry_time": str(entry_t), "exit_time": str(exit_t),
                       "direction": direction, "chance": round(chance, 1),
                       "entry": entry, "exit": exit_price,
                       "points": round(points, 2), "reason": reason})
        cooldown_until = exit_t + timedelta(minutes=10)
        i = j + 1
    return trades, preds


def summarise(trades, preds, test_days):
    out = {"test_days": len(test_days), "trades": len(trades)}
    if trades:
        pts = np.array([t["points"] for t in trades], dtype=float)
        out["win_rate_pct"] = round(float((pts > 0).mean() * 100), 1)
        out["avg_win"] = round(float(pts[pts > 0].mean()), 2) if (pts > 0).any() else None
        out["avg_loss"] = round(float(pts[pts <= 0].mean()), 2) if (pts <= 0).any() else None
        out["gross_points"] = round(float(pts.sum()), 1)
        out["net_by_cost_pts"] = {
            str(c): round(float((pts - c).sum()), 1) for c in COST_SCENARIOS}
        daily = pd.Series(pts).groupby([t["date"] for t in trades]).sum()
        out["days_traded"] = int(len(daily))
        out["best_day"] = round(float(daily.max()), 1)
        out["worst_day"] = round(float(daily.min()), 1)
        cum = np.cumsum(pts - 2)  # 2pt cost par drawdown
        out["max_drawdown_pts_at_2pt_cost"] = round(
            float((np.maximum.accumulate(cum) - cum).max()), 1) if len(cum) else 0
        reasons = {}
        for t in trades:
            reasons[t["reason"]] = reasons.get(t["reason"], 0) + 1
        out["exit_reasons"] = reasons
    # calibration buckets
    buckets = []
    for lo, hi in [(50, 55), (55, 60), (60, 65), (65, 100)]:
        sel = [p for p in preds if lo <= p["chance"] < hi]
        if sel:
            buckets.append({"bucket": f"{lo}-{hi}%", "n": len(sel),
                            "actual_correct_pct": round(
                                float(np.mean([p["correct"] for p in sel]) * 100), 1)})
    out["calibration"] = buckets
    out["afternoon_predictions"] = len(preds)
    if preds:
        out["direction_accuracy_pct"] = round(
            float(np.mean([p["correct"] for p in preds]) * 100), 1)
    return out


def main():
    bars = load_bars()
    df, feats_all = sig.build_features("NIFTY", bars)
    feats = usable_feats(df, feats_all)
    dropped = [f for f in feats_all if f not in feats]
    days = sorted(set(df.index.date))
    print(f"Dataset: {len(days)} din {days[0]}..{days[-1]}, "
          f"features {len(feats)}/{len(feats_all)} (dropped {dropped})")
    test_days = days[TRAIN_DAYS:]
    trades, preds = [], []
    models = move_reg = None
    for k, day in enumerate(test_days):
        if k % RETRAIN_EVERY == 0:
            models, move_reg = sig.train_model(
                "NIFTY", df, feats, before_date=day, train_days=TRAIN_DAYS)
            print(f"retrain before {day} (test day {k+1}/{len(test_days)})")
        day_df = df[df.index.date == day]
        t, p = simulate_day(day_df, feats, models, move_reg)
        trades.extend(t)
        preds.extend(p)
    summary = summarise(trades, preds, test_days)
    summary["dataset"] = {"days": len(days), "from": str(days[0]),
                          "to": str(days[-1]),
                          "features_used": len(feats),
                          "features_dropped": dropped,
                          "train_days": TRAIN_DAYS,
                          "retrain_every_days": RETRAIN_EVERY}
    print(json.dumps(summary, indent=2))
    os.makedirs(os.path.join(BASE, "docs"), exist_ok=True)
    with open(os.path.join(BASE, "docs", "accuracy-groww.json"), "w") as f:
        json.dump({"summary": summary, "trades": trades}, f, indent=2)
    write_report(summary)
    return summary


def write_report(s):
    d = s["dataset"]
    lines = [
        "# Accuracy - Groww data walk-forward (2026-12-29)",
        "",
        f"Dataset: Groww public chart endpoint, NIFTY 5m, {d['days']} din "
        f"({d['from']} se {d['to']}), features {d['features_used']} "
        f"(dropped, Groww par verified nahi: {', '.join(d['features_dropped']) or 'koi nahi'}).",
        f"Train {d['train_days']} din, har {d['retrain_every_days']} din retrain, "
        f"test {s['test_days']} din. Koi threshold tuning test par nahi hui.",
        "",
        "## Robot-rule trades (13:30+, chance>=55%, entry agli candle open,",
        "target/SL/model-exit/stuck/60-min, max 3/day, expiry din band)",
        "",
        f"- Trades: **{s['trades']}** ({s.get('days_traded', 0)} din me)",
        f"- Win rate: **{s.get('win_rate_pct')}%**, avg win {s.get('avg_win')} pts, "
        f"avg loss {s.get('avg_loss')} pts",
        f"- Gross points: **{s.get('gross_points')}**",
    ]
    for c, net in s.get("net_by_cost_pts", {}).items():
        lines.append(f"- Net minus {c} pts/trade cost: **{net} pts**")
    lines += [
        f"- Best day {s.get('best_day')} pts, worst day {s.get('worst_day')} pts, "
        f"max drawdown (2pt cost par) {s.get('max_drawdown_pts_at_2pt_cost')} pts",
        f"- Exit reasons: {s.get('exit_reasons')}",
        "",
        "## Calibration (afternoon predictions, next-20m direction)",
        "",
        f"Total predictions: {s['afternoon_predictions']}, overall direction "
        f"accuracy {s.get('direction_accuracy_pct')}%",
        "",
        "| Chance bucket | n | Asal sahi % |",
        "|---|---|---|",
    ]
    for b in s["calibration"]:
        lines.append(f"| {b['bucket']} | {b['n']} | {b['actual_correct_pct']}% |")
    lines += [
        "",
        "## Sach / caveats",
        "",
        "- Ye paper simulation hai: entry agli candle open, SL pehle jab dono",
        "  ek candle me lage. Asal option premium/theta/spread isme nahi hai -",
        "  cost scenarios sirf spot-points andaaz hain.",
        "- 55% accuracy pakki karne ke liye lagbhag 385 trades chahiye;",
        f"  yahan {s['trades']} trades hain, isliye number andaza hai, proof nahi.",
        "- Groww endpoint unofficial hai; live delay abhi napna baki hai.",
        "- Model ke feature set/thresholds purane experiments se aaye hain jo",
        "  isi tarah ke data par chune gaye the - isliye ye result thoda",
        "  optimistic ho sakta hai. Asli proof aage ke paper record se milega.",
    ]
    with open(os.path.join(BASE, "docs", "accuracy-groww.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
