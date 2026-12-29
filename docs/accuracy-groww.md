# Accuracy - Groww data walk-forward (2026-12-29)

Dataset: Groww public chart endpoint, NIFTY 5m, 250 din (2025-12-22 se 2026-12-29), features 58 (dropped, Groww par verified nahi: r_sec_disp, r_usdinr_chg, r_usdinr_30m).
Train 55 din, har 5 din retrain, test 195 din. Koi threshold tuning test par nahi hui.

## Robot-rule trades (13:30+, chance>=55%, entry agli candle open,
target/SL/model-exit/stuck/60-min, max 3/day, expiry din band)

- Trades: **268** (152 din me)
- Win rate: **37.7%**, avg win 29.5 pts, avg loss -21.06 pts
- Gross points: **-537.8**
- Net minus 0 pts/trade cost: **-537.8 pts**
- Net minus 2 pts/trade cost: **-1073.7 pts**
- Net minus 4 pts/trade cost: **-1609.8 pts**
- Net minus 6 pts/trade cost: **-2145.8 pts**
- Best day 134.0 pts, worst day -103.0 pts, max drawdown (2pt cost par) 1236.2 pts
- Exit reasons: {'stoploss': 137, 'target': 51, 'stuck': 49, '60-min': 18, 'model-exit': 10, 'day-end': 3}

## Calibration (afternoon predictions, next-20m direction)

Total predictions: 2534, overall direction accuracy 51.0%

| Chance bucket | n | Asal sahi % |
|---|---|---|
| 50-55% | 1348 | 49.9% |
| 55-60% | 763 | 52.4% |
| 60-65% | 318 | 49.1% |
| 65-100% | 105 | 61.9% |

## Sach / caveats

- Ye paper simulation hai: entry agli candle open, SL pehle jab dono
  ek candle me lage. Asal option premium/theta/spread isme nahi hai -
  cost scenarios sirf spot-points andaaz hain.
- 55% accuracy pakki karne ke liye lagbhag 385 trades chahiye;
  yahan 268 trades hain, isliye number andaza hai, proof nahi.
- Groww endpoint unofficial hai; live delay abhi napna baki hai.
- Model ke feature set/thresholds purane experiments se aaye hain jo
  isi tarah ke data par chune gaye the - isliye ye result thoda
  optimistic ho sakta hai. Asli proof aage ke paper record se milega.

## Chance bucket ke hisab se trades

| Chance | Trades | Win % | Gross pts | Net (2pt cost) |
|---|---|---|---|---|
| 55-60% | 188 | 39.9% | -5.2 | -381.2 |
| 60-65% | 56 | 35.7% | -256.8 | -368.8 |
| 65%+ | 24 | 25.0% | -275.8 | -323.8 |

Matlab: zyada chance wala signal zyada bharosemand NAHI nikla is
test me. Chance % ko asal odds mat samjho.

## Groww vs Yahoo data

- Groww: 250 din (2025-12-22 se), 18,781 five-minute candles har
  index (NIFTY/BANKNIFTY/SENSEX/VIX/IT), bina login, cache
  `data/groww_cache/` me. 1-minute NIFTY bhi milta hai.
- Yahoo: sirf ~60 din 5m history.
- Overlap ke 4,498 candles me close ka farak: median 0.05 pts,
  mean 0.16 pts, max 4.8 pts, 46% exact match. Data lagbhag wahi
  hai; Groww ka fayda lambi history + app se exact closing match
  hai, Yahoo ka fayda zyada symbols (sectors/USDINR).
- Live delay dono ka abhi napna baki hai (market hours test).

## Verdict (plain)

**Model abhi paisa banane layak nahi hai.** 195 test din, 268
robot-rule trades, gross hi -537.8 points hai, kharcha ke baad
aur bura. Direction accuracy 51.0% hai - sikka uchhalne se
thoda hi upar. Paper record jaari rakho, real paisa bilkul nahi.
Model better karna hai to pehle ye samajhna hoga ki stoploss
137 baar kyun laga aur chance calibration kyun ulta hai.
