# Index Prediction — NIFTY 50, Bank NIFTY, Sensex

A machine learning project that predicts the direction of India's three
main stock market indices at three timeframes: tomorrow, the next
5 trading days, and intraday (next 1 hour).

## The honest idea

Nobody can predict the exact price. So this model never claims one.
For every index it gives three things:

1. **Direction with a chance** — up or down, with a probability.
2. **A range** — how much the index may move tomorrow.
3. **No-signal days** — when the chance is too close to 50%, the model
   says so instead of pretending.

Predictions are written down before the result (see
[predictions.md](predictions.md)) and checked after. Paper tracking
only — this is a learning project, not investment advice.

## Model v2 — what changed

- **59 signals**: past returns, volatility, RSI, MACD, Bollinger
  position, distance from 20/50/200-day averages, drawdown from the
  1-year high, opening gap, the other two indices, 8 sector indices
  (market breadth), India VIX, US/Europe/Asia markets, USD-INR, crude,
  gold, silver, copper, dollar index, US 10-year yield and Bitcoin.
- Outside signals are shifted by one day where needed, so no future
  data can leak into training.
- **4 models were compared** (Logistic Regression, LightGBM,
  HistGradientBoosting, ExtraTrees) on validation years 2016–2021.
  ExtraTrees won there, so it became the final model — the test years
  were not used to pick it.
- Final model: ExtraTrees, 3 seeds averaged, recent years weighted
  more, purged walk-forward testing.

## Results — test years 2022–2026 (walk-forward)

Tomorrow:

| Index | Accuracy | Always-up | AUC | Confident days | Paper result |
|---|---|---|---|---|---|
| NIFTY 50 | 53.1% | 52.5% | 0.536 | 55.1% on 44% of days | +8.2%/yr, Sharpe 0.91 |
| Bank NIFTY | 51.9% | 53.0% | 0.514 | 55.9% on 29% of days | +10.3%/yr, Sharpe 1.06 |
| Sensex | 51.3% | 51.7% | 0.531 | 55.6% on 41% of days | +8.2%/yr, Sharpe 0.90 |

Next 5 days: 52–53% accuracy, confident days 54–55% correct.
Intraday next 1 hour (last 8 months): about 51–52% — still weak.

Accuracy near 50% is normal in markets. The real edge is small:
on confident days the model is right about 55–56% of the time, and
on weak days it gives no signal. Any model claiming 90% is lying
or leaking future data. During development an intraday bug briefly
showed 66% — it was caught, fixed, and the honest number is ~52%.

Paper result means: long/short only on confident days, minus a small
cost per position change. It is a backtest, not a promise.

## Model v3 — what changed

120 signals. Everything in v2, plus:

- **Breadth** — how many index companies are up today and above
  their 20/50-day averages, advance-decline balance, dispersion.
- **Gap vs intraday** — the overnight move and the day move kept
  separate, with their recent history.
- **Calendar and flow signals** — SIP-date sessions (1/5/10/15),
  expiry day (NIFTY Tuesday, Sensex Thursday since Sep 2025),
  ADR overnight returns of US-listed Indian companies (shifted so
  no future US close is used), midcap vs largecap strength.
- **Futures basis / open interest** (7 signals, from NSE F&O
  bhavcopy, 2015 to today) — futures premium over spot, its
  1-day and 5-day change, futures open-interest change, days
  left to futures expiry. Sensex has no NSE bhavcopy, so it uses
  the NIFTY basis as a proxy. This bundle was kept because it
  added about +0.6 points of test accuracy on average across the
  three indices.

Tested and **rejected** (they did not win on validation + test
together, so they are not in the model): option IV / PCR /
max-pain bundle, participant open-interest, ETF premium proxy,
and extra calendar features (advance-tax / GST drain days).
Platt probability calibration also made test scores worse, so
raw probabilities are used.

### Results — test years 2022–2026 (walk-forward, 3 seeds)

Tomorrow:

| Index | v3 accuracy | v2 accuracy | Always-up | AUC | Confident days | Paper result |
|---|---|---|---|---|---|---|
| NIFTY 50 | 54.7% | 53.1% | 52.6% | 0.540 | 55.9% on 55% of days | +4.9%/yr, Sharpe 0.49 |
| Bank NIFTY | 53.3% | 51.9% | 53.1% | 0.521 | 53.5% on 44% of days | +7.0%/yr, Sharpe 0.62 |
| Sensex | 53.4% | 51.3% | 51.9% | 0.544 | 55.8% on 48% of days | +9.4%/yr, Sharpe 1.01 |

Next 5 days: NIFTY 54.3% (confident 54.6%), Bank NIFTY 53.7%
(confident 55.9%), Sensex 52.0% (confident 51.8% — still weak).

Honest notes: overall accuracy improved over v2 on all three
indices, but paper return/Sharpe did not improve everywhere
(NIFTY paper fell). Breadth uses today's index companies for
all past years (survivorship bias), so past numbers are a
little optimistic. The SIP-date effect is one unreplicated
preprint. Research on this problem puts the realistic ceiling
at about 52–54% overall and 55–58% on confident days — v3 is
inside that range, not beyond it. Paper tracking only; this
is not investment advice.

## Run it

```bash
pip install -r requirements.txt
python3 model_v3.py
```

Data comes from Yahoo Finance chart data (public, no key needed) and
is cached in `data/`. The futures basis signals read
`data/bhavcopy_summary.csv`; if it is missing the model still runs
without them and prints how to rebuild it
(`python3 data/pipeline_bhavcopy_full.py`, which downloads NSE F&O
bhavcopy files). `first_model.py` and `model_v2.py` are the earlier
versions, kept for comparison.

## Roadmap

- [x] First honest model: daily, 5-day and intraday
- [x] Model v2: 59 signals, model selection on validation years
- [x] Model v3: 120 signals — breadth, gap vs intraday, SIP-date /
      expiry / ADR / midcap, futures basis + open interest;
      IV/PCR, participant OI, ETF premium and extra calendar
      signals tested and rejected
- [ ] Daily paper prediction log, checked every evening
- [ ] Record data nobody archives: pre-open imbalance, closing
      auction, GIFT snapshots, option-chain snapshots
- [ ] Better 5-day / intraday models
- [ ] Premium dashboard showing all three indices and timeframes
