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

## Run it

```bash
pip install -r requirements.txt
python3 model_v2.py
```

Data comes from Yahoo Finance chart data (public, no key needed) and
is cached in `data/`. `first_model.py` is the simple first version,
kept for comparison.

## Roadmap

- [x] First honest model: daily, 5-day and intraday
- [x] Model v2: 59 signals, model selection on validation years
- [ ] Daily paper prediction log, checked every evening
- [ ] Stronger signals: FII/DII flow, option chain (PCR, max pain),
      news sentiment, GIFT Nifty
- [ ] Probability calibration and better 5-day / intraday models
- [ ] Premium dashboard showing all three indices and timeframes
