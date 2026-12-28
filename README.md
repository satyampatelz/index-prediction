# Index Prediction — NIFTY 50, Bank NIFTY, Sensex

A machine learning project that predicts the direction of India's three
main stock market indices at three timeframes: tomorrow, the next
5 trading days, and intraday (next 30 minutes).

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

## What the model sees

- Past returns (1, 2, 3, 5 and 20 days), volatility, distance from
  20-day and 50-day averages, day range and opening gap
- India VIX (fear index)
- USD-INR, crude oil and the US market (S&P 500), shifted by one day
  so no future data can leak into training

## How it is tested

Walk-forward testing on the last 5 years: train on the past, test on
the next year, move forward. The model is always compared with a
simple baseline — "always say up".

First results (28 Dec 2026, 15 years of daily data, ~3,680 days):

| Index | Tomorrow | Always-up baseline | Confident days | Range coverage |
|---|---|---|---|---|
| NIFTY 50 | 53.0% | 52.6% | 55.0% | 68% |
| Bank NIFTY | 52.9% | 53.1% | 57.6% | 71% |
| Sensex | 52.9% | 51.8% | 56.0% | 68% |

The 5-day and intraday versions do not beat the baseline yet. That is
the next work: better signals, better models, and a daily paper log.

Accuracy near 50% is normal in markets. Any model claiming 90% is
lying or leaking future data.

## Run it

```bash
pip install -r requirements.txt
python3 first_model.py
```

Data comes from Yahoo Finance chart data (public, no key needed).

## Roadmap

- [x] First honest model: daily, 5-day and intraday
- [ ] Daily paper prediction log, checked every evening
- [ ] Stronger signals: FII/DII flow, option chain, news sentiment
- [ ] Better models and probability calibration
- [ ] Premium dashboard showing all three indices and timeframes
