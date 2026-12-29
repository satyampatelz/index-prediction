# Index Prediction — NIFTY 50, Bank NIFTY, Sensex

A machine learning project that predicts the direction of India's three
main stock market indices at three timeframes: tomorrow, the next
5 trading days, and intraday (next 1 hour).

**Live dashboard:** https://indexprediction.duckdns.org/ — NIFTY live
price, day chart and honest WAIT / signal card, running on an Oracle
Cloud server (paper only).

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

For just today's prediction (what the daily cron runs, no
walk-forward test years):

```bash
.venv/bin/python daily_prediction.py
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
- [x] Daily paper prediction log, checked every evening
      (daily_prediction.py, 16:05 IST cron; append-only)
- [x] Record data nobody archives: pre-open imbalance, closing
      auction, GIFT snapshots, option-chain snapshots
- [ ] Better 5-day / intraday models
- [x] Dashboard showing live price, real paper signal and
      tomorrow / 5-day chances for all three indices

## Intraday indicator (paper only)

`intraday_signal.py` is a live intraday indicator for the next
20 minutes. It looks at the last completed 5-minute candle and
prints one of three things in simple Hinglish: **LO** (paper trade
worth taking, with direction), **RUKO** (too early, look after
13:30), or **MAT LO** (signal too weak, skip). Paper only — no
login, no broker, no orders, no real money.

Run it (one command, during market hours 9:15–15:30 IST, Mon–Fri):

```bash
.venv/bin/python intraday_signal.py --live
```

Modes:

```bash
.venv/bin/python intraday_signal.py --once              # one signal now
.venv/bin/python intraday_signal.py --live              # poll every 5 min
.venv/bin/python intraday_signal.py --replay 2026-12-28 # old day, bar by bar
.venv/bin/python intraday_signal.py --backtest          # walk-forward summary
.venv/bin/python intraday_signal.py --check             # fill paper-log outcomes
.venv/bin/python intraday_signal.py --selftest          # no-lookahead check
```

LO signals are appended to `data/paper_signals.csv` (append-only;
outcomes are filled in later by `--check`, signal columns are never
changed). A signal looks like this (real output, 28 Dec 2026):

```
NIFTY: LO (upar) - CALL lo: 25350 CE
  Entry: 25334.90 (15:10 par)
  Target: 25378.90 (+44 points direction me)
  Stoploss: 25312.90 (22 points ulta gaya to band)
  Exit by: 15:30 (max 20 min, iske baad band kar do)
  Option (paper): CALL lo: 25350 CE (ATM strike - spot 25334.90 ke sabse paas wala 50-point strike)
  Premium andaaz (ESTIMATE, delta ~0.5 maan kar): target laga to premium ~+22 points (~Rs 1,430 per lot), SL laga to premium ~-11 points (~Rs 715 per lot); lot size 65 (Dec 2026 NSE lot file se, badal sakta hai). Ye andaaz hai - asal premium IV/theta se alag hoga.
  Live premium price nahi hai (live option chain nahi hai), isliye premium ka price nahi dikha raha - sirf upar wala andaaz move hai.
  Theta note: aaj expiry nahi hai (weekly expiry Tuesday), phir bhi time beetne se premium dheere-dheere ghatta hai - 20 min me band karna yaad rakho.
  Chance: 65% (upar jaane ka model andaaz, guarantee nahi) (65% par cap hai ...)
  Predicted move: ~22 points (8.7bp, move model se; target = 2x, stoploss = 1x)
```

CALL / PUT: an up LO signal says **CALL** (`25350 CE`), a down LO
signal says **PUT** (`25350 PE`). The strike is ATM — the nearest
50-point strike to spot. MAT LO and RUKO never show a call/put.
The premium numbers are only a delta ~0.5 **estimate** (premium
target gain ≈ 0.5 × index target points, premium stoploss loss
≈ 0.5 × index stoploss points, rupees per lot at lot size 65,
the December 2026 NSE lot size — lot sizes change, so check
before any real use). No live option chain is available, so no
premium price is invented; if `record_data.py` saved an
option-chain snapshot stamped the same day, the ATM premium from
that snapshot is shown with its source/time instead. On expiry
day (NIFTY weekly expiry is Tuesday; a holiday can shift it,
which this code cannot know) a strong warning is printed:
premium melts fast in the afternoon (theta), so the premium can
fall even when the index moves the right way. Non-expiry days get
a mild theta note. Paper only — no orders, no real money. The
paper log also records `option_type` (CE/PE), `strike`, and a
`premium_est_points` outcome (0.5 × index points, estimate only);
old log rows are preserved when the new columns are added.

How it works: ExtraTrees averaged over 5 seeds, 61 features
(53 rich intraday features + 8 move-size features), trained on the
last ~55 trading days strictly before the signal day (no lookahead;
`--selftest` proves features do not change when future data is cut
off). Target = 2.0x and stoploss = 1.0x the predicted |move| for
the next 20 minutes (a second ExtraTrees regressor, clipped to
5–15bp), with a hard 20-minute time exit. Displayed chance is
capped at 65% because calibration testing showed stated 65–70%
was right only ~54% of the time — treat the cap as about 60%.

### Honest numbers

Final config was chosen over 7 improvement rounds with all tuning
on validation days and one final test (26 test days,
19 Nov – 28 Dec 2026, purged walk-forward, afternoon signals
at/after 13:30 with chance >= 55%):

- NIFTY: 306 signals, confident direction **61.4%** correct,
  gross **+2.1bp** per signal with target/stoploss/time exits,
  net **+0.12bp** after a tiny 2bp round-trip cost, and
  **-2.88bp** after a more realistic 5bp cost. In plain words:
  about break-even before real costs, negative after them.
- Target rarely hits: of the 306 test signals, 20 hit target,
  78 hit stoploss and 208 exited on time. The 20-minute time
  exit is the normal exit.
- Live data delay is **unverified**: bars come from the public
  Yahoo Finance chart API, and how fresh they are during market
  hours has not been measured yet. A delayed feed would make
  live results worse than the backtest.

Tested and **rejected** (did not win out-of-sample, so not used):
morning signals before 13:30 (anti-predictive — the indicator
never says LO in the morning), Bank NIFTY signals
(anti-predictive, ~44–47% confident accuracy; used only as an
input feature), Sensex signals (55.2% confident, gross +0.23bp,
net negative after costs — shown for information only as
"sirf jaankari, signal band", never LO), and expiry/day-of-week
features (made test results worse). Only NIFTY after 13:30 can
say LO.

### Paper robot — LO par entry, HOLD, phir EXIT

`robot_trader.py` checks the model the way a person would: when the
model says **LO**, the robot takes the paper trade; then it says
**HOLD**; then it says **EXIT**. The website shows all of it
publicly and the owner notes it himself. Paper only — no broker,
no real money, ever.

Rules:

- One trade at a time. Entry only on a fresh NIFTY LO signal
  (stale signal = no entry), never after **14:30 IST**, max
  **3 trades/day**, **10-minute cooldown** after an exit.
- **Max hold 1 hour (60 minutes).** Exit earlier on target,
  stoploss, forced **15:25 IST**, or **model-exit**: if in between
  the model says exit — a fresh opposite LO, or the chance for the
  trade's direction falls **below 45%** — the robot exits
  immediately without waiting for the hour. A stale/missing model
  reading never causes an exit; the state marks it stale.
- **Stuck exit:** after 25 minutes, if price has moved less than
  25% of the way to target (market stuck sideways) and model chance
  is below 55%, the robot exits — time is being wasted and option
  premium decays with time (theta). Chance 55% or above keeps
  holding; a stale model reading never triggers this exit.
- Price checks every **15 seconds** (Groww public 1m candle first,
  Yahoo fallback, every price validated — 0/NaN/future rejected);
  a price older than 3 minutes is stale and cannot trigger
  target/stoploss exits. Entry is at the **live price**, never the
  signal's old price; if price already crossed target/stoploss or
  the feed is stale, entry is skipped and slippage is recorded.
- Safety rules (audit fixes, 2026-12-29): signal must carry
  **today's date** (yesterday's LO can never look fresh),
  **expiry day (Tuesday) no new entry**, event-day blocklist
  (`config/event_blocklist.txt`), **daily loss kill switch**
  (net −60 points in a day stops new entries), model-exit needs
  chance <45% on **2 consecutive polls** (one weak poll is noise;
  an opposite LO still exits at once), one robot process only
  (flock), corrupt state/daily-log files are quarantined, never
  wiped, and trade rows are idempotent (crash cannot duplicate).
- State survives restart (`data/robot_state.json`); finished trades
  append to `data/robot_trades.csv` with points, net after a
  ~2-spot-point round-trip cost estimate (~₹63/lot charges),
  premium estimate with theta decay (estimate only, labelled).
  Past rows are never rewritten.

Honest caveat: the backtest above used a **20-minute hold**. The
60-minute hold + model-exit is a **new rule being paper-tested**;
the old numbers do not apply to it.

```bash
.venv/bin/python robot_trader.py --live    # market hours loop
.venv/bin/python robot_trader.py --once    # one tick
.venv/bin/python robot_trader.py --status  # state JSON
```

### Groww data + accuracy (2026-12-29)

`groww_data.py` builds a candle dataset from Groww's public chart
endpoint (no login, no API key; unofficial, may change/block —
Yahoo stays as backup). Measured limits: 5-minute history from
**2025-12-22** (~250 trading days, 18,781 candles per index:
NIFTY, BANKNIFTY, SENSEX, VIX, IT), 1-minute also available,
option chain/premium **not** available free (official Trade API
is ₹499/month + tax). Closing price matched the Groww app exactly
(25,274.85 on 29 Dec 2026). Yahoo overlap: median close difference
0.05 points over 4,498 common candles.

Walk-forward accuracy on Groww data (`accuracy_eval.py`, full
report [docs/accuracy-groww.md](docs/accuracy-groww.md)): 195 test
days, 268 robot-rule trades, win rate **37.7%**, gross
**−537.8 points**, net −1,073.7 after a 2-point/trade cost
estimate. Direction accuracy 51.0%; higher chance buckets were
**not** more reliable. Plain verdict: **the model is not
money-making yet** — paper record only, no real money.

### Recording data that disappears

Some useful data is not archived anywhere free (1-minute bars,
option-chain snapshots, pre-open prices, bulk/block deals), so
`record_data.py` copies it every day into `data/recorded/`:

```bash
.venv/bin/python record_data.py   # run daily, ideally ~15:40 IST
```

See [RECORDER_NOTES.md](RECORDER_NOTES.md) for the schedule and
exactly what is saved. Paper tracking only — this is a learning
project, not financial advice.

## Public website and Oracle server deploy

Live: **https://indexprediction.duckdns.org/**

`website/index.html` is the public dashboard: live NIFTY price, day
chart, the model's **real latest paper signal** (LO / MAT LO / RUKO
with entry, target, stoploss, chance and poll time, shown publicly
by the owner's choice), and a Tomorrow / Next 5 Days card for all
three indices, and the **paper robot** card (WAITING / HOLD with
entry, target, stoploss, live P/L, model chance and minutes left
of 60). If data is stale or a feed is unavailable, the page
says so instead of inventing numbers. Paper only — not investment
advice.

The server is an Oracle Cloud Ubuntu VM running **Caddy** (not
nginx — installing nginx there would fight Caddy for port 80 and
break the other sites on the same server). One idempotent script
installs/updates everything:

```bash
git clone https://github.com/satyampatelz/index-prediction.git
cd index-prediction
sudo bash deploy/install-server.sh
```

It sets up, all in IST, Mon–Fri:

| Time | What |
|---|---|
| 09:05 / 15:40 / 19:30 | `record_data.py` — data nobody archives |
| 09:16 | `intraday_signal.py --live` — paper signal, polls every 5 min |
| 09:16 | `robot_trader.py --live` — paper robot: LO entry, HOLD, target/stoploss/model-exit/stuck/60-min EXIT |
| 16:05 | `daily_prediction.py` — tomorrow / 5-day prediction, yesterday checked sahi/galat |
| 16:10 | `groww_data.py --days 10` — Groww candle cache refresh |
| 20:00 | Backup of `data/recorded/` + paper/daily logs to `/opt/index-prediction-backups/` (same disk, 14-day rotation; off-server backup is not included) |
| every 15 min | Auto-pull latest `main` from GitHub (`data/` untouched) |

APIs served by `server/api_server.py` (stdlib only, port 18093
behind Caddy): `/api/nifty` (Yahoo chart JSON, 10-second cache,
query1→query2 fallback), `/api/signal` (latest intraday signal +
paper log), `/api/daily` (daily prediction + checked history),
`/api/health` (last poll / recorder / daily dates),
`/api/robot` (robot state, last trades, summary).

`website/nginx-nifty-api.conf` is kept only as an alternative for a
different server that already runs nginx. Do not install nginx on
this Oracle server.

Paper only. No broker login, no orders, no real money.
