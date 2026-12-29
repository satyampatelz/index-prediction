# Recorder notes — `record_data.py`

Paper only. Public data only. No login, no broker, no orders.
The recorder exists because some useful data is **not archived
anywhere free**: if we do not copy it on the day, it is gone.

## Run it

```bash
.venv/bin/python record_data.py                  # today (IST)
.venv/bin/python record_data.py --date 2026-12-28
```

One run takes about 1–2 minutes and saves into
`data/recorded/YYYY-MM-DD/`. Re-running the same day is safe:
bars merge by timestamp (no duplicates), and the option-chain
snapshot also keeps a time-stamped copy
(`option_chain_nifty_raw_HHMM.json`) so a later run never
destroys an earlier snapshot. Every run prints a summary table
and writes `run_summary.json` in the day folder.

If the target day has no bars yet (run before market open, or a
holiday), the recorder saves the **latest available trading
day** instead and says so in the summary. The timestamps inside
the CSVs are always the real bar times, so nothing is mislabelled.

## Suggested daily schedule (IST)

| Time | Why |
|---|---|
| **09:05** | Pre-open attempt. The pre-open session runs about 09:00–09:08; that is the only window where the pre-open endpoint has indicative prices. Outside it, NSE answers `{"data":[],"msg":"No Data Found"}` (verified 29 Dec 2026, 01:03 IST). |
| **15:40** | Main run, just after the 15:30 close. Full day of 1m/5m bars, and the option-chain snapshot is the closing chain (NSE stamps it about 15:45). |
| **19:30** (optional) | Bulk/block deal files are published after the close and replaced the next day. An evening re-run picks up the final files; bars merge with +0 new, and the closing option snapshot stays safe in its time-stamped copy. |

Minimum useful routine: **one run at 15:40 every trading day.**
Add the 09:05 run if pre-open data is wanted for research.

## What is recorded, and from where

### 1. Intraday bars — Yahoo Finance chart API

`https://query1.finance.yahoo.com/v8/finance/chart/<ticker>?period1=…&period2=…&interval=1m|5m`

13 symbols × 2 intervals = 26 bounded requests per run
(max 3 attempts each, 2s/5s backoff, 0.4s pause between):

| File name | Yahoo ticker |
|---|---|
| `NIFTY` | `^NSEI` |
| `BANKNIFTY` | `^NSEBANK` |
| `SENSEX` | `^BSESN` |
| `INDIAVIX` | `^INDIAVIX` |
| `USDINR` | `USDINR=X` |
| `CNXIT`, `CNXFMCG`, `CNXAUTO`, `CNXPHARMA`, `CNXMETAL`, `CNXENERGY`, `CNXPSUBANK`, `CNXREALTY` | same names with `^` prefix |

CSV columns: `timestamp_ist,open,high,low,close,volume`.
Index volume from Yahoo is 0 — that is Yahoo's data, not a bug.
A normal index day is **376 one-minute bars** (09:15–15:30
inclusive) and **76 five-minute bars**. USDINR trades longer
(about 09:00–19:30 IST in Yahoo's feed), so it has more bars
and its last bar can carry odd seconds (e.g. `19:30:23`).

**Yahoo limits (the reason this recorder must run daily):**

- **1m bars: only about the last 7 days** are kept by Yahoo.
- **5m bars: only about the last 60 days** are kept.
- So `--date` can backfill 1m up to ~7 days back and 5m up to
  ~60 days back. Older than that, the recorder says so and
  does not waste a request. Miss more than a week and the
  1-minute history for those days is simply gone.

### 2. NIFTY option chain — NSE public API

The old endpoint from most tutorials,
`https://www.nseindia.com/api/option-chain-indices?symbol=NIFTY`,
is **retired**: verified 29 Dec 2026 it returns HTTP 404
"NSE - Page Not Found". The recorder uses the current public
route instead, with a cookie warm-up on the option-chain page:

1. `GET https://www.nseindia.com/option-chain` (warm-up, cookies)
2. `GET https://www.nseindia.com/api/option-chain-contract-info?symbol=NIFTY`
   → expiry list; the recorder takes the nearest expiry
3. `GET https://www.nseindia.com/api/option-chain-v3?type=Indices&symbol=NIFTY&expiry=<nearest>`

That is at most 4 requests for the chain (v3 retried once on
403/429/5xx/timeout), never hammering. Saved:

- `option_chain_nifty_raw.json` — full raw reply, latest run
- `option_chain_nifty_raw_HHMM.json` — time-stamped copy
- `option_chain_nifty_summary.json` (+ `_HHMM` copy) with:
  underlying, expiry, NSE timestamp, strike count, total CE/PE
  open interest, **PCR (PE OI ÷ CE OI)**, **ATM strike and its
  CE/PE IV** (NSE's own published IV), and **max pain** strike.

If NSE blocks or times out, the recorder saves
`option_chain_nifty_failure.txt` with the HTTP status and a
response snippet instead (and keeps any earlier snapshot from
the same day). NSE's home page answered 403 to scripts in
testing while the option-chain page set cookies fine, and the
APIs timed out once — treat NSE as best-effort, not guaranteed.
Only the nearest expiry is recorded; other expiries would each
need another request.

### 3. Pre-open — NSE public API; GIFT NIFTY — not recorded

Pre-open attempt (1 request, same NSE session):
`https://www.nseindia.com/api/market-data-pre-open?key=NIFTY`.
Verified reachable: at 01:03 IST it returned HTTP 200 with
`{"data":[],"msg":"No Data Found"}` — correct behaviour at
night. Real indicative pre-open prices should appear only
around 09:00–09:08 IST; that window still needs a live
morning run to confirm the payload shape. Saved as
`pre_open_nifty_raw.json` (+ `_HHMM` copy), or a failure note.

**GIFT NIFTY is honestly not recorded.** It trades on NSE IX
in GIFT City, whose website is a JavaScript app; no free
public JSON endpoint for it could be verified, and the
recorder does not scrape guessed endpoints or third-party
sites. Each day folder gets `gift_nifty_not_recorded.txt`
saying this. If a verified public endpoint appears later,
add it next to the pre-open attempt. (News sites quote GIFT
Nifty levels each morning, but that is not a data API.)

### 4. Bulk and block deals — NSE archives

- `https://nsearchives.nseindia.com/content/equities/bulk.csv`
- `https://nsearchives.nseindia.com/content/equities/block.csv`

These hold **only the latest session** and are replaced daily,
which is why we copy them into the day folder as
`bulk_deals.csv` / `block_deals.csv`. The summary prints the
deal date inside the file — before the evening publish, that
date is the previous session, so check it before using the
file as "today's" deals. A session with no block deals gives
a `NO RECORDS` row; that is a real answer, saved as-is.

## Verified first run — 29 Dec 2026, ~01:00 IST (market closed)

Run twice (second run proved idempotency: every bar file
reported **+0 new**). Final state of
`data/recorded/2026-12-29/` (1.4 MB):

- **All 26 bar files saved**, holding the latest trading day,
  **28 Dec 2026** (29 Dec had no bars yet at 1am):
  every index/sector/VIX file 376 rows (1m) / 76 rows (5m),
  09:15–15:30 IST; USDINR 397 rows (1m) / 82 rows (5m),
  09:00–19:30:23 IST.
- **Option chain saved** via the v3 route: nearest expiry
  29-Dec-2026, underlying 25390.65 (matches the NIFTY closing
  bar), NSE timestamp 28-Dec-2026 15:45, 191 strikes,
  PCR 0.9314, ATM 25400 with CE IV 9.2 / PE IV 16.77
  (average 12.985), max pain 25350. Raw JSON is ~411 KB.
- **Pre-open**: endpoint answered 200, empty at night
  (`No Data Found`), saved as-is.
- **GIFT NIFTY**: skipped, note file saved (see above).
- **Bulk deals**: 178 rows, deal date 28-DEC-2026.
  **Block deals**: `NO RECORDS` for the latest session.
- Summary line: **Saved 30 item(s), failed 0, skipped 1.**

Still unverified until a trading-day run: pre-open payload
during 09:00–09:08, and bars for the current day when run
after 15:30 (the merge logic is tested; the live same-day
path is the same code with the target day present).

## Limits and honest warnings

- Yahoo and NSE public endpoints are undocumented and can
  change or block scripts without notice (the option-chain
  endpoint already changed once). Failure notes in the day
  folder are the record of what happened; read them before
  trusting a day's data.
- One snapshot is not intraday option history. Run at 15:40
  for the closing chain; extra runs add `_HHMM` snapshots.
- `data/` is gitignored, so recorded data stays local unless
  deliberately shared. Nothing here is pushed automatically.
- Paper tracking only. This is a learning project, not
  investment advice.
