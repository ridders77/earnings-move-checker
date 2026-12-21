# Decisions log

One line each: what was decided and why. Newest stage at the bottom.

## Stage 1: data layer

- **Replacement tickers: APP and CVNA** (in place of WBD and EA). Both are US large caps ($124B / $73B) with weekly expiries and heavy front-week open interest on Yahoo (checked 2026-11-25), and they are volatile around earnings, which is useful for the study.
- **GitHub Actions bumped to `actions/checkout@v7` and `actions/setup-python@v7`**: their latest releases on 2026-11-25 (v7.0.1 and v7.1.0).
- **NYSE calendar written in-house (`emc/data/calendar.py`)** instead of adding `exchange_calendars`: about 100 lines of explainable rules, no new dependency, tested against published NYSE holiday lists.
- **Snapshot loader: `git pull --ff-only` once before the first read; a failed pull is a warning, not an error.** The local files are still real data, and the newest snapshot date is logged so staleness is visible.
- **Snapshot schedule window is 14:30 ≤ ET time < 16:00 on a full trading day.** 16:00 itself counts as the close, matching the existing BMO/AMC rule, where 16:00 means "after close".
- **Early-close days (13:00 close, e.g. 27 Nov 2026) are off schedule.** A 14:30–16:00 snapshot there is taken after the market has closed, so its quotes are not live. `rel_to_close` is still measured against 16:00 ET as specified, and an `early_close` column shows the actual close.
- **A snapshot file is on schedule only if every quote in it is.** One run takes about 13 minutes, so the first and last timestamps are both reported.
- **Snapshot rows get `source="snapshot"`** (the loader they came through), as CLAUDE.md's example shows. The original vendor (Yahoo) is documented in emc-data.
- **Upcoming earnings from snapshots come from the latest file that lists the ticker, not a union of all days.** A date Yahoo later moved would otherwise survive as a phantom event. The full day-by-day history is available separately (`load_earnings_snapshots`).
- **Prices: store Yahoo's split-adjusted OHLC, not dividend-adjusted; keep `dividend` and `split_ratio` as explicit columns, and rebuild `close_raw` (the price as traded).** A total return is then `(close_t + dividend_t)/close_{t-1} − 1`, which is transparent and easy to explain. `close_raw` matches historical option strikes.
- **Yahoo's `Adj Close` is not stored.** Yahoo rescales the whole past series at every dividend, so cached and newly downloaded values would mix scales at the join.
- **`dividend=0.0` and `split_ratio=1.0` on days with neither are Yahoo's own "none" values, not fills.** Missing prices stay NaN.
- **Price cache: one parquet file per ticker in `data/cache/prices/`, history from 2000-01-01.** Each refresh downloads only the tail, plus a 10-day overlap. If an overlapping close changed by more than 0.01%, or a new split appears, the full history is downloaded again, because Yahoo re-adjusts all past prices after a split.
- **Only completed sessions are cached (16:00 ET close + 2 h settle).** A partial intraday bar is never written.
- **An empty download raises instead of caching an empty table** (refuse rather than guess).
- **Data paths are in `emc/paths.py`, under `<repo>/data` by default; the `EMC_DATA_DIR` environment variable overrides it.**
- **Earnings history from Yahoo `get_earnings_dates(limit=40)`, about 10 years including upcoming, cached for 24 h in `data/cache/earnings/`.** It warns if there are fewer than 12 past dates. Timing comes from the existing BMO/AMC rule.
- **SEC: only original `8-K` forms with Item 2.02 count.** `8-K/A` amendments restate an earlier filing; they are not the announcement.
- **EDGAR `acceptanceDateTime` is UTC (the `Z` is literal) and is converted to US/Eastern.** This reverses the earlier assumption that it was ET wall-clock time. Live data (25 Nov 2026) disproved that: Apple's 8-Ks read 20:30Z in July and 21:30Z in November, and Nvidia's 20:21Z and 21:20Z. That one-hour jump at the clock change is what a fixed 16:30 / 16:20 ET release looks like in UTC. A 2006 filing stamped 01:52Z (impossible as ET) is 21:52 ET the previous evening. A self-check warns on any converted time outside EDGAR's 06:00–22:00 ET window. Rerunning the stage-1 check gave the same 32 dates, timings, accessions and closes. The only change: JPM's 8-Ks now read 06:30–06:46 ET (BMO) instead of 10:30–11:46 (INTRADAY), so its timing source is `sec_8k` rather than `yfinance+sec_8k`.
- **The ±1-day match window is in calendar days.** If several filings qualify, the closest day wins, ties go to the earliest acceptance, and each filing confirms at most one event.
- **SEC timing comes from acceptance time: before 09:30 = BMO, 16:00 or later = AMC, 09:30–16:00 = INTRADAY.**
- **When the filing is on a different day from Yahoo's date, the two are compared by reaction session (the first close that reflects the news), not by label.** For example, AMC on Thursday and a filing at 07:00 Friday describe the same price window, so Yahoo's label is kept with `source="yfinance+sec_8k"`. If the windows differ, the SEC wins on both date and timing, and the conflict is logged.
- **An INTRADAY filing only bounds the release from above.** Yahoo's label is kept if it reacts on or before the filing day; otherwise timing is UNKNOWN (confirmed date, no guessed timing).
- **Yahoo UNKNOWN filled in by SEC is not logged as a conflict.**
- **The `source` column of confirmed events says where the timing came from:** `sec_8k`, `yfinance+sec_8k` or `yfinance` (unconfirmed). This keeps the standard 5-column table; the full per-event audit (accession number, acceptance time, offset, conflict) is a separate table.
- **SEC cache: `company_tickers.json` 7 days, main submissions file 12 h, older submission pages never expire.** If SEC fails, a stale cached copy is used with a warning; with no cache, events stay `confirmed=False` (never guessed).
- **SEC rate is capped at 8 requests/s (≥0.125 s spacing, process-wide lock)**, under the 10/s limit.
- **When SEC refused this machine, the User-Agent was not altered and requests were not retried in a loop.** Changing identity to get past a block would breach the fair-access rules.
- **Done-check closes use split-adjusted `close`; the session window follows CLAUDE.md** (BMO: previous close → announcement-day close; AMC: announcement-day close → next close). UNKNOWN timing gets no window: closes stay NaN.
- **Done-check adds independent sanity checks that need no SEC data:** a weekday that differs from the ticker's usual day, more volume the day before than on the reaction day, no volume spike (<1.5× the 20-session median), a move over 10%, an ex-dividend or split inside the window, price sessions that disagree with the NYSE calendar, and 55–125-day spacing between announcements. These are heuristics for review, not ground truth.
- **The audit table (`data/reports/stage1_sec_audit.csv`) is saved beside the check**, so every confirmation or conflict can be traced to an accession number.

## Stage 2: maths

- **European Black-Scholes (forward form) on American single-stock options.** Short-dated, near-the-money options have almost no early-exercise value (early exercise only pays for a call just before an ex-dividend date, or a deep in-the-money put). An ex-dividend date before expiry is flagged on the result, not refused.
- **Prices are `e^{-r·T_discount} × Black76(F, K, σ, T_variance)` with two clocks:** variance time is trading time (/252) and discount time is calendar ACT/365, because volatility only accrues when the market trades, but interest accrues every day. The implied forward uses calendar time too.
- **Implied vol: `brentq` on [1e-4, 5.0]. Below intrinsic, at/above the no-arbitrage bound (call ≥ D·F, put ≥ D·K) or no root in the bracket → NaN with the reason logged.** Never clipped.
- **Implied forward: legs with a missing mid are skipped; among the remaining strikes the 3 nearest spot are used (median).** The median ignores one bad quote, and skipping is not filling.
- **The risk-free rate loader lives in `emc/data/rates.py`, not in the maths module.** Maths stays pure (no network); the rate is passed in with its `rate_source`.
- **DTB3 (bank-discount basis) is converted to a continuously compounded rate: `r = −(365/91)·ln(1 − d·91/360)`.** Black-Scholes needs a continuous rate; the conversion adds ~8 bp at 4% and is one line to explain.
- **DTB3 cache refreshes after 24 h, or never for a date that already has a later observation (the value can no longer change).** If FRED fails, a cached copy is used (`rate_source="fred_cache"`), else `FALLBACK_RISK_FREE_RATE = 0.042` (`rate_source="fallback"`), close to DTB3 (4.13–4.18%) in late Nov 2026.
- **Stage 2 thresholds (`MAX_STRADDLE_REL_SPREAD`, `FALLBACK_RISK_FREE_RATE`) are plain constants in `settings.py`,** not `.env` values: they are part of the method and should be visible in review.
- **Trading time is the main clock: `T = (share of today's session left + whole sessions up to and including expiry) / 252`.** Weekends and holidays add almost no variance; measuring in calendar days spreads the volatility over days when the market is shut, which understates σ and distorts short (2–10 day) earnings expiries most. Calendar ACT/365 is also returned for the done-check and used for discounting.
- **An early-close session (e.g. 27 Nov 2026) counts as one full trading day; only the snapshot day's own session is pro-rated (against its real 09:30–13:00 length).** Most of a day's variance comes from the overnight gap and the open, not from the extra three hours.
- **Before 09:30 the whole session counts as left (1.0); after the close or on a closed day, none (0.0).**
- **An expiry date that is not a trading day uses the last trading day before it (logged); an expiry whose close is not after the snapshot raises `ValueError`.** Callers only pass expiries still ahead.
- **Event-window and freshness rules live in `implied_move.py` and run before either method;** every failure becomes `status="refused"` with a reason, never an exception or an estimate.
- **Freshness: `source="snapshot"` must be on schedule; `source="yfinance"` (live chain) must be taken 09:30–close ET on a trading day; any other source (e.g. future WRDS end-of-day data) is refused as "no freshness rule yet"** until stage 3 defines one.
- **Quotes from more than one source, or snapshots on more than one ET date, are refused.** The methods assume one consistent moment in time.
- **Spot = median `underlying_price` across the ticker's rows in the snapshot** (yfinance records spot per expiry, seconds apart).
- **Straddle strike = the strike nearest the implied forward with one call and one put row; a tie goes to the lower strike.** If that strike's quotes fail the checks, the method refuses rather than moving to the next strike (moving would be guessing which quote is "right").
- **Two-expiry: the same quote checks and the `MAX_STRADDLE_REL_SPREAD` test apply to each of the two bracketing strikes (they are straddles too).** All eight legs must give a valid IV, or the method refuses.
- **Results carry an `ImpliedMoveResult` with every intermediate value, plus `legs` (bid/ask/mid/IV per option) and `expiries` (T, forward, strikes used, bracketing strikes, log-moneyness, ATM IV).** `to_dict()` gives the flat scalar row for CSV reports.
- **`allow_unconfirmed=True` stamps `date_status="unconfirmed"`.** Upcoming announcements cannot have an 8-K yet, so the maths must run on them; whether an unconfirmed result may feed a live verdict is a stage 4 refusal rule.
- **A fallback risk-free rate is flagged on the result; an ex-dividend date between the snapshot and the last expiry used is flagged (not refused).**
- **Rate sensitivity measured on a realistic CRM-like fixture (spot 198.40, 9- and 16-day expiries, 55%/45% vol, ±1.5% quotes): moving r by ±1 pp changes the straddle implied move by exactly 0 and the two-expiry move by 0.014%.** The forward is read from the market (`F = K + e^{rT}(C−P)`, with C−P small), so r only shifts it by 0.0003; the strike never changes. A stale or fallback rate is therefore harmless here.
- **Realised move window from the NYSE calendar, not from whichever rows the price table has.** A missing close is then visible as missing (refused) instead of silently using the neighbouring day.
- **A BMO announcement on a non-trading day reacts on the next session; an AMC one is measured from the last session before it.** Rare, but defined rather than crashing.
- **Dividends going ex in `(date0, date1]` are added back to the second close (total-return move, `dividend_adjusted=True`);** an ex-date on `date0` is not, because that close is already ex.
- **`compare_moves` returns `move_ratio = NaN, exceeded = None` if the implied move is missing or ≤ 0,** rather than a ratio against nothing.
- **42% benchmark: `P(|Z| > √(2/π)) = 2·(1 − N(0.7979)) = 0.42494`,** tested with `scipy.stats.norm` and checked by a 2-million-draw simulation.
- **No on-schedule snapshot exists yet (the only one, 25 Nov, ran 11:52–12:05 ET), so stage 2 check B uses live yfinance chains captured during market hours on 25 Nov and saved in `data/cache/live_chains/` (gitignored).** The off-schedule snapshot would be refused as stale by the rules above; it is still used to rank candidates by liquidity, which needs no live prices.
- **Check B picks the most liquid BMO event and the two most liquid AMC events before 19 Dec 2026, by open interest within 10% of spot in the first two eligible expiries:** AVGO (AMC 9 Dec), ORCL (AMC 14 Dec), GIS (BMO 17 Dec). DG (BMO 3 Dec) was the other BMO candidate but is thin (1.4k OI) and fails the spread check.
- **Check A: none of the 32 stage-1 events has a weekend or holiday inside its window** (all AMC Mon–Thu, BMO Tue–Fri), so the weekend/holiday worked example is the most recent SEC-confirmed event that has one, from the same tickers' history or a few habitual Monday-morning reporters, and is labelled as outside the 32.
- **Ex-dividend dates for the flag come from Yahoo's `Ticker.calendar`;** if unavailable, no flag (the flag is advisory).
- **Final check B uses live chains captured at 15:04 ET on 25 Nov (inside the 14:30–16:00 window).** An earlier 14:28 ET capture gave AVGO 14.22% / 10.07%, ORCL 18.47% / 13.95%, GIS 8.61% / 3.37% (straddle / two-expiry). The two-expiry figure for GIS moved most (3.37% → 2.69% in 35 minutes): its options are thin and its second expiry is a monthly four weeks later, so E is a small difference of two noisy variances.
- **emc-data collector: cron at 18:45 and 19:45 UTC on weekdays; `collect.py` goes ahead only between 14:30 and 15:15 ET on a full NYSE trading day, so one trigger collects at 14:45 ET year-round.** The other trigger exits 0 with nothing written. Manual `workflow_dispatch` runs pass `--ignore-window`.
- **Early-close days (e.g. 27 Nov 2026) are skipped by the collector,** because a 14:45 ET run is after the 13:00 close and would be off schedule anyway.
- **The collector also skips a scheduled run if today's options file already exists.** This covers the case where GitHub starts the 18:45 UTC winter trigger 45+ minutes late, which would otherwise give two runs in one day.
- **The collector carries its own copy of the NYSE holiday rules (it must stay self-contained),** checked day by day against `emc/data/calendar.py` for 2000–2040 with no mismatches.

## Stage 3: WRDS loader and study (19 Dec 2026)

- **Connect to WRDS with `psycopg2`, not the `wrds` package.** `wrds` 3.5.0 pins `pandas<2.3`, which conflicts with pandas 3.1.1; it wraps the same PostgreSQL server (`wrds-pgdata.wharton.upenn.edu:9737`, db `wrds`).
- **The password is never read by our code.** `WRDS_USERNAME` comes from `.env`; libpq reads the password from the standard pgpass file in the user profile. WRDS's Duo push is approved by hand.
- **Earnings dates and times from I/B/E/S `ibes.actu_epsus` (quarterly EPS, `anndats`/`anntims`), linked to OptionMetrics by 8-digit CUSIP from `optionm.secnmd`.** Yahoo only reaches back ~10 years; I/B/E/S covers 2010-2025. I/B/E/S dates start unconfirmed and go through the stage 1 SEC 8-K rule (`confirm_events(..., primary="ibes")`, labels `ibes+sec_8k` / `sec_8k`).
- **I/B/E/S time 00:00:00 is treated as "not recorded" (UNKNOWN), and 09:30-16:00 as UNKNOWN.** Never guessed; SEC acceptance times usually supply the timing anyway.
- **A ticker maps to the secid that most recently used it.** Tickers get reused; the secid survives renames (FB -> META).
- **OptionMetrics quotes are stamped 1 minute before the session close (15:59 ET, 12:59 on early-close days).** Its end-of-day best bid/offer are taken just before the close. The `wrds` freshness rule = during market hours of a trading day, like live yfinance chains.
- **Mapping rules (no repairs):** strike = strike_price/1000; offer 0 -> NaN ask (no offer); bid 0 kept (real "no bid"); `impl_volatility` < 0 (the -99.99 code) -> NaN; `last` NaN (not in the file); only `ss_flag='0'` standard contracts; crossed rows (bid > ask) dropped and counted. Spot = `optionm.secprd` close; missing or non-positive -> refuse the day.
- **Schema assumptions checked on live WRDS (19 Dec 2026, `scripts/wrds_check.py`, AAPL 28 Jan 2020):** all four tables and columns present (Warwick has I/B/E/S); strike/spot median 0.988, so strike x1000 is right; no -99.99 IV codes (WRDS stores missing IV as null: 55 of 910 rows); no non-standard or crossed rows dropped; all 64 AAPL I/B/E/S events 2010-2025 read AMC. Straddle implied move 4.79%, two-expiry 3.94%.
- **Raw WRDS results are cached as parquet under `data/cache/wrds/` (gitignored).** Option chains are fetched one query per ticker per year for all needed dates; past years of `secprd` never expire.
- **Universe: 36 liquid US large caps (src/emc/study/universe.py).** Liquid enough to pass the 10% spread check; simple histories. Survivorship bias is stated in the results, not hidden.
- **Realised move from Yahoo closes (stage 2 function), not from OptionMetrics.** It is already tested and adds dividends back; every ticker in the universe still trades.
- **Entry offsets 0 (last close before the news) and 3 (Gao, Xing & Zhang 2018 set-up); exit at the first close after the news.** GXZ use the announcement date as day 0; for AMC events that close is before the news, so we exit at the reaction close instead.
- **If the exit day is the option's last trading day, it is valued at intrinsic value against that close.** That is what it settles at; it is not a fallback.
- **Exit quotes looked up with moneyness 1.0** so a big move cannot push the held strike out of the filter.
- **Costs: "mid" (no costs) and "cross" (buy at ask, sell at bid).** Short returns are per unit of premium received, not per unit of margin.
- **Intervals: 95% cluster bootstrap by calendar quarter, 5,000 draws, fixed seed.** Events in one reporting season share shocks.
- **Train 2010-2017, test 2018-2025.** The cheap/rich cut-offs (terciles of implied / trailing mean |realised| over the previous 8 events, min 4) are fitted on train only.
- **A chain that fails schema validation becomes a refusal reason for that event, not a crash for the ticker.**
- **First full run (19 Dec 2026, Ridley's laptop): 2,189 events, 35 of 36 tickers.** Three fixes followed:
  - **Secid chosen per date (`secid_on`).** Disney's 2019 holding-company re-organisation moved DIS to a new secid, so only 27 post-2019 events were found. Rule: use the ticker's current holder if it already existed on that date (covers FB -> META), otherwise the secid whose DIS name record was in force that day. I/B/E/S is linked through the CUSIPs of every secid used.
  - **A trade held across a stock split is refused** (split_ratio from the Yahoo price table, in (entry, max(exit, expiry)]). Netflix split 7:1 on its 15 Jul 2015 results day; the post-split close against the pre-split strike made the hold-to-expiry mean jump (offset 3, train: +17%, CI up to +44%).
  - **Refusal reasons are grouped** with dates, tickers and numbers removed, and the ticker log reports I/B/E/S events and SEC-confirmed counts. XOM produced 0 rows; SEC does show Item 2.02 8-Ks for Exxon (e.g. 06:31 ET on 31 Oct 2025), so the gap is on the I/B/E/S/OptionMetrics side and the new log will show where.
- **October 2025 events have no OptionMetrics quotes:** the WRDS copy ends before them. They are refused with that reason.
- **Second run diagnosis: DIS and XOM events were unconfirmed because SEC's ticker map points to a new holding company's CIK.** DIS -> 1744489 (since 2019; before that TWDC Enterprises 18 Corp, CIK 1001039); XOM -> 2115436 (2026 holding company; before that Exxon Mobil Corp, CIK 34088). The study now also searches these predecessor CIKs (`PREDECESSOR_CIKS`, a short explicit list checked on EDGAR) rather than relaxing the confirmation rule. Checked: 91 Item 2.02 8-Ks for XOM and 69 for DIS from 2010.
- **Final full run (19 Dec 2026): all 36 tickers, 2,290 confirmed events.** Findings in docs/findings.md, quoted from `results/stage3_summary.md` (committed from Ridley's run; aggregates only).

## Stage 5: charts (21 Dec 2026)

- **Charts are drawn only from `results/stage3_summary.json`, not from event-level data.** The event table is built from licensed WRDS data and stays in `data/`; the aggregates are already committed, so anyone can redraw the charts.
- **Three charts, one claim each:** calibration (straddle realised/implied by implied-move quintile, with y = x), share of moves bigger than implied by method and train/test period against the 42.5% benchmark, and mean strategy return at mid and after costs. Intervals are the study's own quarter-clustered bootstrap CIs; points with whiskers, not bars, because the quantity is an estimate with an interval.
- **Strategy chart uses entry at the last close before the news and exit at the first close after it (offset 0)** for buy-all and sell-all, all years; the signal uses its out-of-sample test period only, so no in-sample number is shown as a result.
- **matplotlib 3.11.2 added to requirements.txt (with its pinned dependencies)** for the chart script.
