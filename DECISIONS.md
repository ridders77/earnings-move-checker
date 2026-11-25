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
