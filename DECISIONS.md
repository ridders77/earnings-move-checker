# Decisions log

One line each: what was decided and why. Newest stage at the bottom.

## Stage 1: data layer

- **Replacement tickers: APP and CVNA** (in place of WBD and EA). Both are US large caps ($124B / $73B) with weekly expiries and heavy front-week open interest on Yahoo (checked 2026-11-25), and they are volatile around earnings, which is useful for the study.
- **GitHub Actions bumped to `actions/checkout@v7` and `actions/setup-python@v7`**: their latest releases on 2026-11-25 (v7.0.1 and v7.1.0).
- **NYSE calendar written in-house (`emc/data/calendar.py`)** instead of adding `exchange_calendars`: about 100 lines of explainable rules, no new dependency, tested against published NYSE holiday lists.
