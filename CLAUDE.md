# Earnings Move Checker — project guide for Claude Code

## What this project is
A research tool and study, built in Python. For a US stock with an upcoming earnings announcement, it measures:
1. **The implied move:** how big a move the options market is pricing for the announcement.
2. **The realised move:** how much the stock actually moved on past announcements.

It then gives a view: options look **cheap, fair or rich**. Behind it sits a historical study of whether that comparison was ever worth trading after bid-ask costs. The study replicates and stress-tests published findings on straddle returns around earnings.

The owner is a first-year maths student building this for quant internship applications. **He must be able to explain every formula in an interview**, so the maths code must be clear, commented and derived step by step in docstrings.

## Ground rules (never break these)
1. **AI never does the maths.** Every number comes from tested Python. Any LLM layer (stage 4) only reads, judges and writes, and receives numbers as inputs.
2. **Refuse rather than guess.** If the earnings date is unconfirmed, quotes are stale, the bid-ask spread is too wide or a validation check fails, return a clear refusal with the reason. Never return an estimate.
3. **Every number has a source and a timestamp.** Carry `source` and `snapshot_ts` through every table.
4. **No zero-filling.** Missing data stays missing (NaN or None) and is reported as missing.
5. **Tests first** for every maths function (pytest), including hand-worked examples in the tests.
6. **Never commit licensed or raw market data** to the public code repo. That covers WRDS / OptionMetrics files and raw snapshots. Commit code and aggregated results only. `data/` is gitignored.
7. Ask before deleting files, rewriting git history or creating anything on GitHub.

## Two repositories
- **`earnings-move-checker`** (this repo): all code, tests and the study. Private now, made public when finished.
- **`emc-data`** (private, never public): only a small self-contained collector script, its GitHub Actions workflow, and the daily snapshots it commits. It's kept separate so raw data never ends up in the public repo.

## Layout of this repo
```
src/emc/
  data/
    schemas.py        # standard table definitions (below) + validation
    loaders/
      base.py         # OptionsLoader / EarningsLoader interfaces
      yfinance_loader.py
      snapshot_loader.py   # reads emc-data snapshots
      wrds_loader.py       # OptionMetrics quotes + I/B/E/S dates (docs/wrds_setup.md)
  maths/
    implied_move.py   # straddle method + two-expiry term-structure method
    realised_move.py
  study/              # stage 3
  ai/                 # stage 4
scripts/
tests/
data/                 # gitignored, local only
```

## Standard tables (every loader must output exactly these)
**Option quotes**
| column | type | notes |
|---|---|---|
| source | str | e.g. "yfinance", "snapshot", "wrds" |
| snapshot_ts | datetime (UTC) | when the quote was taken |
| ticker | str | |
| expiry | date | |
| strike | float | |
| option_type | "C" or "P" | |
| bid, ask, last | float or NaN | |
| volume, open_interest | int or NaN | |
| implied_vol | float or NaN | as reported by the source, if any |
| underlying_price | float | spot at snapshot_ts |

**Earnings events**
| column | type | notes |
|---|---|---|
| ticker | str | |
| announce_date | date | |
| timing | "BMO", "AMC" or "UNKNOWN" | before market open / after market close |
| source | str | |
| confirmed | bool | true only when confirmed, e.g. by the SEC 8-K Item 2.02 filing date |

The maths and study code only ever take these tables, so swapping the data source (yfinance → snapshots → WRDS) never touches the maths.

## The maths (stage 2)
- **Straddle implied move:** at-the-money call mid + put mid, divided by spot, for the first expiry after the announcement.
- **Two-expiry method:** with total implied variances for two expiries T1 < T2 that both include the announcement:
  - σ1²·T1 = s²·T1 + E
  - σ2²·T2 = s²·T2 + E
  - s² = (σ2²·T2 − σ1²·T1) / (T2 − T1)
  - E = σ1²·T1 − s²·T1
  - E is the variance of the earnings-day jump. The expected absolute move is √E · √(2/π).
  - If E ≤ 0, refuse (the term structure is inconsistent). Never clip to zero.
- **Realised move:** for BMO announcements, close the day before → close on the announcement day. For AMC, close on the announcement day → close the next trading day. Report both the signed and absolute moves.

## Conventions
- Python 3.13 (installed on the owner's laptop), a virtual environment in `.venv`, dependencies pinned in `requirements.txt`.
- pandas, numpy, scipy, yfinance, pytest. Use pyarrow and parquet for stored data.
- Type hints and short docstrings everywhere. Maths functions get a full derivation in the docstring.
- Timestamps in UTC. Market dates use the US/Eastern calendar.
- Use `logging`, not print, in library code.
- **Windows machine:** use `pathlib`, no hard-coded `/` paths, and keep the repo outside OneDrive (it lives in `C:\dev\`).
- Small commits with clear messages after each working step.

## How the owner works
He has little time. Stages run unattended in auto mode; record decisions in DECISIONS.md. Keep plans short, and at the end of each stage give him:
1. What was built
2. What to check (one or two commands)
3. Anything that needs his decision

Don't ask him questions you can answer from this file.

## Stages
0. Setup + daily collector running
1. Data layer (prices, earnings calendar with timing, validation, caching)
2. Maths (both implied-move methods, realised move, tests hand-checked on 3 real announcements)
3. Study (dataset, statistics, calibration, backtest with costs, findings) ← current
4. AI layer (analyst + devil's advocate, structured output, refusal rules)
5. README, charts, CV bullet
