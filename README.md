# Earnings Move Checker

Write-up on my website: <https://ridders77.github.io/earnings-moves/>

How big a move is the options market pricing for a company's earnings announcement, and how
big is the move that actually happens? This project measures both, from tested Python only,
and studies whether the gap was ever worth trading after bid-ask costs.

* **Implied move**, two ways: the at-the-money straddle, and a two-expiry term-structure
  split that isolates the earnings-day jump variance (`src/emc/maths/implied_move.py`).
* **Realised move**: close before the news to the first close after it, dividends added back
  (`src/emc/maths/realised_move.py`).
* **Data**: daily option snapshots (yfinance, collected by a separate private repo), and for
  history WRDS OptionMetrics quotes with I/B/E/S announcement times, every date confirmed by an
  SEC 8-K Item 2.02 filing.
* **Refuses rather than guesses**: unconfirmed dates, stale quotes, wide spreads and
  inconsistent term structures return a reason, never an estimate.

Derivations: [docs/maths.md](docs/maths.md). Study method: [docs/stage3_study.md](docs/stage3_study.md).

## Results (stage 3: 36 US large caps, 2010-2025, 2,290 confirmed announcements)

Full write-up: [docs/findings.md](docs/findings.md). Tables: `results/stage3_summary.md`.
Intervals are 95% cluster bootstraps by calendar quarter.

| | straddle method | two-expiry method | benchmark |
|---|---|---|---|
| moves bigger than implied | 33.8% (31.4–36.2%) | 43.3% (41.4–45.5%) | 42.5% if fairly priced and moves were normally distributed |
| mean \|realised\| / implied | 0.85 (0.82–0.89) | 1.04 (1.00–1.07) | 1 |

* **The earnings jump is priced about right.** The two-expiry estimate matches the benchmark;
  the straddle overstates the move by about 15% because it also pays for the ordinary days to
  expiry and the volatility risk premium.
* **The published straddle anomaly is absent in large caps.** Gao, Xing & Zhang (2018) report
  about +3.3% for straddles bought three days before earnings; here it is −0.2% (2010-2017) and
  −3.1% (2018-2025) at mid prices, neither positive.
* **Nothing survives costs.** Buying every straddle loses 5.3% of premium per trade after the
  bid-ask spread; selling every straddle loses 2.0%; a cheap/rich signal fitted on 2010-2017
  makes +2.8% at mid in 2018-2025 but −0.8% after costs.

![Straddle calibration](results/charts/calibration_straddle.png)

![Moves bigger than implied, by method](results/charts/exceedance_by_method.png)

![Strategy returns at mid and after costs](results/charts/strategy_returns.png)

Charts are drawn from the committed aggregates by `python scripts/make_charts.py`.

## Running it

Python 3.13, Windows. Setup and WRDS access: [docs/wrds_setup.md](docs/wrds_setup.md).

```powershell
pip install -r requirements.txt
pytest -m "not network"
python scripts\wrds_check.py
python scripts\run_study.py
```

No licensed or raw market data is committed: `data/` is gitignored and rebuilt by the scripts.
