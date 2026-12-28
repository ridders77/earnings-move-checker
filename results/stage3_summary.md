# Stage 3 study: implied vs realised earnings moves, 2010-2025

Tickers (36): AAPL, ADBE, AMD, AMZN, BA, BAC, C, CAT, CRM, CSCO, CVX, DIS, GS, HD, IBM, INTC, JNJ, JPM, KO, MCD, META, MRK, MSFT, NFLX, NKE, NVDA, ORCL, PEP, PFE, PG, QCOM, TXN, UNH, WFC, WMT, XOM. Train = up to 2017-12-31, test = after.
Intervals: 95% cluster bootstrap by calendar quarter.

## Coverage

**offset_0**: 2290 events; straddle implied ok 2124, two-expiry ok 1848, realised ok 2289, both 2124, trades with an exit price 2123.

| refusal (straddle implied move) | events |
|---|---|
| expiry <date> K=<x>: straddle relative spread <x> > MAX_STRADDLE_REL_SPREAD <x> | 125 |
| entry chain: <ticker> <date>: no OptionMetrics quotes | 40 |
| timing UNKNOWN: window undefined | 1 |

| no trade although the implied move was ok | events |
|---|---|
| stock split <x>:<x> between entry <date> and exit/expiry: trade refused | 1 |

**offset_3**: 2290 events; straddle implied ok 2172, two-expiry ok 1855, realised ok 2289, both 2172, trades with an exit price 2168.

| refusal (straddle implied move) | events |
|---|---|
| expiry <date> K=<x>: straddle relative spread <x> > MAX_STRADDLE_REL_SPREAD <x> | 78 |
| entry chain: <ticker> <date>: no OptionMetrics quotes | 39 |
| timing UNKNOWN: window undefined | 1 |

| no trade although the implied move was ok | events |
|---|---|
| stock split <x>:<x> between entry <date> and exit/expiry: trade refused | 3 |
| exit chain: <ticker> <date>: no OptionMetrics quotes | 1 |

## Is the implied move a fair forecast? (entry = last close before the news)

| method | period | n | exceed rate (95% CI) | benchmark (if moves were normally distributed) | median |realised|/implied (CI) | mean ratio (CI) |
|---|---|---|---|---|---|---|
| straddle | all | 2124 | 33.8% (31.4%–36.2%) | 42.5% | 0.71 (0.66–0.76) | 0.85 (0.82–0.89) |
| straddle | train | 1060 | 31.5% (28.4%–34.8%) | 42.5% | 0.66 (0.60–0.74) | 0.83 (0.78–0.87) |
| straddle | test | 1064 | 36.0% (32.6%–39.3%) | 42.5% | 0.77 (0.71–0.82) | 0.88 (0.84–0.92) |
| two_expiry | all | 1848 | 43.3% (41.4%–45.5%) | 42.5% | 0.89 (0.84–0.92) | 1.04 (1.00–1.07) |
| two_expiry | train | 881 | 42.8% (40.2%–45.5%) | 42.5% | 0.88 (0.81–0.92) | 1.05 (1.01–1.10) |
| two_expiry | test | 967 | 43.8% (40.9%–46.9%) | 42.5% | 0.90 (0.83–0.95) | 1.02 (0.97–1.06) |

### Calibration by size of the straddle implied move (all years)

| bin | n | implied range | mean implied | mean |realised| | ratio | exceed rate |
|---|---|---|---|---|---|---|
| 1 | 425 | 1.2%–2.9% | 2.36% | 2.03% | 0.86 | 35.8% |
| 2 | 425 | 2.9%–3.7% | 3.29% | 2.65% | 0.80 | 30.6% |
| 3 | 424 | 3.7%–4.7% | 4.19% | 3.59% | 0.86 | 33.0% |
| 4 | 425 | 4.7%–6.3% | 5.37% | 4.64% | 0.86 | 35.3% |
| 5 | 425 | 6.3%–17.1% | 8.60% | 7.53% | 0.88 | 34.1% |

## Straddle returns, every event (per unit of premium)

| entry offset | period | exit | side | pricing | n | mean (95% CI) | median | hit rate |
|---|---|---|---|---|---|---|---|---|
| 0 | all | reaction_close | long | mid | 2123 | -1.7% (-4.2%–0.8%) | -15.5% | 38.9% |
| 0 | all | reaction_close | long | cross | 2123 | -5.3% (-7.7%–-2.9%) | -18.6% | 36.6% |
| 0 | all | reaction_close | short | cross | 2123 | -2.0% (-4.7%–0.5%) | 12.4% | 58.5% |
| 0 | all | expiry | long | mid | 2123 | 1.5% (-2.0%–5.2%) | -12.2% | 43.6% |
| 0 | all | expiry | long | cross | 2123 | -0.3% (-3.8%–3.3%) | -14.1% | 42.3% |
| 0 | all | expiry | short | cross | 2123 | -3.5% (-7.3%–0.2%) | 10.8% | 55.6% |
| 0 | train | reaction_close | long | mid | 1059 | -1.1% (-4.1%–2.1%) | -14.6% | 39.0% |
| 0 | train | reaction_close | long | cross | 1059 | -4.8% (-7.6%–-1.8%) | -17.0% | 36.5% |
| 0 | train | reaction_close | short | cross | 1059 | -2.8% (-6.2%–0.4%) | 11.1% | 58.3% |
| 0 | train | expiry | long | mid | 1059 | 3.1% (-2.1%–8.7%) | -10.1% | 44.7% |
| 0 | train | expiry | long | cross | 1059 | 1.1% (-4.0%–6.6%) | -11.9% | 43.4% |
| 0 | train | expiry | short | cross | 1059 | -5.2% (-10.9%–0.1%) | 8.1% | 54.3% |
| 0 | test | reaction_close | long | mid | 1064 | -2.4% (-6.0%–1.4%) | -17.5% | 38.8% |
| 0 | test | reaction_close | long | cross | 1064 | -5.9% (-9.5%–-2.2%) | -21.3% | 36.7% |
| 0 | test | reaction_close | short | cross | 1064 | -1.2% (-5.1%–2.4%) | 14.4% | 58.6% |
| 0 | test | expiry | long | mid | 1064 | 0.0% (-4.7%–5.2%) | -14.5% | 42.5% |
| 0 | test | expiry | long | cross | 1064 | -1.7% (-6.3%–3.4%) | -16.1% | 41.3% |
| 0 | test | expiry | short | cross | 1064 | -1.8% (-7.0%–3.0%) | 13.1% | 56.9% |
| 3 | all | reaction_close | long | mid | 2168 | -1.6% (-4.7%–1.6%) | -16.9% | 38.2% |
| 3 | all | reaction_close | long | cross | 2168 | -4.9% (-7.9%–-1.9%) | -19.4% | 36.1% |
| 3 | all | reaction_close | short | cross | 2168 | -1.8% (-5.2%–1.4%) | 13.8% | 59.8% |
| 3 | all | expiry | long | mid | 2168 | 0.9% (-3.7%–5.5%) | -15.2% | 41.6% |
| 3 | all | expiry | long | cross | 2168 | -0.6% (-5.1%–4.0%) | -16.5% | 40.9% |
| 3 | all | expiry | short | cross | 2168 | -2.4% (-7.2%–2.2%) | 14.2% | 57.7% |
| 3 | train | reaction_close | long | mid | 1085 | -0.2% (-3.8%–3.9%) | -14.6% | 38.9% |
| 3 | train | reaction_close | long | cross | 1085 | -3.5% (-6.9%–0.3%) | -16.9% | 36.4% |
| 3 | train | reaction_close | short | cross | 1085 | -3.3% (-7.7%–0.5%) | 11.5% | 58.8% |
| 3 | train | expiry | long | mid | 1085 | 3.9% (-2.5%–11.2%) | -12.2% | 44.2% |
| 3 | train | expiry | long | cross | 1085 | 2.3% (-4.0%–9.4%) | -13.1% | 43.3% |
| 3 | train | expiry | short | cross | 1085 | -5.5% (-13.0%–1.0%) | 10.9% | 55.0% |
| 3 | test | reaction_close | long | mid | 1083 | -3.1% (-8.0%–1.7%) | -19.5% | 37.5% |
| 3 | test | reaction_close | long | cross | 1083 | -6.3% (-11.1%–-1.7%) | -22.7% | 35.7% |
| 3 | test | reaction_close | short | cross | 1083 | -0.3% (-5.2%–4.8%) | 17.3% | 60.8% |
| 3 | test | expiry | long | mid | 1083 | -2.1% (-8.3%–3.8%) | -18.0% | 39.0% |
| 3 | test | expiry | long | cross | 1083 | -3.5% (-9.7%–2.3%) | -18.9% | 38.4% |
| 3 | test | expiry | short | cross | 1083 | 0.7% (-5.4%–6.9%) | 17.2% | 60.3% |

## Cheap / rich signal (cut-offs fitted on train, traded on test)

Cheap if richness < 1.01, rich if > 1.35 (fitted on 917 training events). Long when cheap, short when rich, exit at the reaction close.

| period | pricing | trades | mean (95% CI) | median | hit rate |
|---|---|---|---|---|---|
| train | mid | 612 | 2.6% (-1.0%–6.5%) | 3.1% | 51.5% |
| train | cross | 612 | -1.2% (-4.7%–2.5%) | 0.4% | 50.3% |
| test | mid | 703 | 2.8% (-1.8%–7.4%) | 9.0% | 55.9% |
| test | cross | 703 | -0.8% (-5.4%–3.7%) | 4.9% | 52.9% |
