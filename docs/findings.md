# Stage 3 findings: do options price earnings moves correctly?

Data: WRDS OptionMetrics end-of-day quotes and I/B/E/S announcement dates and times, every date
confirmed by an SEC 8-K Item 2.02 filing; Yahoo closes for realised moves. 36 liquid US large
caps, 2010-2025, 2,290 confirmed announcements. Every number below comes from
`scripts/run_study.py` (full tables: `results/stage3_summary.md`); intervals are 95% cluster
bootstraps by calendar quarter. Train = 2010-2017, test = 2018-2025.

## 1. The straddle overstates the earnings move; the two-expiry estimate does not

| implied-move method | events | share of moves bigger than implied (benchmark 42.5%, if moves were normally distributed) | mean \|realised\| / implied |
|---|---|---|---|
| straddle (ATM, first expiry after the news) | 2,124 | 33.8% (31.4–36.2%) | 0.85 (0.82–0.89) |
| two-expiry (term-structure jump variance) | 1,848 | 43.3% (41.4–45.5%) | 1.04 (1.00–1.07) |

The straddle method says the market expects a bigger move than happens: the average
realised move is about 15% smaller than the straddle implies, and the gap is the same in every size bucket (calibration ratios
0.80–0.88). The two-expiry method lands on the benchmark.

**Why the two disagree.** A straddle pays for *all* the variance until its expiry: the
earnings jump plus the ordinary days in between, priced at an implied volatility that
usually sits above realised volatility (the volatility risk premium). The two-expiry method
subtracts the ordinary-day variance using a second expiry (docs/maths.md §6), leaving only
the earnings jump. That it is close to fair says the **earnings jump itself is priced about
right**; the straddle's apparent richness is the non-earnings part.

Caveat: the two-expiry method refuses more events (it needs two liquid expiries and a positive
jump variance), so its sample is a little more liquid.

## 2. The published straddle result does not appear in large caps, 2010-2025

Gao, Xing & Zhang (2018, *JFQA*) find ATM straddles bought three days before earnings and held
through them earned about +3.3% (mid prices, 1996-2013, all optionable stocks).

| entry | period | long straddle, mid | long straddle, after crossing the spread |
|---|---|---|---|
| 3 days before | 2010-2017 | −0.2% (−3.8% to +3.9%) | −3.5% (−6.9% to +0.3%) |
| 3 days before | 2018-2025 | −3.1% (−8.0% to +1.7%) | −6.3% (−11.1% to −1.7%) |
| last close before | all years | −1.7% (−4.2% to +0.8%) | −5.3% (−7.7% to −2.9%) |

No positive return at mid in either half. This is consistent with GXZ's own cross-section, where
the gains are concentrated in small, volatile, costly-to-trade firms; this study covers only
the most liquid large caps, where it is weakest.

## 3. Nothing survives the bid-ask spread

* Buying every straddle at the last close before the news and selling at the first close after
  it loses 5.3% of the premium per trade after costs (95% CI 2.9% to 7.7%).
* Selling every straddle, which the straddle's richness suggests should pay, loses 2.0% on
  average after costs (CI −4.7% to +0.5%): the median trade wins (median +12.4%, 58.5% of trades win), but the occasional huge move wipes out
  many small gains (negative skew), and crossing the spread twice costs several points.
* The cheap/rich signal (implied move / mean |realised| of the last 8 announcements, terciles
  fitted on 2010-2017) earns +2.8% (−1.8% to +7.4%) at mid in 2018-2025 but −0.8% (−5.4% to +3.7%) after costs.

## Bottom line

For liquid US large caps, options price the earnings jump about right. A naive straddle
reading makes them look rich, but that is ordinary-day variance and the volatility risk premium,
not mispriced earnings risk, and none of the strategies tested makes money after bid-ask costs.

## Limitations

* **Survivorship and liquidity:** 36 companies that are large today; events with a straddle
  spread above 10% are refused (125 events).
* **End-of-day quotes:** a trader near the close gets a slightly different price.
* **Short returns are per unit of premium**, not of the margin a short straddle ties up.
* **OptionMetrics ends before the October 2025 announcements** (40 events refused for
  missing quotes).
