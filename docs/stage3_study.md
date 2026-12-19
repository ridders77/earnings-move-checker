# Stage 3: the study, in plain English

Code: `src/emc/study/` (dataset, straddle returns, statistics, analysis) and
`scripts/run_study.py`. Data: `src/emc/data/loaders/wrds_loader.py`.

## The questions

1. **Is the options market's implied move a fair forecast of the earnings move?**
2. **Does the published result hold?** Gao, Xing & Zhang (2018, *JFQA*,
   "Anticipating Uncertainty: Straddles around Earnings Announcements") find
   that ATM straddles bought three days before an announcement and held through
   it earned about +3.3% on 1996-2013 data, at mid prices, while straddles
   usually lose money at other times.
3. **Was it ever worth trading after the bid-ask spread?** Unconditionally,
   and with a cheap/fair/rich signal fitted on 2010-2017 and tested on 2018-2025.

## The pipeline, one event at a time

1. **Date and timing.** I/B/E/S gives the announcement date and time (before
   09:30 = BMO, from 16:00 = AMC, otherwise UNKNOWN). The same SEC 8-K Item 2.02
   rule as stage 1 confirms it; unconfirmed events are left out.
2. **Windows.** `date0` = last close before the news, `date1` = first close
   after it (stage 2 rule). Entry day = `date0` (offset 0) or three trading days
   earlier (offset 3, the GXZ set-up).
3. **Implied move.** OptionMetrics end-of-day quotes on the entry day go
   through the unchanged stage 2 maths (straddle and two-expiry methods, every
   refusal rule including the 10% spread check).
4. **Realised move.** Stage 2 function, Yahoo closes with dividends added back.
5. **Trade.** Buy (or sell) the straddle the maths picked. Close it at `date1`'s
   close using that day's quotes for the same two options, or at intrinsic value
   if `date1` is its expiry day. A second version holds to expiry.

## Returns with and without costs

Per unit of premium. With entry quotes C 2.00/2.10, P 1.90/2.00 and exit
quotes C 3.00/3.20, P 0.50/0.60:

| | formula | value |
|---|---|---|
| long, mid | 3.65 / 4.00 − 1 | −8.75% |
| long, cross the spread | (3.00 + 0.50) / (2.10 + 2.00) − 1 | −14.63% |
| short, mid | 1 − 3.65 / 4.00 | +8.75% |
| short, cross the spread | 1 − (3.20 + 0.60) / (2.00 + 1.90) | +2.56% |

The spread costs both sides: two round trips through a 5% spread take ~6
points off the long and the short. That gap is the whole "after costs" question.

## Statistics

* **Exceedance rate** vs the 42.5% benchmark (`P(|Z| > √(2/π))`, docs/maths.md §9).
* **Calibration table**: events split into five groups by implied move; in each,
  mean |realised| / mean implied. Near 1 everywhere = well calibrated.
* **Cluster bootstrap by calendar quarter** for every interval. Events in the
  same reporting season share market shocks, so resampling single events would
  pretend there is more independent information than there is.
* **Signal**: `richness = implied / mean |realised| of the previous 8
  announcements` (past only, at least 4). Terciles fitted on 2010-2017; cheap →
  long straddle, rich → short straddle, fair → no trade; tested on 2018-2025.

## What an interviewer might ask

* *Why might straddles before earnings earn positive returns?* GXZ's story:
  investors underestimate the uncertainty that earnings resolve. Alternatives:
  compensation for jump risk the seller bears, or a sample-period effect.
* *Why might the result disappear?* Publication (traders arbitrage it), weekly
  options from ~2011 making the trade cheaper to put on, and costs: a mid-price
  return a small trader cannot earn.
* *Why fit cut-offs on 2010-2017 only?* Fitting on all years and reporting the
  same years is in-sample: the cut-offs would be tuned to the answer.
* *What biases are left?* Survivorship (today's large caps), liquidity
  selection (events failing the spread check are dropped, so results are for
  liquid names), and end-of-day quotes (a real trader near the close may get a
  slightly different price).
