# The maths behind the Earnings Move Checker

A plain-English guide to every formula in `src/emc/maths/`, in the order you
need them. Budget 2–3 hours: read each section, redo the worked example on a
calculator, then try the interview questions without looking.

Each section has four parts: **intuition**, **derivation**, **worked example**
and **what an interviewer might ask**. The examples use round illustrative
numbers. For real ones, open `data/reports/stage2_handcheck.md` (written by
`scripts/stage2_check.py`), which shows every quote and step for three real
upcoming announcements.

Notation: `S` spot price, `F` forward price, `K` strike, `T` time to expiry in
years, `r` risk-free rate (continuously compounded), `σ` (sigma) annualised
volatility, `N(·)` the standard normal cumulative distribution function,
`Z` a standard normal random variable.

---

## 1. Black-Scholes (in forward form)

Code: `emc/maths/black_scholes.py` → `black76`, `bs_price`.

### Intuition

An option's fair price is the **average payoff** at expiry, discounted to
today. To average, you need a model of where the stock can end up. Black-
Scholes assumes the log of the price is normally distributed, with a spread
set by one number, the volatility σ. Bigger σ means a wider range of outcomes,
so the option (which gains from big moves and cannot lose more than its
price) is worth more.

We write the formula with the **forward** `F` instead of the spot `S`. The
forward is the price agreed today for delivery at expiry. It already contains
interest and any dividends the market expects, so we never have to guess a
dividend yield.

### Derivation

1. **Model.** At expiry the forward is `F_T`, with
   `ln F_T ~ Normal(ln F − σ²T/2, σ²T)`. The `−σ²T/2` correction makes the
   average of `F_T` equal to `F`, because a lognormal's mean is
   `exp(μ + variance/2)`. A forward is a fair bet, so its expected future
   value is today's value.
2. **Call payoff.** `max(F_T − K, 0)`. Its expectation splits into two pieces:
   `E[F_T; F_T > K] − K·P(F_T > K)`.
3. **The probability piece.** `P(F_T > K) = N(d2)`, with
   `d2 = (ln(F/K) − σ²T/2) / (σ√T)`. This is the number of standard
   deviations between the median outcome and the strike.
4. **The expectation piece.** `E[F_T; F_T > K] = F·N(d1)`, with
   `d1 = d2 + σ√T`. This is the same kind of probability, but measured with
   outcomes weighted by their size (the "share measure"), which shifts the
   distribution up by one standard deviation.
5. **Undiscounted call (Black-76):** `F·N(d1) − K·N(d2)`.
6. **Discount** at the risk-free rate: `C = e^{−rT}[F·N(d1) − K·N(d2)]`.
7. **Put.** Put-call parity (section 3) gives `P = e^{−rT}[K·N(−d2) − F·N(−d1)]`.

Link to the textbook formula: put `F = S·e^{(r−q)T}` into step 6 and you get
`S·e^{−qT}N(d1) − K·e^{−rT}N(d2)`, the formula with a dividend yield q.

**Two clocks.** In the code, `σ²T` uses *trading* time (section 5) and the
discount `e^{−rT}` uses *calendar* time. Volatility only accrues when the
market trades, but interest accrues every day.

### Worked example

`F = K = 100`, `T = 1`, `r = 0`, `σ = 0.20`.

- `σ√T = 0.20`
- `d1 = (ln 1 + 0.02)/0.20 = 0.10`, `d2 = −0.10`
- `N(0.10) = 0.539828`, `N(−0.10) = 0.460172`
- `C = 100 × 0.539828 − 100 × 0.460172 = 7.9656`
- At the money with r = 0, the put is the same: `P = 7.9656`
- With `r = 5%` (and still `F = 100`): `C = 7.9656 × e^{−0.05} = 7.5771`

Rule of thumb: an at-the-money option is worth about `0.4·F·σ√T`
(`0.4 × 100 × 0.2 = 8.0`).

### What an interviewer might ask

- *Why is there a `−σ²T/2` in d2?* So that the forward's expected value at expiry equals today's forward (lognormal mean correction, Itô's lemma).
- *What are N(d1) and N(d2)?* `N(d2)` is the risk-neutral probability of finishing in the money. `N(d1)` is the call's delta, and the probability under the share measure.
- *Why use the forward instead of S and q?* Single stocks pay discrete dividends. Reading F from put-call parity absorbs them without a dividend model.
- *These are American options. Why is a European formula OK?* Early exercise only pays for a call just before an ex-dividend date, or for a deep in-the-money put. Our options are short-dated and at the money, so the early-exercise premium is tiny. An ex-dividend date before expiry is flagged.
- *Is the price increasing in σ?* Yes. Vega `= e^{−rT}F·φ(d1)√T > 0`. This is why implied vol is unique (section 2).

---

## 2. Implied volatility (IV)

Code: `implied_vol`, `implied_vol_with_reason`.

### Intuition

Black-Scholes turns σ into a price. The market gives us the price, so we run
it backwards: **which σ makes the model price equal the market price?** That σ
is the implied volatility. It is the market's view of future volatility,
quoted in the same units for every strike and expiry.

### Derivation

1. **Bounds first.** With discount factor `D = e^{−rT}`:
   - Call: `D·max(F−K, 0) ≤ C < D·F`
   - Put: `D·max(K−F, 0) ≤ P < D·K`

   The lower bound is the price as σ → 0 (intrinsic value); the upper bound
   is the limit as σ → ∞. A price outside the bounds has **no** σ. We return
   NaN with the reason, and never clip the price to the bound, because that
   would invent a volatility.
2. **Uniqueness.** The price strictly increases in σ (vega > 0), so there is
   at most one root of `f(σ) = BS(σ) − price`.
3. **Root-finding.** Brent's method (`scipy.optimize.brentq`) on the bracket
   `[0.0001, 5.0]`. It keeps the root bracketed like bisection (always
   converges) but takes faster secant / inverse-quadratic steps when it can.
   If `f` has the same sign at both ends, the root is outside the bracket:
   NaN with the reason "solver failed".

### Worked example

Market call price 7.9656 with `F = K = 100`, `T = 1`, `r = 0`. Bisection by hand:

| σ | model price | too high or too low? |
|---|---|---|
| 0.10 | 3.9878 | too low |
| 0.30 | 11.9235 | too high |
| 0.20 | 7.9656 | match |

Brent's method gets there in a handful of steps. Answer: σ = 0.2000.

Below intrinsic: a call with `F = 110`, `K = 100`, `r = 0` priced at 9.50 is
below its intrinsic 10.00. No σ works, so the result is NaN: "price below
intrinsic value".

### What an interviewer might ask

- *Why might a market mid be below intrinsic?* Stale or wide quotes, or an American option near an ex-dividend date where the European bound does not apply. We refuse rather than force a number.
- *Why Brent and not Newton?* Newton uses vega and is fast, but can overshoot when vega is tiny (deep OTM, short expiry). Brent is guaranteed to converge inside a bracket.
- *What's the volatility smile?* IV differs by strike, so the market is not lognormal. We only use IVs at the money, interpolated (section 6).
- *Why do call IV and put IV at the same strike agree?* Put-call parity. With the forward read from the same quotes, they agree up to quote noise. We average them to cancel some of that noise.

---

## 3. The forward from put-call parity

Code: `implied_forward`.

### Intuition

Buy a call and sell a put at the same strike, and you have locked in buying
the stock at K at expiry, whatever happens. That is a forward contract. So the
call-minus-put price tells you the forward price the market is using.

### Derivation

1. At expiry: `max(F_T−K, 0) − max(K−F_T, 0) = F_T − K` in every scenario.
2. Today, a forward bought at K is worth `e^{−rT}(F − K)`. The same payoff must
   have the same price (no arbitrage), so `C − P = e^{−rT}(F − K)`.
3. Rearranged: **`F = K + e^{rT}(C − P)`**.
4. Each strike gives one estimate. We take up to 3 strikes nearest spot (the
   most liquid) and use the **median**, which ignores one bad quote.

Dividends: an expected dividend lowers F (the buyer of a forward does not
receive it). Puts then trade above calls by about the dividend. The formula
picks that up automatically, so no dividend yield is needed.

### Worked example

`K = 100`, call mid 5.20, put mid 4.90, `r = 4%`, `T = 10/365`:

- `rT = 0.04 × 0.027397 = 0.0010959`, `e^{rT} = 1.0010965`
- `F = 100 + 1.0010965 × 0.30 = 100.3003`

With three strikes giving 100.30, 100.31 and 100.95, the median is 100.31. The
outlier is ignored.

### What an interviewer might ask

- *Why not just use F = S·e^{rT}?* That ignores dividends and borrow costs. The market's own F includes them.
- *Why the median and not the mean?* One stale quote can move the mean a lot; the median needs two bad quotes to move.
- *How sensitive is F to r?* Very little. `C − P` is small near the money, so `e^{rT}` multiplies a small number. Moving r by 1 percentage point moved our test forward by 0.0003 (DECISIONS.md).

---

## 4. The straddle implied move

Code: `straddle_implied_move` and method A in `implied_move_for_event`.

### Intuition

A straddle (one call plus one put, same strike) pays `|S_T − K|`: you win
whichever way the stock moves. At the money, its price is the market's
**expected absolute move**. Divide by spot and you have it as a percentage. No
model needed.

### Derivation

1. Payoff at expiry: `|S_T − K|`. At the money (`K ≈ S ≈ F`), the price ≈
   `E|S_T − S|`, ignoring the tiny discounting.
2. If the move is roughly normal with standard deviation `S·σ√T`, then
   `E|X| = sd × √(2/π)` (section 7). So
   **straddle ≈ S·σ√T·√(2/π) ≈ 0.8·S·σ√T**.
3. Dividing by S gives **implied move = (call mid + put mid) / spot**.

**Caveat.** The straddle lives until expiry. It also pays for the ordinary
days between today and expiry, not only the earnings day. It therefore
**overstates** the earnings-only move, and the gap grows with the number of
normal days in front of the event. The two-expiry method (section 6) removes
those days.

### Worked example

Spot 100, call mid 4.10, put mid 3.90: `(4.10 + 3.90)/100 = 0.0800`, so the
market expects a move of about 8%.

Check of the normal approximation: `σ = 0.60`, `T = 5/252`:
`σ√T = 0.084515`, `× 0.797885 = 0.067434`, so the approximate straddle is
6.743. The exact Black-Scholes straddle is 6.741. Close.

### What an interviewer might ask

- *Why the strike nearest the forward, not spot?* At-the-money means at the forward, where the call and put have equal time value. Over a few days the two are close anyway.
- *Why mids?* The fair value is somewhere between bid and ask. We refuse when the spread is too wide (over 10% of the straddle mid) because then the mid is unreliable.
- *What biases the straddle?* Non-earnings days (overstates), and wide spreads (noise). Discounting is negligible.
- *Is the straddle the expected move or the standard deviation?* The expected absolute move. The standard deviation is about 1.25× bigger (`1/√(2/π)`).

---

## 5. Trading time

Code: `emc/maths/time.py` → `time_to_expiry`.

### Intuition

Volatility happens when markets trade and news arrives. A weekend adds almost
no variance. If we counted calendar days, a Friday-to-Monday option would get
3 days of variance for 1 day of trading. The implied σ would then be spread
thin over closed days and understated. For 2–10 day options around earnings,
this matters a lot.

### Derivation

**T = (share of today's session left + whole sessions up to and including the expiry day) / 252**

1. Convert the snapshot time to New York time.
2. Share of today's session left = `(close − now) / (close − 09:30)`. It is 1
   before the open and 0 after the close or on a closed day.
3. Count each trading session after today, up to the expiry day (the NYSE
   calendar skips weekends and holidays). Each counts as 1, early-close days
   too.
4. Divide by 252 trading days a year so σ stays annual.

Expiry is at 16:00 ET, or 13:00 on early-close days. **Calendar time**
(ACT/365) = `(expiry close − now) / 365 days`. It is used for discounting and
for comparison.

### Worked example

Snapshot Friday 20 Nov 2026 at 15:00 ET, expiry Monday 23 Nov:

- Friday: 1 hour of a 6.5-hour session left, so `1/6.5 = 0.1538`
- Whole sessions: Monday, so 1
- `T = 1.1538/252 = 0.004579`
- Calendar: Friday 15:00 → Monday 16:00 = 73 hours, so `73/24/365 = 0.008333`, almost twice as long

Suppose an option's price implies a total variance `σ²T = 0.000412`. In
trading time that is `σ = 0.30`. In calendar time the same price gives
`σ = √(0.000412/0.008333) = 0.222`, which understates the vol per trading day.

Thanksgiving: snapshot Wednesday 25 Nov 2026 at 15:00, expiry Friday 27 Nov
(13:00 close). Thursday is a holiday, Friday counts as 1, so
`T = (0.1538 + 1)/252`.

### What an interviewer might ask

- *Why 252?* The approximate number of US trading days in a year. The exact number does not matter as long as the same count is used everywhere.
- *Is a weekend really zero variance?* Not quite: news can arrive on a weekend. Studies find weekends carry only a small fraction of a weekday's variance, so zero is a simple, defensible approximation.
- *Why count an early-close day as a full day?* Most of a day's variance comes from the overnight gap and the open, not from the last three hours.
- *Which clock for discounting?* Calendar: interest accrues every day.

---

## 6. The two-expiry split

Code: `two_expiry_split` and method B in `implied_move_for_event`.

### Intuition

Two expiries that both include the earnings day contain the **same** jump,
but a different number of normal days. The longer option's extra days are
pure normal days. Comparing the two separates "normal-day variance" from
"earnings-day variance".

### Derivation

1. **ATM vol for each expiry.** Take the two strikes bracketing the forward.
   At each, average the call IV and the put IV. Interpolate linearly in
   log-moneyness `x = ln(K/F)` to `x = 0`:
   `σ_ATM = σ_lo + (0 − x_lo)/(x_hi − x_lo) × (σ_hi − σ_lo)`.
2. **Model** (total variance = normal days + one jump E):
   - `σ1²·T1 = s²·T1 + E`
   - `σ2²·T2 = s²·T2 + E`
3. **Subtract the first from the second:** `s² = (σ2²T2 − σ1²T1)/(T2 − T1)`.
4. **Substitute back:** `E = σ1²T1 − s²T1 = T1·T2·(σ1² − σ2²)/(T2 − T1)`.
   E > 0 exactly when the front vol is above the back vol (the "earnings kink").
5. **Expected absolute move = √E · √(2/π).** `√E` is the earnings-day standard
   deviation.
6. **Refuse**, never clip, if `E ≤ 0` or `s² ≤ 0` (the model does not fit), or
   if `T2 − T1` is under 1 trading day (step 3 divides by almost zero).

### Worked example

`σ1 = 0.60`, `T1 = 5/252`; `σ2 = 0.45`, `T2 = 10/252`.

- Total variances: `0.36 × 5/252 = 1.8/252` and `0.2025 × 10/252 = 2.025/252`
- `s² = (2.025 − 1.8)/252 ÷ (5/252) = 0.225/5 = 0.045`, so s = 21.2%
- `E = 1.8/252 − 0.045 × 5/252 = 1.575/252 = 0.00625`
- Check: `T1·T2·(σ1² − σ2²)/(T2 − T1) = (5·10/252²)(0.1575)/(5/252) = 0.00625` ✓
- `√E = 0.0790569`, so the earnings day has a 7.9% standard deviation
- Expected |move| = `0.0790569 × 0.7978846 = 0.0630783`, about 6.3%

Refusal: `σ1 = 0.30`, `σ2 = 0.40` gives `E = T1T2(0.09 − 0.16)/(T2 − T1) < 0`.
There is no earnings premium in the prices, so we refuse.

Interpolation example: `F = 101`, `K_lo = 100` (IV 0.60), `K_hi = 102.5` (IV 0.80):
`x_lo = −0.00995`, `x_hi = 0.01474`, weight `= 0.403`, so `σ_ATM = 0.681`.

### What an interviewer might ask

- *Why does subtracting remove the earnings?* Both expiries contain the same single jump E; the difference in total variance is only normal days.
- *What does E ≤ 0 mean in practice?* Either no earnings premium is priced, the date is wrong (the event falls after expiry 1), or the quotes are noisy. All are reasons to refuse.
- *Why interpolate in ln(K/F)?* Moneyness is multiplicative: 5% up and 5% down are equally far from the money. Log-moneyness is also the natural variable in Black-Scholes (`d1` contains `ln(F/K)`).
- *Assumption?* That normal-day vol s is the same on both expiries' non-earnings days (a flat "base" term structure). It fails if there are other events (e.g. a Fed meeting) between the two expiries.
- *Why might the straddle be much bigger than this?* The straddle includes the normal days too. For an event three weeks away, that is about 15 days of `s`.

---

## 7. Why √(2/π)

### Intuition

Options price the **spread** (standard deviation) of a move. People think in
**typical size** (average absolute move). For a normal distribution, the
average absolute value is about 80% of the standard deviation.

### Derivation

For `Z ~ N(0, 1)`:

`E|Z| = 2∫₀^∞ z·φ(z) dz = 2∫₀^∞ z·(1/√(2π))·e^{−z²/2} dz`

Substitute `u = z²/2`, so `du = z dz`:

`= (2/√(2π)) ∫₀^∞ e^{−u} du = 2/√(2π) = √(2/π) ≈ 0.7979`

So for `X ~ N(0, σ²)`, **E|X| = σ·√(2/π)**.

### Worked example

Standard deviation 7.906%, so the expected absolute move is
`7.906% × 0.7979 = 6.31%`. In a simulation of 2 million normal draws, the
mean of |Z| is 0.798 (checked in `tests/test_realised_move.py`).

### What an interviewer might ask

- *Derive E|Z|.* The integral above, in three lines.
- *What's the median of |Z|?* 0.674 (the 75th percentile of Z). It is below the mean 0.798 because the right tail pulls the mean up.
- *Is the normal right for earnings moves?* Not quite: real earnings moves have fatter tails. Most of the time the move is smaller than the mean, sometimes much bigger.

---

## 8. The realised move

Code: `emc/maths/realised_move.py` → `realised_window`, `realised_move`.

### Intuition

Measure the stock's move from the last close **before** the news to the first
close **after** it.

### Derivation

- **BMO on day D** (before the open): close on the trading day before D → close on D.
- **AMC on day D** (after the close): close on D → close on the next trading day.
- The NYSE calendar picks the days, so a Friday AMC uses Monday's close, and an AMC the day before a holiday skips it.
- Split-adjusted closes, so a split is not a move.
- If a dividend goes ex inside the window (after the first close, on or before the second), add it back: **simple = (c1 + div)/c0 − 1**.
- Log return = `ln((c1 + div)/c0)`; absolute return = `|simple|`.
- Refuse if the timing is UNKNOWN, a close is missing, or the date is unconfirmed (unless explicitly allowed).

### Worked example

- BMO: close 200 the day before, 210 on the day: `210/200 − 1 = +5.00%`; log `= ln 1.05 = +4.88%`.
- AMC Friday 20 Nov 2026: close Friday → close Monday 23 Nov.
- AMC Wednesday 25 Nov 2026: close Wednesday → close Friday 27 Nov (Thanksgiving skipped).
- Dividend: 100 → 101 with 0.50 going ex on the second day: `(101 + 0.50)/100 − 1 = +1.50%`. Without the add-back, it would read +1.00% and understate the move.

### What an interviewer might ask

- *Why close-to-close and not open-to-close?* The implied move prices the whole close-to-close window that an option holder is exposed to.
- *Simple or log return?* Simple is what a holder made; log returns add across days and match the lognormal model. For moves under 10% they barely differ.
- *Why add the dividend back?* The ex-dividend drop is not news, and option holders don't get dividends. The total return measures the information shock.

---

## 9. The 42% benchmark

Code: `compare_moves`, `EXCEEDANCE_PROBABILITY_NORMAL`.

### Intuition

If the options price earnings correctly, how often should the real move beat
the implied move? Not 50%: the implied move is the **mean** absolute move,
and the mean is above the median.

### Derivation

1. Suppose the move is `X ~ N(0, σ²)` and the market prices it right, so the
   implied move = `E|X| = σ√(2/π)`.
2. `P(|X| > σ√(2/π)) = P(|Z| > √(2/π)) = P(|Z| > 0.7979)`.
3. `= 2(1 − N(0.7979)) = 2(1 − 0.78753) = 0.4249`.

So about **42%** of events should exceed the implied move.
`move_ratio = |realised| / implied` and `exceeded = move_ratio > 1`.

### Worked example

Realised −6%, implied 5%: ratio 1.2, exceeded. Over 100 fairly priced events
you would expect about 42 exceedances; the binomial standard deviation is
`√(100 × 0.425 × 0.575) ≈ 4.9`. So 30 would be about 2.5 standard deviations
low (options rich), and 55 about 2.5 high (options cheap, or fat tails).

### What an interviewer might ask

- *Why isn't it 50%?* Mean > median for |Z|. A few large moves lift the average.
- *If we see 35%, are options overpriced?* Maybe. Check the sample size (binomial error), fat tails, and whether the comparison uses the straddle (which overstates the earnings move, pushing the rate down).
- *How would you test it properly?* Many events, the exceedance rate with a confidence interval, and the average of `move_ratio`. Then check whether a straddle bought or sold on that signal makes money after bid-ask costs (stage 3).

---

## Known weaknesses of the method

- **American exercise.** We price US single-stock (American) options as European. Fine for short at-the-money options; weakest when an ex-dividend date falls before expiry (flagged, not refused).
- **The normal assumption.** `√(2/π)`, the straddle approximation and the 42% benchmark all assume normal moves. Real earnings moves have fat tails, so the expected absolute move can understate the risk of a big gap.
- **The straddle includes non-earnings days.** It overstates the earnings-only move, a lot when the first eligible expiry is weeks away. The two-expiry method fixes this but needs a clean term structure.
- **Two-expiry assumptions.** Constant normal-day vol across the two expiries; no other events in between; quote noise in two IVs can make E negative (refused).
- **Stale or wide quotes.** Mids from wide or stale quotes are not real prices. We refuse off-schedule snapshots, quotes outside market hours, non-positive bids, crossed quotes and straddle spreads over 10%.
- **Event dates.** Upcoming dates are unconfirmed until the 8-K. A wrong date or timing puts the event in the wrong expiry window. Such results are stamped `date_status="unconfirmed"`.
