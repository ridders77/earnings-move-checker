"""Black-Scholes pricing in forward form, implied volatility and the implied forward.

Why the forward form
--------------------
Classic Black-Scholes is written with the spot price ``S``, a rate ``r`` and a
dividend yield ``q``. Single stocks pay discrete dividends whose size and date
we would have to guess. Instead we write every price in terms of the
**forward** ``F`` (the price agreed today for delivery at expiry) and read
``F`` off the option quotes themselves with put-call parity
(:func:`implied_forward`). The forward already contains whatever dividends
the market expects, so no dividend input is needed.

    price = (discount factor) x (Black-76 price)
          = e^{-r T} x Black76(F, K, sigma, T)

American vs European
--------------------
US single-stock options are American: they can be exercised early. This
module uses the European formula. For the short-dated, near-the-money options
the implied-move methods use, the early-exercise premium is tiny: a call is
only worth exercising early just before an ex-dividend date, and a put only
when it is deep in the money with high rates. Neither applies to a one-to-
four-week at-the-money option, so the European price is a close approximation.
The caller flags (does not refuse) events where an ex-dividend date falls
before expiry, because that is when the approximation is weakest.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

log = logging.getLogger(__name__)

IV_LOW = 1e-4   # solver bracket for sigma (annualised)
IV_HIGH = 5.0
N_FORWARD_STRIKES = 3


def _check_type(option_type: str) -> str:
    if option_type not in ("C", "P"):
        raise ValueError(f"option_type must be 'C' or 'P', got {option_type!r}")
    return option_type


def black76(option_type: str, forward: float, strike: float, t: float, sigma: float) -> float:
    """Undiscounted Black-76 price of a European call or put on a forward.

    Derivation, step by step:

    1. Assume the forward price at expiry, ``F_T``, is lognormal around today's
       forward ``F``: ``ln F_T ~ Normal(ln F - sigma^2 T / 2, sigma^2 T)``.
       The ``- sigma^2 T / 2`` term makes the *average* of ``F_T`` equal ``F``
       (a forward is a fair bet, so its expected future value is today's value).
    2. A call pays ``max(F_T - K, 0)``. Its expected payoff splits in two:
       ``E[F_T ; F_T > K] - K * P(F_T > K)``.
    3. ``P(F_T > K) = N(d2)`` with ``d2 = (ln(F/K) - sigma^2 T / 2) / (sigma sqrt T)``:
       it is just how many standard deviations the strike sits below the median.
    4. ``E[F_T ; F_T > K] = F N(d1)`` with ``d1 = d2 + sigma sqrt T``: the same
       probability, but measured with the distribution re-weighted by ``F_T``
       ("share measure"), which shifts it up by one standard deviation.
    5. So ``Call = F N(d1) - K N(d2)``. The put follows from parity
       ``Call - Put = F - K``: ``Put = K N(-d2) - F N(-d1)``.

    Example: F = K = 100, T = 1, sigma = 0.20 gives d1 = 0.1, d2 = -0.1,
    Call = 100 * (0.539828 - 0.460172) = 7.9656.

    With ``sigma <= 0`` or ``t <= 0`` there is no uncertainty left, so the
    price is the intrinsic value ``max(F - K, 0)`` (call) or ``max(K - F, 0)`` (put).
    """
    _check_type(option_type)
    if t <= 0 or sigma <= 0:
        return max(forward - strike, 0.0) if option_type == "C" else max(strike - forward, 0.0)
    sd = sigma * math.sqrt(t)
    d1 = (math.log(forward / strike) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    if option_type == "C":
        return forward * norm.cdf(d1) - strike * norm.cdf(d2)
    return strike * norm.cdf(-d2) - forward * norm.cdf(-d1)


def bs_price(
    option_type: str,
    forward: float,
    strike: float,
    t: float,
    rate: float,
    sigma: float,
    t_discount: float | None = None,
) -> float:
    """Black-Scholes price of a European option, written with the forward.

    ``price = e^{-rate * t_discount} * black76(option_type, forward, strike, t, sigma)``

    Why: the option pays at expiry, so today's price is the expected payoff
    (Black-76, see :func:`black76`) discounted back at the risk-free rate.
    Using ``F = S e^{(r-q)T}`` in Black-76 reproduces the textbook spot formula
    ``S e^{-qT} N(d1) - K e^{-rT} N(d2)`` exactly; we simply never need ``q``.

    Two clocks: ``t`` is the *variance* time (how much trading the volatility
    acts over, trading-day convention in this project) and ``t_discount`` is
    the *interest* time (calendar ACT/365; money earns interest on weekends).
    If ``t_discount`` is omitted it equals ``t``.

    Example: F = 100, K = 100, T = 1, r = 0, sigma = 0.2 -> 7.9656.
    With r = 5%: 7.9656 * e^{-0.05} = 7.5771.
    """
    td = t if t_discount is None else t_discount
    return math.exp(-rate * td) * black76(option_type, forward, strike, t, sigma)


def implied_vol_with_reason(
    price: float,
    option_type: str,
    forward: float,
    strike: float,
    t: float,
    rate: float,
    t_discount: float | None = None,
) -> tuple[float, str | None]:
    """Implied volatility and, if it cannot be found, the reason (NaN, reason).

    Implied volatility is the sigma that makes the model price equal the
    market price: solve ``bs_price(sigma) - price = 0`` for sigma.

    Steps:

    1. **No-arbitrage bounds.** With discount factor ``D = e^{-r t_discount}``:
       a call is worth at least ``D max(F-K, 0)`` (intrinsic value) and less
       than ``D F`` (you can never get more than the stock); a put at least
       ``D max(K-F, 0)`` and less than ``D K``. The Black price rises from the
       lower bound (sigma -> 0) to the upper bound (sigma -> infinity), so a
       price outside the bounds has *no* solution: return NaN with the reason.
       Never clip the price to the bound: that would invent a volatility.
    2. **Root finding.** The price is strictly increasing in sigma (vega > 0),
       so there is at most one root. ``scipy.optimize.brentq`` finds it in the
       bracket ``[1e-4, 5.0]`` (0.01% to 500% annual vol) by combining
       bisection (always safe) with secant/inverse-quadratic steps (fast).
       If the root is outside the bracket the solver fails: NaN with reason.

    Example: F = K = 100, T = 1, r = 0, price 7.9656 -> sigma = 0.2000.
    """
    _check_type(option_type)
    if not all(np.isfinite([price, forward, strike, t, rate])):
        return math.nan, "non-finite input (price, forward, strike, time or rate is NaN)"
    if t <= 0:
        return math.nan, f"time to expiry {t} is not positive"
    if forward <= 0 or strike <= 0:
        return math.nan, "forward and strike must be positive"
    td = t if t_discount is None else t_discount
    disc = math.exp(-rate * td)
    if option_type == "C":
        lower, upper = disc * max(forward - strike, 0.0), disc * forward
    else:
        lower, upper = disc * max(strike - forward, 0.0), disc * strike
    if price < lower:
        return math.nan, f"price {price:.6g} is below intrinsic value {lower:.6g}"
    if price >= upper:
        return math.nan, f"price {price:.6g} is at or above the no-arbitrage bound {upper:.6g}"

    def f(sigma: float) -> float:
        return bs_price(option_type, forward, strike, t, rate, sigma, t_discount=td) - price

    lo_val, hi_val = f(IV_LOW), f(IV_HIGH)
    if lo_val * hi_val > 0:
        return math.nan, (
            f"solver failed: no root in [{IV_LOW}, {IV_HIGH}] "
            f"(price-error {lo_val:.3g} at low end, {hi_val:.3g} at high end)"
        )
    try:
        sigma = brentq(f, IV_LOW, IV_HIGH, xtol=1e-14, rtol=4 * np.finfo(float).eps, maxiter=200)
    except (RuntimeError, ValueError) as exc:  # pragma: no cover - brentq with a valid bracket converges
        return math.nan, f"solver failed: {exc}"
    return float(sigma), None


def implied_vol(
    price: float,
    option_type: str,
    forward: float,
    strike: float,
    t: float,
    rate: float,
    t_discount: float | None = None,
) -> float:
    """Implied volatility, or NaN (with the reason logged as a warning).

    See :func:`implied_vol_with_reason` for the derivation.
    """
    iv, reason = implied_vol_with_reason(price, option_type, forward, strike, t, rate, t_discount)
    if reason:
        log.warning("implied vol %s K=%s: %s", option_type, strike, reason)
    return iv


@dataclass
class ForwardResult:
    """Implied forward and the inputs it came from."""

    forward: float
    strikes: list[float] = field(default_factory=list)      # strikes used
    estimates: list[float] = field(default_factory=list)    # F estimate at each strike used
    reason: str | None = None                                # why NaN, if it is


def implied_forward(
    pairs: Iterable[tuple[float, float, float]],
    spot: float,
    rate: float,
    t: float,
    n_strikes: int = N_FORWARD_STRIKES,
) -> ForwardResult:
    """Forward price implied by put-call parity: median over the strikes nearest spot.

    ``pairs`` holds ``(strike, call_mid, put_mid)``; pairs with a missing mid
    are skipped (never filled).

    Derivation:

    1. Hold a call and sell a put with the same strike K and expiry. At expiry
       you get ``max(F_T-K,0) - max(K-F_T,0) = F_T - K`` whatever happens:
       exactly a forward contract bought at price K.
    2. A forward bought at K is worth ``e^{-rT}(F - K)`` today. Same payoff,
       same price (no arbitrage): ``C - P = e^{-rT}(F - K)``.
    3. Solve for F: ``F = K + e^{rT}(C - P)``.
    4. Each strike gives one estimate. Quotes are noisy, so take up to
       ``n_strikes`` (3) strikes nearest spot (the most liquid ones) and use
       the **median**, which ignores one bad quote.

    Because F is read from the market, it already includes expected
    dividends (a dividend lowers F, which shows up as puts priced above calls),
    so no dividend yield is needed anywhere.

    Example: K = 100, C = 5.20, P = 4.90, r = 4%, T = 10/365:
    ``e^{rT} = 1.0010965``, ``F = 100 + 1.0010965 * 0.30 = 100.3003``.
    """
    valid = [(float(k), float(c), float(p)) for k, c, p in pairs if np.isfinite(c) and np.isfinite(p)]
    if not valid:
        return ForwardResult(math.nan, reason="no strike has both a call and a put mid")
    valid.sort(key=lambda x: (abs(x[0] - spot), x[0]))
    used = valid[:n_strikes]
    growth = math.exp(rate * t)
    estimates = [k + growth * (c - p) for k, c, p in used]
    return ForwardResult(float(np.median(estimates)), [k for k, _, _ in used], estimates)
