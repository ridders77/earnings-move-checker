"""Returns on an at-the-money straddle held over an earnings announcement.

A straddle = one call + one put, same strike K, same expiry. Its payoff at
expiry is ``|S_T - K|``: it gains from a big move either way. Buying one before
earnings is a bet that the stock moves more than the market priced in; selling
one is the opposite bet.

Trade (one per event)
---------------------
* **Entry**: the straddle the implied-move maths already picked (first expiry
  alive after the news, strike nearest the forward), at the close before the
  news (or ``k`` trading days earlier, see the study).
* **Exit**: at the first close after the news (the reaction session), using
  that day's quotes for the *same* call and put. If the option has already
  reached its expiry by then, it is worth its intrinsic value
  ``max(S - K, 0)`` / ``max(K - S, 0)`` at that close.
* **Hold to expiry** (second version): no exit quotes needed; the payoff is
  ``|S_T - K|`` at the expiry close.

Returns are per unit of premium (``0.10`` = +10% of what was paid or received).

Pricing (the cost assumption)
-----------------------------
``mid``: trade at mid-prices, no costs. What most papers report.

``cross``: pay the full bid-ask spread, the honest cost for a small trader:

* long:  buy at the asks, sell at the bids
  ``r = (C_bid' + P_bid') / (C_ask + P_ask) - 1``
* short: sell at the bids, buy back at the asks
  ``r = 1 - (C_ask' + P_ask') / (C_bid + P_bid)``

(primes mark exit prices). Short returns are per unit of premium *received*;
a real short straddle also needs margin, so this is not a return on capital.

Worked example (also a test): entry call 2.00/2.10, put 1.90/2.00 (mid 4.00);
exit call 3.00/3.20, put 0.50/0.60 (mid 3.65).

* long mid:   3.65 / 4.00 - 1 = -8.75%
* long cross: (3.00 + 0.50) / (2.10 + 2.00) - 1 = 3.50 / 4.10 - 1 = -14.63%
* short mid:  +8.75%
* short cross: 1 - (3.20 + 0.60) / (2.00 + 1.90) = 1 - 3.80 / 3.90 = +2.56%

The spread turns a 8.75% gain for the short into 2.56%, and makes the long's
loss much worse: that gap is what the study's "after costs" question is about.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StraddleQuote:
    """Bid and ask of the call and the put at one strike and expiry."""

    call_bid: float
    call_ask: float
    put_bid: float
    put_ask: float

    @property
    def bid(self) -> float:
        return self.call_bid + self.put_bid

    @property
    def ask(self) -> float:
        return self.call_ask + self.put_ask

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0


def entry_problem(q: StraddleQuote) -> str | None:
    """Reason the entry quotes cannot be traded, or None.

    Every leg needs a bid > 0 and ask >= bid (same rule as the implied move).
    """
    for name, b, a in (("call", q.call_bid, q.call_ask), ("put", q.put_bid, q.put_ask)):
        if not (np.isfinite(b) and np.isfinite(a)):
            return f"entry {name}: missing bid or ask"
        if b <= 0:
            return f"entry {name}: bid <= 0"
        if a < b:
            return f"entry {name}: ask < bid"
    return None


def exit_problem(q: StraddleQuote) -> str | None:
    """Reason the exit quotes cannot be traded, or None.

    At exit a bid of 0 is a real price (the leg is worthless and you get
    nothing for it), so only missing or crossed quotes are refused.
    """
    for name, b, a in (("call", q.call_bid, q.call_ask), ("put", q.put_bid, q.put_ask)):
        if not (np.isfinite(b) and np.isfinite(a)):
            return f"exit {name}: missing bid or ask"
        if b < 0 or a < b:
            return f"exit {name}: invalid quote (bid {b:g}, ask {a:g})"
    return None


def straddle_return(entry: StraddleQuote, exit_: StraddleQuote, side: str, pricing: str) -> float:
    """Return per unit of premium for a straddle bought or sold at ``entry`` and closed at ``exit_``.

    ``side`` is "long" or "short"; ``pricing`` is "mid" or "cross" (formulas in
    the module docstring). Returns NaN if either set of quotes is unusable.
    """
    _check(side, pricing)
    if entry_problem(entry) or exit_problem(exit_):
        return math.nan
    if pricing == "mid":
        long_r = exit_.mid / entry.mid - 1.0
        return long_r if side == "long" else -long_r
    if side == "long":
        return exit_.bid / entry.ask - 1.0
    return 1.0 - exit_.ask / entry.bid


def intrinsic_straddle(spot: float, strike: float) -> float:
    """Value of a straddle at expiry: ``max(S-K,0) + max(K-S,0) = |S - K|``."""
    return abs(spot - strike)


def hold_to_expiry_return(entry: StraddleQuote, strike: float, spot_at_expiry: float, side: str, pricing: str) -> float:
    """Return per unit of premium when the straddle is held to expiry.

    long mid:  ``|S_T - K| / mid - 1``;   long cross:  ``|S_T - K| / ask - 1``;
    short mid: ``1 - |S_T - K| / mid``;   short cross: ``1 - |S_T - K| / bid``.

    No exit spread (the options settle at intrinsic value). Interest on the
    premium over the few days is ignored (a few basis points).

    Example: entry 2.00/2.10 and 1.90/2.00, K = 100, S_T = 106 -> payoff 6;
    long cross = 6 / 4.10 - 1 = +46.3%; short cross = 1 - 6 / 3.90 = -53.8%.
    """
    _check(side, pricing)
    if entry_problem(entry) or not np.isfinite(spot_at_expiry) or not np.isfinite(strike):
        return math.nan
    payoff = intrinsic_straddle(spot_at_expiry, strike)
    if side == "long":
        return payoff / (entry.mid if pricing == "mid" else entry.ask) - 1.0
    return 1.0 - payoff / (entry.mid if pricing == "mid" else entry.bid)


def _check(side: str, pricing: str) -> None:
    if side not in ("long", "short"):
        raise ValueError(f"side must be 'long' or 'short', got {side!r}")
    if pricing not in ("mid", "cross"):
        raise ValueError(f"pricing must be 'mid' or 'cross', got {pricing!r}")
