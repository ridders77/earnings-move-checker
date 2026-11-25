"""Realised earnings move: how much the stock actually moved over the announcement.

Window (the two closes that bracket the news)
---------------------------------------------
* BMO on day D (news before the open): close on the trading day before D ->
  close on D.
* AMC on day D (news after the close): close on D -> close on the next
  trading day. An AMC on a Friday therefore uses Monday's close; an AMC
  the day before a holiday skips the holiday.
* UNKNOWN timing: the window is undefined, so refuse.

Trading days come from the NYSE calendar (``emc.data.calendar``). Closes are
Yahoo's split-adjusted closes, so a split never looks like a move.

Dividends: if a dividend goes ex inside the window (after the first close, on
or before the second), the second close has dropped by the dividend for a
reason that is not news. Adding it back gives the **total-return** move:

    simple return = (close1 + dividend) / close0 - 1
"""

from __future__ import annotations

import datetime as dt
import logging
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from emc.data.calendar import is_trading_day, next_trading_day, previous_trading_day
from emc.maths.implied_move import SQRT_2_OVER_PI, EarningsEvent

log = logging.getLogger(__name__)

# P(|Z| > sqrt(2/pi)) for Z ~ N(0,1): the share of events that should beat a
# correctly priced implied move if moves were normal. = 0.4249.
EXCEEDANCE_PROBABILITY_NORMAL: float = float(2.0 * norm.sf(SQRT_2_OVER_PI))


@dataclass
class RealisedMoveResult:
    """Realised move for one event with the closes it came from."""

    ticker: str
    announce_date: dt.date
    timing: str
    status: str = "refused"            # "ok" or "refused"
    refusal_reason: str | None = None
    date_status: str = "confirmed"     # "confirmed" or "unconfirmed"
    source: str | None = None          # source of the price table
    snapshot_ts: pd.Timestamp | None = None   # when the prices were downloaded
    date0: dt.date | None = None
    close0: float = math.nan
    date1: dt.date | None = None
    close1: float = math.nan
    dividend: float = 0.0              # dividends going ex in (date0, date1], added back
    dividend_adjusted: bool = False
    simple_return: float = math.nan    # signed
    log_return: float = math.nan       # signed
    abs_return: float = math.nan       # |simple_return|

    def refuse(self, reason: str) -> RealisedMoveResult:
        self.status, self.refusal_reason = "refused", reason
        log.info("%s %s realised move refused: %s", self.ticker, self.announce_date, reason)
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def realised_window(announce_date: dt.date, timing: str) -> tuple[dt.date, dt.date] | None:
    """(date of the close before the news, date of the first close after it), or None if UNKNOWN.

    BMO on D: (previous trading day, D). AMC on D: (D, next trading day).
    If D itself is not a trading day, BMO reacts on the next session and AMC
    is measured from the last session before D.

    Examples: BMO Mon 23 Nov 2026 -> (Fri 20 Nov, Mon 23 Nov);
    AMC Wed 25 Nov 2026 -> (Wed 25 Nov, Fri 27 Nov), skipping Thanksgiving.
    """
    if timing == "BMO":
        d1 = announce_date if is_trading_day(announce_date) else next_trading_day(announce_date)
        return previous_trading_day(d1), d1
    if timing == "AMC":
        d0 = announce_date if is_trading_day(announce_date) else previous_trading_day(announce_date)
        return d0, next_trading_day(announce_date)
    return None


def realised_move(event: Any, prices: pd.DataFrame, *, allow_unconfirmed: bool = False) -> RealisedMoveResult:
    """Signed simple, signed log and absolute return over the announcement window.

    Steps:

    1. Find the window (see :func:`realised_window`) from the NYSE calendar.
    2. Read the split-adjusted closes ``c0`` (before) and ``c1`` (after). If
       either is missing, refuse: a missing close is never filled.
    3. Add back any dividend ``div`` going ex after ``date0`` and on or before
       ``date1`` (the ex-date is the day the price drops by the dividend).
    4. ``simple = (c1 + div) / c0 - 1``; ``log = ln((c1 + div) / c0)``;
       ``abs = |simple|``. The simple return is what a holder earned; the log
       return is the one that adds up over time and matches the lognormal
       model behind the implied vol.

    Examples: BMO, 200 -> 210: simple = +5.00%, log = ln(1.05) = +4.88%.
    With a dividend: 100 -> 101 plus 0.50 ex in the window: (101.5/100) - 1 = +1.50%.

    Refuses if the timing is UNKNOWN, a close is missing, or the event is
    unconfirmed (unless ``allow_unconfirmed``; then ``date_status="unconfirmed"``).
    """
    ev = EarningsEvent.coerce(event)
    res = RealisedMoveResult(ev.ticker, ev.announce_date, ev.timing,
                             date_status="confirmed" if ev.confirmed else "unconfirmed")
    if not ev.confirmed and not allow_unconfirmed:
        return res.refuse("earnings date unconfirmed (no SEC 8-K); pass allow_unconfirmed=True to override")
    win = realised_window(ev.announce_date, ev.timing)
    if win is None:
        return res.refuse(f"timing {ev.timing}: window undefined")
    res.date0, res.date1 = win
    p = prices[prices["ticker"] == ev.ticker]
    if not p.empty:
        res.source = ",".join(sorted(set(p["source"])))
        res.snapshot_ts = pd.to_datetime(p["snapshot_ts"], utc=True).max()
    dates = np.array(p["date"].tolist(), dtype=object)
    row0, row1 = p[dates == res.date0], p[dates == res.date1]
    res.close0 = float(row0["close"].iloc[0]) if len(row0) else math.nan
    res.close1 = float(row1["close"].iloc[0]) if len(row1) else math.nan
    missing = [str(d) for d, c in ((res.date0, res.close0), (res.date1, res.close1)) if not np.isfinite(c)]
    if missing:
        return res.refuse(f"close missing on {', '.join(missing)}")
    in_window = p[(dates > res.date0) & (dates <= res.date1)]
    res.dividend = float(in_window["dividend"].sum())
    res.dividend_adjusted = res.dividend > 0
    gross = (res.close1 + res.dividend) / res.close0
    res.simple_return = gross - 1.0
    res.log_return = math.log(gross)
    res.abs_return = abs(res.simple_return)
    res.status = "ok"
    return res


@dataclass(frozen=True)
class MoveComparison:
    """Realised vs implied: ``move_ratio = |realised| / implied``; ``exceeded = ratio > 1``."""

    realised: float
    implied: float
    move_ratio: float
    exceeded: bool | None


def compare_moves(realised_return: float, implied_expected_abs_move: float) -> MoveComparison:
    """Compare a realised return with the implied expected absolute move.

    ``move_ratio = |realised| / implied``; ``exceeded = move_ratio > 1``.

    Benchmark: if earnings moves were normal, ``X ~ N(0, sigma^2)``, and the
    options priced them correctly, the implied move would be the expected
    absolute move ``E|X| = sigma * sqrt(2/pi)``. Then

        P(|X| > implied) = P(|Z| > sqrt(2/pi)) = P(|Z| > 0.798) = 2 (1 - N(0.798)) = 0.425,

    so about **42%** of events should exceed the implied move, not 50%: the
    *average* absolute move is above the *median* absolute move (0.674 sigma),
    because a few big moves pull the average up. A long-run exceedance rate
    well below 42% suggests options are rich; well above, cheap (or that real
    moves have fatter tails than the normal).

    Example: realised -6%, implied 5% -> ratio 1.2, exceeded.
    Missing or non-positive implied move -> ratio NaN, exceeded None.
    """
    if not (np.isfinite(realised_return) and np.isfinite(implied_expected_abs_move)) or implied_expected_abs_move <= 0:
        return MoveComparison(realised_return, implied_expected_abs_move, math.nan, None)
    ratio = abs(realised_return) / implied_expected_abs_move
    return MoveComparison(realised_return, implied_expected_abs_move, ratio, bool(ratio > 1.0))
