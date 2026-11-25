"""Time to expiry, in trading time (main convention) and calendar time.

Why trading time
----------------
Volatility is quoted per year, and an option's total variance is
``sigma^2 * T``. Prices only move while news arrives and the market trades:
a weekend adds almost no variance (Monday's open is not three days' worth of
movement away from Friday's close). If we measured ``T`` in calendar days, a
Friday-to-Monday option would get 3 days of variance for 1 day of trading,
and the volatility we back out would be *spread thin* over days when the
market is shut, i.e. understated. Counting trading sessions (252 a year)
puts all the variance where it can actually happen. This matters a lot for
the short (2-10 day) expiries around earnings.

Calendar time (ACT/365) is still computed: it is the right clock for
*interest* (money earns interest every day) and lets the done-check show how
much the two conventions differ.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass

import pandas as pd

from emc.data.calendar import ET, is_trading_day, previous_trading_day, session_close

log = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252
CALENDAR_DAYS_PER_YEAR = 365
SESSION_OPEN = dt.time(9, 30)


@dataclass(frozen=True)
class TimeToExpiry:
    """Both clocks for one (snapshot, expiry) pair, with the pieces they are built from."""

    snapshot_et: dt.datetime
    expiry: dt.date
    expiry_close_et: dt.datetime
    session_fraction_left: float   # share of the snapshot day's session still to trade
    full_sessions: int             # whole sessions after the snapshot day, up to and including expiry
    trading_days: float            # session_fraction_left + full_sessions
    t_trading: float               # trading_days / 252
    calendar_days: float           # (expiry close - snapshot) in days
    t_calendar: float              # calendar_days / 365


def _to_et(ts: dt.datetime | pd.Timestamp) -> dt.datetime:
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        raise ValueError("snapshot timestamp must be timezone-aware (UTC)")
    return ts.tz_convert(ET).to_pydatetime()


def _expiry_close(expiry: dt.date) -> dt.datetime:
    """Close of the expiry session (16:00 ET, 13:00 on early-close days).

    If ``expiry`` is not a trading day (an exchange holiday moved the expiry),
    the last trading day before it is used and a warning is logged.
    """
    d = expiry
    if not is_trading_day(d):
        d = previous_trading_day(d)
        log.warning("expiry %s is not a trading day; using the close of %s", expiry, d)
    close = session_close(d)
    assert close is not None
    return close


def session_fraction_left(snapshot_et: dt.datetime) -> float:
    """Share of the snapshot day's regular session (09:30 to close) still to trade.

    1.0 before the open, 0.0 after the close or on a closed day, otherwise
    ``(close - now) / (close - open)``. Example: 15:00 on a normal day is
    1h / 6.5h = 0.1538; 12:00 on a 13:00 early-close day is 1h / 3.5h = 0.2857.
    """
    d = snapshot_et.date()
    close = session_close(d)
    if close is None:
        return 0.0
    open_ = dt.datetime.combine(d, SESSION_OPEN, tzinfo=ET)
    if snapshot_et <= open_:
        return 1.0
    if snapshot_et >= close:
        return 0.0
    return (close - snapshot_et) / (close - open_)


def time_to_expiry(snapshot_ts: dt.datetime | pd.Timestamp, expiry: dt.date) -> TimeToExpiry:
    """Trading time and calendar time from ``snapshot_ts`` to the expiry close.

    **Trading time** (main convention):

        T = (fraction of the current session left + full sessions up to and including expiry) / 252

    Step by step:

    1. Convert the snapshot to US/Eastern. On a trading day, the share of the
       session still to trade is ``(close - now) / (close - 09:30)``.
    2. Count every trading session strictly after the snapshot day up to and
       including the expiry day (weekends and holidays are skipped by the
       NYSE calendar). Each session counts as one day, early-close days
       included (see DECISIONS.md).
    3. Divide by 252 trading days a year so ``sigma`` stays an annual number.

    **Calendar time** (ACT/365): ``(expiry close - snapshot) / 365 days``.
    Expiry is at 16:00 ET, or 13:00 on an early-close day.

    Example: Friday 20 Nov 2026 15:00 ET to expiry Monday 23 Nov:
    trading = (1/6.5 + 1) / 252 = 0.0045788 (the weekend adds nothing);
    calendar = 73 h / 24 / 365 = 0.0083333, almost twice as long.

    Raises:
        ValueError: naive timestamp, or the expiry close is not after the snapshot.
    """
    snap = _to_et(snapshot_ts)
    close = _expiry_close(expiry)
    if close <= snap:
        raise ValueError(f"expiry {expiry} (close {close:%Y-%m-%d %H:%M} ET) is not after the snapshot {snap:%Y-%m-%d %H:%M} ET")
    frac = session_fraction_left(snap)
    full = 0
    d = snap.date() + dt.timedelta(days=1)
    while d <= close.date():
        if is_trading_day(d):
            full += 1
        d += dt.timedelta(days=1)
    days = frac + full
    cal_days = (close - snap).total_seconds() / 86400.0
    return TimeToExpiry(
        snapshot_et=snap,
        expiry=expiry,
        expiry_close_et=close,
        session_fraction_left=frac,
        full_sessions=full,
        trading_days=days,
        t_trading=days / TRADING_DAYS_PER_YEAR,
        calendar_days=cal_days,
        t_calendar=cal_days / CALENDAR_DAYS_PER_YEAR,
    )


def trading_time_to_expiry(snapshot_ts: dt.datetime | pd.Timestamp, expiry: dt.date) -> float:
    """Year fraction in trading time (/252). See :func:`time_to_expiry`."""
    return time_to_expiry(snapshot_ts, expiry).t_trading


def calendar_time_to_expiry(snapshot_ts: dt.datetime | pd.Timestamp, expiry: dt.date) -> float:
    """Year fraction in calendar time (ACT/365). See :func:`time_to_expiry`."""
    return time_to_expiry(snapshot_ts, expiry).t_calendar
