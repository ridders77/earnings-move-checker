"""US equity market calendar (NYSE rules), with no external dependency.

Used to decide whether a date is a trading day, when the session closes, and
which trading day comes before/after a date. All times are US/Eastern; Python's
``zoneinfo`` handles daylight saving, so "16:00 ET" is 21:00 UTC in winter and
20:00 UTC in summer.

Rules implemented (NYSE Rule 7.2 and the published holiday schedules):

* Weekends are closed.
* Full holidays: New Year's Day, Martin Luther King Jr. Day (3rd Mon Jan),
  Washington's Birthday (3rd Mon Feb), Good Friday, Memorial Day (last Mon May),
  Juneteenth (19 Jun, from 2022), Independence Day (4 Jul), Labor Day
  (1st Mon Sep), Thanksgiving (4th Thu Nov), Christmas (25 Dec).
* Observance: a holiday on Saturday is observed on the Friday before, a holiday
  on Sunday on the Monday after. Exception: when 1 Jan is a Saturday, the
  Friday before (31 Dec) stays open.
* Early (13:00) closes: the day after Thanksgiving, 24 Dec and 3 Jul when they
  are trading days (3 Jul only if 4 Jul is a weekday).
* Unscheduled closures listed in ``_SPECIAL_CLOSURES`` (hurricane, days of
  mourning). Extend the list if a new one happens.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
REGULAR_CLOSE = dt.time(16, 0)
EARLY_CLOSE = dt.time(13, 0)

_SPECIAL_CLOSURES: frozenset[dt.date] = frozenset(
    {
        dt.date(2012, 10, 29),  # Hurricane Sandy
        dt.date(2012, 10, 30),  # Hurricane Sandy
        dt.date(2018, 12, 5),   # National day of mourning, George H. W. Bush
        dt.date(2025, 1, 9),    # National day of mourning, Jimmy Carter
    }
)


def easter_sunday(year: int) -> dt.date:
    """Gregorian Easter Sunday (Anonymous Gregorian / Meeus-Jones-Butcher algorithm).

    Easter is the first Sunday after the first ecclesiastical full moon on or
    after 21 March. The integer steps below compute that date exactly for any
    Gregorian year:

    * ``a = year mod 19`` is the year's place in the 19-year Metonic (moon) cycle.
    * ``b, c`` split the year into century and year-in-century; ``d, e, f, g``
      are the century corrections for leap years and the lunar orbit.
    * ``h`` is the number of days from 21 March to the full moon (mod 30).
    * ``l`` is the number of days from that full moon to the next Sunday.
    * ``m`` corrects a few edge cases so the full moon is never 30 days out.
    * The month and day then follow from ``h + l - 7m + 114``.

    Example: 2026 gives 5 April (so Good Friday 2026 is 3 April).
    """
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return dt.date(year, month, day + 1)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-th given weekday (Mon=0) of a month; n=-1 means the last one."""
    if n > 0:
        first = dt.date(year, month, 1)
        offset = (weekday - first.weekday()) % 7
        return first + dt.timedelta(days=offset + 7 * (n - 1))
    nxt = dt.date(year + (month // 12), month % 12 + 1, 1)
    last = nxt - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


def _observed(d: dt.date) -> dt.date:
    """Saturday holidays move to Friday, Sunday holidays to Monday."""
    if d.weekday() == 5:
        return d - dt.timedelta(days=1)
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


@lru_cache(maxsize=None)
def nyse_holidays(year: int) -> frozenset[dt.date]:
    """Full-day NYSE closures falling in ``year`` (excluding weekends)."""
    days: set[dt.date] = set()

    # New Year's Day: Sunday -> Monday 2 Jan. Saturday -> no weekday holiday
    # (NYSE does not close on Friday 31 Dec).
    ny = dt.date(year, 1, 1)
    if ny.weekday() == 6:
        days.add(ny + dt.timedelta(days=1))
    elif ny.weekday() < 5:
        days.add(ny)

    days.add(_nth_weekday(year, 1, 0, 3))   # MLK Day
    days.add(_nth_weekday(year, 2, 0, 3))   # Washington's Birthday
    days.add(easter_sunday(year) - dt.timedelta(days=2))  # Good Friday
    days.add(_nth_weekday(year, 5, 0, -1))  # Memorial Day
    if year >= 2022:
        days.add(_observed(dt.date(year, 6, 19)))  # Juneteenth
    days.add(_observed(dt.date(year, 7, 4)))       # Independence Day
    days.add(_nth_weekday(year, 9, 0, 1))   # Labor Day
    days.add(_nth_weekday(year, 11, 3, 4))  # Thanksgiving
    days.add(_observed(dt.date(year, 12, 25)))     # Christmas

    days |= {d for d in _SPECIAL_CLOSURES if d.year == year}
    return frozenset(d for d in days if d.year == year)


def is_trading_day(d: dt.date) -> bool:
    """True if NYSE holds a regular session on ``d``."""
    return d.weekday() < 5 and d not in nyse_holidays(d.year)


def is_early_close(d: dt.date) -> bool:
    """True if ``d`` is a trading day that closes at 13:00 ET."""
    if not is_trading_day(d):
        return False
    thanksgiving = _nth_weekday(d.year, 11, 3, 4)
    if d == thanksgiving + dt.timedelta(days=1):
        return True
    if d.month == 12 and d.day == 24:
        return True
    if d.month == 7 and d.day == 3 and dt.date(d.year, 7, 4).weekday() < 5:
        return True
    return False


def session_close(d: dt.date) -> dt.datetime | None:
    """Tz-aware ET datetime of the session close on ``d``, or None if closed."""
    if not is_trading_day(d):
        return None
    return dt.datetime.combine(d, EARLY_CLOSE if is_early_close(d) else REGULAR_CLOSE, tzinfo=ET)


def next_trading_day(d: dt.date) -> dt.date:
    """First trading day strictly after ``d``."""
    d += dt.timedelta(days=1)
    while not is_trading_day(d):
        d += dt.timedelta(days=1)
    return d


def previous_trading_day(d: dt.date) -> dt.date:
    """Last trading day strictly before ``d``."""
    d -= dt.timedelta(days=1)
    while not is_trading_day(d):
        d -= dt.timedelta(days=1)
    return d


def last_completed_session(now_utc: dt.datetime, settle: dt.timedelta = dt.timedelta(hours=2)) -> dt.date:
    """Most recent trading day whose close (+ ``settle``) is at or before ``now_utc``.

    ``settle`` gives the data vendor time to publish the official closing
    price (closing auction prints and corrections arrive after 16:00).
    """
    now_et = now_utc.astimezone(ET)
    d = now_et.date()
    close = session_close(d)
    if close is not None and now_et >= close + settle:
        return d
    return previous_trading_day(d)
