"""Tests for emc.maths.time (trading-time and calendar-time year fractions)."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from emc.data.calendar import ET
from emc.maths.time import calendar_time_to_expiry, time_to_expiry, trading_time_to_expiry


def et(y, m, d, hh, mm=0):
    return dt.datetime(y, m, d, hh, mm, tzinfo=ET)


def test_across_a_weekend():
    # Fri 20 Nov 2026 15:00 ET -> expiry Mon 23 Nov.
    # Friday: 1h of a 6.5h session left = 0.153846; full sessions: Mon = 1.
    # T = 1.153846 / 252 = 0.0045788. Saturday and Sunday add nothing.
    t = time_to_expiry(et(2026, 11, 20, 15), dt.date(2026, 11, 23))
    assert t.session_fraction_left == pytest.approx(1 / 6.5)
    assert t.full_sessions == 1
    assert t.trading_days == pytest.approx(1 + 1 / 6.5)
    assert t.t_trading == pytest.approx((1 + 1 / 6.5) / 252)
    # Calendar: Fri 15:00 -> Mon 16:00 = 73 hours = 73/24 days; /365.
    assert t.calendar_days == pytest.approx(73 / 24)
    assert t.t_calendar == pytest.approx(73 / 24 / 365)
    assert round(t.t_trading, 7) == 0.0045788


def test_thanksgiving_and_early_close():
    # Wed 25 Nov 2026 15:00 ET -> expiry Fri 27 Nov (early close 13:00).
    # Thu 26 Nov is Thanksgiving: no session. Fri counts as one session.
    t = time_to_expiry(et(2026, 11, 25, 15), dt.date(2026, 11, 27))
    assert t.full_sessions == 1
    assert t.t_trading == pytest.approx((1 + 1 / 6.5) / 252)
    assert t.expiry_close_et == et(2026, 11, 27, 13)
    # Calendar: Wed 15:00 -> Fri 13:00 = 46 hours.
    assert t.calendar_days == pytest.approx(46 / 24)


def test_snapshot_during_early_close_session():
    # Fri 27 Nov 2026 12:00 ET: 1h left of a 3.5h session (09:30-13:00) = 0.285714.
    # Expiry Fri 4 Dec: full sessions Mon-Fri = 5. T = 5.285714/252.
    t = time_to_expiry(et(2026, 11, 27, 12), dt.date(2026, 12, 4))
    assert t.session_fraction_left == pytest.approx(1 / 3.5)
    assert t.full_sessions == 5
    assert t.t_trading == pytest.approx((5 + 1 / 3.5) / 252)
    assert t.calendar_days == pytest.approx(7 + 4 / 24)


def test_before_open_whole_session_left_and_after_close_none():
    t = time_to_expiry(et(2026, 11, 23, 8), dt.date(2026, 11, 23))
    assert t.session_fraction_left == 1.0 and t.full_sessions == 0
    assert t.t_trading == pytest.approx(1 / 252)
    t = time_to_expiry(et(2026, 11, 23, 17), dt.date(2026, 11, 24))
    assert t.session_fraction_left == 0.0 and t.full_sessions == 1


def test_weekend_snapshot_has_no_current_session():
    t = time_to_expiry(et(2026, 11, 21, 11), dt.date(2026, 11, 24))
    assert t.session_fraction_left == 0.0
    assert t.full_sessions == 2  # Mon, Tue


def test_accepts_utc_pandas_timestamp():
    ts = pd.Timestamp("2026-11-20 20:00", tz="UTC")  # = 15:00 ET (EST, UTC-5)
    assert trading_time_to_expiry(ts, dt.date(2026, 11, 23)) == pytest.approx((1 + 1 / 6.5) / 252)
    assert calendar_time_to_expiry(ts, dt.date(2026, 11, 23)) == pytest.approx(73 / 24 / 365)


def test_expiry_on_holiday_uses_previous_session(caplog):
    t = time_to_expiry(et(2026, 11, 24, 15), dt.date(2026, 11, 26))  # Thanksgiving
    assert t.expiry_close_et == et(2026, 11, 25, 16)
    assert t.full_sessions == 1
    assert "not a trading day" in caplog.text


def test_expired_option_raises():
    with pytest.raises(ValueError):
        time_to_expiry(et(2026, 11, 23, 16, 30), dt.date(2026, 11, 23))


def test_naive_timestamp_rejected():
    with pytest.raises(ValueError):
        time_to_expiry(dt.datetime(2026, 11, 23, 12), dt.date(2026, 11, 24))
