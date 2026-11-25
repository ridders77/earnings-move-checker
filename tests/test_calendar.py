"""Tests for the NYSE calendar, checked against published NYSE holiday lists."""

from __future__ import annotations

import datetime as dt

import pytest

from emc.data.calendar import (
    easter_sunday,
    is_early_close,
    is_trading_day,
    last_completed_session,
    next_trading_day,
    nyse_holidays,
    previous_trading_day,
    session_close,
)

D = dt.date


@pytest.mark.parametrize(
    "year, easter",
    [(2024, D(2024, 3, 31)), (2025, D(2025, 4, 20)), (2026, D(2026, 4, 5)), (2019, D(2019, 4, 21))],
)
def test_easter(year, easter):
    assert easter_sunday(year) == easter


def test_nyse_holidays_2026_match_published_list():
    # NYSE 2026 schedule. 4 Jul is a Saturday -> observed Fri 3 Jul.
    expected = {
        D(2026, 1, 1), D(2026, 1, 19), D(2026, 2, 16), D(2026, 4, 3), D(2026, 5, 25),
        D(2026, 6, 19), D(2026, 7, 3), D(2026, 9, 7), D(2026, 11, 26), D(2026, 12, 25),
    }
    assert nyse_holidays(2026) == expected


def test_nyse_holidays_2025_include_carter_mourning_day():
    h = nyse_holidays(2025)
    assert D(2025, 1, 9) in h
    assert len(h) == 11


def test_new_year_on_saturday_does_not_close_friday():
    # 1 Jan 2022 was a Saturday: NYSE stayed open on Fri 31 Dec 2021.
    assert is_trading_day(D(2021, 12, 31))
    assert D(2022, 1, 1) not in nyse_holidays(2022)


def test_sunday_holiday_observed_monday():
    # Juneteenth 2022 was a Sunday -> Monday 20 June closed.
    assert not is_trading_day(D(2022, 6, 20))


def test_juneteenth_only_from_2022():
    assert is_trading_day(D(2021, 6, 18))  # Friday, before the holiday existed


@pytest.mark.parametrize(
    "d, early",
    [(D(2026, 11, 27), True), (D(2026, 12, 24), True), (D(2025, 7, 3), True),
     (D(2026, 7, 2), False), (D(2026, 11, 25), False), (D(2026, 11, 26), False)],
)
def test_early_close(d, early):
    assert is_early_close(d) is early


def test_session_close_handles_dst():
    # Summer: 16:00 EDT = 20:00 UTC. Winter: 16:00 EST = 21:00 UTC.
    assert session_close(D(2026, 7, 15)).astimezone(dt.UTC).hour == 20
    assert session_close(D(2026, 11, 25)).astimezone(dt.UTC).hour == 21
    assert session_close(D(2026, 11, 27)).hour == 13
    assert session_close(D(2026, 11, 26)) is None


def test_next_and_previous_trading_day():
    # Wed 25 Nov 2026 -> Thanksgiving Thu 26 closed -> Fri 27.
    assert next_trading_day(D(2026, 11, 25)) == D(2026, 11, 27)
    # Mon 30 Nov -> back over the weekend -> Fri 27.
    assert previous_trading_day(D(2026, 11, 30)) == D(2026, 11, 27)
    # Tue 7 Apr 2026 back over Easter Monday (open) -> Mon 6; Mon 6 -> Thu 2 (Good Friday 3 closed).
    assert previous_trading_day(D(2026, 4, 6)) == D(2026, 4, 2)


def test_last_completed_session():
    utc = dt.UTC
    # 25 Nov 2026 17:00 UTC = 12:00 ET: session still open -> previous day.
    assert last_completed_session(dt.datetime(2026, 11, 25, 17, 0, tzinfo=utc)) == D(2026, 11, 24)
    # 23:30 UTC = 18:30 ET, after close + 2h -> today.
    assert last_completed_session(dt.datetime(2026, 11, 25, 23, 30, tzinfo=utc)) == D(2026, 11, 25)
    # Thanksgiving: last completed is Wed.
    assert last_completed_session(dt.datetime(2026, 11, 26, 23, 0, tzinfo=utc)) == D(2026, 11, 25)
