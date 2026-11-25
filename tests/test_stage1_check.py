"""Offline tests for the done-check's announcement window and volume ratio."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from scripts.stage1_check import volume_ratio, window

D = dt.date


def prices() -> pd.DataFrame:
    # Wed 25 Nov 2026, (Thanksgiving closed), Fri 27, Mon 30.
    return pd.DataFrame({
        "date": [D(2026, 11, 24), D(2026, 11, 25), D(2026, 11, 27), D(2026, 11, 30)],
        "close": [100.0, 101.0, 102.0, 103.0],
        "volume": [10.0, 10.0, 30.0, 10.0],
    })


def test_bmo_window_is_previous_close_to_same_day_close():
    b, a = window(prices(), D(2026, 11, 27), "BMO")
    assert (b["date"], a["date"]) == (D(2026, 11, 25), D(2026, 11, 27))


def test_amc_window_skips_holiday():
    b, a = window(prices(), D(2026, 11, 25), "AMC")
    assert (b["date"], a["date"]) == (D(2026, 11, 25), D(2026, 11, 27))


def test_unknown_timing_has_no_window():
    assert window(prices(), D(2026, 11, 25), "UNKNOWN") == (None, None)


def test_volume_ratio_needs_enough_history():
    # Only 2 sessions before 25 Nov < 10 required -> NaN, not a made-up number.
    assert np.isnan(volume_ratio(prices(), D(2026, 11, 27), D(2026, 11, 25)))
