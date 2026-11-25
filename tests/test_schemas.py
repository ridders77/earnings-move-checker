"""Tests for the standard tables and their validators."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from emc.data.schemas import (
    EARNINGS_EVENTS_COLUMNS,
    OPTION_QUOTES_COLUMNS,
    SchemaError,
    empty_earnings_events,
    empty_option_quotes,
    validate_earnings_events,
    validate_option_quotes,
)


def make_quotes() -> pd.DataFrame:
    """Two hand-written valid quote rows (one with missing bid/ask/volume)."""
    return pd.DataFrame(
        {
            "source": ["test", "test"],
            "snapshot_ts": pd.to_datetime(["2026-11-25 20:30", "2026-11-25 20:30"], utc=True),
            "ticker": ["AAPL", "AAPL"],
            "expiry": [dt.date(2026, 12, 18), dt.date(2026, 12, 18)],
            "strike": [250.0, 250.0],
            "option_type": ["C", "P"],
            "bid": [5.10, np.nan],
            "ask": [5.30, np.nan],
            "last": [5.20, 4.00],
            "volume": [120.0, np.nan],
            "open_interest": [3000.0, 1500.0],
            "implied_vol": [0.31, np.nan],
            "underlying_price": [248.5, 248.5],
        }
    )


def make_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": ["AAPL", "MSFT"],
            "announce_date": [dt.date(2027, 1, 28), dt.date(2027, 1, 27)],
            "timing": ["AMC", "UNKNOWN"],
            "source": ["test", "test"],
            "confirmed": [False, True],
        }
    )


# ---- option quotes -------------------------------------------------------


def test_valid_quotes_pass_and_missing_values_stay_missing():
    df = make_quotes()
    out = validate_option_quotes(df)
    assert out is df
    assert np.isnan(out.loc[1, "bid"])  # not zero-filled


def test_column_order_constant_matches_spec():
    assert list(make_quotes().columns) == OPTION_QUOTES_COLUMNS
    assert list(make_events().columns) == EARNINGS_EVENTS_COLUMNS


def test_empty_tables_are_valid():
    validate_option_quotes(empty_option_quotes())
    validate_earnings_events(empty_earnings_events())


def test_bid_above_ask_fails():
    df = make_quotes()
    df.loc[0, "bid"] = 5.40  # ask is 5.30
    with pytest.raises(SchemaError, match="bid > ask on 1 row"):
        validate_option_quotes(df)


def test_bid_equal_ask_passes():
    df = make_quotes()
    df.loc[0, "bid"] = 5.30
    validate_option_quotes(df)


@pytest.mark.parametrize("col", ["bid", "ask", "last", "strike", "underlying_price", "implied_vol"])
def test_negative_price_fails(col):
    df = make_quotes()
    df.loc[0, col] = -0.01
    if col == "bid":
        df.loc[0, "ask"] = 0.0
    with pytest.raises(SchemaError, match=f"'{col}' has 1 negative"):
        validate_option_quotes(df)


def test_naive_timestamp_fails():
    df = make_quotes()
    df["snapshot_ts"] = df["snapshot_ts"].dt.tz_localize(None)
    with pytest.raises(SchemaError, match="tz-aware UTC"):
        validate_option_quotes(df)


def test_non_utc_timestamp_fails():
    df = make_quotes()
    df["snapshot_ts"] = df["snapshot_ts"].dt.tz_convert("America/New_York")
    with pytest.raises(SchemaError, match="must be in UTC"):
        validate_option_quotes(df)


def test_missing_and_extra_columns_fail():
    df = make_quotes().drop(columns=["ask"]).assign(foo=1)
    with pytest.raises(SchemaError) as exc:
        validate_option_quotes(df)
    msg = str(exc.value)
    assert "missing column(s): ['ask']" in msg
    assert "unexpected column(s): ['foo']" in msg


def test_bad_option_type_fails():
    df = make_quotes()
    df.loc[0, "option_type"] = "CALL"
    with pytest.raises(SchemaError, match="option_type"):
        validate_option_quotes(df)


def test_wrong_type_strike_fails():
    df = make_quotes()
    df["strike"] = ["250", "250"]
    with pytest.raises(SchemaError, match="'strike' must be float"):
        validate_option_quotes(df)


def test_expiry_as_datetime_fails():
    df = make_quotes()
    df["expiry"] = [dt.datetime(2026, 12, 18), dt.datetime(2026, 12, 18)]
    with pytest.raises(SchemaError, match="'expiry' must hold datetime.date"):
        validate_option_quotes(df)


def test_missing_required_value_fails():
    df = make_quotes()
    df.loc[0, "underlying_price"] = np.nan
    with pytest.raises(SchemaError, match="'underlying_price' has 1 missing"):
        validate_option_quotes(df)


def test_fractional_volume_fails():
    df = make_quotes()
    df.loc[0, "volume"] = 1.5
    with pytest.raises(SchemaError, match="'volume' has non-integer"):
        validate_option_quotes(df)


def test_all_problems_reported_together():
    df = make_quotes()
    df.loc[0, "bid"] = 9.0  # crossed
    df.loc[1, "option_type"] = "X"
    with pytest.raises(SchemaError) as exc:
        validate_option_quotes(df)
    assert len(exc.value.problems) == 2


# ---- earnings events -----------------------------------------------------


def test_valid_events_pass():
    validate_earnings_events(make_events())


def test_bad_timing_fails():
    df = make_events()
    df.loc[0, "timing"] = "DURING"
    with pytest.raises(SchemaError, match="timing"):
        validate_earnings_events(df)


def test_confirmed_must_be_bool():
    df = make_events()
    df["confirmed"] = ["yes", "no"]
    with pytest.raises(SchemaError, match="'confirmed' must be boolean"):
        validate_earnings_events(df)


def test_missing_announce_date_fails():
    df = make_events()
    df["announce_date"] = [dt.date(2027, 1, 28), None]
    with pytest.raises(SchemaError, match="'announce_date' has 1 missing"):
        validate_earnings_events(df)
