"""Tests for the yfinance loader. Offline mapping tests + live network tests."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from emc.data.loaders.wrds_loader import WRDSLoader
from emc.data.loaders.yfinance_loader import (
    YFinanceLoader,
    chain_to_quotes,
    classify_timing,
    earnings_frame_to_events,
)
from emc.data.schemas import (
    EARNINGS_EVENTS_COLUMNS,
    OPTION_QUOTES_COLUMNS,
    validate_earnings_events,
    validate_option_quotes,
)


def yahoo_side(strikes: list[float]) -> pd.DataFrame:
    """A canned frame shaped like yfinance's option_chain().calls/puts."""
    n = len(strikes)
    return pd.DataFrame(
        {
            "strike": strikes,
            "lastPrice": [1.0] * n,
            "bid": [0.9] * n,
            "ask": [1.1] * n,
            "volume": [np.nan] + [10.0] * (n - 1),
            "openInterest": [5] * n,
            "impliedVolatility": [0.3] * n,
        }
    )


def test_chain_to_quotes_filters_strikes_and_keeps_nan():
    # spot 100, ±25%  ->  keep 75 <= K <= 125.  70 and 130 are dropped.
    strikes = [70.0, 75.0, 100.0, 125.0, 130.0]
    out = chain_to_quotes(
        yahoo_side(strikes), yahoo_side(strikes),
        ticker="TEST", expiry=dt.date(2026, 12, 18), spot=100.0,
        snapshot_ts=pd.Timestamp("2026-11-25 20:30", tz="UTC"),
    )
    validate_option_quotes(out)
    assert list(out.columns) == OPTION_QUOTES_COLUMNS
    assert len(out) == 6  # 3 strikes x (C, P)
    assert sorted(out["strike"].unique()) == [75.0, 100.0, 125.0]
    assert set(out["option_type"]) == {"C", "P"}
    # 70-strike row (the NaN volume) was filtered; no other NaNs were invented
    assert out["volume"].notna().all()


def test_chain_to_quotes_nan_volume_stays_nan():
    out = chain_to_quotes(
        yahoo_side([100.0]), None,
        ticker="TEST", expiry=dt.date(2026, 12, 18), spot=100.0,
        snapshot_ts=pd.Timestamp("2026-11-25 20:30", tz="UTC"),
    )
    assert np.isnan(out.loc[0, "volume"])


@pytest.mark.parametrize(
    "et_time, expected",
    [("06:30", "BMO"), ("04:00", "BMO"), ("09:29", "BMO"), ("09:30", "UNKNOWN"),
     ("12:00", "UNKNOWN"), ("16:00", "AMC"), ("16:05", "AMC"), ("00:00", "UNKNOWN")],
)
def test_classify_timing(et_time, expected):
    ts = pd.Timestamp(f"2026-11-02 {et_time}", tz="America/New_York")
    assert classify_timing(ts) == expected


def test_earnings_frame_to_events():
    idx = pd.DatetimeIndex(
        ["2027-01-28 16:00", "2026-11-02 07:00", "2026-07-30 00:00"], tz="America/New_York", name="Earnings Date"
    )
    ed = pd.DataFrame({"EPS Estimate": [2.9, 2.0, 1.9]}, index=idx)
    out = earnings_frame_to_events(ed, ticker="AAPL")
    validate_earnings_events(out)
    assert list(out.columns) == EARNINGS_EVENTS_COLUMNS
    assert out["announce_date"].tolist() == [dt.date(2026, 7, 30), dt.date(2026, 11, 2), dt.date(2027, 1, 28)]
    assert out["timing"].tolist() == ["UNKNOWN", "BMO", "AMC"]
    assert not out["confirmed"].any()


def test_wrds_stub_raises():
    with pytest.raises(NotImplementedError, match="WRDS"):
        WRDSLoader().get_option_quotes("AAPL")


# ---- live ----------------------------------------------------------------


@pytest.mark.network
@pytest.mark.parametrize("ticker", ["AAPL"])
def test_live_option_quotes(ticker):
    df = YFinanceLoader().get_option_quotes(ticker, max_days=60, moneyness=0.25)
    assert list(df.columns) == OPTION_QUOTES_COLUMNS
    assert len(df) > 0
    spot = df["underlying_price"].iloc[0]
    assert df["strike"].between(spot * 0.75, spot * 1.25).all()
    assert (df["source"] == "yfinance").all()


@pytest.mark.network
def test_live_earnings_events():
    df = YFinanceLoader().get_earnings_events("AAPL")
    assert list(df.columns) == EARNINGS_EVENTS_COLUMNS
    assert len(df) > 0
    assert not df["confirmed"].any()
