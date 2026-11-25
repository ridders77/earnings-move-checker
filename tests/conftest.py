"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from emc.data.sec_edgar import SecClient


@pytest.fixture(autouse=True)
def reset_sec_circuit_breaker():
    """The SEC refusal breaker is process-wide: reset it around every test."""
    SecClient._refused_until = None
    yield
    SecClient._refused_until = None


# ---------------------------------------------------------------------------
# Synthetic option chains for the stage 2 maths tests
# ---------------------------------------------------------------------------


@pytest.fixture
def make_chain():
    """Factory for a standard option-quotes table priced with Black-Scholes.

    make_chain(snapshot_ts, spot, {expiry: sigma}, rate, strikes, half_spread=0.01,
               source="yfinance", ticker="TEST", forward_shift=0.0)

    Each option's mid is the Black-Scholes price with forward
    F = (spot - forward_shift) * e^{r T_cal}, variance time = trading time and
    discount time = calendar time; bid/ask = mid -/+ half_spread.
    """
    import numpy as np
    import pandas as pd

    from emc.maths.black_scholes import bs_price
    from emc.maths.time import time_to_expiry

    def _make(snapshot_ts, spot, vols, rate, strikes, half_spread=0.01, source="yfinance",
              ticker="TEST", forward_shift=0.0):
        ts = pd.Timestamp(snapshot_ts).tz_convert("UTC")
        rows = []
        for expiry, sigma in vols.items():
            tt = time_to_expiry(ts, expiry)
            fwd = (spot - forward_shift) * np.exp(rate * tt.t_calendar)
            for k in strikes:
                for opt in ("C", "P"):
                    mid = bs_price(opt, fwd, k, tt.t_trading, rate, sigma, t_discount=tt.t_calendar)
                    rows.append({
                        "source": source, "snapshot_ts": ts, "ticker": ticker, "expiry": expiry,
                        "strike": float(k), "option_type": opt,
                        "bid": mid - half_spread, "ask": mid + half_spread, "last": mid,
                        "volume": 100.0, "open_interest": 1000.0, "implied_vol": np.nan,
                        "underlying_price": float(spot),
                    })
        df = pd.DataFrame(rows)
        df["snapshot_ts"] = pd.to_datetime(df["snapshot_ts"], utc=True)
        df["expiry"] = df["expiry"].astype(object)
        return df

    return _make
