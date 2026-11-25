"""yfinance loader: Yahoo Finance option chains and earnings dates.

Yahoo is a free, unofficial source. Its quotes can be delayed and its earnings
times are not confirmed, so every earnings event from here has
``confirmed=False``. Confirmation (SEC 8-K Item 2.02) is added in stage 1.

The mapping from Yahoo's frames to the standard tables lives in pure functions
(:func:`chain_to_quotes`, :func:`earnings_frame_to_events`) so it can be tested
offline. The classes only do the network calls.
"""

from __future__ import annotations

import datetime as dt
import logging
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

from emc.data.loaders.base import EarningsLoader, OptionsLoader
from emc.data.schemas import (
    EARNINGS_EVENTS_COLUMNS,
    OPTION_QUOTES_COLUMNS,
    empty_earnings_events,
    empty_option_quotes,
)

log = logging.getLogger(__name__)

SOURCE = "yfinance"
ET = ZoneInfo("America/New_York")

# Timing rule from the reported ET time of the announcement. Yahoo reports a
# placeholder time (often 00:00) when the time is unknown, so only clear
# pre-open or post-close times are classified.
_BMO_START = dt.time(4, 0)
_BMO_END = dt.time(9, 30)   # exclusive: the regular session opens at 09:30 ET
_AMC_START = dt.time(16, 0)  # inclusive: the regular session closes at 16:00 ET


def classify_timing(ts: pd.Timestamp) -> str:
    """Classify an announcement time as "BMO", "AMC" or "UNKNOWN".

    BMO: 04:00 <= ET time < 09:30.  AMC: ET time >= 16:00.  Anything else
    (including midnight placeholders and times during the session) is UNKNOWN.
    """
    if ts is None or pd.isna(ts):
        return "UNKNOWN"
    t = ts.tz_convert(ET).time() if ts.tzinfo else ts.time()
    if _BMO_START <= t < _BMO_END:
        return "BMO"
    if t >= _AMC_START:
        return "AMC"
    return "UNKNOWN"


def chain_to_quotes(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    *,
    ticker: str,
    expiry: dt.date,
    spot: float,
    snapshot_ts: pd.Timestamp,
    moneyness: float = 0.25,
    source: str = SOURCE,
) -> pd.DataFrame:
    """Map one expiry's Yahoo calls/puts frames to the standard option-quotes table.

    Keeps strikes with ``spot*(1-moneyness) <= strike <= spot*(1+moneyness)``.
    Missing values stay NaN.
    """
    lo, hi = spot * (1 - moneyness), spot * (1 + moneyness)
    parts = []
    for frame, opt_type in ((calls, "C"), (puts, "P")):
        if frame is None or frame.empty:
            continue
        f = frame[(frame["strike"] >= lo) & (frame["strike"] <= hi)]
        parts.append(
            pd.DataFrame(
                {
                    "source": source,
                    "snapshot_ts": snapshot_ts,
                    "ticker": ticker,
                    "expiry": [expiry] * len(f),
                    "strike": f["strike"].astype(float).to_numpy(),
                    "option_type": opt_type,
                    "bid": f["bid"].astype(float).to_numpy(),
                    "ask": f["ask"].astype(float).to_numpy(),
                    "last": f["lastPrice"].astype(float).to_numpy(),
                    "volume": f["volume"].astype(float).to_numpy(),
                    "open_interest": f["openInterest"].astype(float).to_numpy(),
                    "implied_vol": f["impliedVolatility"].astype(float).to_numpy(),
                    "underlying_price": float(spot),
                }
            )
        )
    if not parts:
        return empty_option_quotes()
    out = pd.concat(parts, ignore_index=True)
    out["snapshot_ts"] = pd.to_datetime(out["snapshot_ts"], utc=True)
    out["expiry"] = out["expiry"].astype(object)
    return out[OPTION_QUOTES_COLUMNS]


def earnings_frame_to_events(ed: pd.DataFrame | None, *, ticker: str, source: str = SOURCE) -> pd.DataFrame:
    """Map Yahoo's ``get_earnings_dates`` frame (indexed by ET timestamp) to earnings events.

    ``confirmed`` is always False: Yahoo is not a confirming source.
    """
    if ed is None or ed.empty:
        return empty_earnings_events()
    idx = pd.DatetimeIndex(ed.index)
    if idx.tz is None:
        idx = idx.tz_localize(ET)
    idx = idx.tz_convert(ET)
    out = pd.DataFrame(
        {
            "ticker": ticker,
            "announce_date": [ts.date() for ts in idx],
            "timing": [classify_timing(ts) for ts in idx],
            "source": source,
            "confirmed": np.zeros(len(idx), dtype=bool),
        }
    )
    out = out.drop_duplicates(subset=["ticker", "announce_date"]).sort_values("announce_date")
    return out[EARNINGS_EVENTS_COLUMNS].reset_index(drop=True)


class YFinanceLoader(OptionsLoader, EarningsLoader):
    """Live loader for Yahoo Finance via the ``yfinance`` package."""

    source = SOURCE

    def _fetch_option_quotes(self, ticker: str, max_days: int, moneyness: float) -> pd.DataFrame:
        tk = yf.Ticker(ticker)
        today = dt.datetime.now(ET).date()
        expiries = [
            d for d in (dt.date.fromisoformat(s) for s in tk.options) if 0 <= (d - today).days <= max_days
        ]
        frames = []
        for expiry in expiries:
            snapshot_ts = pd.Timestamp.now(tz="UTC")
            chain = tk.option_chain(expiry.isoformat())
            spot = chain.underlying.get("regularMarketPrice") if chain.underlying else None
            if spot is None or not np.isfinite(spot) or spot <= 0:
                log.warning("%s %s: no valid spot price, expiry skipped", ticker, expiry)
                continue
            frames.append(
                chain_to_quotes(
                    chain.calls, chain.puts, ticker=ticker, expiry=expiry, spot=float(spot),
                    snapshot_ts=snapshot_ts, moneyness=moneyness,
                )
            )
        if not frames:
            log.warning("%s: no option quotes returned", ticker)
            return empty_option_quotes()
        return pd.concat(frames, ignore_index=True)

    def _fetch_earnings_events(self, ticker: str) -> pd.DataFrame:
        ed = yf.Ticker(ticker).get_earnings_dates(limit=40)
        return earnings_frame_to_events(ed, ticker=ticker)
