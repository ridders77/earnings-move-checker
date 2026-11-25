"""Daily price history from Yahoo Finance (yfinance), cached as parquet.

Adjusted vs raw prices
----------------------
Yahoo offers two closes: ``Close`` (adjusted for splits only) and
``Adj Close`` (adjusted for splits *and* dividends). We store:

* ``open, high, low, close``: Yahoo's split-adjusted prices, **not**
  dividend-adjusted. A one-day return around a split is then correct.
* ``dividend``: cash per share going ex on that date (split-adjusted like the
  prices), 0.0 on days without one. This is Yahoo's own value, not a fill:
  Yahoo reports 0 to mean "no dividend that day".
* ``split_ratio``: new shares per old share effective that date (4.0 for a
  4-for-1 split), 1.0 on days without one (Yahoo's 0 is mapped to 1.0, the
  neutral ratio).
* ``close_raw``: the close as actually printed that day, rebuilt as
  ``close_t * product of split_ratio_s for every split date s > t``. This is
  what matches historical option strikes.

``Adj Close`` is deliberately *not* stored. Yahoo rescales the whole past
series at every new dividend, so cached values would silently mix scales.
With explicit dividends the total return over one day is simply::

    r_t = (close_t + dividend_t) / close_{t-1} - 1

Caching
-------
One parquet file per ticker in ``data/cache/prices/``. A call downloads only
the sessions after the last cached date, plus a 10-day overlap. If any
overlapping close changed (Yahoo re-adjusts all history after a split) or a
new split appears, the whole history is downloaded again. Only completed
sessions (16:00 ET close + 2 h settle) are ever cached, never a partial bar.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from emc.data.calendar import ET, last_completed_session
from emc.data.schemas import (
    PRICE_HISTORY_COLUMNS,
    empty_price_history,
    validate_price_history,
)
from emc.paths import CACHE_DIR

log = logging.getLogger(__name__)

SOURCE = "yfinance"
DEFAULT_START = dt.date(2000, 1, 1)
OVERLAP_DAYS = 10
CLOSE_RTOL = 1e-4  # overlap closes differing by more than 0.01% trigger a full reload

# fetcher(ticker, start, end_exclusive) -> Yahoo-shaped frame (Open, High, Low,
# Close, Volume, Dividends, Stock Splits) indexed by ET timestamps.
Fetcher = Callable[[str, dt.date, dt.date], pd.DataFrame]


def yahoo_fetch(ticker: str, start: dt.date, end_exclusive: dt.date) -> pd.DataFrame:
    """Download daily bars with split-adjusted (not dividend-adjusted) prices."""
    import yfinance as yf

    return yf.Ticker(ticker).history(
        start=start.isoformat(), end=end_exclusive.isoformat(), interval="1d",
        auto_adjust=False, actions=True,
    )


def history_to_prices(h: pd.DataFrame | None, *, ticker: str, snapshot_ts: pd.Timestamp) -> pd.DataFrame:
    """Map a Yahoo ``history`` frame to the price-history table (``close_raw`` left NaN).

    Missing prices stay NaN. Rows are sorted by date.
    """
    if h is None or h.empty:
        return empty_price_history()
    idx = pd.DatetimeIndex(h.index)
    idx = (idx.tz_localize(ET) if idx.tz is None else idx).tz_convert(ET)
    splits = h["Stock Splits"].astype(float).to_numpy() if "Stock Splits" in h else np.zeros(len(h))
    divs = h["Dividends"].astype(float).to_numpy() if "Dividends" in h else np.zeros(len(h))
    out = pd.DataFrame(
        {
            "source": SOURCE,
            "snapshot_ts": pd.Timestamp(snapshot_ts).tz_convert("UTC"),
            "ticker": ticker,
            "date": [ts.date() for ts in idx],
            "open": h["Open"].astype(float).to_numpy(),
            "high": h["High"].astype(float).to_numpy(),
            "low": h["Low"].astype(float).to_numpy(),
            "close": h["Close"].astype(float).to_numpy(),
            "volume": h["Volume"].astype(float).to_numpy(),
            "dividend": divs,
            "split_ratio": np.where(splits > 0, splits, 1.0),
            "close_raw": np.nan,
        }
    )
    out["snapshot_ts"] = pd.to_datetime(out["snapshot_ts"], utc=True)
    out["date"] = out["date"].astype(object)
    return out.sort_values("date").reset_index(drop=True)[PRICE_HISTORY_COLUMNS]


def add_close_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Fill ``close_raw = close * (product of split ratios strictly after each date)``.

    Derivation: Yahoo divides every price before a k-for-1 split by k. Undoing
    every later split multiplies the price back by each k. With the ratios
    ordered by date, the product over dates after t is a reverse cumulative
    product shifted by one row. Example: splits of 2 (day 3) and 3 (day 5)
    give factors [6, 6, 3, 3, 1] for days 1..5.
    """
    out = df.sort_values("date").reset_index(drop=True).copy()
    r = out["split_ratio"].to_numpy(dtype=float)
    after = np.append(np.cumprod(r[::-1])[::-1][1:], 1.0) if len(r) else r
    out["close_raw"] = out["close"].to_numpy(dtype=float) * after
    return out


class PriceLoader:
    """Cached daily prices for US stocks.

    Args:
        cache_dir: where per-ticker parquet files live (default data/cache/prices).
        fetcher: download function (injectable for offline tests).
        now: clock returning the current UTC time (injectable for tests).
    """

    source = SOURCE

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        fetcher: Fetcher = yahoo_fetch,
        now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR / "prices"
        self.fetcher = fetcher
        self.now = now

    # ---- cache files ----------------------------------------------------------

    def _path(self, ticker: str) -> Path:
        return self.cache_dir / f"{ticker.upper()}.parquet"

    def _meta_path(self, ticker: str) -> Path:
        return self.cache_dir / f"{ticker.upper()}.meta.json"

    def _read_cache(self, ticker: str) -> tuple[pd.DataFrame | None, dt.date | None]:
        p, m = self._path(ticker), self._meta_path(ticker)
        if not p.exists() or not m.exists():
            return None, None
        df = pd.read_parquet(p)
        df["date"] = [d if not isinstance(d, dt.datetime) else d.date() for d in df["date"]]
        df["date"] = df["date"].astype(object)
        df["snapshot_ts"] = pd.to_datetime(df["snapshot_ts"], utc=True)
        meta = json.loads(m.read_text(encoding="utf-8"))
        return df[PRICE_HISTORY_COLUMNS], dt.date.fromisoformat(meta["history_start"])

    def _write_cache(self, ticker: str, df: pd.DataFrame, history_start: dt.date) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(self._path(ticker), index=False)
        self._meta_path(ticker).write_text(
            json.dumps({"ticker": ticker, "history_start": history_start.isoformat(),
                        "written_utc": self.now().isoformat()}),
            encoding="utf-8",
        )

    # ---- download -----------------------------------------------------------

    def _download(self, ticker: str, start: dt.date, last_session: dt.date) -> pd.DataFrame:
        snapshot_ts = pd.Timestamp(self.now())
        h = self.fetcher(ticker, start, last_session + dt.timedelta(days=1))
        df = history_to_prices(h, ticker=ticker, snapshot_ts=snapshot_ts)
        # Never keep a bar after the last completed session (it may be partial).
        return df[np.array([d <= last_session for d in df["date"]], dtype=bool)].reset_index(drop=True)

    def _full(self, ticker: str, start: dt.date, last_session: dt.date) -> pd.DataFrame:
        log.info("%s: downloading full history from %s", ticker, start)
        df = add_close_raw(self._download(ticker, start, last_session))
        if df.empty:
            raise LookupError(f"{ticker}: the source returned no price history; nothing cached")
        validate_price_history(df)
        self._write_cache(ticker, df, start)
        return df

    def refresh(self, ticker: str, start: dt.date = DEFAULT_START) -> pd.DataFrame:
        """Bring the cache for ``ticker`` up to the last completed session and return it all."""
        ticker = ticker.upper()
        last_session = last_completed_session(self.now())
        cached, cached_start = self._read_cache(ticker)

        if cached is None or cached.empty or start < cached_start:
            return self._full(ticker, min(start, cached_start or start), last_session)

        last_cached = max(cached["date"])
        if last_cached >= last_session:
            log.debug("%s: cache up to date (%s)", ticker, last_cached)
            return cached

        new = self._download(ticker, last_cached - dt.timedelta(days=OVERLAP_DAYS), last_session)
        if new.empty:
            log.warning("%s: no new bars returned after %s; cache kept", ticker, last_cached)
            return cached

        overlap = cached.merge(new, on="date", suffixes=("_old", "_new"))
        changed = ~np.isclose(overlap["close_old"], overlap["close_new"], rtol=CLOSE_RTOL, equal_nan=True)
        new_split = (new["split_ratio"] != 1.0) & np.array([d > last_cached for d in new["date"]])
        if changed.any() or new_split.any():
            log.info("%s: %s; reloading full history", ticker,
                     "new split" if new_split.any() else f"{int(changed.sum())} overlapping close(s) changed")
            return self._full(ticker, cached_start, last_session)

        fresh = new[np.array([d > last_cached for d in new["date"]], dtype=bool)]
        out = add_close_raw(pd.concat([cached, fresh], ignore_index=True))
        validate_price_history(out)
        self._write_cache(ticker, out, cached_start)
        log.info("%s: added %d session(s) up to %s", ticker, len(fresh), max(out["date"]))
        return out

    def get_prices(self, ticker: str, start: dt.date | None = None, end: dt.date | None = None) -> pd.DataFrame:
        """Validated daily prices for ``ticker`` with ``start <= date <= end``."""
        df = self.refresh(ticker, min(start, DEFAULT_START) if start else DEFAULT_START)
        keep = np.ones(len(df), dtype=bool)
        if start is not None:
            keep &= np.array([d >= start for d in df["date"]], dtype=bool)
        if end is not None:
            keep &= np.array([d <= end for d in df["date"]], dtype=bool)
        return validate_price_history(df[keep].reset_index(drop=True))
