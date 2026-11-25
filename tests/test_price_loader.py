"""Offline tests for the price loader: mapping, close_raw, and incremental caching."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from emc.data.loaders.price_loader import PriceLoader, add_close_raw, history_to_prices
from emc.data.schemas import PRICE_HISTORY_COLUMNS, SchemaError, validate_price_history

D = dt.date
UTC = dt.UTC


def yahoo_frame(dates: list[str], closes: list[float], divs=None, splits=None) -> pd.DataFrame:
    """Frame shaped like yfinance ``history(auto_adjust=False, actions=True)``."""
    n = len(dates)
    c = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "Open": c - 1, "High": c + 1, "Low": c - 2, "Close": c, "Adj Close": c * 0.99,
            "Volume": [1000.0] * n,
            "Dividends": divs or [0.0] * n,
            "Stock Splits": splits or [0.0] * n,
        },
        index=pd.DatetimeIndex(pd.to_datetime(dates), name="Date").tz_localize("America/New_York"),
    )


class FakeYahoo:
    """Serves bars from a fixed 'truth' frame; records each call's date range."""

    def __init__(self, truth: pd.DataFrame) -> None:
        self.truth = truth
        self.calls: list[tuple[dt.date, dt.date]] = []

    def __call__(self, ticker, start, end_exclusive):
        self.calls.append((start, end_exclusive))
        d = self.truth.index.date
        return self.truth[(d >= start) & (d < end_exclusive)]


# ---- pure mapping -----------------------------------------------------------


def test_history_to_prices_maps_columns_and_keeps_nan():
    h = yahoo_frame(["2026-11-23", "2026-11-24"], [100.0, 101.0], divs=[0.0, 0.25], splits=[0.0, 0.0])
    h.iloc[0, h.columns.get_loc("Volume")] = np.nan
    out = history_to_prices(h, ticker="TEST", snapshot_ts=pd.Timestamp("2026-11-25 22:00", tz="UTC"))
    assert list(out.columns) == PRICE_HISTORY_COLUMNS
    assert out["date"].tolist() == [D(2026, 11, 23), D(2026, 11, 24)]
    assert out["dividend"].tolist() == [0.0, 0.25]
    assert out["split_ratio"].tolist() == [1.0, 1.0]  # Yahoo's 0 = "no split" -> neutral ratio 1
    assert np.isnan(out.loc[0, "volume"])
    assert "Adj Close" not in out.columns


def test_add_close_raw_hand_example():
    # Splits 2-for-1 on day 3 and 3-for-1 on day 5. Split-adjusted closes all 10.
    # Shares-as-traded prices: days 1-2 = 10*2*3 = 60, days 3-4 = 10*3 = 30, day 5 = 10.
    h = yahoo_frame([f"2026-11-0{i}" for i in (2, 3, 4, 5, 6)], [10.0] * 5, splits=[0, 0, 2.0, 0, 3.0])
    out = add_close_raw(history_to_prices(h, ticker="T", snapshot_ts=pd.Timestamp("2026-11-07", tz="UTC")))
    assert out["close_raw"].tolist() == [60.0, 60.0, 30.0, 30.0, 10.0]
    validate_price_history(out)


def test_validate_rejects_duplicates_and_bad_split():
    h = yahoo_frame(["2026-11-23", "2026-11-24"], [100.0, 101.0])
    df = add_close_raw(history_to_prices(h, ticker="T", snapshot_ts=pd.Timestamp("2026-11-25", tz="UTC")))
    with pytest.raises(SchemaError, match="duplicate"):
        validate_price_history(pd.concat([df, df.iloc[[0]]], ignore_index=True))
    bad = df.copy()
    bad.loc[0, "split_ratio"] = 0.0
    with pytest.raises(SchemaError, match="split_ratio"):
        validate_price_history(bad)


# ---- caching ----------------------------------------------------------------


@pytest.fixture
def truth() -> pd.DataFrame:
    days = pd.bdate_range("2026-10-01", "2026-11-25")
    days = days[days != pd.Timestamp("2026-11-26")]
    return yahoo_frame([d.strftime("%Y-%m-%d") for d in days], list(100.0 + np.arange(len(days))))


def make_loader(tmp_path, fake, now):
    return PriceLoader(cache_dir=tmp_path, fetcher=fake, now=lambda: now)


def test_partial_bar_never_cached(tmp_path, truth):
    # 25 Nov 2026 17:00 UTC = 12:00 ET: the 25 Nov bar is partial and must be dropped.
    fake = FakeYahoo(truth)
    df = make_loader(tmp_path, fake, dt.datetime(2026, 11, 25, 17, 0, tzinfo=UTC)).get_prices("T", start=D(2026, 10, 1))
    assert max(df["date"]) == D(2026, 11, 24)


def test_cache_hit_makes_no_request(tmp_path, truth):
    fake = FakeYahoo(truth)
    now = dt.datetime(2026, 11, 25, 17, 0, tzinfo=UTC)
    make_loader(tmp_path, fake, now).get_prices("T")
    make_loader(tmp_path, fake, now).get_prices("T")
    assert len(fake.calls) == 1


def test_incremental_refresh_fetches_only_the_tail(tmp_path, truth):
    fake = FakeYahoo(truth)
    make_loader(tmp_path, fake, dt.datetime(2026, 11, 20, 23, 30, tzinfo=UTC)).get_prices("T")  # up to Fri 20 Nov
    df = make_loader(tmp_path, fake, dt.datetime(2026, 11, 25, 23, 30, tzinfo=UTC)).get_prices("T")
    assert len(fake.calls) == 2
    start, end = fake.calls[1]
    assert start == D(2026, 11, 10)  # 20 Nov minus the 10-day overlap
    assert end == D(2026, 11, 26)
    assert max(df["date"]) == D(2026, 11, 25)
    assert not pd.Series(df["date"]).duplicated().any()


def test_new_split_triggers_full_reload(tmp_path, truth):
    fake = FakeYahoo(truth)
    make_loader(tmp_path, fake, dt.datetime(2026, 11, 20, 23, 30, tzinfo=UTC)).get_prices("T")
    # A 2-for-1 split on 24 Nov: Yahoo halves every earlier price.
    t2 = truth.copy()
    before = t2.index.date < D(2026, 11, 24)
    for c in ("Open", "High", "Low", "Close"):
        t2.loc[before, c] = t2.loc[before, c] / 2
    t2.loc[t2.index.date == D(2026, 11, 24), "Stock Splits"] = 2.0
    fake.truth = t2
    df = make_loader(tmp_path, fake, dt.datetime(2026, 11, 25, 23, 30, tzinfo=UTC)).get_prices("T")
    assert len(fake.calls) == 3  # initial, tail, full reload
    assert fake.calls[2][0] == D(2000, 1, 1)
    first = df.iloc[0]
    assert first["close"] == pytest.approx(50.0) and first["close_raw"] == pytest.approx(100.0)


def test_earlier_start_than_cache_reloads(tmp_path, truth):
    fake = FakeYahoo(truth)
    now = dt.datetime(2026, 11, 25, 23, 30, tzinfo=UTC)
    make_loader(tmp_path, fake, now).get_prices("T")
    make_loader(tmp_path, fake, now).get_prices("T", start=D(1995, 1, 1))
    assert fake.calls[-1][0] == D(1995, 1, 1)


def test_empty_download_refuses(tmp_path):
    fake = FakeYahoo(yahoo_frame([], []))
    with pytest.raises(LookupError, match="no price history"):
        make_loader(tmp_path, fake, dt.datetime(2026, 11, 25, 23, 30, tzinfo=UTC)).get_prices("NOPE")
    assert not list(tmp_path.iterdir())


@pytest.mark.network
def test_live_nvda_split_and_dividend(tmp_path):
    df = PriceLoader(cache_dir=tmp_path).get_prices("NVDA", start=D(2024, 6, 3), end=D(2024, 6, 14))
    row = df[df["date"] == D(2024, 6, 10)].iloc[0]
    assert row["split_ratio"] == 10.0
    pre = df[df["date"] == D(2024, 6, 7)].iloc[0]
    assert pre["close_raw"] == pytest.approx(pre["close"] * 10)
