"""Offline tests for the snapshot loader, using a tiny fake emc-data clone in tmp_path."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from emc.data.loaders.snapshot_loader import DEFAULT_ROOT, SnapshotLoader, snapshot_timing
from emc.data.schemas import EARNINGS_EVENTS_COLUMNS, OPTION_QUOTES_COLUMNS

D = dt.date


def _quotes(ts_utc: str, ticker: str, spot: float, expiries: list[dt.date], strikes: list[float]) -> pd.DataFrame:
    rows = []
    for e in expiries:
        for k in strikes:
            for t in ("C", "P"):
                rows.append({
                    "source": "yfinance", "snapshot_ts": pd.Timestamp(ts_utc, tz="UTC"), "ticker": ticker,
                    "expiry": e, "strike": k, "option_type": t, "bid": 1.0, "ask": 1.2, "last": 1.1,
                    "volume": np.nan, "open_interest": 10.0, "implied_vol": 0.3, "underlying_price": spot,
                })
    return pd.DataFrame(rows)[OPTION_QUOTES_COLUMNS]


@pytest.fixture
def fake_repo(tmp_path: Path) -> Path:
    """Two snapshot days: 24 Nov 2026 at 15:30 ET (on schedule) and 25 Nov at 11:52 ET (off)."""
    d = tmp_path / "snapshots" / "2026" / "11"
    d.mkdir(parents=True)
    # 24 Nov 2026 (EST, UTC-5): 20:30 UTC = 15:30 ET.
    q1 = pd.concat([
        _quotes("2026-11-24 20:30", "AAPL", 100.0, [D(2026, 11, 27), D(2027, 3, 19)], [70.0, 100.0, 130.0]),
        _quotes("2026-11-24 20:31", "MSFT", 400.0, [D(2026, 11, 27)], [400.0]),
    ], ignore_index=True)
    q1.to_parquet(d / "options_2026-11-24.parquet", index=False)
    # 25 Nov 2026: 16:52 UTC = 11:52 ET (the real off-schedule manual run).
    _quotes("2026-11-25 16:52", "AAPL", 101.0, [D(2026, 11, 27)], [100.0]).to_parquet(
        d / "options_2026-11-25.parquet", index=False)
    e1 = pd.DataFrame({"ticker": ["AAPL", "MSFT"], "announce_date": [D(2027, 1, 27), D(2027, 1, 26)],
                       "timing": ["AMC", "AMC"], "source": ["yfinance"] * 2, "confirmed": [False, False]})
    e2 = pd.DataFrame({"ticker": ["AAPL"], "announce_date": [D(2027, 1, 28)],
                       "timing": ["AMC"], "source": ["yfinance"], "confirmed": [False]})
    e1.to_parquet(d / "earnings_2026-11-24.parquet", index=False)
    e2.to_parquet(d / "earnings_2026-11-25.parquet", index=False)
    (d / "notes.parquet").write_bytes(b"")  # unexpected name: ignored, not read
    return tmp_path


# ---- snapshot_timing ------------------------------------------------------


def test_timing_winter_and_summer_dst():
    t = snapshot_timing([
        "2026-11-24 20:30Z",  # EST: 15:30 ET -> 30 min before close
        "2026-07-15 19:30Z",  # EDT: 15:30 ET -> 30 min before close
        "2026-07-15 20:30Z",  # EDT: 16:30 ET -> 30 min after close
    ])
    assert t["rel_to_close_min"].tolist() == [-30.0, -30.0, 30.0]
    assert t["on_schedule"].tolist() == [True, True, False]


def test_timing_real_25_nov_2026_file_is_off_schedule():
    t = snapshot_timing(["2026-11-25 16:52:03Z"])  # 11:52 ET
    assert t.loc[0, "rel_to_close_min"] == pytest.approx(-(4 * 60 + 7 + 57 / 60))
    assert not t.loc[0, "on_schedule"]


@pytest.mark.parametrize(
    "ts_utc, on",
    [
        ("2026-11-24 19:30Z", True),    # 14:30 ET exactly: window start is inclusive
        ("2026-11-24 19:29Z", False),   # 14:29 ET
        ("2026-11-24 20:59Z", True),    # 15:59 ET
        ("2026-11-24 21:00Z", False),   # 16:00 ET: the close itself, exclusive
        ("2026-11-26 20:30Z", False),   # Thanksgiving: market closed
        ("2026-11-27 20:30Z", False),   # day after Thanksgiving: 13:00 early close
        ("2026-11-28 20:30Z", False),   # Saturday
    ],
)
def test_timing_window_edges(ts_utc, on):
    assert bool(snapshot_timing([ts_utc]).loc[0, "on_schedule"]) is on


def test_timing_uses_et_date_not_utc_date():
    # 02:00 UTC on 25 Nov is 21:00 ET on 24 Nov: measured against 24 Nov's close.
    t = snapshot_timing(["2026-11-25 02:00Z"])
    assert t.loc[0, "date_et"] == D(2026, 11, 24)
    assert t.loc[0, "rel_to_close_min"] == 300.0


# ---- loader ---------------------------------------------------------------


def test_default_root_is_windows_clone():
    assert DEFAULT_ROOT == Path("C:/dev/emc-data")


def test_load_option_quotes_all_days(fake_repo):
    q = SnapshotLoader(fake_repo, pull=False).load_option_quotes()
    assert list(q.columns) == OPTION_QUOTES_COLUMNS
    assert len(q) == 12 + 2 + 2
    assert (q["source"] == "snapshot").all()
    assert q["volume"].isna().all()  # missing stays missing
    assert isinstance(q["expiry"].iloc[0], dt.date)


def test_load_option_quotes_filters(fake_repo):
    ld = SnapshotLoader(fake_repo, pull=False)
    assert set(ld.load_option_quotes(tickers=["MSFT"])["ticker"]) == {"MSFT"}
    assert len(ld.load_option_quotes(start=D(2026, 11, 25))) == 2
    on = ld.load_option_quotes(on_schedule_only=True)
    assert on["snapshot_ts"].dt.date.unique().tolist() == [D(2026, 11, 24)]


def test_get_option_quotes_uses_latest_snapshot_and_windows(fake_repo):
    ld = SnapshotLoader(fake_repo, pull=False)
    # AAPL is in both days -> 25 Nov is used.
    a = ld.get_option_quotes("AAPL", max_days=60, moneyness=0.25)
    assert a["snapshot_ts"].dt.date.unique().tolist() == [D(2026, 11, 25)]
    # MSFT only on 24 Nov.
    m = ld.get_option_quotes("MSFT")
    assert len(m) == 2
    # On 24 Nov, max_days drops the March expiry and moneyness drops 70 and 130.
    q = ld.load_option_quotes(tickers=["AAPL"], end=D(2026, 11, 24))
    assert len(q) == 12
    assert ld.get_option_quotes("NOPE").empty


def test_snapshot_index_flags_25_nov_off_schedule(fake_repo):
    idx = SnapshotLoader(fake_repo, pull=False).snapshot_index()
    assert idx["date_et"].tolist() == [D(2026, 11, 24), D(2026, 11, 25)]
    assert idx["on_schedule"].tolist() == [True, False]
    assert idx.loc[1, "first_rel_to_close_min"] == pytest.approx(-248.0)
    # nothing deleted
    assert (fake_repo / "snapshots/2026/11/options_2026-11-25.parquet").exists()


def test_earnings_latest_snapshot_wins(fake_repo):
    ld = SnapshotLoader(fake_repo, pull=False)
    a = ld.get_earnings_events("AAPL")
    assert list(a.columns) == EARNINGS_EVENTS_COLUMNS
    assert a["announce_date"].tolist() == [D(2027, 1, 28)]  # moved date; old 27 Jan not kept
    assert (a["source"] == "snapshot").all()
    assert ld.get_earnings_events("MSFT")["announce_date"].tolist() == [D(2027, 1, 26)]
    hist = ld.load_earnings_snapshots()
    assert len(hist) == 3 and "snapshot_date" in hist.columns


def test_pull_failure_is_not_fatal(fake_repo, caplog):
    ld = SnapshotLoader(fake_repo, pull=True)  # tmp_path is not a git repo -> pull fails
    q = ld.load_option_quotes()
    assert len(q) > 0
    assert "git pull" in caplog.text


@pytest.mark.network
def test_real_clone_25_nov_off_schedule():
    if not DEFAULT_ROOT.exists():
        pytest.skip("no emc-data clone")
    idx = SnapshotLoader().snapshot_index()
    row = idx[idx["date_et"] == D(2026, 11, 25)]
    assert len(row) == 1 and not row["on_schedule"].iloc[0]
