"""Tests for emc.maths.realised_move (hand-worked closes)."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from emc.maths.implied_move import EarningsEvent
from emc.maths.realised_move import (
    EXCEEDANCE_PROBABILITY_NORMAL,
    compare_moves,
    realised_move,
    realised_window,
)


def prices(rows, ticker="TEST"):
    """rows: list of (date, close) or (date, close, dividend)."""
    out = []
    for r in rows:
        d, c = r[0], r[1]
        div = r[2] if len(r) > 2 else 0.0
        out.append({
            "source": "yfinance", "snapshot_ts": pd.Timestamp("2026-11-30 00:00", tz="UTC"), "ticker": ticker,
            "date": d, "open": c, "high": c, "low": c, "close": c, "volume": 1e6,
            "dividend": div, "split_ratio": 1.0, "close_raw": c,
        })
    df = pd.DataFrame(out)
    df["snapshot_ts"] = pd.to_datetime(df["snapshot_ts"], utc=True)
    df["date"] = df["date"].astype(object)
    return df


def ev(d, timing, confirmed=True):
    return EarningsEvent("TEST", d, timing, "test", confirmed)


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------


def test_window_bmo():
    assert realised_window(dt.date(2026, 11, 18), "BMO") == (dt.date(2026, 11, 17), dt.date(2026, 11, 18))


def test_window_bmo_after_weekend():
    # BMO Monday 23 Nov: previous close is Friday 20 Nov
    assert realised_window(dt.date(2026, 11, 23), "BMO") == (dt.date(2026, 11, 20), dt.date(2026, 11, 23))


def test_window_amc_friday_uses_monday():
    assert realised_window(dt.date(2026, 11, 20), "AMC") == (dt.date(2026, 11, 20), dt.date(2026, 11, 23))


def test_window_amc_before_holiday_skips_it():
    # AMC Wed 25 Nov 2026: Thu 26 is Thanksgiving, so the reaction close is Fri 27 (13:00 early close)
    assert realised_window(dt.date(2026, 11, 25), "AMC") == (dt.date(2026, 11, 25), dt.date(2026, 11, 27))


def test_window_unknown_is_none():
    assert realised_window(dt.date(2026, 11, 25), "UNKNOWN") is None


# ---------------------------------------------------------------------------
# Moves
# ---------------------------------------------------------------------------


def test_bmo_hand_worked():
    # close 200 the day before, 210 on the day: 210/200 - 1 = +5.00%
    p = prices([(dt.date(2026, 11, 16), 199.0), (dt.date(2026, 11, 17), 200.0), (dt.date(2026, 11, 18), 210.0)])
    r = realised_move(ev(dt.date(2026, 11, 18), "BMO"), p)
    assert r.status == "ok"
    assert (r.date0, r.close0, r.date1, r.close1) == (dt.date(2026, 11, 17), 200.0, dt.date(2026, 11, 18), 210.0)
    assert r.simple_return == pytest.approx(0.05)
    assert r.log_return == pytest.approx(math.log(1.05))
    assert r.abs_return == pytest.approx(0.05)
    assert r.dividend_adjusted is False and r.dividend == 0.0


def test_amc_friday_uses_monday_close():
    p = prices([(dt.date(2026, 11, 20), 100.0), (dt.date(2026, 11, 23), 94.0)])
    r = realised_move(ev(dt.date(2026, 11, 20), "AMC"), p)
    assert r.date1 == dt.date(2026, 11, 23)
    assert r.simple_return == pytest.approx(-0.06) and r.abs_return == pytest.approx(0.06)


def test_amc_before_holiday():
    p = prices([(dt.date(2026, 11, 25), 50.0), (dt.date(2026, 11, 27), 52.0)])
    r = realised_move(ev(dt.date(2026, 11, 25), "AMC"), p)
    assert (r.date0, r.date1) == (dt.date(2026, 11, 25), dt.date(2026, 11, 27))
    assert r.simple_return == pytest.approx(0.04)


def test_dividend_added_back():
    # 100 -> 101 with a 0.50 dividend going ex on the second day: (101 + 0.5)/100 - 1 = +1.50%
    p = prices([(dt.date(2026, 11, 17), 100.0), (dt.date(2026, 11, 18), 101.0, 0.50)])
    r = realised_move(ev(dt.date(2026, 11, 18), "BMO"), p)
    assert r.simple_return == pytest.approx(0.015)
    assert r.log_return == pytest.approx(math.log(1.015))
    assert r.dividend == 0.5 and r.dividend_adjusted is True


def test_dividend_on_first_day_not_added():
    # Ex-date on the first close: that close is already ex, so nothing to add back.
    p = prices([(dt.date(2026, 11, 17), 100.0, 0.5), (dt.date(2026, 11, 18), 101.0)])
    r = realised_move(ev(dt.date(2026, 11, 18), "BMO"), p)
    assert r.simple_return == pytest.approx(0.01) and r.dividend_adjusted is False


def test_refuse_unknown_timing():
    p = prices([(dt.date(2026, 11, 17), 100.0), (dt.date(2026, 11, 18), 101.0)])
    r = realised_move(ev(dt.date(2026, 11, 18), "UNKNOWN"), p)
    assert r.status == "refused" and "UNKNOWN" in r.refusal_reason
    assert math.isnan(r.simple_return)


def test_refuse_missing_close():
    p = prices([(dt.date(2026, 11, 17), 100.0)])
    r = realised_move(ev(dt.date(2026, 11, 18), "BMO"), p)
    assert r.status == "refused" and "missing" in r.refusal_reason
    p = prices([(dt.date(2026, 11, 17), 100.0), (dt.date(2026, 11, 18), np.nan)])
    assert realised_move(ev(dt.date(2026, 11, 18), "BMO"), p).status == "refused"


def test_refuse_unconfirmed_unless_allowed():
    p = prices([(dt.date(2026, 11, 17), 100.0), (dt.date(2026, 11, 18), 101.0)])
    r = realised_move(ev(dt.date(2026, 11, 18), "BMO", confirmed=False), p)
    assert r.status == "refused" and "unconfirmed" in r.refusal_reason
    r = realised_move(ev(dt.date(2026, 11, 18), "BMO", confirmed=False), p, allow_unconfirmed=True)
    assert r.status == "ok" and r.date_status == "unconfirmed"


def test_other_tickers_ignored_and_provenance_kept():
    p = pd.concat([prices([(dt.date(2026, 11, 17), 100.0), (dt.date(2026, 11, 18), 101.0)]),
                   prices([(dt.date(2026, 11, 17), 5.0), (dt.date(2026, 11, 18), 9.0)], ticker="OTHER")])
    r = realised_move(ev(dt.date(2026, 11, 18), "BMO"), p)
    assert r.simple_return == pytest.approx(0.01)
    assert r.source == "yfinance" and r.snapshot_ts is not None


# ---------------------------------------------------------------------------
# Comparison with the implied move
# ---------------------------------------------------------------------------


def test_compare_moves():
    c = compare_moves(-0.06, 0.05)            # |-6%| / 5% = 1.2
    assert c.move_ratio == pytest.approx(1.2) and c.exceeded is True
    c = compare_moves(0.02, 0.05)
    assert c.move_ratio == pytest.approx(0.4) and c.exceeded is False


def test_compare_moves_missing_inputs():
    c = compare_moves(0.02, float("nan"))
    assert math.isnan(c.move_ratio) and c.exceeded is None
    c = compare_moves(0.02, 0.0)
    assert math.isnan(c.move_ratio) and c.exceeded is None


def test_benchmark_42_percent():
    # If moves are normal with sd sigma and the implied move is the expected
    # absolute move sigma*sqrt(2/pi), then P(|X| > implied) = P(|Z| > 0.7979) = 0.4249.
    k = math.sqrt(2 / math.pi)
    assert round(k, 4) == 0.7979
    p = 2 * norm.sf(k)
    assert p == pytest.approx(0.42494, abs=1e-5)
    assert round(p, 3) == 0.425
    assert EXCEEDANCE_PROBABILITY_NORMAL == pytest.approx(p)
    # And by simulation, E|Z| = sqrt(2/pi):
    z = np.random.default_rng(0).standard_normal(2_000_000)
    assert np.mean(np.abs(z)) == pytest.approx(k, abs=2e-3)
    assert np.mean(np.abs(z) > k) == pytest.approx(0.4249, abs=2e-3)
