"""Tests for emc.data.rates (FRED DTB3 risk-free rate), offline with fake fetchers."""

from __future__ import annotations

import datetime as dt
import math

import pytest

from emc import settings
from emc.data.rates import RateLoader, discount_to_continuous, parse_fred_csv

CSV = "observation_date,DTB3\n2026-11-18,4.16\n2026-11-19,4.16\n2026-11-20,4.13\n2026-11-26,.\n2026-11-23,4.18\n"


def test_discount_yield_to_continuous_hand_worked():
    # d = 4% bank discount, 91-day bill: price = 1 - 0.04 * 91/360 = 0.989889
    # r = -ln(0.989889) * 365/91 = 0.040762
    r = discount_to_continuous(0.04)
    assert r == pytest.approx(-math.log(1 - 0.04 * 91 / 360) * 365 / 91)
    assert round(r, 6) == 0.040762


def test_parse_skips_missing_dots_and_sorts():
    s = parse_fred_csv(CSV)
    assert list(s.index) == [dt.date(2026, 11, 18), dt.date(2026, 11, 19), dt.date(2026, 11, 20), dt.date(2026, 11, 23)]
    assert s.iloc[-1] == pytest.approx(4.18)


def test_latest_on_or_before(tmp_path):
    calls = []
    loader = RateLoader(cache_dir=tmp_path, fetcher=lambda: calls.append(1) or CSV,
                        now=lambda: dt.datetime(2026, 11, 25, 12, tzinfo=dt.UTC))
    r = loader.get_rate(dt.date(2026, 11, 22))  # Sunday -> Friday 20th value 4.13
    assert r.rate_date == dt.date(2026, 11, 20)
    assert r.discount_yield == pytest.approx(0.0413)
    assert r.rate == pytest.approx(discount_to_continuous(0.0413))
    assert r.rate_source == "fred" and r.series == "DTB3"
    loader.get_rate(dt.date(2026, 11, 23))
    assert len(calls) == 1  # second call served from the fresh cache


def test_fallback_when_fred_unreachable_and_no_cache(tmp_path, caplog):
    def boom():
        raise OSError("offline")
    loader = RateLoader(cache_dir=tmp_path, fetcher=boom)
    r = loader.get_rate(dt.date(2026, 11, 23))
    assert r.rate_source == "fallback"
    assert r.rate == settings.FALLBACK_RISK_FREE_RATE
    assert r.rate_date is None
    assert "fallback" in caplog.text


def test_stale_cache_used_when_fred_unreachable(tmp_path):
    ok = RateLoader(cache_dir=tmp_path, fetcher=lambda: CSV, now=lambda: dt.datetime(2026, 11, 1, tzinfo=dt.UTC))
    ok.get_rate(dt.date(2026, 11, 20))

    def boom():
        raise OSError("offline")
    later = RateLoader(cache_dir=tmp_path, fetcher=boom, now=lambda: dt.datetime(2026, 12, 1, tzinfo=dt.UTC))
    r = later.get_rate(dt.date(2026, 11, 23))
    assert r.rate_source == "fred_cache" and r.rate_date == dt.date(2026, 11, 23)


def test_date_before_series_starts_falls_back(tmp_path):
    loader = RateLoader(cache_dir=tmp_path, fetcher=lambda: CSV)
    assert loader.get_rate(dt.date(2000, 1, 3)).rate_source == "fallback"


def test_settings_constants():
    assert settings.MAX_STRADDLE_REL_SPREAD == 0.10
    assert 0 < settings.FALLBACK_RISK_FREE_RATE < 0.2
