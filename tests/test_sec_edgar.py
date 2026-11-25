"""Offline tests for the SEC EDGAR client, using hand-written JSON fixtures (fictional CIK 42)."""

from __future__ import annotations

import datetime as dt
import json
import shutil
import time
from pathlib import Path

import pandas as pd
import pytest

from emc.data.sec_edgar import (
    MIN_INTERVAL_S,
    SecClient,
    SecUnavailable,
    acceptance_to_et,
    parse_company_tickers,
    parse_submissions,
    sec_user_agent,
)

FIX = Path(__file__).parent / "fixtures" / "sec"


class FakeResponse:
    def __init__(self, status: int, payload=None, text: str = "") -> None:
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        return self._payload


class FakeSession:
    """Serves fixture files by URL basename; records every URL requested."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.urls: list[str] = []

    def get(self, url, timeout):
        self.urls.append(url)
        if self.status != 200:
            return FakeResponse(self.status, text="<p>Reference ID: 0.abc.123</p>")
        return FakeResponse(200, json.loads((FIX / url.rsplit("/", 1)[1]).read_text()))


def test_user_agent_comes_from_setting(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "Jane Doe jane@uni.example.org")
    assert SecClient().session.headers["User-Agent"] == "Jane Doe jane@uni.example.org"


@pytest.mark.parametrize("value, why", [
    ("", "not set"),
    ("Jane Doe", "no contact e-mail"),
    ("Ridley Dawrant YOUR.REAL@EMAIL", "placeholder"),
])
def test_unusable_user_agent_is_refused(monkeypatch, tmp_path, value, why):
    monkeypatch.setenv("SEC_USER_AGENT", value)
    with pytest.raises(SecUnavailable, match=why):
        sec_user_agent()
    # The client refuses before any request is sent.
    with pytest.raises(SecUnavailable, match=why):
        SecClient(cache_dir=tmp_path).get_json("https://www.sec.gov/x.json", "x.json", None)


def test_parse_company_tickers():
    m = parse_company_tickers(json.loads((FIX / "company_tickers.json").read_text()))
    assert m == {"TEST": 42, "AAPL": 320193}


def test_acceptance_time_is_utc_converted_to_eastern():
    ts = acceptance_to_et("2026-10-29T20:31:02.000Z")
    assert str(ts.tz) == "America/New_York"
    assert (ts.hour, ts.minute) == (16, 31)          # 20:31 UTC - 4 h (EDT) = 16:31 ET


def test_acceptance_time_real_aapl_pair_across_dst():
    # Hand-checked on Apple's real 8-Ks (accessions 0000320193-26-000018 and -000024).
    # Apple releases at 16:30 ET every quarter; in UTC that is 20:30 under EDT (UTC-4)
    # and 21:30 under EST (UTC-5, from 1 Nov 2026). Both must come back as 16:30 ET.
    jul = acceptance_to_et("2026-07-30T20:30:28.000Z")
    nov = acceptance_to_et("2026-11-02T21:30:23.000Z")
    assert (jul.date(), jul.hour, jul.minute) == (dt.date(2026, 7, 30), 16, 30)
    assert (nov.date(), nov.hour, nov.minute) == (dt.date(2026, 11, 2), 16, 30)


def test_acceptance_late_evening_utc_belongs_to_previous_et_day():
    # 01:52 UTC on 4 Aug 2006 = 21:52 EDT on 3 Aug: the date changes too.
    ts = acceptance_to_et("2006-08-04T01:52:48.000Z")
    assert (ts.date(), ts.hour, ts.minute) == (dt.date(2006, 8, 3), 21, 52)


def test_parse_submissions_keeps_only_original_8k_with_item_202():
    block = json.loads((FIX / "CIK0000000042.json").read_text())["filings"]["recent"]
    f = parse_submissions(block)
    # Kept: the two 8-Ks with 2.02. Dropped: Form 4, 8-K/A, 8-K with only 5.02.
    assert f["accession"].tolist() == ["0000000042-26-000002", "0000000042-26-000005"]
    assert f["filing_date"].tolist() == [dt.date(2026, 7, 30), dt.date(2026, 10, 29)]


def test_parse_submissions_warns_on_impossible_time(caplog):
    block = {"accessionNumber": ["x"], "filingDate": ["2026-01-02"], "acceptanceDateTime": ["2026-01-02T09:00:00.000Z"],
             "form": ["8-K"], "items": ["2.02"]}
    parse_submissions(block)  # 09:00 UTC = 04:00 EST, before EDGAR opens
    assert "convention may have changed" in caplog.text


def test_earnings_filings_reads_older_page_and_caches(tmp_path):
    sess = FakeSession()
    c = SecClient(cache_dir=tmp_path, session=sess)
    f = c.earnings_filings("TEST", since=dt.date(2025, 10, 1))
    assert f["accession"].tolist() == [
        "0000000042-25-000009", "0000000042-26-000000", "0000000042-26-000002", "0000000042-26-000005"]
    assert len(sess.urls) == 3  # tickers, main submissions, one older page
    # Every response cached: a second client makes no requests at all.
    sess2 = FakeSession()
    SecClient(cache_dir=tmp_path, session=sess2).earnings_filings("TEST", since=dt.date(2025, 10, 1))
    assert sess2.urls == []
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "CIK0000000042-submissions-001.json", "CIK0000000042.json", "company_tickers.json"]


def test_older_page_skipped_when_not_needed(tmp_path):
    sess = FakeSession()
    f = SecClient(cache_dir=tmp_path, session=sess).earnings_filings("TEST", since=dt.date(2026, 6, 1))
    assert len(sess.urls) == 2
    assert all(a.date() >= dt.date(2026, 6, 1) for a in f["acceptance_et"])


def test_refusal_without_cache_raises_with_reference(tmp_path):
    with pytest.raises(SecUnavailable, match=r"HTTP 403 \(SEC reference 0.abc.123\)"):
        SecClient(cache_dir=tmp_path, session=FakeSession(403)).cik("TEST")


def test_refusal_stops_further_requests(tmp_path):
    sess = FakeSession(403)
    c = SecClient(cache_dir=tmp_path, session=sess)
    for _ in range(3):
        with pytest.raises(SecUnavailable):
            c.cik("TEST")
    assert len(sess.urls) == 1  # only the first request went out


def test_refusal_with_stale_cache_uses_cache(tmp_path, caplog):
    shutil.copy(FIX / "company_tickers.json", tmp_path / "company_tickers.json")
    old = time.time() - 30 * 86400
    import os
    os.utime(tmp_path / "company_tickers.json", (old, old))
    sess = FakeSession(403)
    assert SecClient(cache_dir=tmp_path, session=sess).cik("TEST") == 42
    assert len(sess.urls) == 1 and "using cached copy" in caplog.text


def test_offline_mode_never_requests(tmp_path):
    sess = FakeSession()
    with pytest.raises(SecUnavailable, match="offline"):
        SecClient(cache_dir=tmp_path, session=sess, offline=True).cik("TEST")
    assert sess.urls == []


def test_unknown_ticker_keyerror(tmp_path):
    with pytest.raises(KeyError):
        SecClient(cache_dir=tmp_path, session=FakeSession()).cik("ZZZZ")


def test_rate_limit_spacing(tmp_path):
    sess = FakeSession()
    c = SecClient(cache_dir=tmp_path, session=sess)
    t0 = time.monotonic()
    for i in range(4):
        c.get_json("https://www.sec.gov/files/company_tickers.json", f"t{i}.json", None)
    # 4 requests need at least 3 gaps of MIN_INTERVAL_S (<= 10 requests/second).
    assert time.monotonic() - t0 >= 3 * MIN_INTERVAL_S * 0.95
    assert MIN_INTERVAL_S >= 0.1


@pytest.mark.network
def test_live_sec_aapl_cik(tmp_path):
    try:
        assert SecClient(cache_dir=tmp_path).cik("AAPL") == 320193
    except SecUnavailable as exc:
        pytest.skip(f"SEC refused or unreachable: {exc}")
