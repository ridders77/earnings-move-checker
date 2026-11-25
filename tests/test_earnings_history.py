"""Offline tests for SEC confirmation of earnings dates (hand-worked cases)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from emc.data.loaders.earnings_history import (
    EarningsHistoryLoader,
    confirm_events,
    reaction_session,
    sec_timing,
)
from emc.data.schemas import EARNINGS_EVENTS_COLUMNS, validate_earnings_events
from emc.data.sec_edgar import FILING_COLUMNS, SecClient

from tests.test_sec_edgar import FakeSession

D = dt.date
ET = "America/New_York"


def events(*rows) -> pd.DataFrame:
    """rows: (date, timing) for ticker TEST from Yahoo."""
    return pd.DataFrame(
        {"ticker": "TEST", "announce_date": [r[0] for r in rows], "timing": [r[1] for r in rows],
         "source": "yfinance", "confirmed": False}
    )[EARNINGS_EVENTS_COLUMNS]


def filings(*accepted: str) -> pd.DataFrame:
    """accepted: ET wall-clock times like '2026-10-29 16:31'."""
    return pd.DataFrame(
        {"accession": [f"acc{i}" for i in range(len(accepted))], "form": "8-K",
         "filing_date": [pd.Timestamp(a).date() for a in accepted],
         "acceptance_et": [pd.Timestamp(a, tz=ET) for a in accepted], "items": "2.02,9.01"}
    )[FILING_COLUMNS]


# ---- building blocks ----------------------------------------------------------


@pytest.mark.parametrize("t, label", [("07:00", "BMO"), ("09:29", "BMO"), ("09:30", "INTRADAY"),
                                      ("15:59", "INTRADAY"), ("16:00", "AMC"), ("16:31", "AMC")])
def test_sec_timing(t, label):
    assert sec_timing(pd.Timestamp(f"2026-10-29 {t}", tz=ET)) == label


def test_reaction_session():
    assert reaction_session(D(2026, 10, 29), "BMO") == D(2026, 10, 29)
    assert reaction_session(D(2026, 10, 29), "AMC") == D(2026, 10, 30)
    assert reaction_session(D(2026, 10, 30), "AMC") == D(2026, 11, 2)    # Friday AMC -> Monday
    assert reaction_session(D(2026, 11, 25), "AMC") == D(2026, 11, 27)   # over Thanksgiving
    assert reaction_session(D(2026, 10, 29), "UNKNOWN") is None


# ---- matching cases -----------------------------------------------------------


def one(ev, fl):
    out, audit = confirm_events(ev, fl)
    validate_earnings_events(out)
    return out.iloc[0], audit.iloc[0]


def test_same_day_agreement():
    r, a = one(events((D(2026, 10, 29), "AMC")), filings("2026-10-29 16:31"))
    assert (r.announce_date, r.timing, r.source, r.confirmed) == (D(2026, 10, 29), "AMC", "sec_8k", True)
    assert a.conflict is None and a.accession == "acc0"


def test_same_day_conflict_sec_wins_and_is_logged(caplog):
    r, a = one(events((D(2026, 10, 29), "BMO")), filings("2026-10-29 16:31"))
    assert (r.timing, r.source) == ("AMC", "sec_8k")
    assert "yahoo BMO, sec AMC" in a.conflict
    assert "SEC wins" in caplog.text


def test_unknown_filled_without_conflict():
    r, a = one(events((D(2026, 10, 29), "UNKNOWN")), filings("2026-10-29 07:00"))
    assert (r.timing, r.confirmed) == ("BMO", True) and a.conflict is None


def test_next_morning_filing_consistent_with_amc():
    # Release Thu AMC (Yahoo), 8-K accepted Fri 07:00. Same reaction session (Fri): keep Yahoo's label.
    r, a = one(events((D(2026, 10, 29), "AMC")), filings("2026-10-30 07:00"))
    assert (r.announce_date, r.timing, r.source) == (D(2026, 10, 29), "AMC", "yfinance+sec_8k")
    assert a.day_offset == 1 and a.conflict is None


def test_off_by_one_inconsistent_sec_wins_date_and_timing():
    # Yahoo: Thu BMO (reacts Thu). SEC: Fri 16:30 AMC (reacts Mon). SEC wins.
    r, a = one(events((D(2026, 10, 29), "BMO")), filings("2026-10-30 16:30"))
    assert (r.announce_date, r.timing, r.source) == (D(2026, 10, 30), "AMC", "sec_8k")
    assert a.conflict.startswith("date/timing")


def test_no_filing_within_one_day_stays_unconfirmed():
    r, a = one(events((D(2026, 10, 29), "AMC")), filings("2026-10-31 16:30", "2026-10-27 16:30"))
    assert (r.confirmed, r.source, r.timing) == (False, "yfinance", "AMC")
    assert a.accession is None


def test_intraday_filing_after_bmo_release_is_consistent():
    r, _ = one(events((D(2026, 10, 29), "BMO")), filings("2026-10-29 11:15"))
    assert (r.timing, r.source, r.confirmed) == ("BMO", "yfinance+sec_8k", True)


def test_intraday_filing_contradicting_amc_gives_unknown():
    # Filed 11:15 but Yahoo says released after the close: impossible, so timing UNKNOWN (no guess).
    r, a = one(events((D(2026, 10, 29), "AMC")), filings("2026-10-29 11:15"))
    assert (r.timing, r.confirmed, r.source) == ("UNKNOWN", True, "sec_8k")
    assert "intraday" in a.conflict


def test_closest_filing_preferred_and_used_once():
    ev = events((D(2026, 10, 29), "AMC"), (D(2027, 1, 28), "AMC"))
    fl = filings("2026-10-28 16:30", "2026-10-29 16:30")
    out, audit = confirm_events(ev, fl)
    assert audit["accession"].tolist()[0] == "acc1"     # same-day beats day-before
    assert audit["accession"].isna().tolist() == [False, True]
    assert out["confirmed"].tolist() == [True, False]


def test_no_filings_at_all():
    out, audit = confirm_events(events((D(2026, 10, 29), "AMC")), pd.DataFrame(columns=FILING_COLUMNS))
    assert not out["confirmed"].any() and len(audit) == 1


# ---- loader -----------------------------------------------------------------------


def yahoo_frame(times: list[str]) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(times), name="Earnings Date").tz_localize(ET)
    return pd.DataFrame({"EPS Estimate": 1.0}, index=idx)


def test_loader_confirms_with_fixture(tmp_path):
    sec = SecClient(cache_dir=tmp_path, session=FakeSession())
    yahoo = lambda t: yahoo_frame(["2026-10-29 16:00", "2026-07-30 16:00", "2026-01-29 16:00",
                                    "2025-10-30 06:00", "2027-01-28 16:00"])
    ld = EarningsHistoryLoader(sec=sec, cache_dir=tmp_path, yahoo=yahoo)
    ev, audit = ld.get_events_with_audit("TEST")
    assert list(ev.columns) == EARNINGS_EVENTS_COLUMNS
    assert ev["confirmed"].tolist() == [True, True, True, True, False]  # upcoming 2027 one unconfirmed
    assert ev["timing"].tolist() == ["BMO", "AMC", "AMC", "AMC", "AMC"]
    assert ld.sec_error is None


def test_loader_sec_unavailable_leaves_all_unconfirmed(tmp_path, caplog):
    sec = SecClient(cache_dir=tmp_path, session=FakeSession(403))
    ld = EarningsHistoryLoader(sec=sec, cache_dir=tmp_path, yahoo=lambda t: yahoo_frame(["2026-10-29 16:00"]))
    ev = ld.get_earnings_events("TEST")
    assert not ev["confirmed"].any() and (ev["source"] == "yfinance").all()
    assert "403" in ld.sec_error and "left unconfirmed" in caplog.text


@pytest.mark.network
def test_live_aapl_history_has_12_past_events(tmp_path):
    ev = EarningsHistoryLoader(sec=SecClient(cache_dir=tmp_path), cache_dir=tmp_path).get_earnings_events("AAPL")
    past = [d for d in ev["announce_date"] if d < dt.date.today()]
    assert len(past) >= 12
