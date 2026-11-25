"""Offline tests for the stage 2 done-check helpers."""

from __future__ import annotations

import datetime as dt

import pandas as pd

from emc.data.calendar import ET
from scripts.post_event_check import status_for
from scripts.stage2_check import market_open, pick, rank_candidates

D = dt.date


def test_rank_and_pick(make_chain):
    snap = pd.Timestamp(dt.datetime(2026, 11, 25, 12, tzinfo=ET))
    strikes = [90.0, 95.0, 100.0, 105.0, 110.0]
    q = pd.concat([
        make_chain(snap, 100.0, {D(2026, 12, 4): 0.6, D(2026, 12, 11): 0.5}, 0.04, strikes, ticker="AAA"),
        make_chain(snap, 100.0, {D(2026, 12, 4): 0.6, D(2026, 12, 11): 0.5}, 0.04, strikes, ticker="BBB"),
        make_chain(snap, 100.0, {D(2026, 12, 4): 0.6}, 0.04, strikes, ticker="CCC"),          # one expiry only
        make_chain(snap, 100.0, {D(2026, 12, 4): 0.6, D(2026, 12, 11): 0.5}, 0.04, strikes, ticker="DDD"),
    ], ignore_index=True)
    q.loc[q["ticker"] == "BBB", "open_interest"] = 5000.0
    earnings = pd.DataFrame({
        "ticker": ["AAA", "BBB", "CCC", "DDD", "EEE"],
        "announce_date": [D(2026, 12, 2), D(2026, 12, 3), D(2026, 12, 2), D(2026, 12, 21), D(2026, 12, 2)],
        "timing": ["AMC", "BMO", "AMC", "AMC", "UNKNOWN"],
        "source": "snapshot", "confirmed": False,
    })
    r = rank_candidates(earnings, q, today=D(2026, 11, 25))
    assert list(r["ticker"]) == ["BBB", "AAA"]        # CCC: 1 expiry; DDD: after 19 Dec; EEE: UNKNOWN
    assert (r.iloc[1]["expiry1"], r.iloc[1]["expiry2"]) == (D(2026, 12, 4), D(2026, 12, 11))
    p = pick(r)
    assert set(p["timing"]) == {"AMC", "BMO"}


def test_market_open():
    assert market_open(dt.datetime(2026, 11, 25, 15, tzinfo=ET))
    assert not market_open(dt.datetime(2026, 11, 26, 11, tzinfo=ET))   # Thanksgiving
    assert not market_open(dt.datetime(2026, 11, 27, 13, 30, tzinfo=ET))  # after the early close


def test_post_event_not_yet_then_ready():
    ev = {"ticker": "AVGO", "announce_date": "2026-12-09", "timing": "AMC"}
    state, d1 = status_for(ev, dt.datetime(2026, 11, 25, 20, tzinfo=dt.UTC))
    assert (state, d1) == ("not yet", D(2026, 12, 10))
    # 10 Dec close + 2 h settle = 18:00 ET = 23:00 UTC
    assert status_for(ev, dt.datetime(2026, 12, 10, 22, 59, tzinfo=dt.UTC))[0] == "not yet"
    assert status_for(ev, dt.datetime(2026, 12, 10, 23, 1, tzinfo=dt.UTC))[0] == "ready"
