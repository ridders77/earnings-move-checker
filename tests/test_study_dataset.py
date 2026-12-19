"""End-to-end study rows on synthetic WRDS data (Black-Scholes chains, fake SQL connection)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from emc.data.calendar import ET
from emc.data.loaders.wrds_loader import WRDSLoader
from emc.data.rates import RateResult
from emc.data.sec_edgar import FILING_COLUMNS
from emc.study.dataset import (
    StudyInputs,
    build_dataset,
    effective_expiry,
    shift_trading_days,
)
from emc.study.straddle_returns import StraddleQuote, hold_to_expiry_return, straddle_return
from tests.test_realised_move import prices as price_table
from tests.test_wrds_loader import FakeConn

d = dt.date
CLOSE_UTC = {  # 15:59 ET in UTC (EST before 8 Mar 2020)
    day: pd.Timestamp(f"{day} 20:59", tz="UTC")
    for day in (d(2020, 2, 27), d(2020, 3, 3), d(2020, 3, 4), d(2020, 3, 5))
}
SPOT = {d(2020, 2, 27): 100.0, d(2020, 3, 2): 100.0, d(2020, 3, 3): 100.0, d(2020, 3, 4): 106.0,
        d(2020, 3, 5): 100.0, d(2020, 3, 6): 97.0, d(2020, 3, 13): 105.0}
STRIKES = [90, 95, 100, 105, 110]
EXPIRIES = {d(2020, 3, 6): 0.60, d(2020, 3, 13): 0.45}


def test_helpers():
    assert shift_trading_days(d(2020, 3, 3), 3) == d(2020, 2, 27)
    assert shift_trading_days(d(2020, 3, 3), 0) == d(2020, 3, 3)
    assert effective_expiry(d(2014, 1, 18)) == d(2014, 1, 17)  # old Saturday expiry -> Friday


@pytest.fixture
def setup(make_chain, tmp_path):
    chains = {day: make_chain(ts, SPOT[day], EXPIRIES, 0.01, STRIKES, half_spread=0.02, source="wrds")
              for day, ts in CLOSE_UTC.items()}
    opp = []
    for day, ch in chains.items():
        for r in ch.itertuples(index=False):
            opp.append({"secid": 1, "date": day, "exdate": r.expiry, "cp_flag": r.option_type,
                        "strike_price": int(r.strike * 1000), "best_bid": max(r.bid, 0.0), "best_offer": r.ask,
                        "volume": 5, "open_interest": 50, "impl_volatility": -99.99, "ss_flag": "0"})
    secnmd = pd.DataFrame({"secid": [1], "effect_date": [d(2000, 1, 1)], "cusip": ["12345678"],
                           "ticker": ["TEST"], "issuer": ["TEST CO"]})
    secprd = pd.DataFrame({"secid": 1, "date": list(SPOT), "close": list(SPOT.values())})
    ibes = pd.DataFrame({
        "anndats": [d(2020, 1, 28), d(2020, 3, 3), d(2020, 3, 6)],
        "anntims": ["16:05:00", "16:05:00", "07:00:00"],
        "pends": [d(2019, 12, 31)] * 3, "cusip": ["12345678"] * 3, "oftic": ["TEST"] * 3,
    })
    conn = FakeConn(secnmd, secprd, pd.DataFrame(opp), ibes)
    filings = pd.DataFrame({  # 8-Ks confirm the March events only; January stays unconfirmed
        "accession": ["a1", "a2"], "form": ["8-K", "8-K"], "filing_date": [d(2020, 3, 3), d(2020, 3, 6)],
        "acceptance_et": [pd.Timestamp("2020-03-03 16:10", tz=ET), pd.Timestamp("2020-03-06 07:00", tz=ET)],
        "items": ["2.02", "2.02"],
    })[FILING_COLUMNS]
    closes = [(day, s) for day, s in SPOT.items()]
    inputs = StudyInputs(
        wrds=WRDSLoader(conn=conn, cache_dir=tmp_path),
        prices=lambda t: price_table(closes, ticker=t),
        filings=lambda t, since: filings,
        rate=lambda day: RateResult(0.01, "given", None, None),
    )
    return inputs, chains


def leg(chain, expiry, k, opt):
    r = chain[(chain["expiry"] == expiry) & (chain["strike"] == k) & (chain["option_type"] == opt)].iloc[0]
    return float(r["bid"]), float(r["ask"])


def test_amc_event_rows(setup):
    inputs, chains = setup
    events, audit, tlog = build_dataset(["TEST"], inputs, start=d(2020, 1, 1), end=d(2020, 12, 31),
                                        entry_offsets=(0, 3))
    assert tlog.iloc[0]["status"] == "ok"
    # January event is unconfirmed (no 8-K) and left out; two March events x two offsets.
    assert len(events) == 4
    assert sorted(audit["source"]) == ["ibes", "sec_8k", "sec_8k"]

    r = events[(events["announce_date"] == d(2020, 3, 3)) & (events["entry_offset"] == 0)].iloc[0]
    assert (r["date0"], r["date1"], r["entry_date"]) == (d(2020, 3, 3), d(2020, 3, 4), d(2020, 3, 3))
    assert r["implied_status"] == "ok" and r["two_expiry_status"] == "ok"
    assert r["expiry1"] == d(2020, 3, 6) and r["strike"] == 100.0
    # Hand check: implied = (call mid + put mid) / spot from the synthetic chain.
    cb, ca = leg(chains[d(2020, 3, 3)], d(2020, 3, 6), 100, "C")
    pb, pa = leg(chains[d(2020, 3, 3)], d(2020, 3, 6), 100, "P")
    assert r["implied_straddle"] == pytest.approx(((cb + ca) / 2 + (pb + pa) / 2) / 100.0)
    # Realised: 100 -> 106 = +6%.
    assert r["realised_return"] == pytest.approx(0.06)
    assert r["ratio_straddle"] == pytest.approx(0.06 / r["implied_straddle"])
    # Trade: exit at 4 Mar quotes of the same call and put.
    entry = StraddleQuote(cb, ca, pb, pa)
    xcb, xca = leg(chains[d(2020, 3, 4)], d(2020, 3, 6), 100, "C")
    xpb, xpa = leg(chains[d(2020, 3, 4)], d(2020, 3, 6), 100, "P")
    exit_ = StraddleQuote(xcb, xca, xpb, xpa)
    assert r["exit_how"] == "quotes"
    for side in ("long", "short"):
        for pricing in ("mid", "cross"):
            assert r[f"ret_{side}_{pricing}"] == pytest.approx(straddle_return(entry, exit_, side, pricing))
    # Hold to expiry: S on 6 Mar = 97 -> payoff |97 - 100| = 3.
    assert r["spot_at_expiry"] == 97.0
    assert r["hold_long_cross"] == pytest.approx(hold_to_expiry_return(entry, 100.0, 97.0, "long", "cross"))
    assert r["ret_long_mid"] > 0  # a 6% move on a ~5% implied: the long straddle made money

    r3 = events[(events["announce_date"] == d(2020, 3, 3)) & (events["entry_offset"] == 3)].iloc[0]
    assert r3["entry_date"] == d(2020, 2, 27) and r3["implied_status"] == "ok"


def test_bmo_event_exits_at_intrinsic_on_expiry_day(setup):
    inputs, _ = setup
    events, _, _ = build_dataset(["TEST"], inputs, start=d(2020, 3, 5), end=d(2020, 3, 31), entry_offsets=(0,))
    r = events[events["announce_date"] == d(2020, 3, 6)].iloc[0]
    assert r["timing"] == "BMO" and (r["date0"], r["date1"]) == (d(2020, 3, 5), d(2020, 3, 6))
    assert r["expiry1"] == d(2020, 3, 6)      # BMO on D: an expiry on D already sees the news
    assert r["exit_how"] == "intrinsic"
    # Close 97 vs K = 100: call worth 0, put worth 3.
    assert (r["exit_call_bid"], r["exit_put_bid"]) == (0.0, 3.0)
    assert r["ret_long_mid"] == pytest.approx(r["hold_long_mid"])


def test_missing_chain_is_a_reason_not_a_crash(setup):
    inputs, _ = setup
    # Entry offset 1 for the AMC event is 2 Mar, a day with no chain stored: refused with a reason.
    events, _, _ = build_dataset(["TEST"], inputs, start=d(2020, 3, 1), end=d(2020, 3, 4), entry_offsets=(1,))
    r = events.iloc[0]
    assert r["entry_date"] == d(2020, 3, 2)
    assert "no OptionMetrics quotes" in r["implied_reason"]
    assert np.isnan(r.get("implied_straddle", np.nan))


def test_unknown_ticker_is_logged(setup):
    inputs, _ = setup
    events, _, tlog = build_dataset(["NOPE"], inputs)
    assert events.empty
    assert tlog.iloc[0]["status"] == "failed" and "not found" in tlog.iloc[0]["reason"]


def test_split_inside_the_trade_refuses_it(setup):
    from emc.study.dataset import split_between

    inputs, _ = setup
    base = inputs.prices

    def with_split(t):
        p = base(t).copy()
        p.loc[[x == d(2020, 3, 4) for x in p["date"]], "split_ratio"] = 7.0
        return p

    assert split_between(with_split("TEST"), "TEST", d(2020, 3, 3), d(2020, 3, 6)) == 7.0
    assert split_between(with_split("TEST"), "TEST", d(2020, 3, 4), d(2020, 3, 6)) is None  # on entry day: not inside
    inputs.prices = with_split
    events, _, _ = build_dataset(["TEST"], inputs, start=d(2020, 3, 1), end=d(2020, 3, 4), entry_offsets=(0,))
    r = events.iloc[0]
    assert r["implied_status"] == "ok"                 # the implied move is unaffected
    assert "stock split 7:1" in r["trade_reason"]
    assert np.isnan(r.get("ret_long_mid", np.nan)) and np.isnan(r.get("hold_long_mid", np.nan))


def test_predecessor_ciks_are_searched():
    from emc.study.dataset import filings_with_predecessors

    calls = []

    class Sec:
        def earnings_filings(self, ticker, since, cik=None):
            calls.append(cik)
            acc = "new" if cik is None else f"old{cik}"
            return pd.DataFrame({"accession": [acc, "dup"], "form": ["8-K"] * 2, "filing_date": [d(2020, 1, 1)] * 2,
                                 "acceptance_et": [pd.Timestamp("2020-01-01 07:00", tz=ET)] * 2,
                                 "items": ["2.02"] * 2})[FILING_COLUMNS]

    f = filings_with_predecessors(Sec())("DIS", d(2010, 1, 1))
    assert calls == [None, 1001039]
    assert sorted(f["accession"]) == ["dup", "new", "old1001039"]   # duplicates removed
    calls.clear()
    filings_with_predecessors(Sec())("AAPL", d(2010, 1, 1))
    assert calls == [None]
