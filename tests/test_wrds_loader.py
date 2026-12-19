"""WRDS loader tests. No network: a fake connection answers the SQL with small hand-made tables."""

from __future__ import annotations

import datetime as dt
import re

import numpy as np
import pandas as pd
import pytest

from emc.data.loaders.wrds_loader import (
    PostgresConnection,
    WRDSConfigError,
    WRDSDataError,
    WRDSLoader,
    filter_quotes,
    ibes_timing,
    ibes_to_events,
    opprcd_to_quotes,
    quote_timestamp_utc,
)
from emc.data.schemas import EARNINGS_EVENTS_COLUMNS, OPTION_QUOTES_COLUMNS, validate_option_quotes

D = dt.date(2020, 3, 3)  # a Tuesday


def opp_row(exdate, cp, strike, bid, offer, iv=0.30, ss="0", date=D, secid=101):
    return {"secid": secid, "date": date, "exdate": exdate, "cp_flag": cp, "strike_price": int(strike * 1000),
            "best_bid": bid, "best_offer": offer, "volume": 10, "open_interest": 100,
            "impl_volatility": iv, "ss_flag": ss}


class FakeConn:
    """Answers the loader's queries from in-memory tables and records every call."""

    def __init__(self, secnmd, secprd, opprcd, ibes):
        self.secnmd, self.secprd, self.opprcd, self.ibes = secnmd, secprd, opprcd, ibes
        self.calls: list[str] = []

    def query(self, sql, params=None):
        params = params or {}
        self.calls.append(sql)
        if "optionm.secnmd" in sql:
            ids = set(self.secnmd.loc[self.secnmd["ticker"] == params["t"], "secid"])
            return self.secnmd[self.secnmd["secid"].isin(ids)].copy()
        if "max(date)" in sql:
            p = self.secprd[self.secprd["secid"] == params["s"]]
            return pd.DataFrame({"d": [max(p["date"]) if len(p) else None]})
        if "optionm.secprd" in sql:
            p = self.secprd
            keep = (p["secid"] == params["s"]) & np.array([params["a"] <= d <= params["b"] for d in p["date"]])
            return p.loc[keep, ["date", "close"]].copy()
        m = re.search(r"optionm\.opprcd(\d{4})", sql)
        if m:
            o = self.opprcd
            keep = (o["secid"] == params["s"]) & o["date"].isin(params["d"])
            keep &= np.array([(e - d).days <= params["n"] for e, d in zip(o["exdate"], o["date"], strict=True)])
            return o[keep].copy()
        if "ibes.actu_epsus" in sql:
            i = self.ibes
            return i[i["cusip"].isin(params["c"])].copy()
        raise AssertionError(f"unexpected SQL: {sql}")


@pytest.fixture
def fake():
    secnmd = pd.DataFrame({
        "secid": [101, 101, 999],
        "effect_date": [dt.date(2005, 1, 1), dt.date(2022, 6, 9), dt.date(1999, 1, 1)],
        "cusip": ["30303M10", "30303M10", "11111110"],
        "ticker": ["FB", "META", "META"],   # 999 used META long ago: must be ignored
        "issuer": ["FACEBOOK", "META PLATFORMS", "OLD META CO"],
    })
    secprd = pd.DataFrame({"secid": [101, 101], "date": [D, dt.date(2020, 3, 4)], "close": [100.0, 103.0]})
    e1, e2 = dt.date(2020, 3, 6), dt.date(2020, 3, 20)
    opprcd = pd.DataFrame([
        opp_row(e1, "C", 100, 2.00, 2.10),
        opp_row(e1, "P", 100, 1.90, 2.00, iv=-99.99),
        opp_row(e1, "C", 105, 0.40, 0.45),
        opp_row(e1, "P", 105, 5.00, 4.90),          # crossed -> dropped
        opp_row(e1, "C", 95, 0.00, 0.00),           # no bid, no offer
        opp_row(e1, "C", 100, 1.00, 1.10, ss="1"),  # adjusted contract -> dropped
        opp_row(e2, "C", 100, 3.00, 3.10),
        opp_row(dt.date(2020, 6, 19), "C", 100, 8.0, 8.2),  # beyond 60 days -> not fetched
    ])
    ibes = pd.DataFrame({
        "anndats": [dt.date(2020, 1, 29), dt.date(2020, 4, 29), dt.date(2020, 4, 29)],
        "anntims": ["16:05:00", "16:01:00", "16:01:00"],
        "pends": [dt.date(2019, 12, 31), dt.date(2020, 3, 31), dt.date(2020, 3, 31)],
        "cusip": ["30303M10"] * 3, "oftic": ["FB"] * 3,
    })
    return FakeConn(secnmd, secprd, opprcd, ibes)


# ---- pure mapping -----------------------------------------------------------


def test_quote_timestamp_is_one_minute_before_close():
    assert quote_timestamp_utc(dt.date(2020, 3, 3)) == pd.Timestamp("2020-03-03 20:59", tz="UTC")   # EST
    assert quote_timestamp_utc(dt.date(2020, 7, 1)) == pd.Timestamp("2020-07-01 19:59", tz="UTC")   # EDT
    assert quote_timestamp_utc(dt.date(2020, 11, 27)) == pd.Timestamp("2020-11-27 17:59", tz="UTC")  # early close
    with pytest.raises(WRDSDataError, match="not a trading day"):
        quote_timestamp_utc(dt.date(2020, 3, 7))  # Saturday


def test_opprcd_mapping_hand_example(fake):
    q, dropped = opprcd_to_quotes(fake.opprcd, ticker="meta", date=D, spot=100.0)
    validate_option_quotes(q)
    assert list(q.columns) == OPTION_QUOTES_COLUMNS
    assert dropped == {"non_standard": 1, "crossed": 1}
    call = q[(q["strike"] == 100.0) & (q["option_type"] == "C") & (q["expiry"] == dt.date(2020, 3, 6))].iloc[0]
    assert (call["bid"], call["ask"], call["implied_vol"]) == (2.00, 2.10, 0.30)
    put = q[(q["strike"] == 100.0) & (q["option_type"] == "P") & (q["expiry"] == dt.date(2020, 3, 6))].iloc[0]
    assert np.isnan(put["implied_vol"])          # -99.99 -> missing
    zero = q[q["strike"] == 95.0].iloc[0]
    assert zero["bid"] == 0.0 and np.isnan(zero["ask"])   # offer 0 = no offer
    assert (q["source"] == "wrds").all() and (q["ticker"] == "META").all()
    assert q["last"].isna().all()
    assert (q["snapshot_ts"] == pd.Timestamp("2020-03-03 20:59", tz="UTC")).all()


def test_opprcd_refuses_missing_spot(fake):
    with pytest.raises(WRDSDataError, match="no valid underlying close"):
        opprcd_to_quotes(fake.opprcd, ticker="META", date=D, spot=float("nan"))
    with pytest.raises(WRDSDataError):
        opprcd_to_quotes(fake.opprcd, ticker="META", date=D, spot=-50.0)


def test_filter_quotes_window_and_moneyness(fake):
    q, _ = opprcd_to_quotes(fake.opprcd, ticker="META", date=D, spot=100.0)
    f = filter_quotes(q, date=D, max_days=10, moneyness=0.04)
    # 10 days: only the 6 Mar expiry; ±4% of 100: strikes 96..104, so only 100.
    assert set(f["expiry"]) == {dt.date(2020, 3, 6)}
    assert set(f["strike"]) == {100.0}


@pytest.mark.parametrize("t, want", [
    ("07:00:00", "BMO"), ("09:29:59", "BMO"), ("09:30:00", "UNKNOWN"), ("12:00:00", "UNKNOWN"),
    ("16:00:00", "AMC"), ("16:05:00", "AMC"), ("00:00:00", "UNKNOWN"), (None, "UNKNOWN"),
    ("", "UNKNOWN"), ("nonsense", "UNKNOWN"), (dt.time(6, 0), "BMO"),
])
def test_ibes_timing(t, want):
    assert ibes_timing(t) == want


def test_ibes_to_events_dedupes_and_flags_disagreement():
    raw = pd.DataFrame({
        "anndats": [dt.date(2020, 1, 29), dt.date(2020, 4, 29), dt.date(2020, 4, 29), dt.date(2020, 7, 30)],
        "anntims": ["16:05:00", "16:01:00", "16:01:00", "08:00:00"],
    })
    ev = ibes_to_events(raw, ticker="meta")
    assert list(ev.columns) == EARNINGS_EVENTS_COLUMNS
    assert list(ev["timing"]) == ["AMC", "AMC", "BMO"]
    assert not ev["confirmed"].any() and (ev["source"] == "ibes").all()
    raw2 = pd.DataFrame({"anndats": [dt.date(2020, 4, 29)] * 2, "anntims": ["07:00:00", "16:01:00"]})
    assert ibes_to_events(raw2, ticker="X")["timing"].tolist() == ["UNKNOWN"]


# ---- loader with the fake connection ------------------------------------------


def test_secid_uses_company_that_holds_ticker_now(fake, tmp_path):
    ld = WRDSLoader(conn=fake, cache_dir=tmp_path)
    assert ld.secid("META") == 101
    assert ld.secid("FB") == 101          # same company before the rename
    assert ld.cusips("META") == ["30303M10"]
    with pytest.raises(WRDSDataError, match="not found"):
        ld.secid("ZZZZ")


def test_get_option_quotes_on_and_cache(fake, tmp_path):
    ld = WRDSLoader(conn=fake, cache_dir=tmp_path)
    q = ld.get_option_quotes_on("META", D, max_days=60, moneyness=0.25)
    assert set(q["expiry"]) == {dt.date(2020, 3, 6), dt.date(2020, 3, 20)}
    assert (q["underlying_price"] == 100.0).all()
    n = len(fake.calls)
    # Second call: everything comes from the parquet cache, no new SQL.
    q2 = ld.get_option_quotes_on("META", D, max_days=60, moneyness=0.25)
    assert len(fake.calls) == n
    pd.testing.assert_frame_equal(q, q2)
    # Offline loader on the same cache works without a connection.
    q3 = WRDSLoader(cache_dir=tmp_path, offline=True).get_option_quotes_on("META", D)
    pd.testing.assert_frame_equal(q, q3)


def test_get_option_quotes_refusals(fake, tmp_path):
    ld = WRDSLoader(conn=fake, cache_dir=tmp_path)
    with pytest.raises(WRDSDataError, match="not a trading day"):
        ld.get_option_quotes_on("META", dt.date(2020, 3, 7))
    with pytest.raises(WRDSDataError, match="no OptionMetrics quotes"):
        ld.get_option_quotes_on("META", dt.date(2020, 3, 5))
    with pytest.raises(WRDSDataError, match="offline"):
        WRDSLoader(cache_dir=tmp_path / "empty", offline=True).get_option_quotes_on("META", D)


def test_missing_spot_is_refused(fake, tmp_path):
    fake.secprd = fake.secprd[fake.secprd["date"] != D]
    with pytest.raises(WRDSDataError, match="no valid underlying close"):
        WRDSLoader(conn=fake, cache_dir=tmp_path).get_option_quotes_on("META", D)


def test_prefetch_batches_one_query_per_year(fake, tmp_path):
    d2 = dt.date(2020, 3, 4)
    fake.opprcd = pd.concat([fake.opprcd, pd.DataFrame([opp_row(dt.date(2020, 3, 6), "C", 100, 2.5, 2.6, date=d2)])])
    ld = WRDSLoader(conn=fake, cache_dir=tmp_path)
    ld.prefetch("META", [D, d2])
    assert sum("opprcd2020" in c for c in fake.calls) == 1
    assert len(ld.raw_chain("META", d2)) == 1


def test_latest_quotes_via_standard_interface(fake, tmp_path):
    fake.opprcd = pd.concat([fake.opprcd, pd.DataFrame([
        opp_row(dt.date(2020, 3, 6), "C", 100, 3.0, 3.1, date=dt.date(2020, 3, 4)),
        opp_row(dt.date(2020, 3, 6), "P", 100, 0.5, 0.6, date=dt.date(2020, 3, 4)),
    ])])
    q = WRDSLoader(conn=fake, cache_dir=tmp_path).get_option_quotes("META")
    assert len(q) == 2 and (q["underlying_price"] == 103.0).all()


def test_earnings_events_from_ibes(fake, tmp_path):
    ev = WRDSLoader(conn=fake, cache_dir=tmp_path).get_earnings_events("META")
    assert ev["announce_date"].tolist() == [dt.date(2020, 1, 29), dt.date(2020, 4, 29)]
    assert ev["timing"].tolist() == ["AMC", "AMC"]
    assert not ev["confirmed"].any()


def test_postgres_connection_needs_username_and_never_a_password(monkeypatch, tmp_path):
    monkeypatch.delenv("WRDS_USERNAME", raising=False)
    monkeypatch.setattr("emc.data.loaders.wrds_loader.get_setting", lambda name: None)
    with pytest.raises(WRDSConfigError, match="WRDS_USERNAME"):
        PostgresConnection()

    seen = {}

    class Cur:
        description = [("x",)]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params):
            seen["sql"] = sql

        def fetchall(self):
            return [(1,), (2,)]

    class Conn:
        def cursor(self):
            return Cur()

        def rollback(self):
            seen["rollback"] = True

        def close(self):
            pass

    def connect(**kw):
        seen["kw"] = kw
        return Conn()

    c = PostgresConnection(username="ridley", connect=connect)
    df = c.query("select 1 as x")
    assert df["x"].tolist() == [1, 2]
    assert seen["kw"]["host"] == "wrds-pgdata.wharton.upenn.edu" and seen["kw"]["port"] == 9737
    assert "password" not in seen["kw"]          # libpq reads it from pgpass
    assert seen["rollback"]


def test_secid_on_follows_reorganisations_and_renames(fake, tmp_path):
    # Disney-style: old secid 201 traded as DIS until a 2019 re-organisation moved
    # the ticker to new secid 202 (old one renamed). Meta-style: 101 renamed FB -> META.
    extra = pd.DataFrame({
        "secid": [201, 201, 202],
        "effect_date": [dt.date(1990, 1, 1), dt.date(2019, 3, 20), dt.date(2019, 3, 20)],
        "cusip": ["25468710", "25468799", "25468710"],
        "ticker": ["DIS", "TWDCO", "DIS"],
        "issuer": ["WALT DISNEY CO", "TWDC ENTERPRISES", "WALT DISNEY CO"],
    })
    fake.secnmd = pd.concat([fake.secnmd, extra], ignore_index=True)
    ld = WRDSLoader(conn=fake, cache_dir=tmp_path)
    assert ld.secid("DIS") == 202
    assert ld.secid_on("DIS", dt.date(2015, 5, 5)) == 201
    assert ld.secid_on("DIS", dt.date(2019, 3, 20)) == 202
    assert ld.secid_on("DIS", dt.date(2024, 1, 2)) == 202
    assert ld.study_secids("DIS") == [201, 202]
    assert ld.cusips("DIS") == ["25468710", "25468799"]
    # Meta: before the 2022 rename the ticker was FB, but it is the same company.
    assert ld.secid_on("META", dt.date(2015, 5, 5)) == 101


def test_chains_and_spot_use_the_secid_of_the_day(fake, tmp_path):
    old_day = dt.date(2015, 5, 5)
    fake.secnmd = pd.concat([fake.secnmd, pd.DataFrame({
        "secid": [201, 201, 202], "effect_date": [dt.date(1990, 1, 1), dt.date(2019, 3, 20), dt.date(2019, 3, 20)],
        "cusip": ["25468710", "25468799", "25468710"], "ticker": ["DIS", "TWDCO", "DIS"], "issuer": ["A", "B", "C"],
    })], ignore_index=True)
    fake.secprd = pd.concat([fake.secprd, pd.DataFrame({"secid": [201], "date": [old_day], "close": [110.0]})])
    fake.opprcd = pd.concat([fake.opprcd, pd.DataFrame([
        opp_row(dt.date(2015, 5, 8), "C", 110, 2.0, 2.1, date=old_day, secid=201),
        opp_row(dt.date(2015, 5, 8), "P", 110, 1.9, 2.0, date=old_day, secid=201),
    ])])
    q = WRDSLoader(conn=fake, cache_dir=tmp_path).get_option_quotes_on("DIS", old_day)
    assert len(q) == 2 and (q["underlying_price"] == 110.0).all() and (q["ticker"] == "DIS").all()
