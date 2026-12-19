"""Tests for emc.maths.implied_move (straddle and two-expiry methods)."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from emc.data.calendar import ET
from emc.maths.implied_move import (
    EarningsEvent,
    check_quote_legs,
    check_snapshot_window,
    eligible_expiries,
    implied_move_for_event,
    straddle_implied_move,
    two_expiry_split,
)

SQRT_2_OVER_PI = math.sqrt(2 / math.pi)

# Snapshot Wed 18 Nov 2026 15:00 ET (market open). Event AMC Thu 19 Nov:
# the first eligible expiry is on/after Fri 20 Nov.
SNAP = pd.Timestamp(dt.datetime(2026, 11, 18, 15, 0, tzinfo=ET)).tz_convert("UTC")
D = dt.date(2026, 11, 19)
E_D = dt.date(2026, 11, 19)      # daily expiry on the announcement day: excluded for AMC
E1 = dt.date(2026, 11, 20)
E2 = dt.date(2026, 11, 27)
STRIKES = [90.0, 92.5, 95.0, 97.5, 100.0, 102.5, 105.0, 107.5, 110.0]
RATE = 0.04


def amc_event(confirmed=True):
    return EarningsEvent("TEST", D, "AMC", "test", confirmed)


@pytest.fixture
def chain(make_chain):
    return make_chain(SNAP, 100.0, {E_D: 0.30, E1: 0.70, E2: 0.50}, RATE, STRIKES)


# ---------------------------------------------------------------------------
# Pure formulas
# ---------------------------------------------------------------------------


def test_straddle_hand_worked():
    # (4.10 + 3.90) / 100 = 0.0800
    assert straddle_implied_move(4.10, 3.90, 100.0) == pytest.approx(0.08)


def test_two_expiry_hand_worked():
    # sigma1 = 0.60, T1 = 5/252 ; sigma2 = 0.45, T2 = 10/252
    # total variances: 0.36*5/252 = 1.8/252 ; 0.2025*10/252 = 2.025/252
    # s^2 = (2.025 - 1.8)/252 / (5/252) = 0.225/5 = 0.045
    # E = 1.8/252 - 0.045*5/252 = 1.575/252 = 0.00625
    # sqrt(E) = 0.0790569 ; expected |move| = 0.0790569 * 0.7978846 = 0.0630783
    r = two_expiry_split(0.60, 5 / 252, 0.45, 10 / 252)
    assert r.status == "ok"
    assert r.s2 == pytest.approx(0.045)
    assert r.E == pytest.approx(0.00625)
    assert round(r.sqrt_E, 7) == 0.0790569
    assert round(r.expected_abs_move, 7) == 0.0630783
    assert r.s == pytest.approx(math.sqrt(0.045))
    # E also equals T1 T2 (sigma1^2 - sigma2^2) / (T2 - T1)
    t1, t2 = 5 / 252, 10 / 252
    assert r.E == pytest.approx(t1 * t2 * (0.36 - 0.2025) / (t2 - t1))


def test_two_expiry_refuses_when_e_not_positive():
    r = two_expiry_split(0.30, 5 / 252, 0.40, 10 / 252)
    assert r.status == "refused" and "E" in r.refusal_reason
    assert r.E < 0                      # value kept for the audit, never clipped
    assert math.isnan(r.expected_abs_move)


def test_two_expiry_refuses_when_s2_not_positive():
    r = two_expiry_split(0.90, 5 / 252, 0.30, 10 / 252)
    assert r.status == "refused" and "s^2" in r.refusal_reason


def test_two_expiry_refuses_when_expiries_less_than_one_day_apart():
    r = two_expiry_split(0.60, 5 / 252, 0.45, 5.5 / 252)
    assert r.status == "refused" and "trading day" in r.refusal_reason


# ---------------------------------------------------------------------------
# Event-window rules
# ---------------------------------------------------------------------------


def test_eligible_expiries_amc_excludes_announcement_day():
    assert eligible_expiries(D, "AMC", [E_D, E1, E2]) == [E1, E2]


def test_eligible_expiries_bmo_includes_announcement_day():
    assert eligible_expiries(D, "BMO", [dt.date(2026, 11, 18), E_D, E1]) == [E_D, E1]


def test_amc_friday_first_eligible_is_monday():
    fri = dt.date(2026, 11, 20)
    assert eligible_expiries(fri, "AMC", [fri, dt.date(2026, 11, 23)]) == [dt.date(2026, 11, 23)]


def test_snapshot_after_amc_close_refused():
    late = pd.Timestamp(dt.datetime(2026, 11, 19, 16, 30, tzinfo=ET))
    assert check_snapshot_window(D, "AMC", late) is not None
    ok = pd.Timestamp(dt.datetime(2026, 11, 19, 15, 0, tzinfo=ET))
    assert check_snapshot_window(D, "AMC", ok) is None


def test_snapshot_on_bmo_day_refused():
    same_day = pd.Timestamp(dt.datetime(2026, 11, 19, 8, 0, tzinfo=ET))
    assert check_snapshot_window(D, "BMO", same_day) is not None
    day_before = pd.Timestamp(dt.datetime(2026, 11, 18, 15, 0, tzinfo=ET))
    assert check_snapshot_window(D, "BMO", day_before) is None


def test_snapshot_after_announcement_refused_end_to_end(chain):
    late = chain.copy()
    late["snapshot_ts"] = pd.Timestamp(dt.datetime(2026, 11, 20, 15, 0, tzinfo=ET)).tz_convert("UTC")
    res = implied_move_for_event(amc_event(), late, rate=RATE)
    for r in res.values():
        assert r.status == "refused" and "after" in r.refusal_reason


def test_unknown_timing_refused(chain):
    ev = EarningsEvent("TEST", D, "UNKNOWN", "test", True)
    for r in implied_move_for_event(ev, chain, rate=RATE).values():
        assert r.status == "refused" and "UNKNOWN" in r.refusal_reason


# ---------------------------------------------------------------------------
# Freshness and confirmation
# ---------------------------------------------------------------------------


def test_off_schedule_snapshot_refused_as_stale(make_chain):
    # source "snapshot" taken at 12:00 ET is off schedule (window is 14:30-16:00)
    ts = pd.Timestamp(dt.datetime(2026, 11, 18, 12, 0, tzinfo=ET))
    q = make_chain(ts, 100.0, {E1: 0.7, E2: 0.5}, RATE, STRIKES, source="snapshot")
    for r in implied_move_for_event(amc_event(), q, rate=RATE).values():
        assert r.status == "refused" and "stale" in r.refusal_reason


def test_on_schedule_snapshot_accepted(make_chain):
    ts = pd.Timestamp(dt.datetime(2026, 11, 18, 15, 0, tzinfo=ET))
    q = make_chain(ts, 100.0, {E1: 0.7, E2: 0.5}, RATE, STRIKES, source="snapshot")
    assert implied_move_for_event(amc_event(), q, rate=RATE)["straddle"].status == "ok"


def test_live_chain_outside_market_hours_refused(make_chain):
    ts = pd.Timestamp(dt.datetime(2026, 11, 18, 17, 0, tzinfo=ET))
    q = make_chain(ts, 100.0, {E1: 0.7, E2: 0.5}, RATE, STRIKES, source="yfinance")
    assert "stale" in implied_move_for_event(amc_event(), q, rate=RATE)["straddle"].refusal_reason


def test_unconfirmed_refused_unless_allowed(chain):
    res = implied_move_for_event(amc_event(confirmed=False), chain, rate=RATE)
    assert all(r.status == "refused" and "unconfirmed" in r.refusal_reason for r in res.values())
    res = implied_move_for_event(amc_event(confirmed=False), chain, rate=RATE, allow_unconfirmed=True)
    assert all(r.status == "ok" and r.date_status == "unconfirmed" for r in res.values())
    res = implied_move_for_event(amc_event(), chain, rate=RATE)
    assert all(r.date_status == "confirmed" for r in res.values())


# ---------------------------------------------------------------------------
# Quote checks: each refusal reason has a fixture
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "legs, expected",
    [
        ((0.0, 2.1, 2.0, 2.1), "bid <= 0"),
        ((-0.1, 2.1, 2.0, 2.1), "bid <= 0"),
        ((np.nan, 2.1, 2.0, 2.1), "missing bid or ask"),
        ((2.0, 2.1, 2.0, np.nan), "missing bid or ask"),
        ((2.0, 1.9, 2.0, 2.1), "ask < bid"),
        ((1.8, 2.3, 1.8, 2.3), "relative spread"),   # (2.3+2.3-1.8-1.8)/4.1 = 0.244
    ],
)
def test_quote_check_reasons(legs, expected):
    _, reason = check_quote_legs(*legs, max_rel_spread=0.10)
    assert reason is not None and expected in reason


def test_quote_check_passes_and_reports_spread():
    # (2.1 + 2.0 - 2.0 - 1.9) / (2.05 + 1.95) = 0.2/4.0 = 0.05
    rel, reason = check_quote_legs(2.0, 2.1, 1.9, 2.0, max_rel_spread=0.10)
    assert reason is None and rel == pytest.approx(0.05)


def _atm_strike_rows(q, strike, expiry):
    return (q["strike"] == strike) & (q["expiry"] == expiry)


@pytest.mark.parametrize(
    "mutate, expected",
    [
        ({"bid": 0.0}, "bid <= 0"),
        ({"bid": np.nan}, "missing bid or ask"),
        ({"ask": np.nan}, "missing bid or ask"),
        ({"bid": 9.0, "ask": 8.0}, "ask < bid"),
    ],
)
def test_straddle_refuses_bad_leg(chain, mutate, expected):
    q = chain.copy()
    m = _atm_strike_rows(q, 100.0, E1) & (q["option_type"] == "C")
    for col, v in mutate.items():
        q.loc[m, col] = v
    r = implied_move_for_event(amc_event(), q, rate=RATE)["straddle"]
    assert r.status == "refused" and expected in r.refusal_reason


def test_straddle_refuses_wide_spread(chain):
    q = chain.copy()
    m = _atm_strike_rows(q, 100.0, E1)
    q.loc[m, "bid"] = q.loc[m, "bid"] * 0.85
    q.loc[m, "ask"] = q.loc[m, "ask"] * 1.15
    r = implied_move_for_event(amc_event(), q, rate=RATE)["straddle"]
    assert r.status == "refused" and "relative spread" in r.refusal_reason
    assert r.rel_spread > 0.10                      # the value is kept for the audit
    # A looser limit passes the same quotes
    r = implied_move_for_event(amc_event(), q, rate=RATE, max_rel_spread=0.5)["straddle"]
    assert r.status == "ok"


# ---------------------------------------------------------------------------
# End-to-end on a synthetic chain with known answers
# ---------------------------------------------------------------------------


def test_straddle_end_to_end(chain):
    r = implied_move_for_event(amc_event(), chain, rate=RATE)["straddle"]
    assert r.status == "ok" and r.method == "straddle"
    assert r.expiry1 == E1                          # 19 Nov excluded, 20 Nov first eligible
    assert r.strike == 100.0                        # nearest the forward (~100.03)
    assert r.forward1 == pytest.approx(100.0 * math.exp(RATE * r.T1_calendar), abs=1e-6)
    assert r.implied_move == pytest.approx((r.call_mid + r.put_mid) / r.spot)
    assert r.source == "yfinance" and r.snapshot_ts == SNAP
    assert r.rate == RATE and r.rate_source == "given"
    # every intermediate is carried
    assert {leg.option_type for leg in r.legs} == {"C", "P"}
    assert np.isfinite([r.call_bid, r.call_ask, r.put_bid, r.put_ask, r.T1]).all()


def test_two_expiry_recovers_known_vols(chain):
    r = implied_move_for_event(amc_event(), chain, rate=RATE)["two_expiry"]
    assert r.status == "ok"
    assert (r.expiry1, r.expiry2) == (E1, E2)
    # flat smile per expiry -> ATM IV equals the vol used to price
    assert r.sigma1 == pytest.approx(0.70, abs=1e-6)
    assert r.sigma2 == pytest.approx(0.50, abs=1e-6)
    ref = two_expiry_split(0.70, r.T1, 0.50, r.T2)
    assert r.E == pytest.approx(ref.E, rel=1e-5)
    assert r.s2 == pytest.approx(ref.s2, rel=1e-5)
    assert r.implied_move == pytest.approx(math.sqrt(ref.E) * SQRT_2_OVER_PI, rel=1e-5)
    assert r.sqrt_E == pytest.approx(math.sqrt(r.E))
    # bracketing strikes and the log-moneyness interpolation are recorded
    d1 = r.expiries[0]
    assert d1.k_lo <= d1.forward < d1.k_hi
    assert d1.x_lo == pytest.approx(math.log(d1.k_lo / d1.forward))
    assert len(r.legs) == 8


def test_two_expiry_interpolates_in_log_moneyness(make_chain):
    # Different vols per strike: K=100 priced at 0.60, K=102.5 at 0.80 (expiry 1).
    q1 = make_chain(SNAP, 101.0, {E1: 0.60}, 0.0, [100.0])
    q2 = make_chain(SNAP, 101.0, {E1: 0.80}, 0.0, [102.5])
    q3 = make_chain(SNAP, 101.0, {E2: 0.50}, 0.0, STRIKES)
    q = pd.concat([q1, q2, q3], ignore_index=True)
    r = implied_move_for_event(amc_event(), q, rate=0.0)["two_expiry"]
    d1 = r.expiries[0]
    w = (0 - math.log(100.0 / d1.forward)) / (math.log(102.5 / d1.forward) - math.log(100.0 / d1.forward))
    assert d1.atm_iv == pytest.approx(0.60 + w * (0.80 - 0.60), abs=1e-6)


def test_two_expiry_refused_on_inverted_term_structure(make_chain):
    q = make_chain(SNAP, 100.0, {E1: 0.30, E2: 0.40}, RATE, STRIKES)
    r = implied_move_for_event(amc_event(), q, rate=RATE)["two_expiry"]
    assert r.status == "refused" and "E" in r.refusal_reason
    assert r.E < 0


def test_two_expiry_needs_two_eligible_expiries(make_chain):
    q = make_chain(SNAP, 100.0, {E_D: 0.3, E1: 0.7}, RATE, STRIKES)
    res = implied_move_for_event(amc_event(), q, rate=RATE)
    assert res["straddle"].status == "ok"
    assert res["two_expiry"].status == "refused" and "two eligible" in res["two_expiry"].refusal_reason


def test_quotes_from_two_snapshots_refused(chain):
    other = chain.copy()
    other["snapshot_ts"] = other["snapshot_ts"] - pd.Timedelta(days=1)
    q = pd.concat([chain, other], ignore_index=True)
    assert "more than one snapshot" in implied_move_for_event(amc_event(), q, rate=RATE)["straddle"].refusal_reason


def test_ex_dividend_before_expiry_is_flagged_not_refused(chain):
    res = implied_move_for_event(amc_event(), chain, rate=RATE, ex_dividend_date=dt.date(2026, 11, 24))
    assert res["straddle"].status == "ok" and not any("ex-dividend" in f for f in res["straddle"].flags)
    assert res["two_expiry"].status == "ok" and any("ex-dividend" in f for f in res["two_expiry"].flags)


def test_fallback_rate_is_flagged(chain):
    r = implied_move_for_event(amc_event(), chain, rate=0.042, rate_source="fallback")["straddle"]
    assert r.rate_source == "fallback" and any("fallback" in f for f in r.flags)


def test_result_to_dict_is_flat(chain):
    d = implied_move_for_event(amc_event(), chain, rate=RATE)["two_expiry"].to_dict()
    assert d["method"] == "two_expiry" and d["status"] == "ok"
    assert "legs" not in d and "E" in d and "s2" in d


# ---------------------------------------------------------------------------
# Rate sensitivity on a realistic fixture
# ---------------------------------------------------------------------------


def test_rate_sensitivity_of_straddle_is_small(make_chain):
    # CRM-like chain: spot 198.40, strikes every 2.5, 9 and 16 calendar days,
    # front vol 0.55 (earnings inside), back 0.45, quotes +/-1.5% around the mid.
    snap = pd.Timestamp(dt.datetime(2026, 11, 25, 15, 0, tzinfo=ET))
    strikes = [180 + 2.5 * i for i in range(17)]
    q = make_chain(snap, 198.40, {dt.date(2026, 12, 4): 0.55, dt.date(2026, 12, 11): 0.45}, 0.0415, strikes,
                   half_spread=0.0)
    mids = (q["bid"] + q["ask"]) / 2
    q["bid"], q["ask"] = mids * 0.985, mids * 1.015
    ev = EarningsEvent("TEST", dt.date(2026, 12, 2), "AMC", "test", True)
    base = implied_move_for_event(ev, q, rate=0.0415)
    for dr in (-0.01, 0.01):
        bumped = implied_move_for_event(ev, q, rate=0.0415 + dr)
        for m in ("straddle", "two_expiry"):
            assert bumped[m].status == "ok"
        rel = abs(bumped["straddle"].implied_move / base["straddle"].implied_move - 1)
        rel_b = abs(bumped["two_expiry"].implied_move / base["two_expiry"].implied_move - 1)
        print(f"rate {dr:+.2f}: straddle change {rel:.3e}, two-expiry change {rel_b:.3e}, "
              f"forward {base['straddle'].forward1:.4f} -> {bumped['straddle'].forward1:.4f}, "
              f"strike {bumped['straddle'].strike}")
        assert rel < 0.005


def test_wrds_freshness_rule():
    from emc.maths.implied_move import check_freshness

    ok = pd.Series([pd.Timestamp("2020-03-03 20:59", tz="UTC")])          # 15:59 ET
    assert check_freshness("wrds", ok) is None
    after = pd.Series([pd.Timestamp("2020-03-03 21:30", tz="UTC")])       # 16:30 ET
    assert "WRDS quotes" in check_freshness("wrds", after)
    weekend = pd.Series([pd.Timestamp("2020-03-07 20:59", tz="UTC")])
    assert check_freshness("wrds", weekend).startswith("stale")
