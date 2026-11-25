"""Tests for emc.maths.black_scholes (hand-worked numbers in comments)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from emc.maths.black_scholes import (
    black76,
    bs_price,
    implied_forward,
    implied_vol,
    implied_vol_with_reason,
)


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------


def test_atm_call_hand_worked():
    # S = F = 100, K = 100, T = 1, r = 0, sigma = 0.20
    # d1 = (ln(F/K) + sigma^2 T / 2) / (sigma sqrt T) = (0 + 0.02) / 0.2 = 0.1 ; d2 = -0.1
    # C = F N(0.1) - K N(-0.1) = 100 * (0.5398278 - 0.4601722) = 7.96557
    c = bs_price("C", forward=100.0, strike=100.0, t=1.0, rate=0.0, sigma=0.20)
    assert round(c, 4) == 7.9656


def test_put_equals_call_at_the_forward_when_r_is_zero():
    c = bs_price("C", 100.0, 100.0, 1.0, 0.0, 0.20)
    p = bs_price("P", 100.0, 100.0, 1.0, 0.0, 0.20)
    assert p == pytest.approx(c, abs=1e-12)


@pytest.mark.parametrize("k", [70.0, 95.0, 100.0, 104.0, 140.0])
@pytest.mark.parametrize("r", [0.0, 0.04])
def test_put_call_parity(k, r):
    # C - P = e^{-rT} (F - K)
    f, t, sigma = 102.0, 0.3, 0.35
    c = bs_price("C", f, k, t, r, sigma)
    p = bs_price("P", f, k, t, r, sigma)
    assert c - p == pytest.approx(math.exp(-r * t) * (f - k), abs=1e-10)


def test_price_is_discount_factor_times_black76():
    f, k, t, r, sigma = 105.0, 100.0, 0.5, 0.05, 0.3
    assert bs_price("C", f, k, t, r, sigma) == pytest.approx(math.exp(-r * t) * black76("C", f, k, t, sigma))


def test_separate_discount_time():
    # Variance clock and discount clock can differ: price = e^{-r t_discount} * Black76(sigma, t)
    f, k, sigma = 100.0, 100.0, 0.4
    p = bs_price("C", f, k, t=10 / 252, rate=0.04, sigma=sigma, t_discount=14 / 365)
    assert p == pytest.approx(math.exp(-0.04 * 14 / 365) * black76("C", f, k, 10 / 252, sigma))


def test_zero_vol_or_time_gives_discounted_intrinsic():
    assert black76("C", 110.0, 100.0, 0.0, 0.3) == pytest.approx(10.0)
    assert black76("P", 110.0, 100.0, 1.0, 0.0) == pytest.approx(0.0)
    assert black76("P", 90.0, 100.0, 1.0, 0.0) == pytest.approx(10.0)


def test_bad_option_type():
    with pytest.raises(ValueError):
        bs_price("X", 100, 100, 1, 0, 0.2)


# ---------------------------------------------------------------------------
# Implied volatility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("opt", ["C", "P"])
@pytest.mark.parametrize("k", [80.0, 90.0, 100.0, 110.0, 120.0])
@pytest.mark.parametrize("sigma", [0.10, 0.20, 0.40, 0.80, 1.50])
def test_iv_round_trip(opt, k, sigma):
    f, t, r = 100.0, 0.25, 0.04
    price = bs_price(opt, f, k, t, r, sigma)
    assert implied_vol(price, opt, f, k, t, r) == pytest.approx(sigma, abs=1e-8)


def test_iv_round_trip_short_dated_with_separate_clocks():
    f, k, t, td, r, sigma = 250.0, 255.0, 6.3 / 252, 9.1 / 365, 0.042, 0.62
    price = bs_price("P", f, k, t, r, sigma, t_discount=td)
    assert implied_vol(price, "P", f, k, t, r, t_discount=td) == pytest.approx(sigma, abs=1e-8)


def test_iv_below_intrinsic_is_nan_with_reason(caplog):
    # Call with F = 110, K = 100, r = 0: intrinsic 10. A price of 9.5 is impossible.
    iv, reason = implied_vol_with_reason(9.5, "C", 110.0, 100.0, 0.5, 0.0)
    assert math.isnan(iv)
    assert "below intrinsic" in reason
    with caplog.at_level("WARNING"):
        assert math.isnan(implied_vol(9.5, "C", 110.0, 100.0, 0.5, 0.0))
    assert "below intrinsic" in caplog.text


def test_iv_above_upper_bound_is_nan():
    # A call can never be worth more than the discounted forward (here 100).
    iv, reason = implied_vol_with_reason(100.5, "C", 100.0, 100.0, 0.5, 0.0)
    assert math.isnan(iv) and "no-arbitrage" in reason
    # A put can never be worth more than the discounted strike.
    iv, reason = implied_vol_with_reason(101.0, "P", 100.0, 100.0, 0.5, 0.0)
    assert math.isnan(iv) and "no-arbitrage" in reason


def test_iv_outside_bracket_is_nan_not_clipped():
    # Price consistent with sigma = 6.0 (outside [1e-4, 5]): refuse, never clip to 5.
    price = bs_price("C", 100.0, 100.0, 1.0, 0.0, 6.0)
    iv, reason = implied_vol_with_reason(price, "C", 100.0, 100.0, 1.0, 0.0)
    assert math.isnan(iv) and "solver" in reason


def test_iv_nan_or_nonpositive_inputs():
    assert math.isnan(implied_vol(float("nan"), "C", 100, 100, 1, 0))
    iv, reason = implied_vol_with_reason(5.0, "C", 100, 100, 0.0, 0)
    assert math.isnan(iv) and "time" in reason


# ---------------------------------------------------------------------------
# Implied forward from put-call parity
# ---------------------------------------------------------------------------


def _pairs(f, r, t, strikes, sigma=0.3):
    """(strike, call_mid, put_mid) priced consistently with forward f."""
    return [(k, bs_price("C", f, k, t, r, sigma), bs_price("P", f, k, t, r, sigma)) for k in strikes]


def test_implied_forward_hand_worked():
    # K = 100, C = 5.20, P = 4.90, r = 4%, T = 10/365:
    # e^{rT} = e^{0.0010959} = 1.0010965 ; F = 100 + 1.0010965 * 0.30 = 100.3003
    res = implied_forward([(100.0, 5.20, 4.90)], spot=100.1, rate=0.04, t=10 / 365)
    assert res.forward == pytest.approx(100.0 + math.exp(0.04 * 10 / 365) * 0.30, abs=1e-12)
    assert round(res.forward, 4) == 100.3003
    assert res.strikes == [100.0]


def test_implied_forward_uses_median_of_three_nearest_spot():
    f, r, t = 201.3, 0.04, 20 / 365
    pairs = _pairs(f, r, t, [180, 190, 195, 200, 205, 210, 220])
    # Distort a far strike: it must not be used.
    pairs[0] = (180, pairs[0][1] + 5.0, pairs[0][2])
    res = implied_forward(pairs, spot=200.4, rate=r, t=t)
    assert sorted(res.strikes) == [195, 200, 205]
    assert res.forward == pytest.approx(f, abs=1e-9)


def test_implied_forward_median_resists_one_bad_strike():
    f, r, t = 100.0, 0.0, 0.1
    pairs = _pairs(f, r, t, [95, 100, 105])
    pairs[2] = (105, pairs[2][1] + 1.0, pairs[2][2])  # F estimate at 105 is 1.0 too high
    res = implied_forward(pairs, spot=100.0, rate=r, t=t)
    assert res.forward == pytest.approx(100.0, abs=1e-9)
    assert len(res.estimates) == 3


def test_implied_forward_skips_missing_mids():
    pairs = [(95.0, float("nan"), 1.0), (100.0, 3.0, 2.5), (105.0, 1.0, float("nan"))]
    res = implied_forward(pairs, spot=100.0, rate=0.0, t=0.1)
    assert res.strikes == [100.0] and res.forward == pytest.approx(100.5)


def test_implied_forward_nothing_usable():
    res = implied_forward([(100.0, float("nan"), 1.0)], spot=100.0, rate=0.0, t=0.1)
    assert math.isnan(res.forward) and res.reason


def test_forward_absorbs_dividend():
    # Spot 100, r = 0, a 2.00 dividend before expiry: the true forward is 98.
    pairs = _pairs(98.0, 0.0, 0.2, [95, 100, 105])
    res = implied_forward(pairs, spot=100.0, rate=0.0, t=0.2)
    assert res.forward == pytest.approx(98.0, abs=1e-9)
    assert np.isfinite(res.forward)
