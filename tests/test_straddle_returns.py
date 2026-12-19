"""Straddle trade returns: the worked examples from the module docstring, by hand."""

from __future__ import annotations

import math

import pytest

from emc.study.straddle_returns import (
    StraddleQuote,
    entry_problem,
    exit_problem,
    hold_to_expiry_return,
    intrinsic_straddle,
    straddle_return,
)

ENTRY = StraddleQuote(2.00, 2.10, 1.90, 2.00)   # mid 4.00, bid 3.90, ask 4.10
EXIT = StraddleQuote(3.00, 3.20, 0.50, 0.60)    # mid 3.65, bid 3.50, ask 3.80


def test_quote_sums():
    assert (ENTRY.bid, ENTRY.ask, ENTRY.mid) == pytest.approx((3.90, 4.10, 4.00))
    assert EXIT.mid == pytest.approx(3.65)


@pytest.mark.parametrize("side, pricing, want", [
    ("long", "mid", 3.65 / 4.00 - 1),     # -8.75%
    ("long", "cross", 3.50 / 4.10 - 1),   # -14.63%
    ("short", "mid", 1 - 3.65 / 4.00),    # +8.75%
    ("short", "cross", 1 - 3.80 / 3.90),  # +2.56%
])
def test_straddle_return_hand_example(side, pricing, want):
    assert straddle_return(ENTRY, EXIT, side, pricing) == pytest.approx(want)


def test_spread_always_hurts():
    for side in ("long", "short"):
        assert straddle_return(ENTRY, EXIT, side, "cross") < straddle_return(ENTRY, EXIT, side, "mid")


def test_exit_bid_zero_is_a_real_price():
    worthless_put = StraddleQuote(5.00, 5.20, 0.00, 0.05)
    assert exit_problem(worthless_put) is None
    assert straddle_return(ENTRY, worthless_put, "long", "cross") == pytest.approx(5.00 / 4.10 - 1)


def test_bad_quotes_give_nan():
    assert entry_problem(StraddleQuote(0.0, 0.1, 1.9, 2.0)) == "entry call: bid <= 0"
    assert "missing" in entry_problem(StraddleQuote(math.nan, 2.1, 1.9, 2.0))
    assert "ask < bid" in entry_problem(StraddleQuote(2.2, 2.1, 1.9, 2.0))
    assert "missing" in exit_problem(StraddleQuote(3.0, math.nan, 0.5, 0.6))
    assert math.isnan(straddle_return(ENTRY, StraddleQuote(3.0, math.nan, 0.5, 0.6), "long", "mid"))


def test_hold_to_expiry_hand_example():
    assert intrinsic_straddle(106.0, 100.0) == 6.0 == intrinsic_straddle(94.0, 100.0)
    assert hold_to_expiry_return(ENTRY, 100.0, 106.0, "long", "cross") == pytest.approx(6 / 4.10 - 1)   # +46.3%
    assert hold_to_expiry_return(ENTRY, 100.0, 106.0, "short", "cross") == pytest.approx(1 - 6 / 3.90)  # -53.8%
    assert hold_to_expiry_return(ENTRY, 100.0, 100.0, "long", "mid") == pytest.approx(-1.0)  # pinned at K
    assert math.isnan(hold_to_expiry_return(ENTRY, 100.0, math.nan, "long", "mid"))


def test_bad_arguments():
    with pytest.raises(ValueError):
        straddle_return(ENTRY, EXIT, "sideways", "mid")
    with pytest.raises(ValueError):
        hold_to_expiry_return(ENTRY, 100.0, 100.0, "long", "free")
