"""Study statistics: hand-worked examples."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from emc.study.stats import (
    calibration_table,
    classify,
    cluster_bootstrap,
    exceedance,
    fit_thresholds,
    quarter_label,
    signal_returns,
    summarise_returns,
    trailing_mean_abs_move,
)


def test_quarter_label():
    assert quarter_label(dt.date(2015, 8, 4)) == "2015Q3"
    assert quarter_label(dt.date(2020, 1, 1)) == "2020Q1"
    assert quarter_label(dt.date(2020, 12, 31)) == "2020Q4"


def test_cluster_bootstrap_only_resamples_whole_clusters():
    est = cluster_bootstrap([1, 2, 3, 4], ["a", "a", "b", "b"], n_boot=2000, seed=1)
    assert est.value == 2.5 and est.n == 4 and est.n_clusters == 2
    # Possible means: 1.5 (aa), 2.5 (ab/ba), 3.5 (bb).
    assert est.lo == 1.5 and est.hi == 3.5


def test_cluster_bootstrap_reproducible_and_drops_nan():
    a = cluster_bootstrap([1, 2, np.nan, 4, 5], list("aabbc"), seed=7)
    b = cluster_bootstrap([1, 2, np.nan, 4, 5], list("aabbc"), seed=7)
    assert a == b and a.n == 4
    assert math.isnan(cluster_bootstrap([np.nan], ["a"]).value)


def test_cluster_bootstrap_covers_true_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, 400)
    est = cluster_bootstrap(x, np.repeat(np.arange(40), 10), seed=3)
    assert est.lo < 0.0 < est.hi
    assert est.hi - est.lo == pytest.approx(2 * 1.96 / 20, rel=0.3)  # width ~ 2 * 1.96 * sd / sqrt(400)


def test_exceedance_counts_and_benchmark():
    ex = exceedance([True, False, None, True, False], ["q1", "q1", "q1", "q2", "q2"])
    assert (ex.n, ex.n_exceeded) == (4, 2)
    assert ex.rate.value == 0.5
    assert ex.benchmark == pytest.approx(0.4249, abs=1e-4)
    assert 0 < ex.p_value_binomial <= 1


def test_calibration_table_hand_example():
    implied = [0.02, 0.02, 0.06, 0.06]
    real = [0.01, 0.03, 0.03, 0.03]
    t = calibration_table(implied, real, n_bins=2)
    assert t["n"].tolist() == [2, 2]
    assert t["mean_realised_abs"].tolist() == pytest.approx([0.02, 0.03])
    assert t["ratio"].tolist() == pytest.approx([1.0, 0.5])
    assert t["exceed_rate"].tolist() == pytest.approx([0.5, 0.0])


def test_trailing_mean_uses_only_the_past():
    df = pd.DataFrame({
        "ticker": ["A"] * 6 + ["B"],
        "announce_date": [dt.date(2020, m, 1) for m in range(1, 7)] + [dt.date(2020, 1, 1)],
        "abs_realised": [0.02, 0.04, np.nan, 0.06, 0.08, 0.50, 0.10],
    })
    t = trailing_mean_abs_move(df, n=8, min_n=3)
    # Event 4 (Apr) sees 2%, 4% only (Mar missing) -> NaN; May sees 2,4,6 -> 4%; Jun sees 2,4,6,8 -> 5%.
    assert np.isnan(t.iloc[3])
    assert t.iloc[4] == pytest.approx(0.04)
    assert t.iloc[5] == pytest.approx(0.05)
    assert np.isnan(t.iloc[6])  # B has no history


def test_thresholds_classify_and_trade():
    lo, hi = fit_thresholds([0.6, 0.8, 1.0, 1.2, 1.4, 1.6])
    assert lo < 1.0 < hi
    assert classify(0.5, lo, hi) == "cheap" and classify(2.0, lo, hi) == "rich"
    assert classify(1.1, lo, hi) == "fair" and classify(np.nan, lo, hi) is None
    out = signal_returns(["cheap", "rich", "fair", None], [0.1, -0.2, 0.3, 0.4], [-0.12, 0.15, -0.31, -0.4])
    assert out[:2].tolist() == [0.1, 0.15] and np.isnan(out[2:]).all()
    with pytest.raises(ValueError):
        fit_thresholds([1.0, np.nan])


def test_summarise_returns():
    s = summarise_returns([0.1, -0.1, 0.3, np.nan], ["a", "a", "b", "b"])
    assert s["n"] == 3 and s["mean"] == pytest.approx(0.1) and s["median"] == pytest.approx(0.1)
    assert s["hit_rate"] == pytest.approx(2 / 3)
