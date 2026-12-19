"""Study analysis on a small synthetic event table."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from emc.study.analysis import analyse, coverage, json_ready, period, to_markdown
from emc.study.stats import quarter_label


def synthetic_events(n_per_ticker: int = 40, seed: int = 0) -> pd.DataFrame:
    """Quarterly events 2010-2019 for three tickers; options priced 'fairly' (normal moves)."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in ("AAA", "BBB", "CCC"):
        for i in range(n_per_ticker):
            day = dt.date(2010 + i // 4, 1 + 3 * (i % 4), 20)
            implied = rng.uniform(0.03, 0.08)
            sigma = implied / np.sqrt(2 / np.pi)
            real = rng.normal(0, sigma)
            for off in (0, 3):
                ok = i % 10 != 0  # every 10th event refused
                long_mid = abs(real) / implied - 1 + rng.normal(0, 0.05)
                rows.append({
                    "ticker": t, "announce_date": day, "quarter": quarter_label(day), "entry_offset": off,
                    "implied_status": "ok" if ok else "refused",
                    "implied_reason": None if ok else "expiry X: straddle relative spread 0.2 > 0.10",
                    "implied_straddle": implied if ok else np.nan,
                    "two_expiry_status": "ok" if ok else "refused",
                    "implied_two_expiry": implied * 0.9 if ok else np.nan,
                    "realised_status": "ok", "realised_return": real, "abs_realised": abs(real),
                    "ratio_straddle": abs(real) / implied if ok else np.nan,
                    "ratio_two_expiry": abs(real) / (0.9 * implied) if ok else np.nan,
                    "exceeded_straddle": bool(abs(real) > implied) if ok else None,
                    "exceeded_two_expiry": bool(abs(real) > 0.9 * implied) if ok else None,
                    "ret_long_mid": long_mid if ok else np.nan, "ret_short_mid": -long_mid if ok else np.nan,
                    "ret_long_cross": long_mid - 0.05 if ok else np.nan,
                    "ret_short_cross": -long_mid - 0.05 if ok else np.nan,
                })
    return pd.DataFrame(rows)


def test_period_split():
    df = synthetic_events()
    tr, te = period(df, "train"), period(df, "test")
    assert len(tr) + len(te) == len(df)
    assert max(tr["announce_date"]) <= dt.date(2017, 12, 31) < min(te["announce_date"])


def test_coverage_counts():
    c = coverage(synthetic_events()[lambda x: x["entry_offset"] == 0])
    assert c["events"] == 120 and c["implied_ok_straddle"] == 108 and c["both_ok_straddle"] == 108
    assert list(c["top_refusals"].values()) == [12]


def test_analyse_end_to_end_and_report():
    s = analyse(synthetic_events())
    f = s["forecast"]["straddle"]["all"]
    assert f["n"] == 108
    # Moves drawn as normal with E|X| = implied: about 42% should exceed.
    assert f["exceed_lo"] < 0.4249 < f["exceed_hi"]
    # Hold-to-expiry columns were never filled, so those rows report n = 0, not zeros.
    hold = [r for r in s["straddle_returns"] if r["exit"] == "expiry"]
    assert all(r["n"] == 0 for r in hold)
    cross = [r for r in s["straddle_returns"] if r["exit"] == "reaction_close" and r["period"] == "all"
             and r["entry_offset"] == 0 and r["side"] == "long"]
    mid, cr = (next(r for r in cross if r["pricing"] == p) for p in ("mid", "cross"))
    assert cr["mean"] == pytest.approx(mid["mean"] - 0.05)
    assert s["signal"]["status"] == "ok"
    assert s["signal"]["cut_cheap"] < s["signal"]["cut_rich"]
    md = to_markdown(s)
    assert "## Coverage" in md and "Cheap / rich signal" in md
    json.dumps(json_ready(s))  # serialisable


def test_signal_refuses_without_training_history():
    df = synthetic_events()
    df = df[[d.year >= 2018 for d in df["announce_date"]]]
    assert analyse(df)["signal"]["status"] == "refused"


def test_reason_category_groups_like_reasons():
    from emc.study.analysis import reason_category

    a = reason_category("expiry 2015-07-24 K=482.5: straddle relative spread 0.1228 > MAX_STRADDLE_REL_SPREAD 0.10")
    b = reason_category("expiry 2018-10-26 K=1792.5: straddle relative spread 0.1021 > MAX_STRADDLE_REL_SPREAD 0.10")
    assert a == b == "expiry <date> K=<x>: straddle relative spread <x> > MAX_STRADDLE_REL_SPREAD <x>"
    assert reason_category("entry chain: AAPL 2025-10-30: no OptionMetrics quotes") == \
        reason_category("entry chain: MSFT 2025-10-29: no OptionMetrics quotes") == \
        "entry chain: <ticker> <date>: no OptionMetrics quotes"
