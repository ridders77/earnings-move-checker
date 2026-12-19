"""Statistics for the stage 3 study: bootstrap intervals, exceedance, calibration, signal.

Why a *cluster* bootstrap
-------------------------
Earnings events are not independent: in a given quarter many firms report
within a few weeks, and a market-wide shock (March 2020) moves all of them.
Treating 2,000 events as 2,000 independent draws would make the confidence
intervals too narrow. So we resample whole **calendar quarters** of events
(with replacement), not single events: the dependence inside a quarter is
kept, and only quarters are treated as independent. The interval is the
2.5% and 97.5% percentiles of the resampled statistic (percentile method).

Everything here is pure numpy/scipy on the event table; no data access.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from emc.maths.realised_move import EXCEEDANCE_PROBABILITY_NORMAL

DEFAULT_BOOT = 5000
DEFAULT_SEED = 20260101


def quarter_label(d: dt.date) -> str:
    """Calendar quarter of a date, e.g. 2015-08-04 -> "2015Q3"."""
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


@dataclass(frozen=True)
class Estimate:
    """A statistic with its 95% cluster-bootstrap interval."""

    value: float
    lo: float
    hi: float
    n: int
    n_clusters: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def cluster_bootstrap(
    values: Sequence[float] | np.ndarray,
    clusters: Sequence[str] | np.ndarray,
    stat: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
    level: float = 0.95,
) -> Estimate:
    """Statistic of ``values`` and a percentile interval from resampling whole clusters.

    Steps: (1) group the values by cluster; (2) ``n_boot`` times, draw as many
    clusters as there are, with replacement, and pool their values; (3) compute
    ``stat`` on each pooled sample; (4) the interval is the ``(1-level)/2`` and
    ``(1+level)/2`` percentiles. NaNs are dropped first (and not counted in n).

    Example: values [1, 2, 3, 4] in clusters [a, a, b, b]: every resample is
    one of {1,2,1,2}, {1,2,3,4}, {3,4,1,2}, {3,4,3,4}, so the mean can only be
    1.5, 2.5 or 3.5.
    """
    v = np.asarray(values, dtype=float)
    c = np.asarray(clusters)
    ok = np.isfinite(v)
    v, c = v[ok], c[ok]
    if v.size == 0:
        return Estimate(math.nan, math.nan, math.nan, 0, 0)
    labels, idx = np.unique(c, return_inverse=True)
    groups = [v[idx == g] for g in range(len(labels))]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    boot = np.array([stat(np.concatenate([groups[g] for g in row])) for row in draws])
    a = (1.0 - level) / 2.0
    return Estimate(float(stat(v)), float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a)),
                    int(v.size), int(len(groups)))


@dataclass(frozen=True)
class Exceedance:
    """How often the realised move beat the implied move, against the 42.5% benchmark."""

    n: int
    n_exceeded: int
    rate: Estimate
    benchmark: float
    p_value_binomial: float  # two-sided, treats events as independent (optimistic)


def exceedance(exceeded: Sequence[bool | None], clusters: Sequence[str]) -> Exceedance:
    """Share of events with ``|realised| > implied``, with a cluster-bootstrap interval.

    Benchmark ``P(|Z| > sqrt(2/pi)) = 0.4249``: if moves were normal and
    correctly priced, 42.5% of events should exceed the implied move. The
    binomial p-value assumes independent events; the bootstrap interval does
    not, so trust the interval more.
    """
    e = pd.Series(list(exceeded), dtype=object)
    keep = e.notna().to_numpy()
    x = e[keep].astype(bool).to_numpy().astype(float)
    cl = np.asarray(clusters)[keep]
    est = cluster_bootstrap(x, cl)
    k, n = int(x.sum()), int(x.size)
    p = binomtest(k, n, EXCEEDANCE_PROBABILITY_NORMAL).pvalue if n else math.nan
    return Exceedance(n, k, est, EXCEEDANCE_PROBABILITY_NORMAL, float(p))


def calibration_table(implied: Sequence[float], realised_abs: Sequence[float], n_bins: int = 5) -> pd.DataFrame:
    """Group events by implied move (quantile bins) and compare averages.

    Columns: bin, n, implied_lo, implied_hi, mean_implied, mean_realised_abs,
    ratio (= mean |realised| / mean implied) and exceed_rate. A well-calibrated
    market has ratio near 1 in every bin; ratio < 1 everywhere means options
    were rich across the board, a slope means some sizes are mispriced.
    """
    df = pd.DataFrame({"implied": np.asarray(implied, float), "real": np.asarray(realised_abs, float)}).dropna()
    if df.empty:
        return pd.DataFrame(columns=["bin", "n", "implied_lo", "implied_hi", "mean_implied",
                                     "mean_realised_abs", "ratio", "exceed_rate"])
    df["bin"] = pd.qcut(df["implied"], q=min(n_bins, df["implied"].nunique()), labels=False, duplicates="drop") + 1
    g = df.groupby("bin")
    out = pd.DataFrame({
        "n": g.size(),
        "implied_lo": g["implied"].min(),
        "implied_hi": g["implied"].max(),
        "mean_implied": g["implied"].mean(),
        "mean_realised_abs": g["real"].mean(),
    })
    out["ratio"] = out["mean_realised_abs"] / out["mean_implied"]
    out["exceed_rate"] = g.apply(lambda x: float((x["real"] > x["implied"]).mean()), include_groups=False)
    return out.reset_index()


# ---------------------------------------------------------------------------
# Cheap / fair / rich signal
# ---------------------------------------------------------------------------


def trailing_mean_abs_move(df: pd.DataFrame, n: int = 8, min_n: int = 4) -> pd.Series:
    """For each event, the mean ``|realised|`` of the same ticker's previous ``n`` events.

    Uses only events *before* the current one (no look-ahead), and only those
    with a realised move. Fewer than ``min_n`` earlier moves -> NaN (no history,
    no signal). Requires columns ticker, announce_date, abs_realised.

    Example: past moves 2%, 4%, 6%, 8% (n = 8, min_n = 4) -> 5%; with only
    three past moves -> NaN.
    """
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _, g in df.sort_values("announce_date").groupby("ticker", sort=False):
        past: list[float] = []
        for i, row in g.iterrows():
            if len(past) >= min_n:
                out.loc[i] = float(np.mean(past[-n:]))
            if np.isfinite(row["abs_realised"]):
                past.append(float(row["abs_realised"]))
    return out


def fit_thresholds(richness: Sequence[float]) -> tuple[float, float]:
    """Tercile cut-offs of ``richness = implied / trailing mean |realised|`` on the training set.

    Below the lower tercile = "cheap", above the upper = "rich", else "fair".
    Fitted on the training years only, then applied unchanged to the test years.
    """
    r = np.asarray(richness, float)
    r = r[np.isfinite(r)]
    if r.size < 3:
        raise ValueError("need at least 3 finite values to fit terciles")
    lo, hi = np.quantile(r, [1 / 3, 2 / 3])
    return float(lo), float(hi)


def classify(richness: float, lo: float, hi: float) -> str | None:
    """"cheap" if richness < lo, "rich" if > hi, "fair" otherwise; None if missing."""
    if not np.isfinite(richness):
        return None
    if richness < lo:
        return "cheap"
    if richness > hi:
        return "rich"
    return "fair"


def signal_returns(label: Sequence[str | None], long_ret: Sequence[float], short_ret: Sequence[float]) -> np.ndarray:
    """Trade the signal: long the straddle when cheap, short when rich, nothing when fair.

    Returns one value per event: the long return, the short return, or NaN
    (no trade). Example: labels [cheap, rich, fair], long [0.1, -0.2, 0.3],
    short [-0.12, 0.15, -0.31] -> [0.1, 0.15, NaN].
    """
    lab = list(label)
    lr, sr = np.asarray(long_ret, float), np.asarray(short_ret, float)
    out = np.full(len(lab), np.nan)
    for i, x in enumerate(lab):
        if x == "cheap":
            out[i] = lr[i]
        elif x == "rich":
            out[i] = sr[i]
    return out


def summarise_returns(returns: Sequence[float], clusters: Sequence[str]) -> dict[str, float | int]:
    """n, mean (with cluster-bootstrap 95% CI), median, hit rate, std of per-trade returns."""
    r = np.asarray(returns, float)
    ok = np.isfinite(r)
    est = cluster_bootstrap(r, clusters)
    rr = r[ok]
    return {
        "n": int(rr.size),
        "mean": est.value, "mean_lo": est.lo, "mean_hi": est.hi,
        "median": float(np.median(rr)) if rr.size else math.nan,
        "hit_rate": float((rr > 0).mean()) if rr.size else math.nan,
        "std": float(rr.std(ddof=1)) if rr.size > 1 else math.nan,
        "n_quarters": est.n_clusters,
    }
