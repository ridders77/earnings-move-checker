"""Stage 3 analysis: turn the event table into the study's numbers.

Questions, in order:

1. **Coverage.** How many events survive each check, and why the rest were refused.
2. **Is the implied move a fair forecast?** Exceedance rate against the 42.5%
   benchmark, median and mean ``|realised| / implied``, and a calibration table
   by size of implied move. Reported for 2010-2017 (train), 2018-2025 (test)
   and all years.
3. **Replication: do straddles bought before earnings make money?** Gao, Xing
   & Zhang (2018, JFQA) report about +3% for ATM straddles held from three
   days before the announcement through the announcement, at mid prices, on
   1996-2013 data. We redo it for 2010-2025 (entry offset 3 and 0), at mid and
   after crossing the bid-ask spread.
4. **Cheap / fair / rich signal, out of sample.** ``richness = implied move /
   mean |realised| of the ticker's previous 8 announcements``. Tercile cut-offs
   are fitted on 2010-2017 only, then applied unchanged to 2018-2025: long the
   straddle when cheap, short when rich. Reported at mid and after costs.

Every interval is a 95% cluster bootstrap by calendar quarter (see stats.py).
"""

from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any

import numpy as np
import pandas as pd

from emc.study.stats import (
    calibration_table,
    classify,
    cluster_bootstrap,
    exceedance,
    fit_thresholds,
    signal_returns,
    summarise_returns,
    trailing_mean_abs_move,
)

TRAIN_END = dt.date(2017, 12, 31)
PERIODS = ("all", "train", "test")
METHODS = ("straddle", "two_expiry")

NEEDED = [
    "ticker", "announce_date", "quarter", "entry_offset", "implied_status", "implied_reason",
    "implied_straddle", "implied_two_expiry", "two_expiry_status", "realised_status", "realised_return",
    "abs_realised", "ratio_straddle", "ratio_two_expiry", "exceeded_straddle", "exceeded_two_expiry",
    "trade_reason",
] + [f"{kind}_{side}_{pricing}" for kind in ("ret", "hold") for side in ("long", "short")
     for pricing in ("mid", "cross")]


def _complete(events: pd.DataFrame) -> pd.DataFrame:
    """Add any column an early refusal left out, as missing (NaN/None)."""
    out = events.copy()
    for c in NEEDED:
        if c not in out.columns:
            out[c] = np.nan
    return out


def period(df: pd.DataFrame, name: str, train_end: dt.date = TRAIN_END) -> pd.DataFrame:
    if name == "all":
        return df
    is_train = np.array([d <= train_end for d in df["announce_date"]], dtype=bool)
    return df[is_train] if name == "train" else df[~is_train]


def reason_category(reason: str) -> str:
    """Refusal reason with the event-specific details removed, so reasons can be counted.

    Example: "expiry 2015-07-24 K=482.5: straddle relative spread 0.1228 > MAX_STRADDLE_REL_SPREAD 0.10"
    -> "expiry <date> K=<x>: straddle relative spread <x> > MAX_STRADDLE_REL_SPREAD <x>".
    """
    r = re.sub(r"\d{4}-\d{2}-\d{2}", "<date>", str(reason))
    r = re.sub(r"\b[A-Z]{1,5}(?= <date>)", "<ticker>", r)
    r = re.sub(r"-?\d+(\.\d+)?(e-?\d+)?", "<x>", r)
    return r


def coverage(df: pd.DataFrame, top: int = 8) -> dict[str, Any]:
    """Counts at each step and the most common refusal reasons (details removed)."""
    df = _complete(df)
    ok_i = df["implied_status"] == "ok"
    ok_r = df["realised_status"] == "ok"
    reasons = df.loc[~ok_i, "implied_reason"].dropna().map(reason_category).value_counts().head(top)
    trade = df.loc[ok_i & df["ret_long_mid"].isna(), "trade_reason"].dropna().map(reason_category)
    return {
        "events": int(len(df)),
        "implied_ok_straddle": int(ok_i.sum()),
        "implied_ok_two_expiry": int((df["two_expiry_status"] == "ok").sum()),
        "realised_ok": int(ok_r.sum()),
        "both_ok_straddle": int((ok_i & ok_r).sum()),
        "trades_with_exit": int(df["ret_long_mid"].notna().sum()),
        "top_refusals": {str(k): int(v) for k, v in reasons.items()},
        "trade_refusals": {str(k): int(v) for k, v in trade.value_counts().head(top).items()},
    }


def forecast_quality(df: pd.DataFrame, method: str) -> dict[str, Any]:
    """Exceedance and |realised|/implied ratios for one implied-move method."""
    ratio = df[f"ratio_{method}"].astype(float).to_numpy()
    ex = exceedance(df[f"exceeded_{method}"].tolist(), df["quarter"].to_numpy())
    med = cluster_bootstrap(ratio, df["quarter"].to_numpy(), stat=np.median)
    mean = cluster_bootstrap(ratio, df["quarter"].to_numpy(), stat=np.mean)
    return {
        "n": ex.n, "exceed_rate": ex.rate.value, "exceed_lo": ex.rate.lo, "exceed_hi": ex.rate.hi,
        "benchmark": ex.benchmark, "p_binomial": ex.p_value_binomial,
        "median_ratio": med.value, "median_ratio_lo": med.lo, "median_ratio_hi": med.hi,
        "mean_ratio": mean.value, "mean_ratio_lo": mean.lo, "mean_ratio_hi": mean.hi,
    }


def straddle_returns_table(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Unconditional straddle returns: every event, long and short, mid and cross, both exits."""
    out = []
    for offset in sorted(df["entry_offset"].dropna().unique()):
        sub = df[df["entry_offset"] == offset]
        for p in PERIODS:
            s = period(sub, p)
            for kind in ("ret", "hold"):
                for side in ("long", "short"):
                    for pricing in ("mid", "cross"):
                        col = f"{kind}_{side}_{pricing}"
                        out.append({"entry_offset": int(offset), "period": p,
                                    "exit": "reaction_close" if kind == "ret" else "expiry",
                                    "side": side, "pricing": pricing,
                                    **summarise_returns(s[col].astype(float).to_numpy(), s["quarter"].to_numpy())})
    return out


def signal_backtest(df: pd.DataFrame, train_end: dt.date = TRAIN_END) -> dict[str, Any]:
    """Fit cheap/rich terciles on train, trade them on test (entry offset 0, exit at reaction close)."""
    d0 = df[df["entry_offset"] == 0].copy()
    d0["trailing_abs"] = trailing_mean_abs_move(d0)
    d0["richness"] = d0["implied_straddle"].astype(float) / d0["trailing_abs"]
    train = period(d0, "train", train_end)
    finite = train["richness"].replace([np.inf, -np.inf], np.nan).dropna()
    if len(finite) < 3:
        return {"status": "refused", "reason": f"only {len(finite)} training events with a richness value"}
    lo, hi = fit_thresholds(finite)
    d0["label"] = [classify(x, lo, hi) for x in d0["richness"].astype(float)]
    res: dict[str, Any] = {"status": "ok", "cut_cheap": lo, "cut_rich": hi, "n_train": int(len(finite)), "results": []}
    for p in ("train", "test"):
        s = period(d0, p, train_end)
        counts = s["label"].value_counts().to_dict()
        for pricing in ("mid", "cross"):
            r = signal_returns(s["label"].tolist(), s[f"ret_long_{pricing}"], s[f"ret_short_{pricing}"])
            res["results"].append({"period": p, "pricing": pricing, "labels": {str(k): int(v) for k, v in counts.items()},
                                   **summarise_returns(r, s["quarter"].to_numpy())})
    return res


def analyse(events: pd.DataFrame, train_end: dt.date = TRAIN_END) -> dict[str, Any]:
    """All study numbers as a JSON-ready dict."""
    df = _complete(events)
    main = df[df["entry_offset"] == 0]
    out: dict[str, Any] = {
        "train_end": train_end.isoformat(),
        "tickers": sorted(set(df["ticker"])),
        "coverage": {f"offset_{int(k)}": coverage(g) for k, g in df.groupby("entry_offset")},
        "forecast": {m: {p: forecast_quality(period(main, p, train_end), m) for p in PERIODS} for m in METHODS},
        "calibration_straddle": calibration_table(main["implied_straddle"].astype(float),
                                                  main["abs_realised"].where(main["implied_status"] == "ok")
                                                  .astype(float)).to_dict("records"),
        "straddle_returns": straddle_returns_table(df),
        "signal": signal_backtest(df, train_end),
    }
    return out


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def _pct(x: float, digits: int = 1) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.{digits}f}%"


def _num(x: float, digits: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def to_markdown(s: dict[str, Any]) -> str:
    """Readable summary of :func:`analyse` (aggregates only, safe to commit)."""
    L = ["# Stage 3 study: implied vs realised earnings moves, 2010-2025", "",
         f"Tickers ({len(s['tickers'])}): {', '.join(s['tickers'])}. Train = up to {s['train_end']}, test = after.",
         "Intervals: 95% cluster bootstrap by calendar quarter.", "", "## Coverage", ""]
    for k, c in s["coverage"].items():
        L.append(f"**{k}**: {c['events']} events; straddle implied ok {c['implied_ok_straddle']}, "
                 f"two-expiry ok {c['implied_ok_two_expiry']}, realised ok {c['realised_ok']}, "
                 f"both {c['both_ok_straddle']}, trades with an exit price {c['trades_with_exit']}.")
        if c["top_refusals"]:
            L.append("")
            L.append("| refusal (straddle implied move) | events |")
            L.append("|---|---|")
            L += [f"| {r} | {n} |" for r, n in c["top_refusals"].items()]
        if c.get("trade_refusals"):
            L += ["", "| no trade although the implied move was ok | events |", "|---|---|"]
            L += [f"| {r} | {n} |" for r, n in c["trade_refusals"].items()]
        L.append("")
    L += ["## Is the implied move a fair forecast? (entry = last close before the news)", "",
          "| method | period | n | exceed rate (95% CI) | benchmark (if moves were normally distributed) | median |realised|/implied (CI) | mean ratio (CI) |",
          "|---|---|---|---|---|---|---|"]
    for m, by in s["forecast"].items():
        for p, f in by.items():
            L.append(f"| {m} | {p} | {f['n']} | {_pct(f['exceed_rate'])} ({_pct(f['exceed_lo'])}–{_pct(f['exceed_hi'])}) "
                     f"| {_pct(f['benchmark'])} | {_num(f['median_ratio'])} ({_num(f['median_ratio_lo'])}–"
                     f"{_num(f['median_ratio_hi'])}) | {_num(f['mean_ratio'])} ({_num(f['mean_ratio_lo'])}–"
                     f"{_num(f['mean_ratio_hi'])}) |")
    L += ["", "### Calibration by size of the straddle implied move (all years)", "",
          "| bin | n | implied range | mean implied | mean |realised| | ratio | exceed rate |", "|---|---|---|---|---|---|---|"]
    for b in s["calibration_straddle"]:
        L.append(f"| {b['bin']} | {b['n']} | {_pct(b['implied_lo'])}–{_pct(b['implied_hi'])} | {_pct(b['mean_implied'], 2)} "
                 f"| {_pct(b['mean_realised_abs'], 2)} | {_num(b['ratio'])} | {_pct(b['exceed_rate'])} |")
    L += ["", "## Straddle returns, every event (per unit of premium)", "",
          "| entry offset | period | exit | side | pricing | n | mean (95% CI) | median | hit rate |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in s["straddle_returns"]:
        if r["side"] == "short" and r["pricing"] == "mid":
            continue  # exactly minus the long mid return
        L.append(f"| {r['entry_offset']} | {r['period']} | {r['exit']} | {r['side']} | {r['pricing']} | {r['n']} "
                 f"| {_pct(r['mean'])} ({_pct(r['mean_lo'])}–{_pct(r['mean_hi'])}) | {_pct(r['median'])} "
                 f"| {_pct(r['hit_rate'])} |")
    sig = s["signal"]
    L += ["", "## Cheap / rich signal (cut-offs fitted on train, traded on test)", ""]
    if sig["status"] != "ok":
        L.append(f"Refused: {sig['reason']}")
    else:
        L.append(f"Cheap if richness < {_num(sig['cut_cheap'])}, rich if > {_num(sig['cut_rich'])} "
                 f"(fitted on {sig['n_train']} training events). Long when cheap, short when rich, exit at the reaction close.")
        L += ["", "| period | pricing | trades | mean (95% CI) | median | hit rate |", "|---|---|---|---|---|---|"]
        for r in sig["results"]:
            L.append(f"| {r['period']} | {r['pricing']} | {r['n']} | {_pct(r['mean'])} ({_pct(r['mean_lo'])}–"
                     f"{_pct(r['mean_hi'])}) | {_pct(r['median'])} | {_pct(r['hit_rate'])} |")
    L.append("")
    return "\n".join(L)


def json_ready(x: Any) -> Any:
    """Make numpy scalars, NaN and dates JSON-safe (NaN -> None)."""
    if isinstance(x, dict):
        return {str(k): json_ready(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [json_ready(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dt.date):
        return x.isoformat()
    return x
