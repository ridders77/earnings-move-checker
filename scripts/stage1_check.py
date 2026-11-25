"""Stage 1 done-check: last 8 earnings announcements per ticker with the closes around them.

For each announcement:
  * BMO on day D: close_before = close of the last session before D, close_after = close on D.
  * AMC on day D: close_before = close on D, close_after = close of the next session.
  * UNKNOWN: the window is undefined, so both closes stay missing (no guess).

Closes are Yahoo's split-adjusted closes. Sessions come from the price data
itself and are cross-checked against the NYSE calendar.

Writes data/reports/stage1_check.csv (and stage1_sec_audit.csv) and prints both.

Usage:  python scripts/stage1_check.py [TICKER ...]
"""

from __future__ import annotations

import datetime as dt
import logging
import sys

import numpy as np
import pandas as pd

from emc.data.calendar import ET, is_trading_day, next_trading_day, previous_trading_day
from emc.data.loaders.earnings_history import EarningsHistoryLoader
from emc.data.loaders.price_loader import PriceLoader
from emc.paths import REPORTS_DIR

log = logging.getLogger("stage1_check")

N_EVENTS = 8
BIG_MOVE = 0.10
VOL_LOOKBACK = 20      # sessions used for the normal-volume baseline
VOL_SPIKE = 1.5        # reaction-day volume should be at least 1.5x the baseline median


def volume_ratio(prices: pd.DataFrame, day: dt.date, ref: dt.date) -> float:
    """Volume on ``day`` divided by the median volume of the VOL_LOOKBACK sessions before ``ref``."""
    dates = np.array(prices["date"].tolist(), dtype=object)
    base = prices.loc[dates < ref, "volume"].tail(VOL_LOOKBACK)
    v = prices.loc[dates == day, "volume"]
    if len(v) == 0 or base.notna().sum() < VOL_LOOKBACK // 2:
        return np.nan
    return float(v.iloc[0] / base.median())


def window(prices: pd.DataFrame, d: dt.date, timing: str) -> tuple[pd.Series | None, pd.Series | None]:
    """(row before, row after) of the price table for an announcement, or (None, None)."""
    dates = np.array(prices["date"].tolist(), dtype=object)
    if timing == "BMO":
        before = prices[dates < d]
        after = prices[dates >= d]
    elif timing == "AMC":
        before = prices[dates <= d]
        after = prices[dates > d]
    else:
        return None, None
    return (before.iloc[-1] if len(before) else None), (after.iloc[0] if len(after) else None)


def check_ticker(ticker: str, eh: EarningsHistoryLoader, pl: PriceLoader, today: dt.date) -> tuple[pd.DataFrame, pd.DataFrame]:
    events, audit = eh.get_events_with_audit(ticker)
    prices = pl.get_prices(ticker, start=dt.date(2015, 1, 1))
    past = events[[d < today for d in events["announce_date"]]].tail(N_EVENTS)
    usual = past["timing"][past["timing"] != "UNKNOWN"].mode()
    usual = usual.iloc[0] if len(usual) else None
    weekdays = pd.Series([d.weekday() for d in past["announce_date"]])
    usual_wd = int(weekdays.mode().iloc[0]) if len(weekdays) and (weekdays == weekdays.mode().iloc[0]).mean() >= 0.6 else None

    rows = []
    prev_date = None
    for ev in past.itertuples(index=False):
        d, timing = ev.announce_date, ev.timing
        b, a = window(prices, d, timing)
        flags = []
        if not ev.confirmed:
            flags.append("unconfirmed")
        if timing == "UNKNOWN":
            flags.append("timing UNKNOWN: window undefined")
        elif usual and timing != usual:
            flags.append(f"timing {timing} differs from usual {usual}")
        if not is_trading_day(d):
            flags.append("announce date not a trading day")
        if usual_wd is not None and d.weekday() != usual_wd:
            flags.append(f"{d:%A}, usual day is {dt.date(2024, 1, 1 + usual_wd):%A}")
        vr_after = vr_before = np.nan
        if b is not None and a is not None:
            exp_b = previous_trading_day(d) if timing == "BMO" else d
            exp_a = d if timing == "BMO" else next_trading_day(d)
            if (b["date"], a["date"]) != (exp_b, exp_a):
                flags.append(f"price sessions {b['date']}->{a['date']} != calendar {exp_b}->{exp_a}")
            if a["dividend"] > 0:
                flags.append(f"ex-dividend {a['dividend']:.4f} in window")
            if a["split_ratio"] != 1.0:
                flags.append("split in window")
            # Independent timing check: the news should hit volume on the reaction session.
            vr_after = volume_ratio(prices, a["date"], b["date"])
            vr_before = volume_ratio(prices, b["date"], b["date"])
            if np.isfinite(vr_after) and vr_after < VOL_SPIKE:
                flags.append(f"no volume spike on reaction day ({vr_after:.1f}x)")
            if np.isfinite(vr_before) and np.isfinite(vr_after) and vr_before > vr_after:
                flags.append(f"bigger volume on the day BEFORE ({vr_before:.1f}x vs {vr_after:.1f}x): timing/date?")
        elif timing != "UNKNOWN":
            flags.append("close missing (after-close not yet available?)")
        move = (a["close"] / b["close"] - 1) if (b is not None and a is not None) else np.nan
        if np.isfinite(move) and abs(move) > BIG_MOVE:
            flags.append(f"large move {move:+.1%}")
        if prev_date is not None and not 55 <= (d - prev_date).days <= 125:
            flags.append(f"{(d - prev_date).days} days since previous announcement")
        prev_date = d
        rows.append({
            "ticker": ticker, "date": d, "timing": timing, "confirmed": bool(ev.confirmed),
            "timing_source": ev.source,
            "close_before_date": b["date"] if b is not None else None,
            "close_before": b["close"] if b is not None else np.nan,
            "close_after_date": a["date"] if a is not None else None,
            "close_after": a["close"] if a is not None else np.nan,
            "move": move,
            "vol_ratio_reaction": vr_after,
            "vol_ratio_prior": vr_before,
            "flags": "; ".join(flags),
        })
    keep = set(past["announce_date"])
    audit = audit[[d in keep for d in audit["announce_date"]]]
    return pd.DataFrame(rows), audit


def main(tickers: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 80)

    today = dt.datetime.now(ET).date()
    eh, pl = EarningsHistoryLoader(), PriceLoader()
    tables, audits, sec_errors = [], [], {}
    for t in tickers:
        tab, aud = check_ticker(t, eh, pl, today)
        tables.append(tab)
        audits.append(aud)
        if eh.sec_error:
            sec_errors[t] = eh.sec_error
    report = pd.concat(tables, ignore_index=True)
    audit = pd.concat(audits, ignore_index=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "stage1_check.csv"
    report.to_csv(out, index=False, float_format="%.4f")
    audit.to_csv(REPORTS_DIR / "stage1_sec_audit.csv", index=False)

    show = report.copy()
    show["move"] = show["move"].map(lambda x: f"{x:+.2%}" if pd.notna(x) else "NaN")
    print(show.to_string(index=False))
    print(f"\nSaved {out}")
    print(f"Confirmed by SEC: {int(report['confirmed'].sum())}/{len(report)}")
    if sec_errors:
        print("SEC unavailable:", "; ".join(f"{k}: {v}" for k, v in sec_errors.items()))
    flagged = report[report["flags"].str.replace("unconfirmed", "").str.strip("; ") != ""]
    print(f"Rows with flags beyond 'unconfirmed': {len(flagged)}")
    return 0


if __name__ == "__main__":
    sys.exit(main([t.upper() for t in sys.argv[1:]] or ["AAPL", "MSFT", "NVDA", "JPM"]))
