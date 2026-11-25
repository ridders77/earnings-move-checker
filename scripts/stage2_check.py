"""Stage 2 done-check: realised moves on past events, implied moves on upcoming ones.

A. Realised moves for the SEC-confirmed events in data/reports/stage1_check.csv
   -> data/reports/stage2_realised.csv, with the full arithmetic printed for
   one BMO, one AMC and one event with a weekend/holiday in its window.
B. Implied moves (straddle and two-expiry) for 3 upcoming announcements
   -> data/reports/stage2_handcheck.md (every input quote and step),
      data/reports/stage2_implied.csv and data/reports/stage2_events.json
      (read by scripts/post_event_check.py).

Quote source for B, in order of preference:
  1. the latest on-schedule emc-data snapshot that covers the event;
  2. a live yfinance chain taken during market hours, saved in
     data/cache/live_chains/ (``--capture`` saves one now if the market is open);
  3. the off-schedule snapshot (the maths will refuse it as stale, and says so).

Usage:
  python scripts/stage2_check.py              # A and B
  python scripts/stage2_check.py --capture    # first save live chains of the chosen tickers
  python scripts/stage2_check.py --tickers ORCL AVGO GIS
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from emc.data.calendar import ET, is_trading_day, session_close
from emc.data.loaders.price_loader import PriceLoader
from emc.data.loaders.snapshot_loader import SnapshotLoader
from emc.data.rates import BILL_DAYS, RateLoader
from emc.maths.implied_move import (
    SQRT_2_OVER_PI,
    EarningsEvent,
    ImpliedMoveResult,
    check_freshness,
    eligible_expiries,
    implied_move_for_event,
)
from emc.maths.realised_move import realised_move
from emc.maths.time import time_to_expiry
from emc.paths import CACHE_DIR, REPORTS_DIR

log = logging.getLogger("stage2_check")

LIVE_DIR = CACHE_DIR / "live_chains"
SELECT_BEFORE = dt.date(2026, 12, 19)
N_PICK_BMO, N_PICK_AMC = 1, 2
STRADDLE_VS_TWO_EXPIRY_FLAG = 1.5   # flag when straddle move > 1.5 x two-expiry move


# ---------------------------------------------------------------------------
# A. Realised moves
# ---------------------------------------------------------------------------


def part_a(pl: PriceLoader) -> pd.DataFrame:
    s1 = pd.read_csv(REPORTS_DIR / "stage1_check.csv", parse_dates=["date"])
    s1 = s1[s1["confirmed"]]
    rows, results = [], []
    for t, g in s1.groupby("ticker", sort=False):
        prices = pl.get_prices(t, start=dt.date(2015, 1, 1))
        for r in g.itertuples(index=False):
            ev = EarningsEvent(t, r.date.date(), r.timing, r.timing_source, bool(r.confirmed))
            res = realised_move(ev, prices)
            results.append((res, prices))
            rows.append(res.to_dict())
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS_DIR / "stage2_realised.csv", index=False, float_format="%.6f")

    print("=" * 100)
    print(f"A. Realised moves: {len(out)} SEC-confirmed events, {int((out['status'] == 'ok').sum())} ok")
    show = out[["ticker", "announce_date", "timing", "date0", "close0", "date1", "close1", "dividend",
                "simple_return", "log_return", "abs_return", "status"]].copy()
    for c in ("simple_return", "log_return", "abs_return"):
        show[c] = show[c].map(lambda x: f"{x:+.4%}" if pd.notna(x) else "NaN")
    print(show.to_string(index=False))
    print(f"Saved {REPORTS_DIR / 'stage2_realised.csv'}")

    # Cross-check against stage 1's independently computed move
    merged = out.merge(s1.assign(announce_date=[d.date() for d in s1["date"]])[["ticker", "announce_date", "move"]],
                       on=["ticker", "announce_date"])
    diff = (merged["simple_return"] - merged["move"]).abs()
    print(f"Max |stage2 simple return - stage1 move| = {diff.max():.2e} "
          f"(differences come only from dividends added back: {int(merged['dividend_adjusted'].sum())} event(s))")

    ok = [r for r, _ in results if r.status == "ok"]
    picks = {
        "BMO": next((r for r in ok if r.timing == "BMO"), None),
        "AMC": next((r for r in ok if r.timing == "AMC" and (r.date1 - r.date0).days == 1), None),
        "weekend/holiday": next((r for r in ok if (r.date1 - r.date0).days > 1), None),
    }
    if picks["weekend/holiday"] is None:
        picks["weekend/holiday"] = _gap_event_outside(pl)
    for label, r in picks.items():
        print("-" * 100)
        if r is None:
            print(f"{label}: no example found")
            continue
        print(f"Worked example ({label}): {r.ticker} {r.announce_date} {r.timing} (source {r.source})")
        print(arithmetic(r))
    return out


def _gap_event_outside(pl: PriceLoader):
    """None of the 32 have a weekend/holiday inside the window: find a confirmed one in the same tickers' history."""
    from emc.data.loaders.earnings_history import EarningsHistoryLoader

    eh = EarningsHistoryLoader()
    # The 4 stage-1 tickers first, then names that often report on a Monday morning
    # or around holidays (one extra SEC lookup each, cached).
    for t in ("JPM", "AAPL", "MSFT", "NVDA", "MCD", "CAT", "KO", "HD"):
        ev = eh.get_earnings_events(t)
        prices = pl.get_prices(t, start=dt.date(2015, 1, 1))
        for e in ev.sort_values("announce_date", ascending=False).itertuples(index=False):
            if not e.confirmed or e.timing not in ("BMO", "AMC"):
                continue
            r = realised_move(e, prices)
            if r.status == "ok" and (r.date1 - r.date0).days > 1:
                print(f"(none of the 32 stage-1 events has a weekend or holiday inside its window; "
                      f"using the most recent SEC-confirmed {t} event that does)")
                r.source = f"{r.source} (outside the 32 stage-1 events)"
                return r
    return None


def arithmetic(r) -> str:
    gap = (r.date1 - r.date0).days
    skipped = [r.date0 + dt.timedelta(days=i) for i in range(1, gap)]
    lines = [
        f"  window: {r.timing} on {r.announce_date:%a %d %b %Y} -> close {r.date0:%a %d %b} to close {r.date1:%a %d %b}",
    ]
    if skipped:
        lines.append("  skipped (no session): " + ", ".join(
            f"{d:%a %d %b}{' (holiday)' if d.weekday() < 5 and not is_trading_day(d) else ''}" for d in skipped))
    lines += [
        f"  close0 = {r.close0:.4f}   close1 = {r.close1:.4f}   dividend ex in window = {r.dividend:.4f}",
        f"  simple = ({r.close1:.4f} + {r.dividend:.4f}) / {r.close0:.4f} - 1 = {r.simple_return:+.6f} = {r.simple_return:+.4%}",
        f"  log    = ln({(r.close1 + r.dividend):.4f} / {r.close0:.4f}) = {r.log_return:+.6f}",
        f"  abs    = {r.abs_return:.6f}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# B. Implied moves on upcoming announcements
# ---------------------------------------------------------------------------


def rank_candidates(earnings: pd.DataFrame, quotes: pd.DataFrame, today: dt.date,
                    before: dt.date = SELECT_BEFORE) -> pd.DataFrame:
    """Upcoming events with >= 2 eligible expiries in ``quotes``, ranked by near-ATM open interest.

    Liquidity = open interest summed over the first two eligible expiries,
    strikes within 10% of spot.
    """
    rows = []
    for r in earnings.itertuples(index=False):
        if not (today < r.announce_date < before) or r.timing not in ("AMC", "BMO"):
            continue
        q = quotes[quotes["ticker"] == r.ticker]
        if q.empty:
            continue
        el = eligible_expiries(r.announce_date, r.timing, list(q["expiry"]))
        if len(el) < 2:
            continue
        spot = float(q["underlying_price"].median())
        near = q[q["expiry"].isin(el[:2]) & ((q["strike"] / spot - 1).abs() < 0.10)]
        rows.append({"ticker": r.ticker, "announce_date": r.announce_date, "timing": r.timing,
                     "expiry1": el[0], "expiry2": el[1], "open_interest": float(near["open_interest"].sum()),
                     "volume": float(near["volume"].fillna(0).sum())})
    cols = ["ticker", "announce_date", "timing", "expiry1", "expiry2", "open_interest", "volume"]
    return pd.DataFrame(rows, columns=cols).sort_values("open_interest", ascending=False).reset_index(drop=True)


def pick(ranked: pd.DataFrame, n_bmo: int = N_PICK_BMO, n_amc: int = N_PICK_AMC) -> pd.DataFrame:
    """Most liquid BMO event(s) and AMC event(s), for a mix of timings."""
    b = ranked[ranked["timing"] == "BMO"].head(n_bmo)
    a = ranked[ranked["timing"] == "AMC"].head(n_amc + (n_bmo - len(b)))
    return pd.concat([a, b]).sort_values("announce_date").reset_index(drop=True)


def market_open(now: dt.datetime) -> bool:
    et = now.astimezone(ET)
    close = session_close(et.date())
    return close is not None and dt.datetime.combine(et.date(), dt.time(9, 30), tzinfo=ET) <= et < close


def capture_live(tickers: list[str]) -> None:
    from emc.data.loaders.yfinance_loader import YFinanceLoader

    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    y = YFinanceLoader()
    for t in tickers:
        q = y.get_option_quotes(t, max_days=60, moneyness=0.25)
        p = LIVE_DIR / f"{t}_{q['snapshot_ts'].min():%Y%m%dT%H%M%SZ}.parquet"
        q.to_parquet(p, index=False)
        print(f"captured {t}: {len(q)} quotes -> {p.name}")


def live_chain(ticker: str) -> tuple[pd.DataFrame | None, Path | None]:
    """Latest saved live chain for ``ticker`` that was taken during market hours."""
    for p in sorted(LIVE_DIR.glob(f"{ticker}_*.parquet"), reverse=True):
        q = pd.read_parquet(p)
        q["snapshot_ts"] = pd.to_datetime(q["snapshot_ts"], utc=True)
        q["expiry"] = q["expiry"].astype(object)
        if check_freshness("yfinance", q["snapshot_ts"]) is None:
            return q, p
    return None, None


def choose_quotes(ticker: str, snap_loader: SnapshotLoader, index: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    on = index[index["on_schedule"]]
    if not on.empty:
        d = on["date_et"].max()
        q = snap_loader.load_option_quotes([ticker], start=d, end=d)
        if not q.empty:
            return q, f"emc-data snapshot {d} (on schedule)"
    q, p = live_chain(ticker)
    if q is not None:
        return q, f"live yfinance chain {p.name}, taken during market hours (no on-schedule snapshot exists yet)"
    d = index["date_et"].max()
    q = snap_loader.load_option_quotes([ticker], start=d, end=d)
    return q, f"OFF-SCHEDULE emc-data snapshot {d} (no on-schedule snapshot or live chain; expect a stale refusal)"


def ex_dividend_date(ticker: str) -> dt.date | None:
    try:
        import yfinance as yf

        v = yf.Ticker(ticker).calendar.get("Ex-Dividend Date")
        return v if isinstance(v, dt.date) else None
    except Exception as exc:  # network/parse: the flag is optional
        log.warning("%s: ex-dividend date unavailable (%s)", ticker, exc)
        return None


def fmt(x: float, nd: int = 6) -> str:
    return "NaN" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def handcheck_section(ev: EarningsEvent, res: dict[str, ImpliedMoveResult], quote_desc: str, rate_info,
                      exdiv: dt.date | None, q: pd.DataFrame) -> tuple[str, list[str]]:
    a, b = res["straddle"], res["two_expiry"]
    odd: list[str] = []
    L = [f"## {ev.ticker}: {ev.timing} on {ev.announce_date:%a %d %b %Y}", ""]
    L += [f"- Earnings date: from the latest emc-data earnings snapshot (Yahoo), **unconfirmed** (no 8-K yet); "
          f"run with `allow_unconfirmed=True`, so results carry `date_status=\"{a.date_status}\"`.",
          f"- Quotes: {quote_desc}. `source={a.source}`, `snapshot_ts={a.snapshot_ts}` "
          f"({a.snapshot_ts.tz_convert(ET):%Y-%m-%d %H:%M:%S} ET)." if a.snapshot_ts is not None else f"- Quotes: {quote_desc}",
          f"- Spot S = median underlying_price = **{fmt(a.spot, 4)}**.",
          f"- Rate: DTB3 {rate_info.discount_yield if rate_info.discount_yield is not None else 'n/a'} "
          f"on {rate_info.rate_date} ({rate_info.rate_source}) -> r = -(365/{BILL_DAYS}) ln(1 - d x {BILL_DAYS}/360) "
          f"= **{rate_info.rate:.6f}**.",
          f"- Next ex-dividend date (Yahoo): {exdiv or 'none listed'}.", ""]
    if a.status != "ok" and b.status != "ok" and not a.expiries:
        L += [f"**Refused:** {a.refusal_reason}", ""]
        odd.append(f"{ev.ticker}: refused ({a.refusal_reason})")
        return "\n".join(L), odd

    # Time and forward for each expiry used
    dets = {d.expiry: d for d in (a.expiries + b.expiries)}
    tt = {e: time_to_expiry(a.snapshot_ts, e) for e in dets}
    L += ["### Time to expiry and the implied forward", ""]
    for e, d in sorted(dets.items()):
        L += [f"**Expiry {e:%a %d %b %Y}** (close {'13:00' if session_close(e) and session_close(e).hour == 13 else '16:00'} ET)", "",
              f"- Trading time: {tt[e].session_fraction_left:.6f} of today's session left + {tt[e].full_sessions} whole "
              f"sessions = {d.trading_days:.6f} trading days -> T = {d.trading_days:.6f} / 252 = **{d.t_trading:.6f}**",
              f"- Calendar time: {d.t_calendar * 365:.6f} days -> T_cal = / 365 = **{d.t_calendar:.6f}** "
              f"(calendar/trading = {d.t_calendar / d.t_trading:.3f}x)",
              f"- Forward: e^(r T_cal) = e^({rate_info.rate:.6f} x {d.t_calendar:.6f}) = {math.exp(rate_info.rate * d.t_calendar):.8f}", ""]
        L += ["| K | call bid | call ask | call mid | put bid | put ask | put mid | F = K + e^(rT)(C - P) |",
              "|---|---|---|---|---|---|---|---|"]
        for k, f_est in zip(d.forward_strikes, d.forward_estimates):
            g = q[(q["expiry"] == e) & (q["strike"] == k)]
            c, p = g[g["option_type"] == "C"].iloc[0], g[g["option_type"] == "P"].iloc[0]
            L.append(f"| {k:g} | {c['bid']:.2f} | {c['ask']:.2f} | {(c['bid'] + c['ask']) / 2:.4f} | {p['bid']:.2f} | "
                     f"{p['ask']:.2f} | {(p['bid'] + p['ask']) / 2:.4f} | {f_est:.4f} |")
        L += ["", f"Median -> **F = {d.forward:.4f}**", ""]

    # Method A
    L += ["### Method A: straddle", ""]
    if a.status == "ok" or math.isfinite(a.strike):
        L += [f"- First eligible expiry {a.expiry1}; strike nearest F = {a.forward1:.4f}: **K = {a.strike:g}**",
              f"- Call {a.call_bid:.2f} / {a.call_ask:.2f} -> mid {a.call_mid:.4f}; put {a.put_bid:.2f} / {a.put_ask:.2f} -> mid {a.put_mid:.4f}",
              f"- Relative spread = ({a.call_ask:.2f} + {a.put_ask:.2f} - {a.call_bid:.2f} - {a.put_bid:.2f}) / "
              f"({a.call_mid:.4f} + {a.put_mid:.4f}) = {fmt(a.rel_spread, 4)} (limit 0.10)"]
    if a.status == "ok":
        L += [f"- Implied move = ({a.call_mid:.4f} + {a.put_mid:.4f}) / {a.spot:.4f} = **{a.implied_move:.6f} = {a.implied_move:.2%}**", ""]
    else:
        L += [f"- **Refused:** {a.refusal_reason}", ""]
        odd.append(f"{ev.ticker} straddle refused: {a.refusal_reason}")

    # Method B
    L += ["### Method B: two-expiry term structure", ""]
    for i, d in enumerate(b.expiries, start=1):
        legs = [lg for lg in b.legs if lg.expiry == d.expiry]
        if not legs:
            continue
        L += [f"**Expiry {i}: {d.expiry}**, bracketing strikes K_lo = {d.k_lo:g}, K_hi = {d.k_hi:g} around F = {d.forward:.4f}", "",
              "| K | type | bid | ask | mid | IV (Black, F, T_trading, discount T_cal) |", "|---|---|---|---|---|---|"]
        for lg in legs:
            L.append(f"| {lg.strike:g} | {lg.option_type} | {lg.bid:.2f} | {lg.ask:.2f} | {lg.mid:.4f} | {fmt(lg.iv, 6)} |")
        if math.isfinite(d.atm_iv):
            w = (0 - d.x_lo) / (d.x_hi - d.x_lo)
            L += ["", f"- IV(K_lo) = avg(call, put) = {d.iv_lo:.6f}; IV(K_hi) = {d.iv_hi:.6f}",
                  f"- x_lo = ln({d.k_lo:g}/{d.forward:.4f}) = {d.x_lo:.6f}; x_hi = ln({d.k_hi:g}/{d.forward:.4f}) = {d.x_hi:.6f}",
                  f"- weight = (0 - x_lo)/(x_hi - x_lo) = {w:.6f}; sigma{i} = {d.iv_lo:.6f} + {w:.6f} x ({d.iv_hi:.6f} - {d.iv_lo:.6f}) = **{d.atm_iv:.6f}**", ""]
    if math.isfinite(b.sigma1) and math.isfinite(b.sigma2):
        w1, w2 = b.sigma1 ** 2 * b.T1, b.sigma2 ** 2 * b.T2
        L += [f"- Total variances: sigma1^2 T1 = {b.sigma1:.6f}^2 x {b.T1:.6f} = {w1:.8f}; "
              f"sigma2^2 T2 = {b.sigma2:.6f}^2 x {b.T2:.6f} = {w2:.8f}",
              f"- s^2 = ({w2:.8f} - {w1:.8f}) / ({b.T2:.6f} - {b.T1:.6f}) = **{fmt(b.s2, 6)}** (s = {fmt(b.s, 4)}, normal-day vol)",
              f"- E = sigma1^2 T1 - s^2 T1 = {w1:.8f} - {fmt(b.s2, 6)} x {b.T1:.6f} = **{fmt(b.E, 8)}**",
              f"  (check: T1 T2 (sigma1^2 - sigma2^2)/(T2 - T1) = "
              f"{b.T1 * b.T2 * (b.sigma1 ** 2 - b.sigma2 ** 2) / (b.T2 - b.T1):.8f})"]
    if b.status == "ok":
        L += [f"- sqrt(E) = **{b.sqrt_E:.6f}** (earnings-day standard deviation); "
              f"expected |move| = {b.sqrt_E:.6f} x {SQRT_2_OVER_PI:.7f} = **{b.implied_move:.6f} = {b.implied_move:.2%}**", ""]
        # calendar-time version: total variances do not depend on the clock; the split does
        d1, d2 = b.expiries
        w1, w2 = b.sigma1 ** 2 * b.T1, b.sigma2 ** 2 * b.T2
        e_cal = (w1 * d2.t_calendar - w2 * d1.t_calendar) / (d2.t_calendar - d1.t_calendar)
        move_cal = math.sqrt(e_cal) * SQRT_2_OVER_PI if e_cal > 0 else math.nan
        L += ["**Trading time vs calendar time.** The total variances sigma^2 T are fixed by the prices whichever clock is used; "
              "only the split changes. E = (w1 T2 - w2 T1)/(T2 - T1):",
              f"- trading time: T1 = {b.T1:.6f}, T2 = {b.T2:.6f} -> E = {b.E:.8f}, move {b.implied_move:.2%}",
              f"- calendar time: T1 = {d1.t_calendar:.6f}, T2 = {d2.t_calendar:.6f} -> E = {e_cal:.8f}, move {fmt(move_cal * 100, 2)}%",
              f"- calendar-time sigmas would be {math.sqrt(w1 / d1.t_calendar):.4f} and {math.sqrt(w2 / d2.t_calendar):.4f} "
              f"(vs {b.sigma1:.4f} and {b.sigma2:.4f} in trading time)", ""]
        if math.isfinite(move_cal) and abs(move_cal / b.implied_move - 1) > 0.10:
            odd.append(f"{ev.ticker}: two-expiry move is {b.implied_move:.2%} in trading time but {move_cal:.2%} in "
                       "calendar time; the expiries span different numbers of weekends/holidays")
    else:
        L += [f"- **Refused:** {b.refusal_reason}", ""]
        odd.append(f"{ev.ticker} two-expiry refused: {b.refusal_reason}")

    # Consistency and flags
    if a.status == "ok" and b.status == "ok":
        ratio = a.implied_move / b.implied_move
        from_sigma1 = SQRT_2_OVER_PI * b.sigma1 * math.sqrt(b.T1) if a.expiry1 == b.expiry1 else math.nan
        L += ["### Cross-checks", "",
              f"- Straddle / two-expiry = {a.implied_move:.4f} / {b.implied_move:.4f} = **{ratio:.2f}x**",
              f"- Normal-approximation straddle from sigma1: sqrt(2/pi) sigma1 sqrt(T1) = {fmt(from_sigma1, 6)} "
              f"vs straddle {a.implied_move:.6f}",
              f"- Normal days priced into the straddle: {b.expiries[0].trading_days - 1:.2f} non-earnings trading days "
              f"at s = {b.s:.4f}", ""]
        if ratio > STRADDLE_VS_TWO_EXPIRY_FLAG:
            msg = (f"{ev.ticker}: straddle move {a.implied_move:.2%} is {ratio:.2f}x the two-expiry move {b.implied_move:.2%}; "
                   f"the first eligible expiry is {b.expiries[0].trading_days:.1f} trading days away, so the straddle "
                   "also prices many normal days")
            odd.append(msg)
    for f in a.flags + [f for f in b.flags if f not in a.flags]:
        odd.append(f"{ev.ticker}: {f}")
    if odd:
        L += ["### Flags", ""] + [f"- {o}" for o in odd] + [""]
    return "\n".join(L), odd


NOT_YET_TESTED = [
    "Re-run B from an on-schedule snapshot taken on the last session before each announcement "
    "(AVGO: 8 Dec, ORCL: 14 Dec before the close, GIS: 16 Dec) and compare with today's numbers: the straddle should "
    "shrink towards the two-expiry move as the normal days run off.",
    "Snapshot-to-snapshot stability: the same event's two-expiry E across consecutive daily snapshots "
    "(needs several on-schedule snapshots; only one off-schedule snapshot exists today).",
    "Freshness rule on real on-schedule snapshot files (so far only tested on fixtures and live chains).",
    "Realised vs implied for these 3 events (scripts/post_event_check.py on or after 18 Dec 2026), including SEC confirmation "
    "of date and timing for upcoming events.",
    "Exceedance rate vs the 42% benchmark: needs implied moves for many past events (stage 3 data), not just 3.",
    "An AMC event where the first eligible expiry is the very next session (e.g. a Thursday AMC with a Friday weekly): "
    "the straddle and two-expiry methods should then nearly agree.",
    "Behaviour across a real ex-dividend date inside the option life (flag only so far).",
]


def part_b(tickers: list[str] | None, capture: bool, today: dt.date) -> pd.DataFrame:
    sl = SnapshotLoader()
    index = sl.snapshot_index()
    on_schedule = bool(index["on_schedule"].any())
    latest = index["date_et"].max()
    earnings = sl.load_earnings_snapshots(start=latest, end=latest)
    q_rank = sl.load_option_quotes(start=latest, end=latest)
    ranked = rank_candidates(earnings, q_rank, today)
    print("=" * 100)
    print(f"B. Candidates from snapshot {latest} ({'on' if on_schedule else 'OFF'} schedule), ranked by near-ATM open interest:")
    print(ranked.to_string(index=False))
    chosen = ranked[ranked["ticker"].isin(tickers)] if tickers else pick(ranked)
    print(f"Chosen: {', '.join(chosen['ticker'])}")
    if capture:
        if market_open(dt.datetime.now(dt.UTC)):
            capture_live(list(chosen["ticker"]))
        else:
            print("--capture ignored: the market is closed")

    rates = RateLoader()
    sections, all_odd, rows, events_json = [], [], [], []
    for c in chosen.itertuples(index=False):
        er = earnings[earnings["ticker"] == c.ticker].iloc[0]
        ev = EarningsEvent(c.ticker, c.announce_date, c.timing, str(er["source"]), bool(er["confirmed"]))
        q, desc = choose_quotes(c.ticker, sl, index)
        snap_date = pd.to_datetime(q["snapshot_ts"], utc=True).min().tz_convert(ET).date()
        rate_info = rates.get_rate(snap_date)
        exdiv = ex_dividend_date(c.ticker)
        res = implied_move_for_event(ev, q, rate=rate_info.rate, rate_source=rate_info.rate_source,
                                     allow_unconfirmed=True, ex_dividend_date=exdiv)
        text, odd = handcheck_section(ev, res, desc, rate_info, exdiv, q)
        sections.append(text)
        all_odd += odd
        for m, r in res.items():
            rows.append(r.to_dict())
        events_json.append({
            "ticker": ev.ticker, "announce_date": ev.announce_date.isoformat(), "timing": ev.timing,
            "quote_source": desc, "snapshot_ts": str(res["straddle"].snapshot_ts),
            **{f"{m}_status": r.status for m, r in res.items()},
            **{f"{m}_move": (r.implied_move if math.isfinite(r.implied_move) else None) for m, r in res.items()},
            **{f"{m}_refusal": r.refusal_reason for m, r in res.items()},
        })

    out = pd.DataFrame(rows)
    out.to_csv(REPORTS_DIR / "stage2_implied.csv", index=False)
    (REPORTS_DIR / "stage2_events.json").write_text(json.dumps(events_json, indent=2), encoding="utf-8")

    table = ["| ticker | date | timing | straddle move | two-expiry move | status |", "|---|---|---|---|---|---|"]
    for e in events_json:
        st = "ok" if e["straddle_status"] == e["two_expiry_status"] == "ok" else \
            f"straddle {e['straddle_status']}, two-expiry {e['two_expiry_status']}"
        sm = f"{e['straddle_move']:.2%}" if e["straddle_move"] is not None else "refused"
        tm = f"{e['two_expiry_move']:.2%}" if e["two_expiry_move"] is not None else "refused"
        table.append(f"| {e['ticker']} | {e['announce_date']} | {e['timing']} | {sm} | {tm} | {st} (unconfirmed date) |")

    last = index[index["date_et"] == latest].iloc[0]
    span = f"{last['first_ts'].tz_convert(ET):%H:%M}-{last['last_ts'].tz_convert(ET):%H:%M} ET"
    md = [f"# Stage 2 hand-check: implied moves ({dt.datetime.now(ET):%Y-%m-%d %H:%M} ET)", "",
          "Every number below comes from `emc.maths` (tested Python). Each step is written out so it can be redone "
          "with a calculator. Conventions: trading time T = (share of today's session left + whole sessions to expiry) "
          "/ 252 for variance; calendar ACT/365 for discounting; mids = (bid + ask)/2.", "",
          f"Snapshot status: latest emc-data snapshot is {latest}, "
          f"{'on schedule' if on_schedule else f'**OFF schedule** (taken {span}, outside 14:30-16:00), so the maths would refuse it as stale'}. "
          "Quotes used are listed per event.", "",
          "## Results", "", *table, "",
          "Candidates (ranked by near-ATM open interest in the first two eligible expiries):", "",
          ranked.to_markdown(index=False) if hasattr(ranked, "to_markdown") and _has_tabulate() else
          "```\n" + ranked.to_string(index=False) + "\n```", "",
          "Rule used to choose: the most liquid BMO event and the two most liquid AMC events announcing before "
          f"{SELECT_BEFORE:%d %b %Y}.", ""]
    md += sections
    md += ["## Anything odd", ""] + ([f"- {o}" for o in all_odd] or ["- nothing flagged"]) + [""]
    md += ["## Not yet testable (needs more snapshots or the events to happen)", ""] + [f"- {x}" for x in NOT_YET_TESTED]
    path = REPORTS_DIR / "stage2_handcheck.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n".join(table))
    print("\nFlags:")
    for o in all_odd:
        print(" -", o)
    print(f"\nSaved {path}, {REPORTS_DIR / 'stage2_implied.csv'}, {REPORTS_DIR / 'stage2_events.json'}")
    return out


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", action="store_true", help="save live chains of the chosen tickers first (market hours)")
    ap.add_argument("--tickers", nargs="*", help="override the automatic choice")
    ap.add_argument("--skip-a", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    today = dt.datetime.now(ET).date()
    if not args.skip_a:
        part_a(PriceLoader())
    part_b([t.upper() for t in args.tickers] if args.tickers else None, args.capture, today)
    return 0


if __name__ == "__main__":
    sys.exit(main())
