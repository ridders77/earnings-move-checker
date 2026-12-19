"""Stage 3 dataset: one row per (earnings event, entry day), 2010-2025.

For every event of every ticker in the universe:

1. **Event date and timing.** Candidate dates and times from I/B/E/S
   (via WRDS), confirmed against SEC 8-K Item 2.02 filings with the same rule
   as stage 1 (:func:`emc.data.loaders.earnings_history.confirm_events`). Only
   confirmed events are used unless ``allow_unconfirmed`` (then every row is
   stamped ``date_status="unconfirmed"`` by the maths).
2. **Windows.** ``date0`` = last close before the news, ``date1`` = first
   close after it (:func:`emc.maths.realised_move.realised_window`). The entry
   day is ``date0`` moved back ``entry_offset`` trading days (0 = the last
   moment before the news; 3 = the Gao, Xing & Zhang (2018) set-up).
3. **Implied move** from the OptionMetrics end-of-day chain on the entry day,
   by both stage 2 methods, with every stage 2 refusal rule unchanged.
4. **Realised move** from the stage 2 function (Yahoo closes with dividends).
5. **Straddle trade**: the straddle picked by the straddle method, bought or
   sold at the entry close and closed at ``date1``'s close (or held to expiry),
   at mid and after crossing the spread (:mod:`emc.study.straddle_returns`).

Nothing is filled: every missing piece becomes NaN plus a reason column.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from emc.data.calendar import is_trading_day, previous_trading_day
from emc.data.loaders.earnings_history import MATCH_WINDOW_DAYS, confirm_events
from emc.data.loaders.wrds_loader import WRDSDataError, WRDSLoader
from emc.data.rates import RateResult
from emc.data.schemas import SchemaError
from emc.data.sec_edgar import FILING_COLUMNS, SecUnavailable
from emc.maths.implied_move import EarningsEvent, implied_move_for_event
from emc.maths.realised_move import compare_moves, realised_move, realised_window
from emc.study.stats import quarter_label
from emc.study.straddle_returns import StraddleQuote, exit_problem, hold_to_expiry_return, straddle_return

log = logging.getLogger(__name__)

STUDY_START = dt.date(2010, 1, 1)
STUDY_END = dt.date(2025, 12, 31)
ENTRY_OFFSETS = (0, 3)
MAX_DAYS = 60          # expiries kept: up to 60 calendar days after the entry
MONEYNESS = 0.25       # strikes kept: spot +/- 25%
EXIT_MONEYNESS = 1.0   # at exit, look up the strike even after a huge move


# SEC's ticker map points to the company that files *today*. When a company
# re-organised under a new holding company, its earlier 8-Ks sit under the old
# CIK, so they are added explicitly (names checked on EDGAR, 19 Dec 2026).
PREDECESSOR_CIKS: dict[str, tuple[int, ...]] = {
    "DIS": (1001039,),   # TWDC Enterprises 18 Corp. (Walt Disney before the March 2019 holding company)
    "XOM": (34088,),     # Exxon Mobil Corp (before the 2026 holding company, new CIK 2115436)
}


def filings_with_predecessors(sec: Any) -> Callable[[str, dt.date], pd.DataFrame]:
    """Wrap ``sec.earnings_filings`` so a ticker's predecessor CIKs are searched too."""

    def get(ticker: str, since: dt.date) -> pd.DataFrame:
        frames = [sec.earnings_filings(ticker, since)]
        for cik in PREDECESSOR_CIKS.get(ticker.upper(), ()):
            frames.append(sec.earnings_filings(ticker, since, cik=cik))
        frames = [f for f in frames if len(f)]
        if not frames:
            return pd.DataFrame(columns=FILING_COLUMNS)
        out = pd.concat(frames, ignore_index=True).drop_duplicates("accession")
        return out.sort_values("acceptance_et").reset_index(drop=True)

    return get


@dataclass
class StudyInputs:
    """Data access for the study (each piece injectable for offline tests).

    wrds: option quotes, spot closes and I/B/E/S dates.
    prices: ticker -> price-history standard table (for the realised move).
    filings: (ticker, since) -> SEC 8-K Item 2.02 filings; None skips confirmation.
    rate: date -> risk-free rate (FRED DTB3, latest on or before the date).
    """

    wrds: WRDSLoader
    prices: Callable[[str], pd.DataFrame]
    filings: Callable[[str, dt.date], pd.DataFrame] | None
    rate: Callable[[dt.date], RateResult]


def shift_trading_days(d: dt.date, k: int) -> dt.date:
    """The trading day ``k`` sessions before the trading day ``d`` (k = 0 -> d)."""
    for _ in range(k):
        d = previous_trading_day(d)
    return d


def effective_expiry(expiry: dt.date) -> dt.date:
    """Last trading session of an option: the expiry date, or the trading day before it.

    Before 2015 monthly options carried a Saturday expiry date; they stopped
    trading on the Friday. Holidays move an expiry back the same way.
    """
    return expiry if is_trading_day(expiry) else previous_trading_day(expiry)


def split_between(prices: pd.DataFrame, ticker: str, after: dt.date, until: dt.date) -> float | None:
    """Split ratio of a split effective in ``(after, until]``, or None if there was none.

    A split changes what one option contract delivers: OptionMetrics then marks
    the old contracts non-standard and lists new ones, and the raw close is no
    longer comparable with the old strike. A trade held across a split is
    therefore refused, never "adjusted" by us. Example: Netflix split 7:1 on
    15 Jul 2015, its results day.
    """
    p = prices[prices["ticker"] == ticker]
    inside = np.array([after < d <= until for d in p["date"]], dtype=bool)
    ratios = p.loc[inside, "split_ratio"].astype(float)
    ratios = ratios[ratios != 1.0]
    return float(ratios.iloc[0]) if len(ratios) else None


def confirmed_events(ticker: str, inputs: StudyInputs, start: dt.date, end: dt.date
                     ) -> tuple[pd.DataFrame, pd.DataFrame, str | None]:
    """I/B/E/S events in [start, end] with SEC confirmation applied.

    Returns (events, audit, sec_error). If SEC is unavailable every event stays
    unconfirmed and ``sec_error`` says why.
    """
    ev = inputs.wrds.get_earnings_events(ticker)
    keep = np.array([start <= d <= end for d in ev["announce_date"]], dtype=bool)
    ev = ev[keep].reset_index(drop=True)
    sec_error = None
    filings = pd.DataFrame(columns=FILING_COLUMNS)
    if inputs.filings is None:
        sec_error = "SEC confirmation skipped"
    elif len(ev):
        since = min(ev["announce_date"]) - dt.timedelta(days=MATCH_WINDOW_DAYS + 1)
        try:
            filings = inputs.filings(ticker, since)
        except (SecUnavailable, KeyError) as exc:
            sec_error = f"{type(exc).__name__}: {exc}"
            log.warning("%s: SEC confirmation unavailable (%s)", ticker, sec_error)
    out, audit = confirm_events(ev, filings, primary="ibes")
    return out, audit, sec_error


def _find_pair(quotes: pd.DataFrame, expiry: dt.date, strike: float) -> StraddleQuote | None:
    g = quotes[(quotes["expiry"] == expiry) & np.isclose(quotes["strike"], strike)]
    c, p = g[g["option_type"] == "C"], g[g["option_type"] == "P"]
    if len(c) != 1 or len(p) != 1:
        return None
    return StraddleQuote(float(c["bid"].iloc[0]), float(c["ask"].iloc[0]),
                         float(p["bid"].iloc[0]), float(p["ask"].iloc[0]))


def _exit_quote(inputs: StudyInputs, ticker: str, date1: dt.date, expiry: dt.date, strike: float
                ) -> tuple[StraddleQuote | None, str | None, str | None]:
    """Exit prices at ``date1``'s close: (quote, how, refusal reason).

    If ``date1`` is the option's last trading session, it settles at intrinsic
    value against that day's close (``how="intrinsic"``); otherwise the same
    call and put are looked up in ``date1``'s chain (``how="quotes"``).
    """
    if date1 >= effective_expiry(expiry):
        s = inputs.wrds.spot_closes(ticker, [date1]).get(date1, math.nan)
        if not np.isfinite(s):
            return None, None, f"no close on expiry day {date1}"
        c, p = max(s - strike, 0.0), max(strike - s, 0.0)
        return StraddleQuote(c, c, p, p), "intrinsic", None
    try:
        q = inputs.wrds.get_option_quotes_on(ticker, date1, MAX_DAYS, EXIT_MONEYNESS)
    except (WRDSDataError, SchemaError) as exc:
        return None, None, f"exit chain: {exc}"
    pair = _find_pair(q, expiry, strike)
    if pair is None:
        return None, None, f"exit: no single call/put pair at {expiry} K={strike:g} on {date1}"
    problem = exit_problem(pair)
    return (None, None, problem) if problem else (pair, "quotes", None)


def evaluate_event(ev: EarningsEvent, inputs: StudyInputs, prices: pd.DataFrame, entry_offset: int = 0,
                   allow_unconfirmed: bool = False) -> dict[str, Any]:
    """One study row for one event and entry offset (see the module docstring)."""
    row: dict[str, Any] = {
        "ticker": ev.ticker, "announce_date": ev.announce_date, "timing": ev.timing,
        "event_source": ev.source, "confirmed": ev.confirmed, "quarter": quarter_label(ev.announce_date),
        "entry_offset": entry_offset,
    }
    win = realised_window(ev.announce_date, ev.timing)
    if win is None:
        row["implied_reason"] = row["realised_reason"] = row["trade_reason"] = f"timing {ev.timing}: window undefined"
        return row
    date0, date1 = win
    entry = shift_trading_days(date0, entry_offset)
    row.update(date0=date0, date1=date1, entry_date=entry)

    # Realised move (stage 2 function, unchanged).
    rm = realised_move(ev, prices, allow_unconfirmed=allow_unconfirmed)
    row.update(realised_status=rm.status, realised_reason=rm.refusal_reason, realised_return=rm.simple_return,
               abs_realised=rm.abs_return, dividend_adjusted=rm.dividend_adjusted)

    # Implied move (stage 2 maths, unchanged) from the entry day's chain.
    try:
        quotes = inputs.wrds.get_option_quotes_on(ev.ticker, entry, MAX_DAYS, MONEYNESS)
    except (WRDSDataError, SchemaError) as exc:
        row["implied_reason"] = row["trade_reason"] = f"entry chain: {exc}"
        return row
    rr = inputs.rate(entry)
    res = implied_move_for_event(ev, quotes, rate=rr.rate, rate_source=rr.rate_source,
                                 allow_unconfirmed=allow_unconfirmed)
    st, te = res["straddle"], res["two_expiry"]
    row.update(
        spot=st.spot, rate=rr.rate, rate_source=rr.rate_source, date_status=st.date_status,
        implied_status=st.status, implied_reason=st.refusal_reason, implied_straddle=st.implied_move,
        expiry1=st.expiry1, strike=st.strike, rel_spread=st.rel_spread,
        entry_call_bid=st.call_bid, entry_call_ask=st.call_ask, entry_put_bid=st.put_bid, entry_put_ask=st.put_ask,
        two_expiry_status=te.status, two_expiry_reason=te.refusal_reason, implied_two_expiry=te.implied_move,
        two_expiry_E=te.E, flags=";".join(st.flags),
    )
    for name, implied in (("straddle", st.implied_move), ("two_expiry", te.implied_move)):
        cmp_ = compare_moves(rm.simple_return, implied)
        row[f"ratio_{name}"], row[f"exceeded_{name}"] = cmp_.move_ratio, cmp_.exceeded

    # Straddle trade.
    if st.status != "ok":
        row["trade_reason"] = f"no straddle: {st.refusal_reason}"
        return row
    entry_q = StraddleQuote(st.call_bid, st.call_ask, st.put_bid, st.put_ask)
    eff = effective_expiry(st.expiry1)
    split = split_between(prices, ev.ticker, entry, max(date1, eff))
    if split is not None:
        row["trade_reason"] = f"stock split {split:g}:1 between entry {entry} and exit/expiry: trade refused"
        row["expiry_effective"] = eff
        return row
    exit_q, how, why = _exit_quote(inputs, ev.ticker, date1, st.expiry1, st.strike)
    row.update(exit_how=how, trade_reason=why)
    if exit_q is not None:
        row.update(exit_call_bid=exit_q.call_bid, exit_call_ask=exit_q.call_ask,
                   exit_put_bid=exit_q.put_bid, exit_put_ask=exit_q.put_ask)
        for side in ("long", "short"):
            for pricing in ("mid", "cross"):
                row[f"ret_{side}_{pricing}"] = straddle_return(entry_q, exit_q, side, pricing)
    s_t = inputs.wrds.spot_closes(ev.ticker, [eff]).get(eff, math.nan)
    row.update(expiry_effective=eff, spot_at_expiry=s_t)
    for side in ("long", "short"):
        for pricing in ("mid", "cross"):
            row[f"hold_{side}_{pricing}"] = hold_to_expiry_return(entry_q, st.strike, s_t, side, pricing)
    return row


def ticker_rows(ticker: str, inputs: StudyInputs, *, start: dt.date = STUDY_START, end: dt.date = STUDY_END,
                entry_offsets: Iterable[int] = ENTRY_OFFSETS, allow_unconfirmed: bool = False
                ) -> tuple[list[dict[str, Any]], pd.DataFrame, str | None]:
    """All study rows for one ticker, plus the SEC audit table and any SEC error."""
    ticker = ticker.upper()
    events, audit, sec_error = confirmed_events(ticker, inputs, start, end)
    prices = inputs.prices(ticker)
    offsets = list(entry_offsets)

    # Download every chain this ticker needs in one query per year.
    days: set[dt.date] = set()
    use = []
    for e in events.itertuples(index=False):
        ev = EarningsEvent.coerce(e._asdict())
        if not ev.confirmed and not allow_unconfirmed:
            continue
        use.append(ev)
        win = realised_window(ev.announce_date, ev.timing)
        if win:
            days.update(shift_trading_days(win[0], k) for k in offsets)
            days.add(win[1])
    if days:
        inputs.wrds.prefetch(ticker, days, MAX_DAYS)

    rows = []
    for ev in use:
        for k in offsets:
            rows.append(evaluate_event(ev, inputs, prices, k, allow_unconfirmed))
    skipped = len(events) - len(use)
    if skipped:
        log.info("%s: %d unconfirmed event(s) left out", ticker, skipped)
    return rows, audit.assign(ticker=ticker), sec_error


def build_dataset(tickers: Iterable[str], inputs: StudyInputs, **kw: Any) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run :func:`ticker_rows` for every ticker.

    Returns (events, audit, ticker_log). A ticker that fails outright (not in
    OptionMetrics, no prices) is recorded in ``ticker_log`` with the reason and
    the run carries on; nothing is silently skipped.
    """
    rows, audits, logs = [], [], []
    for t in tickers:
        try:
            r, a, sec_error = ticker_rows(t, inputs, **kw)
        except (WRDSDataError, LookupError, ValueError) as exc:
            log.error("%s: failed (%s)", t, exc)
            logs.append({"ticker": t, "status": "failed", "reason": f"{type(exc).__name__}: {exc}", "rows": 0})
            continue
        rows.extend(r)
        audits.append(a)
        n_conf = int(a["confirmed"].astype(bool).sum()) if len(a) else 0
        logs.append({"ticker": t, "status": "ok", "reason": sec_error, "ibes_events": int(len(a)),
                     "sec_confirmed": n_conf, "rows": len(r)})
        if len(r) == 0:
            log.warning("%s: no rows (%d I/B/E/S events, %d confirmed by SEC)", t, len(a), n_conf)
        log.info("%s: %d row(s)", t, len(r))
    events = pd.DataFrame(rows)
    audit = pd.concat(audits, ignore_index=True) if audits else pd.DataFrame()
    return events, audit, pd.DataFrame(logs)
