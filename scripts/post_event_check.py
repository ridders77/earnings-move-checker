"""Follow-up for the stage 2 hand-check: realised vs implied for the 3 upcoming events.

Reads data/reports/stage2_events.json (written by scripts/stage2_check.py).
For each event:
  1. If the reaction close has not happened yet (or is not yet settled), print "not yet".
  2. Otherwise confirm the date and timing against SEC 8-K Item 2.02
     (EarningsHistoryLoader). If the SEC disagrees with the date/timing the
     implied moves were computed for, say so: the event window may differ.
  3. Compute the realised move and print it against both implied moves,
     with move_ratio = |realised| / implied and exceeded = ratio > 1.

Usage:  python scripts/post_event_check.py
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import sys

import pandas as pd

from emc.data.calendar import last_completed_session
from emc.maths.implied_move import EarningsEvent
from emc.maths.realised_move import EXCEEDANCE_PROBABILITY_NORMAL, compare_moves, realised_move, realised_window
from emc.paths import REPORTS_DIR

log = logging.getLogger("post_event_check")


def status_for(ev: dict, now_utc: dt.datetime) -> tuple[str, dt.date]:
    """("not yet" | "ready", date of the reaction close)."""
    d = dt.date.fromisoformat(ev["announce_date"])
    _, d1 = realised_window(d, ev["timing"])
    return ("ready" if last_completed_session(now_utc) >= d1 else "not yet"), d1


def sec_event(ticker: str, d: dt.date, eh) -> pd.Series | None:
    """The SEC-confirmed event within 1 calendar day of ``d``, if any."""
    events = eh.get_earnings_events(ticker)
    near = events[[abs((x - d).days) <= 1 for x in events["announce_date"]]]
    near = near[near["confirmed"]]
    return near.iloc[0] if len(near) else None


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    path = REPORTS_DIR / "stage2_events.json"
    if not path.exists():
        print(f"{path} not found: run scripts/stage2_check.py first")
        return 1
    events = json.loads(path.read_text(encoding="utf-8"))
    now = dt.datetime.now(dt.UTC)
    eh = pl = None
    for ev in events:
        head = f"{ev['ticker']} {ev['announce_date']} {ev['timing']}"
        state, d1 = status_for(ev, now)
        if state == "not yet":
            print(f"{head}: not yet (reaction close {d1}; run on or after {d1 + dt.timedelta(days=1)})")
            continue
        if eh is None:
            from emc.data.loaders.earnings_history import EarningsHistoryLoader
            from emc.data.loaders.price_loader import PriceLoader
            eh, pl = EarningsHistoryLoader(), PriceLoader()
        d = dt.date.fromisoformat(ev["announce_date"])
        sec = sec_event(ev["ticker"], d, eh)
        if sec is None:
            print(f"{head}: no SEC 8-K Item 2.02 within 1 day yet{f' ({eh.sec_error})' if eh.sec_error else ''}: refused")
            continue
        note = ""
        if (sec["announce_date"], sec["timing"]) != (d, ev["timing"]):
            note = (f"  NOTE: SEC says {sec['announce_date']} {sec['timing']} (implied moves assumed {d} {ev['timing']}); "
                    "check the implied windows still hold")
        r = realised_move(EarningsEvent.coerce(sec), pl.get_prices(ev["ticker"], start=d - dt.timedelta(days=10)))
        print(f"{head}: confirmed by SEC ({sec['source']})")
        if note:
            print(note)
        if r.status != "ok":
            print(f"  realised move refused: {r.refusal_reason}")
            continue
        print(f"  realised: close {r.date0} {r.close0:.4f} -> {r.date1} {r.close1:.4f}"
              f"{f' + dividend {r.dividend:.4f}' if r.dividend_adjusted else ''}: {r.simple_return:+.2%} "
              f"(log {r.log_return:+.4f})")
        for m in ("straddle", "two_expiry"):
            imp = ev.get(f"{m}_move")
            if imp is None:
                print(f"  vs {m:<10}: implied refused ({ev.get(f'{m}_refusal')})")
                continue
            c = compare_moves(r.simple_return, imp)
            print(f"  vs {m:<10}: implied {imp:.2%}  ratio |realised|/implied = {c.move_ratio:.2f}  "
                  f"exceeded = {c.exceeded}")
    print(f"\nBenchmark: with normal moves and fair pricing, {EXCEEDANCE_PROBABILITY_NORMAL:.1%} of events exceed the implied move.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
