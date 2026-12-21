"""First implied-vs-realised report from the emc-data snapshots (exploratory, not the stage 3 study).

For every event the collector listed with an announcement between the first and
last snapshot:
  * implied move (straddle and two-expiry) from the LAST on-schedule snapshot that
    is still before the event (check_snapshot_window), plus the straddle from every
    earlier on-schedule snapshot to see how the implied move builds up;
  * the realised move close to close (CLAUDE.md windows) from Yahoo daily prices via
    PriceLoader + realised_move;
  * a realised-move PROXY (cross-check) from the snapshots' own underlying_price: the 14:45 ET
    spot in the last snapshot before the event to the 14:45 ET spot in the first
    snapshot after it. This is NOT the close-to-close move CLAUDE.md defines (that
    needs daily closes from Yahoo, not reachable from where this was run). The
    proxy adds about one normal day of variance to the jump.

Dates are Yahoo's (unconfirmed by SEC here), so allow_unconfirmed=True and every
row says date_status="unconfirmed". The risk-free rate is the fallback constant
(FRED unreachable); stage 2 measured the straddle's sensitivity to r as zero.

Usage:  python scripts/first_report.py <path to emc-data clone> <output dir>
"""
from __future__ import annotations

import datetime as dt
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from emc.data.loaders.snapshot_loader import SnapshotLoader, snapshot_timing
from emc.maths.implied_move import check_snapshot_window, implied_move_for_event
from emc.data.loaders.price_loader import PriceLoader
from emc.maths.realised_move import EXCEEDANCE_PROBABILITY_NORMAL, realised_move
from emc.settings import FALLBACK_RISK_FREE_RATE

log = logging.getLogger("first_report")


def main(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sl = SnapshotLoader(root, pull=False)
    files = sl.list_files()
    opt_files = files[files.kind == "options"].sort_values("date_et")
    first_snap, last_snap = opt_files.date_et.min(), opt_files.date_et.max()

    # events: every (ticker, date, timing) any earnings file listed inside the snapshot span
    ev = pd.concat([pd.read_parquet(p) for p in files[files.kind == "earnings"].path])
    ev["announce_date"] = pd.to_datetime(ev["announce_date"]).dt.date
    ev = ev[(ev.announce_date >= first_snap) & (ev.announce_date <= last_snap)]
    ev = ev.drop_duplicates(["ticker", "announce_date", "timing"]).sort_values(["announce_date", "ticker"])
    dupes = ev[ev.duplicated("ticker", keep=False)]
    if len(dupes):
        log.warning("ticker listed with more than one date/timing: %s", dupes.to_dict("records"))
    tickers = sorted(ev.ticker.unique())

    q = pd.concat([sl._read_options(p, tickers) for p in opt_files.path])
    timing = snapshot_timing(q.drop_duplicates("snapshot_ts").snapshot_ts)
    timing["date_et"] = timing.snapshot_et.dt.date
    per_day = timing.groupby("date_et").agg(first=("snapshot_et", "min"), last=("snapshot_et", "max"),
                                            on_schedule=("on_schedule", "all"))
    on_sched = per_day.on_schedule.to_dict()
    q["date_et"] = q.snapshot_ts.dt.tz_convert("America/New_York").dt.date
    spot = q.groupby(["ticker", "date_et"]).underlying_price.median()

    rows, path_rows = [], []
    for e in ev.itertuples(index=False):
        before = [d for d in sorted(q.date_et.unique())
                  if on_sched.get(d) and check_snapshot_window(e.announce_date, e.timing,
                      q.loc[q.date_et == d, "snapshot_ts"].iloc[0]) is None]
        base = {"ticker": e.ticker, "announce_date": e.announce_date, "timing": e.timing}
        if not before:
            rows.append(base | {"status": "refused", "reason": "no on-schedule snapshot before the event"})
            continue
        # straddle path through time
        for d in before:
            r = implied_move_for_event(e, q[(q.ticker == e.ticker) & (q.date_et == d)], rate=FALLBACK_RISK_FREE_RATE,
                                       rate_source="fallback", methods=("straddle",), allow_unconfirmed=True)["straddle"]
            path_rows.append(base | {"snapshot_date": d, "days_before": int(np.busday_count(d, e.announce_date)),
                                     "straddle": r.implied_move, "status": r.status, "reason": r.refusal_reason,
                                     "expiry1": r.expiry1})
        d0 = before[-1]
        res = implied_move_for_event(e, q[(q.ticker == e.ticker) & (q.date_et == d0)], rate=FALLBACK_RISK_FREE_RATE,
                                     rate_source="fallback", allow_unconfirmed=True)
        st, te = res["straddle"], res["two_expiry"]
        after = [d for d in sorted(q.date_et.unique()) if d > d0 and
                 check_snapshot_window(e.announce_date, e.timing, q.loc[q.date_et == d, "snapshot_ts"].iloc[0]) is not None]
        d1 = after[0] if after else None
        s0 = spot.get((e.ticker, d0), np.nan)
        s1 = spot.get((e.ticker, d1), np.nan) if d1 else np.nan
        realised = s1 / s0 - 1 if d1 else np.nan
        gap = int(np.busday_count(d0, d1)) if d1 else None
        rows.append(base | {
            "status": "ok", "pre_snapshot": d0, "post_snapshot": d1, "sessions_between": gap,
            "spot_pre": s0, "spot_post": s1, "realised_proxy": realised,
            "straddle": st.implied_move, "straddle_status": st.status, "straddle_reason": st.refusal_reason,
            "straddle_expiry": st.expiry1, "straddle_rel_spread": st.rel_spread,
            "two_expiry": te.implied_move, "two_expiry_status": te.status, "two_expiry_reason": te.refusal_reason,
            "two_expiry_expiries": f"{te.expiry1} / {te.expiry2}" if te.expiry2 else None,
            "ratio_straddle": abs(realised) / st.implied_move if st.status == "ok" else np.nan,
            "ratio_two_expiry": abs(realised) / te.implied_move if te.status == "ok" else np.nan,
            "flags": "; ".join(sorted(set(st.flags + te.flags))),
        })
    res_df = pd.DataFrame(rows)
    pl = PriceLoader()
    cc = []
    for e in ev.itertuples(index=False):
        prices = pl.get_prices(e.ticker, start=e.announce_date - dt.timedelta(days=10))
        m = realised_move(e, prices, allow_unconfirmed=True)
        cc.append({"ticker": e.ticker, "announce_date": e.announce_date, "realised_cc": m.simple_return,
                   "cc_status": m.status, "cc_reason": m.refusal_reason, "cc_date0": m.date0, "cc_date1": m.date1})
    res_df = res_df.merge(pd.DataFrame(cc), on=["ticker", "announce_date"], how="left")
    res_df["ratio_cc"] = res_df.realised_cc.abs() / res_df.straddle
    res_df["ratio_cc_2x"] = res_df.realised_cc.abs() / res_df.two_expiry
    path_df = pd.DataFrame(path_rows)
    res_df.to_csv(out / "first_report_events.csv", index=False)
    path_df.to_csv(out / "first_report_straddle_path.csv", index=False)
    print(res_df.drop(columns=["flags"]).to_string())
    ok = res_df[res_df.ratio_cc.notna()]
    print(f"\nN with straddle + close-to-close move: {len(ok)}")
    if len(ok):
        print(f"median |realised|/straddle: {ok.ratio_cc.median():.2f}; "
              f"exceeded: {(ok.ratio_cc > 1).sum()}/{len(ok)} "
              f"(benchmark if straddle were fair and moves normal: {EXCEEDANCE_PROBABILITY_NORMAL:.0%})")
    print(per_day.to_string())
    per_day.to_csv(out / "first_report_snapshot_days.csv")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
