"""WRDS smoke test: run this once after setting up WRDS (docs/wrds_setup.md).

1. Connects (approve the Duo push on your phone).
2. Checks every table and column the loader uses exists, so a schema
   difference shows up here, not halfway through the study.
3. For one ticker and one known announcement, prints the I/B/E/S events, the
   OptionMetrics chain summary and both implied moves, plus sanity checks on
   the assumptions in wrds_loader.py (strike scale, -99.99 IV code, quote time).

Nothing is written except the gitignored cache under data/cache/wrds/.

Usage:
  python scripts/wrds_check.py
  python scripts/wrds_check.py --ticker MSFT --date 2020-01-29
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys

import numpy as np

from emc.data.loaders.wrds_loader import IBES_COLUMNS, OPPRCD_COLUMNS, PostgresConnection, WRDSLoader
from emc.data.rates import RateLoader
from emc.maths.implied_move import EarningsEvent, implied_move_for_event
from emc.maths.realised_move import realised_window

log = logging.getLogger("wrds_check")

EXPECTED = {
    ("optionm", "secnmd"): ["secid", "effect_date", "cusip", "ticker", "issuer"],
    ("optionm", "secprd"): ["secid", "date", "close"],
    ("optionm", "opprcd2020"): OPPRCD_COLUMNS,
    ("ibes", "actu_epsus"): IBES_COLUMNS + ["pdicity", "measure"],
}


def check_schema(conn: PostgresConnection) -> bool:
    ok = True
    for (schema, table), cols in EXPECTED.items():
        df = conn.query(
            "select column_name from information_schema.columns where table_schema = %(s)s and table_name = %(t)s",
            {"s": schema, "t": table},
        )
        have = set(df["column_name"]) if len(df) else set()
        if not have:
            print(f"  MISSING TABLE {schema}.{table} (no access, or a different name)")
            ok = False
            continue
        missing = [c for c in cols if c not in have]
        print(f"  {schema}.{table}: {'ok' if not missing else 'MISSING ' + str(missing)}")
        ok &= not missing
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--date", default="2020-01-28", help="a known announcement date of --ticker")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    conn = PostgresConnection()
    print("1. Connection")
    print("  ", conn.query("select current_user as u, now() as t").iloc[0].to_dict())
    print("2. Tables and columns")
    if not check_schema(conn):
        print("Schema check failed: fix before running the study (see docs/wrds_setup.md).")
        return 1

    ld = WRDSLoader(conn=conn)
    t, day = args.ticker.upper(), dt.date.fromisoformat(args.date)
    print(f"3. {t}: secid {ld.secid(t)}, CUSIPs {ld.cusips(t)}")
    ev = ld.get_earnings_events(t)
    print(f"   I/B/E/S events 2010-2025: {len(ev)}; timing counts {ev['timing'].value_counts().to_dict()}")
    match = ev[ev["announce_date"] == day]
    if match.empty:
        print(f"   {day} is not an I/B/E/S announcement date for {t}; nearest: "
              f"{min(ev['announce_date'], key=lambda d: abs((d - day).days)) if len(ev) else 'none'}")
        return 1
    e = EarningsEvent.coerce(match.iloc[0].to_dict())
    win = realised_window(e.announce_date, e.timing)
    if win is None:
        print(f"   timing {e.timing}: pick an event with BMO/AMC timing")
        return 1
    q = ld.get_option_quotes_on(t, win[0])
    raw = ld.raw_chain(t, win[0])
    spot = float(q["underlying_price"].iloc[0])
    print(f"   chain on {win[0]}: {len(q)} quotes kept, {len(raw)} raw rows, dropped {ld.last_dropped}")
    print(f"   spot {spot:.2f}; strike/spot median {np.median(q['strike'] / spot):.3f} (should be ~1: strike scale)")
    print(f"   raw impl_volatility < 0: {int((raw['impl_volatility'].astype(float) < 0).sum())} rows "
          f"(-99.99 code), null: {int(raw['impl_volatility'].isna().sum())}")
    print(f"   expiries: {sorted(set(q['expiry']))[:6]}")
    rr = RateLoader().get_rate(win[0])
    res = implied_move_for_event(e, q, rate=rr.rate, rate_source=rr.rate_source, allow_unconfirmed=True)
    for m, r in res.items():
        print(f"   {m}: {r.status} {r.implied_move if r.status == 'ok' else r.refusal_reason}")
    print("Done. If the numbers look sensible, run scripts/run_study.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
