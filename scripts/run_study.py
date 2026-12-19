"""Stage 3: build the 2010-2025 event table from WRDS and write the study summary.

Needs (see docs/wrds_setup.md): WRDS set up (WRDS_USERNAME in .env + pgpass),
SEC_USER_AGENT in .env (8-K confirmation), internet for Yahoo prices and FRED.

Writes:
  data/study/events.parquet, audit.parquet, tickers.parquet   (gitignored: built from licensed data)
  results/stage3_summary.md and results/stage3_summary.json   (aggregates only: safe to commit)

Usage:
  python scripts/run_study.py                       # full universe, entry offsets 0 and 3
  python scripts/run_study.py --tickers AAPL MSFT   # a quick pilot
  python scripts/run_study.py --analyse-only        # redo the summary from data/study/events.parquet
  python scripts/run_study.py --offline             # use only the WRDS cache (no connection)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys

import pandas as pd

from emc.data.loaders.price_loader import PriceLoader
from emc.data.loaders.wrds_loader import WRDSLoader
from emc.data.rates import RateLoader
from emc.data.sec_edgar import SecClient
from emc.paths import DATA_DIR, REPO_ROOT
from emc.study.analysis import analyse, json_ready, to_markdown
from emc.study.dataset import (
    ENTRY_OFFSETS,
    STUDY_END,
    STUDY_START,
    StudyInputs,
    build_dataset,
    filings_with_predecessors,
)
from emc.study.universe import UNIVERSE

STUDY_DIR = DATA_DIR / "study"
RESULTS_DIR = REPO_ROOT / "results"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", default=list(UNIVERSE))
    ap.add_argument("--start", type=dt.date.fromisoformat, default=STUDY_START)
    ap.add_argument("--end", type=dt.date.fromisoformat, default=STUDY_END)
    ap.add_argument("--offsets", nargs="+", type=int, default=list(ENTRY_OFFSETS))
    ap.add_argument("--allow-unconfirmed", action="store_true",
                    help="also use events SEC could not confirm (sensitivity run only; labelled)")
    ap.add_argument("--no-sec", action="store_true", help="skip SEC confirmation (implies nothing is confirmed)")
    ap.add_argument("--offline", action="store_true", help="WRDS cache only")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    events_path = STUDY_DIR / "events.parquet"

    if not args.analyse_only:
        sec = SecClient()
        inputs = StudyInputs(
            wrds=WRDSLoader(start=args.start, end=args.end, offline=args.offline),
            prices=lambda t: PriceLoader().get_prices(t),
            filings=None if args.no_sec else filings_with_predecessors(sec),
            rate=RateLoader().get_rate,
        )
        events, audit, tickers = build_dataset(args.tickers, inputs, start=args.start, end=args.end,
                                               entry_offsets=args.offsets, allow_unconfirmed=args.allow_unconfirmed)
        if events.empty:
            print(tickers.to_string())
            print("No events built: see the ticker log above.")
            return 1
        events.to_parquet(events_path, index=False)
        audit.astype({c: str for c in audit.columns if audit[c].dtype == object}).to_parquet(
            STUDY_DIR / "audit.parquet", index=False)
        tickers.to_parquet(STUDY_DIR / "tickers.parquet", index=False)
        print(tickers.to_string())
    events = pd.read_parquet(events_path)
    summary = analyse(events)
    summary["run"] = {"utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                      "allow_unconfirmed": args.allow_unconfirmed, "no_sec": args.no_sec}
    RESULTS_DIR.mkdir(exist_ok=True)
    suffix = "_unconfirmed" if args.allow_unconfirmed or args.no_sec else ""
    md = to_markdown(summary)
    if suffix:
        md = "> Sensitivity run: includes events SEC did not confirm.\n\n" + md
    (RESULTS_DIR / f"stage3_summary{suffix}.md").write_text(md, encoding="utf-8")
    (RESULTS_DIR / f"stage3_summary{suffix}.json").write_text(json.dumps(json_ready(summary), indent=2),
                                                               encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
