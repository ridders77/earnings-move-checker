"""Past (and upcoming) earnings announcements: Yahoo dates, confirmed against SEC 8-K Item 2.02.

Pipeline
--------
1. Yahoo (yfinance ``get_earnings_dates``) gives dates and times. Timing is
   classified with the existing rule (BMO: 04:00-09:30 ET, AMC: >= 16:00 ET,
   otherwise UNKNOWN), and every event starts ``confirmed=False``.
2. SEC EDGAR gives the 8-K filings with Item 2.02 and their acceptance time.
3. :func:`confirm_events` matches each Yahoo event to a filing accepted within
   ±1 calendar day. Matched events get ``confirmed=True`` and SEC timing;
   unmatched events stay ``confirmed=False`` (never guessed).

SEC timing from the acceptance time ``A`` (ET):
  * A < 09:30 -> BMO;  A >= 16:00 -> AMC;  09:30 <= A < 16:00 -> INTRADAY.

Reaction session: the first close that reflects the news.
  * BMO on day d -> d itself (or the next trading day if d is closed)
  * AMC on day d -> the next trading day after d

Resolution for a matched event (Yahoo date D, Yahoo timing y; SEC date A_d, label s):
  * s in {BMO, AMC} and A_d == D: timing = s (source "sec_8k"). If y differs,
    log the conflict; the SEC wins.
  * s in {BMO, AMC} and A_d != D: if both give the same reaction session
    (e.g. AMC on D vs. a filing at 07:00 on D+1), they describe the same price
    window: keep Yahoo's (D, y), source "yfinance+sec_8k". Otherwise the SEC
    wins on date and timing (A_d, s), and the conflict is logged.
  * s == INTRADAY: the release happened no later than the filing, so the
    reaction session is at most A_d. If Yahoo's reaction session is on or
    before A_d, Yahoo's (D, y) is consistent: keep it ("yfinance+sec_8k").
    Otherwise (or Yahoo UNKNOWN), timing = UNKNOWN on A_d, source "sec_8k".

``source`` in the output therefore says where the timing came from:
"sec_8k", "yfinance+sec_8k" (Yahoo label, consistent with the SEC filing)
or "yfinance" (unconfirmed).
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from emc.data.calendar import ET, is_trading_day, next_trading_day
from emc.data.loaders.base import EarningsLoader
from emc.data.loaders.yfinance_loader import earnings_frame_to_events
from emc.data.schemas import EARNINGS_EVENTS_COLUMNS, empty_earnings_events, validate_earnings_events
from emc.data.sec_edgar import FILING_COLUMNS, SecClient, SecUnavailable
from emc.paths import CACHE_DIR

log = logging.getLogger(__name__)

MATCH_WINDOW_DAYS = 1
MIN_PAST_EVENTS = 12
YAHOO_LIMIT = 40          # rows requested from Yahoo (~10 years incl. upcoming)
YAHOO_TTL = dt.timedelta(hours=24)

AUDIT_COLUMNS = [
    "ticker", "yahoo_date", "yahoo_timing", "accession", "acceptance_et", "sec_timing",
    "day_offset", "announce_date", "timing", "source", "confirmed", "conflict",
]


def sec_timing(acceptance_et: pd.Timestamp) -> str:
    """BMO if accepted before 09:30 ET, AMC if at/after 16:00 ET, else INTRADAY."""
    t = acceptance_et.tz_convert(ET).time()
    if t < dt.time(9, 30):
        return "BMO"
    if t >= dt.time(16, 0):
        return "AMC"
    return "INTRADAY"


def reaction_session(d: dt.date, timing: str) -> dt.date | None:
    """First trading day whose close reflects news released on ``d`` with ``timing``."""
    if timing == "BMO":
        return d if is_trading_day(d) else next_trading_day(d)
    if timing == "AMC":
        return next_trading_day(d)
    return None


def confirm_events(
    events: pd.DataFrame, filings: pd.DataFrame, primary: str = "yfinance"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match candidate events to SEC 8-K Item 2.02 filings (see module docstring).

    Args:
        events: standard earnings-events table from Yahoo or I/B/E/S (one ticker).
        filings: :data:`FILING_COLUMNS` frame for the same ticker.
        primary: name of the candidate source, used in the ``source`` label
            ``f"{primary}+sec_8k"`` ("yfinance" for Yahoo, "ibes" for I/B/E/S).
            The audit table's ``yahoo_*`` columns then hold that source's values.

    Returns:
        (events, audit): the standard table with confirmation applied, and a
        per-event audit table (:data:`AUDIT_COLUMNS`).
    """
    used: set[str] = set()
    out_rows, audit = [], []
    acc_dates = [a.date() for a in filings["acceptance_et"]] if len(filings) else []

    for ev in events.sort_values("announce_date").itertuples(index=False):
        D, y = ev.announce_date, ev.timing
        best = None
        for j, a_d in enumerate(acc_dates):
            off = (a_d - D).days
            acc = filings.iloc[j]
            if abs(off) > MATCH_WINDOW_DAYS or acc["accession"] in used:
                continue
            key = (abs(off), acc["acceptance_et"])
            if best is None or key < best[0]:
                best = (key, j, off)

        row = {"ticker": ev.ticker, "announce_date": D, "timing": y, "source": ev.source, "confirmed": False}
        rec = {"ticker": ev.ticker, "yahoo_date": D, "yahoo_timing": y, "accession": None,
               "acceptance_et": pd.NaT, "sec_timing": None, "day_offset": np.nan, "conflict": None}

        if best is not None:
            _, j, off = best
            f = filings.iloc[j]
            used.add(f["accession"])
            a_d, s = f["acceptance_et"].date(), sec_timing(f["acceptance_et"])
            rec.update(accession=f["accession"], acceptance_et=f["acceptance_et"], sec_timing=s, day_offset=off)
            row["confirmed"] = True
            y_rs = reaction_session(D, y)

            if s in ("BMO", "AMC"):
                if a_d == D:
                    row.update(timing=s, source="sec_8k")
                    if y not in (s, "UNKNOWN"):  # filling in UNKNOWN is not a conflict
                        rec["conflict"] = f"timing: yahoo {y}, sec {s}"
                elif y_rs is not None and y_rs == reaction_session(a_d, s):
                    row.update(source=f"{primary}+sec_8k")
                else:
                    row.update(announce_date=a_d, timing=s, source="sec_8k")
                    rec["conflict"] = f"date/timing: yahoo {D} {y}, sec {a_d} {s}"
            else:  # INTRADAY filing
                if y_rs is not None and y_rs <= a_d:
                    row.update(source=f"{primary}+sec_8k")
                else:
                    row.update(announce_date=a_d, timing="UNKNOWN", source="sec_8k")
                    rec["conflict"] = f"intraday filing {f['acceptance_et']:%H:%M} ET; yahoo {D} {y}"

            if rec["conflict"]:
                log.warning("%s %s: SEC/Yahoo conflict (%s); SEC wins -> %s %s",
                            ev.ticker, D, rec["conflict"], row["announce_date"], row["timing"])

        out_rows.append(row)
        rec.update({k: row[k] for k in ("announce_date", "timing", "source", "confirmed")})
        audit.append(rec)

    if not out_rows:
        return empty_earnings_events(), pd.DataFrame(columns=AUDIT_COLUMNS)
    out = pd.DataFrame(out_rows, columns=EARNINGS_EVENTS_COLUMNS)
    out["confirmed"] = out["confirmed"].astype(bool)
    out["announce_date"] = out["announce_date"].astype(object)
    dup = out.duplicated(["ticker", "announce_date"], keep=False)
    if dup.any():
        log.warning("%s: %d events collapse onto the same date after SEC resolution; kept both for review",
                    events["ticker"].iloc[0], int(dup.sum()))
    return out.reset_index(drop=True), pd.DataFrame(audit, columns=AUDIT_COLUMNS)


def yahoo_earnings_frame(ticker: str, cache_dir: Path, limit: int = YAHOO_LIMIT) -> pd.DataFrame:
    """Yahoo ``get_earnings_dates`` frame, cached for 24 h in ``cache_dir``."""
    path = cache_dir / f"{ticker.upper()}_yahoo.parquet"
    if path.exists():
        age = dt.datetime.now(dt.UTC) - dt.datetime.fromtimestamp(path.stat().st_mtime, dt.UTC)
        if age <= YAHOO_TTL:
            df = pd.read_parquet(path)
            return df.set_index(pd.DatetimeIndex(df.pop("earnings_ts")).tz_convert(ET))
    import yfinance as yf

    ed = yf.Ticker(ticker).get_earnings_dates(limit=limit)
    if ed is None or ed.empty:
        raise LookupError(f"{ticker}: Yahoo returned no earnings dates")
    cache_dir.mkdir(parents=True, exist_ok=True)
    store = ed.copy()
    store.columns = [str(c) for c in store.columns]
    store.insert(0, "earnings_ts", pd.DatetimeIndex(ed.index))
    store.reset_index(drop=True).to_parquet(path, index=False)
    return ed


class EarningsHistoryLoader(EarningsLoader):
    """Yahoo earnings dates with SEC 8-K Item 2.02 confirmation.

    Args:
        sec: SEC client (default: caching client under data/cache/sec).
        cache_dir: where Yahoo earnings frames are cached.
        yahoo: function ticker -> Yahoo earnings frame (injectable for tests).
    """

    source = "yfinance+sec"

    def __init__(self, sec: SecClient | None = None, cache_dir: Path | None = None, yahoo=None) -> None:
        self.sec = sec or SecClient()
        self.cache_dir = cache_dir or CACHE_DIR / "earnings"
        self._yahoo = yahoo or (lambda t: yahoo_earnings_frame(t, self.cache_dir))
        self.last_audit: pd.DataFrame | None = None
        self.sec_error: str | None = None

    def get_events_with_audit(self, ticker: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Validated events plus the audit table explaining each confirmation."""
        ticker = ticker.upper()
        events = earnings_frame_to_events(self._yahoo(ticker), ticker=ticker)
        today = dt.datetime.now(ET).date()
        n_past = int(sum(d < today for d in events["announce_date"]))
        if n_past < MIN_PAST_EVENTS:
            log.warning("%s: only %d past earnings dates from Yahoo (want >= %d)", ticker, n_past, MIN_PAST_EVENTS)

        self.sec_error = None
        filings = pd.DataFrame(columns=FILING_COLUMNS)
        if len(events):
            since = min(events["announce_date"]) - dt.timedelta(days=MATCH_WINDOW_DAYS + 1)
            try:
                filings = self.sec.earnings_filings(ticker, since)
            except (SecUnavailable, KeyError) as exc:
                self.sec_error = f"{type(exc).__name__}: {exc}"
                log.warning("%s: SEC confirmation unavailable (%s); all events left unconfirmed",
                            ticker, self.sec_error)

        out, audit = confirm_events(events, filings)
        self.last_audit = audit
        return validate_earnings_events(out), audit

    def _fetch_earnings_events(self, ticker: str) -> pd.DataFrame:
        return self.get_events_with_audit(ticker)[0]
