"""Loader for the daily snapshots collected in the private ``emc-data`` repo.

The collector (``emc-data/collect.py``) writes, per US/Eastern calendar day:

* ``snapshots/YYYY/MM/options_YYYY-MM-DD.parquet``: option quotes (standard table)
* ``snapshots/YYYY/MM/earnings_YYYY-MM-DD.parquet``: the next earnings event
  per ticker as Yahoo listed it that day (standard table)
* ``logs/YYYY-MM-DD.json``: the run report (start/finish time, failures)

This loader reads a local clone (by default ``C:\\dev\\emc-data``), running
``git pull --ff-only`` first, and returns the standard tables, validated.

Schedule check
--------------
The collector is meant to run shortly before the US close so quotes are live
and close to the end-of-day level. :func:`snapshot_timing` measures each
snapshot time against 16:00 US/Eastern on its own ET date (``zoneinfo`` handles
daylight saving) and flags it ``on_schedule`` only if it was taken on a full
trading day between 14:30 (inclusive) and 16:00 (exclusive) ET. Off-schedule
files are never deleted: they are reported, and callers can drop them with
``on_schedule_only=True``.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from emc.data.calendar import ET, is_early_close, is_trading_day
from emc.data.loaders.base import EarningsLoader, OptionsLoader
from emc.data.schemas import (
    EARNINGS_EVENTS_COLUMNS,
    OPTION_QUOTES_COLUMNS,
    empty_earnings_events,
    empty_option_quotes,
    validate_earnings_events,
    validate_option_quotes,
)

log = logging.getLogger(__name__)

DEFAULT_ROOT = Path("C:/dev/emc-data")
SCHEDULE_START = dt.time(14, 30)  # inclusive
SCHEDULE_END = dt.time(16, 0)     # exclusive: 16:00 is the close itself
US_CLOSE = dt.time(16, 0)

_FILE_RE = re.compile(r"^(options|earnings)_(\d{4}-\d{2}-\d{2})\.parquet$")


# ---------------------------------------------------------------------------
# Schedule helper (pure, testable)
# ---------------------------------------------------------------------------


def snapshot_timing(ts: pd.Series | pd.DatetimeIndex | list) -> pd.DataFrame:
    """Time of each snapshot relative to the US close, and whether it is on schedule.

    For a UTC timestamp ``ts`` with ET calendar date ``d``:

    * ``close_16_et`` = 16:00 ET on ``d`` (DST-aware via ``zoneinfo``)
    * ``rel_to_close`` = ``ts - close_16_et``: negative before the close,
      positive after it. ``rel_to_close_min`` is the same in minutes.
    * ``on_schedule`` = ``d`` is a full trading day (not a weekend, holiday or
      13:00 early-close day) and 14:30 <= ET time < 16:00.

    Early-close days are off schedule because a 14:30-16:00 snapshot there is
    taken after the 13:00 close, when quotes are no longer live.

    Returns one row per input timestamp, in input order.
    """
    s = pd.to_datetime(pd.Series(ts), utc=True).reset_index(drop=True)
    et = s.dt.tz_convert(ET)
    dates = [t.date() if pd.notna(t) else None for t in et]
    close16 = pd.Series(
        [pd.Timestamp(dt.datetime.combine(d, US_CLOSE, tzinfo=ET)) if d else pd.NaT for d in dates],
        dtype="datetime64[us, America/New_York]",
    )
    rel = et - close16
    trading = np.array([is_trading_day(d) if d else False for d in dates], dtype=bool)
    early = np.array([is_early_close(d) if d else False for d in dates], dtype=bool)
    times = [t.time() if pd.notna(t) else None for t in et]
    in_window = np.array([t is not None and SCHEDULE_START <= t < SCHEDULE_END for t in times], dtype=bool)
    return pd.DataFrame(
        {
            "snapshot_ts": s,
            "snapshot_et": et,
            "date_et": dates,
            "trading_day": trading,
            "early_close": early,
            "rel_to_close": rel,
            "rel_to_close_min": rel.dt.total_seconds() / 60.0,
            "on_schedule": trading & ~early & in_window,
        }
    )


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class SnapshotLoader(OptionsLoader, EarningsLoader):
    """Reads emc-data snapshots and returns the standard tables.

    Args:
        root: local clone of emc-data.
        pull: run ``git pull --ff-only`` once, before the first read.
    """

    source = "snapshot"

    def __init__(self, root: Path | str = DEFAULT_ROOT, pull: bool = True) -> None:
        self.root = Path(root)
        self._pull = pull
        self._pulled = False

    # ---- housekeeping -------------------------------------------------------

    def pull(self) -> bool:
        """``git pull --ff-only`` in the clone. Returns True on success.

        A failed pull (offline, diverged clone) is logged as a warning and the
        local files are still read: they are real data, only possibly not the
        newest. The newest date read is logged so staleness is visible.
        """
        self._pulled = True
        try:
            r = subprocess.run(
                ["git", "-C", str(self.root), "pull", "--ff-only", "--quiet"],
                capture_output=True, text=True, timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.warning("git pull in %s failed: %s; reading local files", self.root, exc)
            return False
        if r.returncode != 0:
            log.warning("git pull in %s failed (%s); reading local files", self.root, r.stderr.strip())
            return False
        log.info("git pull in %s: ok", self.root)
        return True

    def _ensure_pulled(self) -> None:
        if self._pull and not self._pulled:
            self.pull()

    def list_files(self) -> pd.DataFrame:
        """All snapshot files: columns ``date_et`` (date), ``kind`` ("options"/"earnings"), ``path``."""
        self._ensure_pulled()
        rows = []
        for p in sorted((self.root / "snapshots").rglob("*.parquet")):
            m = _FILE_RE.match(p.name)
            if not m:
                log.warning("ignoring unexpected file %s", p)
                continue
            rows.append({"date_et": dt.date.fromisoformat(m.group(2)), "kind": m.group(1), "path": p})
        if not rows:
            log.warning("no snapshot files under %s", self.root / "snapshots")
        return pd.DataFrame(rows, columns=["date_et", "kind", "path"])

    def _paths(self, kind: str, start: dt.date | None, end: dt.date | None) -> list[tuple[dt.date, Path]]:
        f = self.list_files()
        f = f[f["kind"] == kind]
        if start is not None:
            f = f[f["date_et"] >= start]
        if end is not None:
            f = f[f["date_et"] <= end]
        return list(zip(f["date_et"], f["path"]))

    # ---- option quotes ------------------------------------------------------

    @staticmethod
    def _read_options(path: Path, tickers: list[str] | None) -> pd.DataFrame:
        filters = [("ticker", "in", tickers)] if tickers else None
        df = pd.read_parquet(path, filters=filters)
        df = df[OPTION_QUOTES_COLUMNS].copy()
        df["source"] = SnapshotLoader.source  # provenance: read from emc-data snapshots
        df["snapshot_ts"] = pd.to_datetime(df["snapshot_ts"], utc=True)
        df["expiry"] = [d if isinstance(d, dt.date) and not isinstance(d, dt.datetime) else pd.Timestamp(d).date()
                        for d in df["expiry"]]
        df["expiry"] = df["expiry"].astype(object)
        return df

    def load_option_quotes(
        self,
        tickers: list[str] | None = None,
        start: dt.date | None = None,
        end: dt.date | None = None,
        on_schedule_only: bool = False,
    ) -> pd.DataFrame:
        """Validated option quotes from every snapshot day in [start, end].

        ``source`` is set to "snapshot" (the collector's original source was
        Yahoo via yfinance); ``snapshot_ts`` is kept exactly as collected.
        With ``on_schedule_only`` rows taken off schedule are dropped (the
        files themselves are never touched).
        """
        frames = [self._read_options(p, tickers) for _, p in self._paths("options", start, end)]
        frames = [f for f in frames if not f.empty]
        if not frames:
            return validate_option_quotes(empty_option_quotes())
        out = pd.concat(frames, ignore_index=True)
        if on_schedule_only:
            ok = snapshot_timing(out["snapshot_ts"])["on_schedule"].to_numpy()
            if (~ok).any():
                log.info("dropping %d off-schedule option rows", int((~ok).sum()))
            out = out[ok].reset_index(drop=True)
        return validate_option_quotes(out)

    def _fetch_option_quotes(self, ticker: str, max_days: int, moneyness: float) -> pd.DataFrame:
        """Latest snapshot for ``ticker``: expiries within ``max_days`` of the snapshot date,
        strikes within ``underlying_price * (1 ± moneyness)``."""
        for date_et, path in reversed(self._paths("options", None, None)):
            df = self._read_options(path, [ticker])
            if df.empty:
                continue
            days = np.array([(e - date_et).days for e in df["expiry"]])
            spot = df["underlying_price"]
            keep = (days >= 0) & (days <= max_days) & df["strike"].between(spot * (1 - moneyness), spot * (1 + moneyness))
            log.info("%s: latest snapshot %s", ticker, date_et)
            return df[keep].reset_index(drop=True)
        log.warning("%s: not found in any snapshot", ticker)
        return empty_option_quotes()

    # ---- schedule report ----------------------------------------------------

    def snapshot_index(self) -> pd.DataFrame:
        """One row per options snapshot file with its timing relative to the close.

        Columns: date_et, path, n_rows, first_ts, last_ts, first_rel_to_close_min,
        last_rel_to_close_min, trading_day, early_close, on_schedule.
        A file is on schedule only if *every* quote in it is on schedule.
        """
        rows = []
        for date_et, path in self._paths("options", None, None):
            ts = pd.read_parquet(path, columns=["snapshot_ts"])["snapshot_ts"]
            t = snapshot_timing(ts)
            first, last = t["snapshot_ts"].min(), t["snapshot_ts"].max()
            edge = snapshot_timing([first, last])
            rows.append(
                {
                    "date_et": date_et,
                    "path": path,
                    "n_rows": len(ts),
                    "first_ts": first,
                    "last_ts": last,
                    "first_rel_to_close_min": edge.loc[0, "rel_to_close_min"],
                    "last_rel_to_close_min": edge.loc[1, "rel_to_close_min"],
                    "trading_day": bool(t["trading_day"].all()),
                    "early_close": bool(t["early_close"].any()),
                    "on_schedule": bool(t["on_schedule"].all()),
                }
            )
            if not rows[-1]["on_schedule"]:
                log.warning(
                    "snapshot %s is OFF schedule (%s to %s ET)", date_et,
                    first.tz_convert(ET).strftime("%H:%M"), last.tz_convert(ET).strftime("%H:%M"),
                )
        cols = ["date_et", "path", "n_rows", "first_ts", "last_ts", "first_rel_to_close_min",
                "last_rel_to_close_min", "trading_day", "early_close", "on_schedule"]
        return pd.DataFrame(rows, columns=cols)

    # ---- earnings -----------------------------------------------------------

    def load_earnings_snapshots(self, start: dt.date | None = None, end: dt.date | None = None) -> pd.DataFrame:
        """Every earnings snapshot row, with the ET date it was collected (``snapshot_date``).

        This is the history of what Yahoo listed as the *next* event on each
        day: useful to spot rescheduled dates. The standard columns are validated.
        """
        frames = []
        for date_et, path in self._paths("earnings", start, end):
            df = pd.read_parquet(path)[EARNINGS_EVENTS_COLUMNS].copy()
            df["announce_date"] = df["announce_date"].astype(object)
            df["source"] = self.source
            df["snapshot_date"] = date_et
            frames.append(df)
        if not frames:
            out = empty_earnings_events()
            out["snapshot_date"] = pd.Series(dtype=object)
            return out
        out = pd.concat(frames, ignore_index=True)
        validate_earnings_events(out[EARNINGS_EVENTS_COLUMNS])
        return out

    def _fetch_earnings_events(self, ticker: str) -> pd.DataFrame:
        """The upcoming event(s) for ``ticker`` from the latest earnings snapshot that lists it.

        Older snapshots are not merged in: if Yahoo moved a date, the old date
        would otherwise survive as an event that never happened.
        """
        for date_et, path in reversed(self._paths("earnings", None, None)):
            df = pd.read_parquet(path, filters=[("ticker", "==", ticker)])
            if df.empty:
                continue
            df = df[EARNINGS_EVENTS_COLUMNS].copy()
            df["announce_date"] = df["announce_date"].astype(object)
            df["source"] = self.source
            log.info("%s: earnings from snapshot %s", ticker, date_et)
            return df.reset_index(drop=True)
        log.warning("%s: no earnings snapshot lists this ticker", ticker)
        return empty_earnings_events()
