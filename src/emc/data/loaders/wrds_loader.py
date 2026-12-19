"""WRDS loader: OptionMetrics IvyDB US option quotes and I/B/E/S earnings dates.

What comes from where
---------------------
* **Option quotes**: ``optionm.opprcdYYYY`` (one table per year). One row per
  option contract per day with the end-of-day best bid and best offer across
  US exchanges, volume, open interest and OptionMetrics' implied vol.
* **Spot**: ``optionm.secprd``, the underlying's closing price that day.
* **Ticker -> security id**: ``optionm.secnmd`` (name history: secid, ticker,
  CUSIP, effective date). OptionMetrics keys everything on ``secid``, which
  survives ticker changes (FB -> META keeps one secid). The secid is chosen
  per date (:meth:`WRDSLoader.secid_on`), because a re-organisation can move a
  ticker to a new secid (Disney, 2019).
* **Earnings dates and times**: I/B/E/S actuals ``ibes.actu_epsus``
  (``anndats`` = announcement date, ``anntims`` = announcement time), linked to
  the OptionMetrics security by 8-digit CUSIP. These are *candidate* dates: they
  start ``confirmed=False`` and are confirmed against SEC 8-K Item 2.02 filings
  by the study (same rule as the Yahoo dates, see ``earnings_history.py``).

Mapping to the standard option-quotes table
-------------------------------------------
* ``strike = strike_price / 1000``: OptionMetrics stores strikes x 1000.
* ``bid = best_bid``, ``ask = best_offer``. An offer of 0 means "no offer" and
  becomes NaN (an ask of 0 cannot be a real price); a bid of 0 is a real
  "nobody is bidding" and is kept (the maths refuses legs with bid <= 0).
  Rows with bid > ask (crossed, a data error) are dropped and counted.
* ``implied_vol = impl_volatility``; OptionMetrics writes -99.99 when it
  could not compute one, so any negative value becomes NaN.
* ``last`` is NaN: the option price file has no last-trade price.
* Only standard contracts (``ss_flag = '0'``) are kept. After a split or a
  special dividend, adjusted contracts deliver an odd basket of shares, so
  their strike is not comparable with spot.
* ``underlying_price`` = secprd ``close`` on the same date. A missing or
  non-positive close raises :class:`WRDSDataError` (never filled).
* ``snapshot_ts``: OptionMetrics takes its end-of-day quotes just before the
  close, so every row is stamped 1 minute before the session close (15:59 ET,
  or 12:59 ET on an early-close day), converted to UTC.
* Open interest in IvyDB is the previous day's figure (exchanges publish it
  overnight); it is only used to describe liquidity, never in the maths.

Connection and credentials
--------------------------
The official ``wrds`` Python package pins ``pandas < 2.3``, which clashes with
this repo's pandas 3, so we connect to the same PostgreSQL server directly with
``psycopg2``. The username comes from ``WRDS_USERNAME`` (``.env`` or the
environment). **The password is never read by this code**: libpq reads it from
the standard pgpass file (``%APPDATA%\\postgresql\\pgpass.conf`` on Windows,
``~/.pgpass`` elsewhere). WRDS also sends a Duo push on connect, which you
approve on your phone. See ``docs/wrds_setup.md``.

Caching: raw query results are cached as parquet under
``data/cache/wrds/`` (gitignored: licensed data must never be committed), so a
rerun of the study needs no WRDS connection.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from emc.data.calendar import is_trading_day, session_close
from emc.data.loaders.base import EarningsLoader, OptionsLoader
from emc.data.schemas import (
    EARNINGS_EVENTS_COLUMNS,
    OPTION_QUOTES_COLUMNS,
    empty_earnings_events,
    validate_earnings_events,
    validate_option_quotes,
)
from emc.paths import CACHE_DIR
from emc.settings import get_setting

log = logging.getLogger(__name__)

SOURCE = "wrds"
WRDS_HOST = "wrds-pgdata.wharton.upenn.edu"
WRDS_PORT = 9737
WRDS_DBNAME = "wrds"
USERNAME_SETTING = "WRDS_USERNAME"

QUOTE_LEAD = dt.timedelta(minutes=1)   # quotes stamped 1 minute before the close
STRIKE_SCALE = 1000.0                  # opprcd.strike_price = strike x 1000
STANDARD_SETTLEMENT = "0"              # ss_flag for standard contracts

OPPRCD_COLUMNS = [
    "secid", "date", "exdate", "cp_flag", "strike_price", "best_bid", "best_offer",
    "volume", "open_interest", "impl_volatility", "ss_flag",
]
IBES_COLUMNS = ["anndats", "anntims", "pends", "cusip", "oftic"]

# I/B/E/S time -> session. Same boundaries as the SEC rule.
BMO_BEFORE = dt.time(9, 30)
AMC_FROM = dt.time(16, 0)


class WRDSConfigError(RuntimeError):
    """WRDS is not set up on this machine (no username, no driver)."""


class WRDSDataError(LookupError):
    """WRDS returned no usable data for a request (the reason is in the message)."""


class SqlConnection(Protocol):
    """Anything that runs a parameterised SQL query and returns a DataFrame."""

    def query(self, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame: ...


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


class PostgresConnection:
    """Lazy psycopg2 connection to the WRDS PostgreSQL server.

    The password is supplied by libpq from the pgpass file; this class never
    sees it. WRDS may send a Duo push on connect: approve it on your phone.
    """

    def __init__(self, username: str | None = None, connect: Any = None) -> None:
        self.username = username or get_setting(USERNAME_SETTING)
        if not self.username:
            raise WRDSConfigError(
                f"{USERNAME_SETTING} is not set: add 'WRDS_USERNAME=yourname' to .env (see docs/wrds_setup.md)"
            )
        self._connect = connect
        self._conn: Any = None

    def _open(self) -> Any:
        if self._conn is None:
            connect = self._connect
            if connect is None:
                try:
                    import psycopg2
                except ImportError as exc:  # pragma: no cover - depends on the machine
                    raise WRDSConfigError("psycopg2 is not installed: pip install -r requirements.txt") from exc
                connect = psycopg2.connect
            log.info("connecting to %s:%d as %s (approve the Duo push if asked)", WRDS_HOST, WRDS_PORT, self.username)
            self._conn = connect(host=WRDS_HOST, port=WRDS_PORT, dbname=WRDS_DBNAME, user=self.username,
                                 sslmode="require", connect_timeout=60)
        return self._conn

    def query(self, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
        conn = self._open()
        with conn.cursor() as cur:
            cur.execute(sql, params or {})
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        conn.rollback()  # read-only: end the transaction so the session stays clean
        return pd.DataFrame(rows, columns=cols)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


# ---------------------------------------------------------------------------
# Pure mapping functions (tested offline)
# ---------------------------------------------------------------------------


def quote_timestamp_utc(d: dt.date) -> pd.Timestamp:
    """UTC stamp for OptionMetrics end-of-day quotes on ``d``: 1 minute before the close.

    Examples: Tue 3 Mar 2020 -> 15:59 EST = 20:59 UTC; Wed 1 Jul 2020 -> 15:59 EDT = 19:59 UTC;
    Fri 27 Nov 2020 (early close) -> 12:59 EST = 17:59 UTC.

    Raises:
        WRDSDataError: ``d`` is not an NYSE trading day (there should be no quotes).
    """
    close = session_close(d)
    if close is None:
        raise WRDSDataError(f"{d} is not a trading day; OptionMetrics should have no quotes for it")
    return pd.Timestamp(close - QUOTE_LEAD).tz_convert("UTC")


def _as_date(v: Any) -> dt.date:
    if isinstance(v, pd.Timestamp | dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    return dt.date.fromisoformat(str(v)[:10])


def opprcd_to_quotes(raw: pd.DataFrame, *, ticker: str, date: dt.date, spot: float) -> tuple[pd.DataFrame, dict[str, int]]:
    """Map raw ``opprcd`` rows for ONE (security, date) to the standard option-quotes table.

    Returns ``(quotes, dropped)`` where ``dropped`` counts rows removed and why
    (``non_standard``, ``crossed``). Rows are only ever removed, never repaired.

    Example row: strike_price 150000, best_bid 2.35, best_offer 2.45,
    impl_volatility -99.99 -> strike 150.0, bid 2.35, ask 2.45, implied_vol NaN.
    """
    if not np.isfinite(spot) or spot <= 0:
        raise WRDSDataError(f"{ticker} {date}: no valid underlying close (got {spot!r})")
    dropped = {"non_standard": 0, "crossed": 0}
    if raw.empty:
        return _empty_quotes(), dropped

    r = raw.copy()
    std = r["ss_flag"].astype(str).str.strip() == STANDARD_SETTLEMENT
    dropped["non_standard"] = int((~std).sum())
    r = r[std]

    bid = pd.to_numeric(r["best_bid"], errors="coerce").astype(float)
    ask = pd.to_numeric(r["best_offer"], errors="coerce").astype(float)
    ask = ask.where(ask > 0)               # offer 0 = no offer -> missing
    iv = pd.to_numeric(r["impl_volatility"], errors="coerce").astype(float)
    iv = iv.where(iv >= 0)                 # -99.99 = not computed -> missing

    out = pd.DataFrame({
        "source": SOURCE,
        "snapshot_ts": quote_timestamp_utc(date),
        "ticker": ticker.upper(),
        "expiry": [_as_date(x) for x in r["exdate"]],
        "strike": pd.to_numeric(r["strike_price"]).astype(float).to_numpy() / STRIKE_SCALE,
        "option_type": r["cp_flag"].astype(str).str.strip().str.upper().to_numpy(),
        "bid": bid.to_numpy(),
        "ask": ask.to_numpy(),
        "last": np.nan,
        "volume": pd.to_numeric(r["volume"], errors="coerce").astype(float).to_numpy(),
        "open_interest": pd.to_numeric(r["open_interest"], errors="coerce").astype(float).to_numpy(),
        "implied_vol": iv.to_numpy(),
        "underlying_price": float(spot),
    })
    crossed = out["bid"].notna() & out["ask"].notna() & (out["bid"] > out["ask"])
    dropped["crossed"] = int(crossed.sum())
    out = out[~crossed]
    if any(dropped.values()):
        log.info("%s %s: dropped %s", ticker, date, dropped)
    out["snapshot_ts"] = pd.to_datetime(out["snapshot_ts"], utc=True)
    out["expiry"] = out["expiry"].astype(object)
    out = out.sort_values(["expiry", "strike", "option_type"]).reset_index(drop=True)
    return out[OPTION_QUOTES_COLUMNS], dropped


def _empty_quotes() -> pd.DataFrame:
    from emc.data.schemas import empty_option_quotes

    return empty_option_quotes()


def filter_quotes(q: pd.DataFrame, *, date: dt.date, max_days: int, moneyness: float) -> pd.DataFrame:
    """Keep expiries after ``date`` and at most ``max_days`` calendar days ahead, and
    strikes within ``spot * (1 ± moneyness)``. Same meaning as the other loaders."""
    if q.empty:
        return q
    spot = float(q["underlying_price"].iloc[0])
    last = date + dt.timedelta(days=max_days)
    keep = np.array([date < e <= last for e in q["expiry"]], dtype=bool)
    keep &= ((q["strike"] >= spot * (1 - moneyness)) & (q["strike"] <= spot * (1 + moneyness))).to_numpy()
    return q[keep].reset_index(drop=True)


def ibes_timing(anntims: Any) -> str:
    """BMO / AMC / UNKNOWN from an I/B/E/S announcement time (US/Eastern).

    * before 09:30 -> BMO; at or after 16:00 -> AMC;
    * 09:30-16:00 (during the session) -> UNKNOWN: the window is undefined;
    * missing, or exactly 00:00:00 (I/B/E/S's placeholder for "time not
      recorded") -> UNKNOWN. Never guessed.

    Examples: "07:00:00" -> BMO, "16:05:00" -> AMC, "12:00:00" -> UNKNOWN, "00:00:00" -> UNKNOWN.
    """
    if anntims is None or (isinstance(anntims, float) and np.isnan(anntims)):
        return "UNKNOWN"
    if isinstance(anntims, dt.time):
        t = anntims
    else:
        s = str(anntims).strip()
        if not s:
            return "UNKNOWN"
        try:
            t = dt.time.fromisoformat(s)
        except ValueError:
            log.warning("unreadable I/B/E/S time %r -> UNKNOWN", anntims)
            return "UNKNOWN"
    if t == dt.time(0, 0):
        return "UNKNOWN"
    if t < BMO_BEFORE:
        return "BMO"
    if t >= AMC_FROM:
        return "AMC"
    return "UNKNOWN"


def ibes_to_events(raw: pd.DataFrame, *, ticker: str) -> pd.DataFrame:
    """Map I/B/E/S actuals rows (one security) to the standard earnings-events table.

    One event per announcement date. If several rows share a date (e.g. a
    restated period announced the same day) and their timings disagree, the
    timing is UNKNOWN rather than a pick. Every event starts ``confirmed=False``
    with ``source="ibes"``: I/B/E/S is not the primary source; the SEC 8-K is.
    """
    if raw.empty:
        return empty_earnings_events()
    r = raw.dropna(subset=["anndats"]).copy()
    r["announce_date"] = [_as_date(x) for x in r["anndats"]]
    r["timing"] = [ibes_timing(x) for x in r["anntims"]]
    rows = []
    for d, g in r.groupby("announce_date", sort=True):
        timings = set(g["timing"])
        timing = timings.pop() if len(timings) == 1 else "UNKNOWN"
        if len(set(g["timing"])) > 1:
            log.warning("%s %s: I/B/E/S rows disagree on timing %s -> UNKNOWN", ticker, d, sorted(set(g["timing"])))
        rows.append({"ticker": ticker.upper(), "announce_date": d, "timing": timing,
                     "source": "ibes", "confirmed": False})
    out = pd.DataFrame(rows, columns=EARNINGS_EVENTS_COLUMNS)
    out["announce_date"] = out["announce_date"].astype(object)
    out["confirmed"] = out["confirmed"].astype(bool)
    return out


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class WRDSLoader(OptionsLoader, EarningsLoader):
    """Historical option quotes (OptionMetrics) and earnings dates (I/B/E/S) from WRDS.

    Args:
        conn: an :class:`SqlConnection` (default: :class:`PostgresConnection`,
            opened on first use). Tests pass a fake.
        cache_dir: raw-result cache (default ``data/cache/wrds``).
        start, end: date range for earnings events.
        offline: only read the cache; raise :class:`WRDSDataError` on a miss.
    """

    source = SOURCE

    def __init__(
        self,
        conn: SqlConnection | None = None,
        cache_dir: Path | str | None = None,
        start: dt.date = dt.date(2010, 1, 1),
        end: dt.date = dt.date(2025, 12, 31),
        offline: bool = False,
    ) -> None:
        self._conn = conn
        self.cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR / "wrds"
        self.start, self.end = start, end
        self.offline = offline
        self.last_dropped: dict[str, int] = {}
        self._secids: dict[str, int] = {}

    @property
    def conn(self) -> SqlConnection:
        if self._conn is None:
            self._conn = PostgresConnection()
        return self._conn

    def _query(self, sql: str, params: dict[str, Any]) -> pd.DataFrame:
        if self.offline:
            raise WRDSDataError("offline mode and the result is not cached")
        return self.conn.query(sql, params)

    # ---- identifiers ----------------------------------------------------------

    def secnmd(self, ticker: str) -> pd.DataFrame:
        """Name-history rows (secid, effect_date, cusip, ticker) for every secid that ever used ``ticker``."""
        ticker = ticker.upper()
        path = self.cache_dir / "secnmd" / f"{ticker}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        df = self._query(
            "select secid, effect_date, cusip, ticker, issuer from optionm.secnmd "
            "where secid in (select secid from optionm.secnmd where ticker = %(t)s) order by secid, effect_date",
            {"t": ticker},
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        return df

    def secid(self, ticker: str) -> int:
        """The OptionMetrics secid that most recently used ``ticker``.

        Ticker symbols get reused by different companies over time. We take the
        security whose latest name record with this ticker is the most recent,
        i.e. the company that holds the ticker now, and log any others.
        """
        ticker = ticker.upper()
        if ticker in self._secids:
            return self._secids[ticker]
        nm = self.secnmd(ticker)
        own = nm[nm["ticker"].astype(str).str.upper() == ticker.upper()]
        if own.empty:
            raise WRDSDataError(f"{ticker}: not found in optionm.secnmd")
        latest = own.groupby("secid")["effect_date"].max().sort_values()
        if len(latest) > 1:
            log.warning("%s: ticker used by several secids %s; using %s (most recent)",
                        ticker, list(latest.index), latest.index[-1])
        self._secids[ticker] = int(latest.index[-1])
        return self._secids[ticker]

    def secid_on(self, ticker: str, d: dt.date) -> int:
        """The secid that traded as ``ticker`` on date ``d``.

        Rule (two cases, both seen in the study universe):

        * If the company that holds the ticker now already existed on ``d``
          (its first name record is on or before ``d``), use it. This covers
          renames: Facebook traded as FB until June 2022 under the same secid
          that is META today.
        * Otherwise the ticker belonged to an older security on ``d``: use the
          secid whose name record with this ticker was in force on ``d``. This
          covers re-organisations that create a new security under the old
          ticker: Disney's 2019 holding-company switch gave DIS a new secid,
          so DIS before March 2019 is the old secid.
        * If no record matches, the current holder is used and a warning logged.
        """
        cur = self.secid(ticker)
        nm = self.secnmd(ticker)
        dates = [_as_date(x) for x in nm["effect_date"]]
        if d >= min(x for x, sid in zip(dates, nm["secid"], strict=True) if sid == cur):
            return cur
        rows = nm.assign(start=dates).sort_values(["secid", "start"])
        rows["end"] = rows.groupby("secid")["start"].shift(-1)
        own = rows[(rows["ticker"].astype(str).str.upper() == ticker.upper()) & (rows["start"] <= d)]
        own = own[[e is None or pd.isna(e) or d < e for e in own["end"]]]
        if own.empty:
            log.warning("%s: no security traded under this ticker on %s; using current secid %s", ticker, d, cur)
            return cur
        return int(own.sort_values("start")["secid"].iloc[-1])

    def study_secids(self, ticker: str) -> list[int]:
        """Every secid :meth:`secid_on` can return for a date in [start, end]."""
        nm = self.secnmd(ticker)
        checks = {self.start, self.end} | {_as_date(x) for x in nm["effect_date"] if self.start <= _as_date(x) <= self.end}
        return sorted({self.secid_on(ticker, d) for d in checks})

    def cusips(self, ticker: str) -> list[str]:
        """Every 8-digit CUSIP of every secid used for the ticker in [start, end] (to link I/B/E/S)."""
        nm = self.secnmd(ticker)
        sids = self.study_secids(ticker)
        return sorted({str(c).strip()[:8] for c in nm.loc[nm["secid"].isin(sids), "cusip"].dropna()})

    # ---- spot -----------------------------------------------------------------

    def spot_closes(self, ticker: str, dates: Iterable[dt.date]) -> dict[dt.date, float]:
        """Underlying close by date from ``optionm.secprd`` (cached per secid and year)."""
        out: dict[dt.date, float] = {}
        by_year: dict[tuple[int, int], list[dt.date]] = {}
        for d in set(dates):
            by_year.setdefault((self.secid_on(ticker, d), d.year), []).append(d)
        for sid, year in sorted(by_year):
            path = self.cache_dir / "secprd" / str(sid) / f"{year}.parquet"
            if path.exists():
                df = pd.read_parquet(path)
            else:
                df = self._query(
                    "select date, close from optionm.secprd where secid = %(s)s "
                    "and date between %(a)s and %(b)s",
                    {"s": sid, "a": dt.date(year, 1, 1), "b": dt.date(year, 12, 31)},
                )
                if year < dt.date.today().year:  # a past year can no longer change
                    path.parent.mkdir(parents=True, exist_ok=True)
                    df.to_parquet(path, index=False)
            m = {_as_date(d): float(c) for d, c in zip(df["date"], df["close"], strict=True) if c is not None}
            for d in by_year[(sid, year)]:
                if d in m:
                    out[d] = m[d]
        return out

    # ---- option quotes --------------------------------------------------------

    def _opprcd_path(self, sid: int, d: dt.date) -> Path:
        return self.cache_dir / "opprcd" / str(sid) / f"{d.isoformat()}.parquet"

    def prefetch(self, ticker: str, dates: Iterable[dt.date], max_days: int = 60) -> None:
        """Download (and cache) the raw chains for many dates in one query per year."""
        by_year: dict[tuple[int, int], list[dt.date]] = {}
        for d in sorted(set(dates)):
            sid = self.secid_on(ticker, d)
            if not self._opprcd_path(sid, d).exists():
                by_year.setdefault((sid, d.year), []).append(d)
        for (sid, year), ds in by_year.items():
            log.info("%s: downloading %d option-chain day(s) from optionm.opprcd%d", ticker, len(ds), year)
            df = self._query(
                f"select {', '.join(OPPRCD_COLUMNS)} from optionm.opprcd{int(year)} "
                "where secid = %(s)s and date = any(%(d)s) and exdate <= date + %(n)s",
                {"s": sid, "d": ds, "n": int(max_days)},
            )
            dcol = [_as_date(x) for x in df["date"]] if len(df) else []
            for d in ds:
                part = df[[x == d for x in dcol]] if len(df) else df
                p = self._opprcd_path(sid, d)
                p.parent.mkdir(parents=True, exist_ok=True)
                part.reset_index(drop=True).to_parquet(p, index=False)

    def raw_chain(self, ticker: str, d: dt.date, max_days: int = 60) -> pd.DataFrame:
        """Raw ``opprcd`` rows for ``ticker`` on ``d`` (cached)."""
        sid = self.secid_on(ticker, d)
        p = self._opprcd_path(sid, d)
        if not p.exists():
            self.prefetch(ticker, [d], max_days)
        return pd.read_parquet(p)

    def get_option_quotes_on(self, ticker: str, d: dt.date, max_days: int = 60, moneyness: float = 0.25) -> pd.DataFrame:
        """Validated end-of-day option quotes for ``ticker`` on the trading day ``d``.

        Raises:
            WRDSDataError: not a trading day, no options that day, or no valid spot close.
        """
        ticker = ticker.upper()
        if not is_trading_day(d):
            raise WRDSDataError(f"{d} is not a trading day")
        raw = self.raw_chain(ticker, d, max_days)
        if raw.empty:
            raise WRDSDataError(f"{ticker} {d}: no OptionMetrics quotes")
        spot = self.spot_closes(ticker, [d]).get(d, float("nan"))
        q, self.last_dropped = opprcd_to_quotes(raw, ticker=ticker, date=d, spot=spot)
        return validate_option_quotes(filter_quotes(q, date=d, max_days=max_days, moneyness=moneyness))

    def _fetch_option_quotes(self, ticker: str, max_days: int, moneyness: float) -> pd.DataFrame:
        """Latest day available in OptionMetrics (it lags real time by weeks to months)."""
        sid = self.secid(ticker)
        df = self._query("select max(date) as d from optionm.secprd where secid = %(s)s", {"s": sid})
        if df.empty or df["d"].iloc[0] is None:
            raise WRDSDataError(f"{ticker}: no prices in optionm.secprd")
        d = _as_date(df["d"].iloc[0])
        log.info("%s: latest OptionMetrics date is %s", ticker, d)
        return self.get_option_quotes_on(ticker, d, max_days, moneyness)

    # ---- earnings events --------------------------------------------------------

    def ibes_actuals(self, ticker: str) -> pd.DataFrame:
        """Raw quarterly EPS actuals rows from I/B/E/S for the ticker's CUSIPs (cached)."""
        ticker = ticker.upper()
        cus = self.cusips(ticker)
        if not cus:
            raise WRDSDataError(f"{ticker}: no CUSIP in optionm.secnmd to link I/B/E/S")
        # The CUSIP list is part of the key, so a change in the secid rule refetches.
        path = self.cache_dir / "ibes" / f"{ticker}_{self.start}_{self.end}_{'-'.join(cus)}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        df = self._query(
            f"select {', '.join(IBES_COLUMNS)} from ibes.actu_epsus "
            "where cusip = any(%(c)s) and pdicity = 'QTR' and measure = 'EPS' "
            "and anndats between %(a)s and %(b)s order by anndats",
            {"c": cus, "a": self.start, "b": self.end},
        )
        df["anntims"] = df["anntims"].astype(str) if len(df) else df["anntims"]
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        meta = {"ticker": ticker, "cusips": cus, "written_utc": dt.datetime.now(dt.UTC).isoformat()}
        path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
        return df

    def _fetch_earnings_events(self, ticker: str) -> pd.DataFrame:
        events = ibes_to_events(self.ibes_actuals(ticker), ticker=ticker)
        return validate_earnings_events(events)


__all__ = [
    "PostgresConnection", "SqlConnection", "WRDSConfigError", "WRDSDataError", "WRDSLoader",
    "filter_quotes", "ibes_timing", "ibes_to_events", "opprcd_to_quotes", "quote_timestamp_utc",
]
