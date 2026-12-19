"""SEC EDGAR client: ticker -> CIK, and 8-K filings that carry Item 2.02.

Item 2.02 ("Results of Operations and Financial Condition") is the 8-K item a
company files when it publishes an earnings release, so an 8-K with Item 2.02
dated on/near the announcement confirms the date, and its EDGAR *acceptance
time* bounds when the news became public.

Fair access (https://www.sec.gov/os/accessing-edgar-data):
  * a declared User-Agent with a contact: the ``SEC_USER_AGENT`` setting from
    the gitignored ``.env`` (see :mod:`emc.settings`); without a usable one we
    refuse to call SEC rather than send an anonymous or placeholder identity;
  * at most 10 requests per second (we space requests >= 0.125 s apart);
  * every response is cached on disk under ``data/cache/sec/`` and reused.

Acceptance-time convention
--------------------------
The submissions JSON writes ``acceptanceDateTime`` like
``"2026-07-30T20:30:28.000Z"``. The ``Z`` is meant literally: the time is
**UTC**, and we convert it to US/Eastern. Evidence (live data, Nov 2026): Apple's
8-Ks read 20:30Z in July (EDT) and 21:30Z in November (EST). That one-hour jump
when the clocks change is what a fixed 16:30 ET release looks like in UTC; an
ET wall-clock stamp would not move. Nvidia shows the same (20:21Z -> 21:20Z).
Self-check: EDGAR accepts filings 06:00-22:00 ET, so :func:`parse_submissions`
logs a warning for a converted time outside that window, which would mean the
convention has changed.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd

from emc.data.calendar import ET
from emc.paths import CACHE_DIR
from emc.settings import get_setting

log = logging.getLogger(__name__)

USER_AGENT_SETTING = "SEC_USER_AGENT"
PLACEHOLDER_MARKERS = ("YOUR.REAL", "EXAMPLE.COM", "YOUR_EMAIL", "YOUR@")
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
MIN_INTERVAL_S = 0.125  # 8 requests/s at most, under SEC's 10/s limit
BACKOFF_AFTER_REFUSAL = dt.timedelta(minutes=10)  # after a 403/429, stop asking for a while

TTL_TICKERS = dt.timedelta(days=7)
TTL_SUBMISSIONS = dt.timedelta(hours=12)  # the main file gains new filings
# Older pages (CIK..-submissions-001.json) never change: no expiry.

FILING_COLUMNS = ["accession", "form", "filing_date", "acceptance_et", "items"]


class SecUnavailable(RuntimeError):
    """SEC could not be reached or refused the request, and no cached copy exists."""


def sec_user_agent() -> str:
    """The declared User-Agent, from the ``SEC_USER_AGENT`` setting.

    Raises :class:`SecUnavailable` if it is unset, has no e-mail address, or
    still holds a placeholder: SEC requires a real contact, so we refuse.
    """
    ua = get_setting(USER_AGENT_SETTING)
    if ua is None:
        raise SecUnavailable(f"{USER_AGENT_SETTING} is not set (add it to .env: 'Name you@example.org')")
    if "@" not in ua:
        raise SecUnavailable(f"{USER_AGENT_SETTING} has no contact e-mail address")
    if any(m in ua.upper() for m in PLACEHOLDER_MARKERS):
        raise SecUnavailable(f"{USER_AGENT_SETTING} still holds a placeholder e-mail; put your real one in .env")
    return ua


# ---------------------------------------------------------------------------
# Pure parsing (offline-testable)
# ---------------------------------------------------------------------------


def parse_company_tickers(data: dict[str, Any]) -> dict[str, int]:
    """``company_tickers.json`` -> {TICKER: CIK}. The file is {"0": {"cik_str", "ticker", "title"}, ...}."""
    return {str(v["ticker"]).upper(): int(v["cik_str"]) for v in data.values()}


def acceptance_to_et(value: str) -> pd.Timestamp:
    """Parse an EDGAR ``acceptanceDateTime`` (UTC, see module docstring) and convert it to US/Eastern.

    Example: ``"2026-11-02T21:30:23.000Z"`` -> 2026-11-02 16:30:23 EST (UTC-5).
    """
    ts = pd.Timestamp(value)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.tz_convert(ET)


def parse_submissions(block: dict[str, list]) -> pd.DataFrame:
    """Columnar filings block (``filings.recent`` or an older page) -> 8-K rows with Item 2.02.

    Only original 8-K forms are kept (amendments, 8-K/A, restate earlier
    filings and are not the announcement). Returns FILING_COLUMNS.
    """
    n = len(block.get("form", []))
    rows = []
    for i in range(n):
        form = block["form"][i]
        items = [s.strip() for s in str(block.get("items", [""] * n)[i] or "").split(",")]
        if form != "8-K" or "2.02" not in items:
            continue
        acc = acceptance_to_et(block["acceptanceDateTime"][i])
        if not dt.time(6, 0) <= acc.time() <= dt.time(22, 0):
            log.warning("acceptance %s is %s ET, outside EDGAR's 06:00-22:00 window: "
                        "time convention may have changed", block["acceptanceDateTime"][i], f"{acc:%H:%M}")
        rows.append({
            "accession": block["accessionNumber"][i],
            "form": form,
            "filing_date": dt.date.fromisoformat(block["filingDate"][i]),
            "acceptance_et": acc,
            "items": ",".join(items),
        })
    out = pd.DataFrame(rows, columns=FILING_COLUMNS)
    return out.sort_values("acceptance_et").reset_index(drop=True) if len(out) else out


# ---------------------------------------------------------------------------
# HTTP + cache
# ---------------------------------------------------------------------------


class SecClient:
    """Rate-limited, caching client for the two SEC endpoints we need.

    Args:
        cache_dir: where raw JSON responses are stored.
        offline: never touch the network; use cached files only.
        session: a ``requests.Session``-like object (injectable for tests).
    """

    _lock = threading.Lock()
    _last_request = 0.0
    _refused_until: dt.datetime | None = None  # process-wide circuit breaker

    def __init__(self, cache_dir: Path | str | None = None, offline: bool = False, session: Any = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR / "sec"
        self.offline = offline
        self._session = session

    @property
    def session(self) -> Any:
        if self._session is None:
            import requests

            s = requests.Session()
            s.headers.update({"User-Agent": sec_user_agent(), "Accept-Encoding": "gzip, deflate"})
            self._session = s
        return self._session

    def _throttle(self) -> None:
        with SecClient._lock:
            wait = SecClient._last_request + MIN_INTERVAL_S - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            SecClient._last_request = time.monotonic()

    def get_json(self, url: str, cache_name: str, ttl: dt.timedelta | None) -> Any:
        """Return JSON for ``url``, from cache when fresh (``ttl=None``: never expires).

        If the network fails or SEC refuses, a stale cached copy is used (with a
        warning); without one, :class:`SecUnavailable` is raised.
        """
        path = self.cache_dir / cache_name
        if path.exists():
            age = dt.datetime.now(dt.UTC) - dt.datetime.fromtimestamp(path.stat().st_mtime, dt.UTC)
            if self.offline or ttl is None or age <= ttl:
                return json.loads(path.read_text(encoding="utf-8"))
        if self.offline:
            raise SecUnavailable(f"offline and no cached copy of {cache_name}")
        blocked = SecClient._refused_until
        if blocked is not None and dt.datetime.now(dt.UTC) < blocked:
            return self._stale_or_raise(path, f"SEC refused an earlier request; not retrying before {blocked:%H:%M} UTC")

        session = self.session  # raises SecUnavailable if SEC_USER_AGENT is unusable
        self._throttle()
        try:
            r = session.get(url, timeout=30)
        except Exception as exc:  # noqa: BLE001 - any transport error
            return self._stale_or_raise(path, f"{url}: {exc}")
        if r.status_code != 200:
            m = re.search(r"Reference ID:\s*([\w.]+)", r.text or "")
            ref = f" (SEC reference {m.group(1)})" if m else ""
            if r.status_code in (403, 429):
                SecClient._refused_until = dt.datetime.now(dt.UTC) + BACKOFF_AFTER_REFUSAL
            return self._stale_or_raise(path, f"{url}: HTTP {r.status_code}{ref}")
        data = r.json()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return data

    @staticmethod
    def _stale_or_raise(path: Path, why: str) -> Any:
        if path.exists():
            log.warning("SEC request failed (%s); using cached copy %s", why, path.name)
            return json.loads(path.read_text(encoding="utf-8"))
        raise SecUnavailable(why)

    # ---- high-level -----------------------------------------------------------

    def cik(self, ticker: str) -> int:
        """CIK for ``ticker`` from SEC's company_tickers.json. Raises KeyError if unknown."""
        m = parse_company_tickers(self.get_json(TICKERS_URL, "company_tickers.json", TTL_TICKERS))
        return m[ticker.upper()]

    def earnings_filings(self, ticker: str, since: dt.date, cik: int | None = None) -> pd.DataFrame:
        """8-K filings with Item 2.02 for ``ticker`` accepted on or after ``since``.

        Reads ``filings.recent`` and, when it does not reach back to ``since``,
        the older pages listed in ``filings.files``. ``cik`` overrides the
        ticker lookup (for a predecessor company's filings).
        """
        cik = self.cik(ticker) if cik is None else cik
        main_name = f"CIK{cik:010d}.json"
        sub = self.get_json(SUBMISSIONS_URL.format(name=main_name), main_name, TTL_SUBMISSIONS)
        frames = [parse_submissions(sub["filings"]["recent"])]
        for page in sub["filings"].get("files", []):
            if dt.date.fromisoformat(page["filingTo"]) < since:
                continue
            frames.append(parse_submissions(self.get_json(SUBMISSIONS_URL.format(name=page["name"]), page["name"], None)))
        frames = [f for f in frames if len(f)]
        if not frames:
            return pd.DataFrame(columns=FILING_COLUMNS)
        out = pd.concat(frames, ignore_index=True).drop_duplicates("accession")
        out = out[[a.date() >= since for a in out["acceptance_et"]]]
        return out.sort_values("acceptance_et").reset_index(drop=True)
