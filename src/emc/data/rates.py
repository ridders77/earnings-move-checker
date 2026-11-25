"""Risk-free rate: the 3-month US Treasury bill from FRED (series DTB3).

Source: https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3 (no API key).
The CSV is cached in ``data/cache/rates/DTB3.csv``. For a snapshot date we use
the latest observation on or before that date (never a later one: that would
use information not yet known).

Conversion to a continuously compounded rate
--------------------------------------------
FRED reports DTB3 on a *bank discount* basis ``d`` (percent): a bill paying
1 at maturity in ``n = 91`` days costs ``P = 1 - d * n / 360``. The Black-
Scholes formulas want a continuously compounded rate ``r`` with
``P = e^{-r n / 365}``, so

    r = -(365 / n) * ln(1 - d * n / 360)

Example: d = 4.00% -> P = 1 - 0.04 * 91/360 = 0.989889 -> r = 4.0762%.

Fallbacks: if FRED is unreachable a cached copy is used (``rate_source=
"fred_cache"``); with no usable cache the constant
``settings.FALLBACK_RISK_FREE_RATE`` is used (``rate_source="fallback"``).
The implied move barely depends on r (see DECISIONS.md), so a fallback is
acceptable, but it is always stamped.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from emc import settings
from emc.paths import CACHE_DIR

log = logging.getLogger(__name__)

SERIES = "DTB3"
FRED_URL = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={SERIES}"
BILL_DAYS = 91
CACHE_TTL = dt.timedelta(hours=24)
STALE_WARN_DAYS = 7


def fred_fetch() -> str:
    """Download the DTB3 CSV text from FRED."""
    import requests

    r = requests.get(FRED_URL, timeout=30, headers={"User-Agent": "emc-research/0.1"})
    r.raise_for_status()
    return r.text


def discount_to_continuous(d: float, days: int = BILL_DAYS) -> float:
    """Bank-discount yield (decimal) of a ``days``-day bill -> continuous rate (ACT/365).

    ``P = 1 - d * days/360`` is the bill price; ``r = -ln(P) * 365/days``.
    Example: 0.04 -> 0.040762.
    """
    return -math.log(1.0 - d * days / 360.0) * 365.0 / days


def parse_fred_csv(text: str) -> pd.Series:
    """FRED CSV -> Series of percent values indexed by date. FRED's '.' (no value) rows are dropped."""
    df = pd.read_csv(io.StringIO(text))
    df.columns = ["date", "value"]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    s = pd.Series(df["value"].to_numpy(dtype=float), index=[dt.date.fromisoformat(str(d)[:10]) for d in df["date"]])
    return s.sort_index()


@dataclass(frozen=True)
class RateResult:
    """Risk-free rate for one date, with its provenance."""

    rate: float                 # continuously compounded, annual, decimal
    rate_source: str            # "fred", "fred_cache" or "fallback"
    rate_date: dt.date | None   # date of the FRED observation used (None for fallback)
    discount_yield: float | None  # the raw DTB3 value as a decimal (None for fallback)
    series: str = SERIES


class RateLoader:
    """Risk-free rates from FRED DTB3, cached on disk."""

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        fetcher: Callable[[], str] = fred_fetch,
        now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR / "rates"
        self.fetcher = fetcher
        self.now = now

    @property
    def _csv(self) -> Path:
        return self.cache_dir / f"{SERIES}.csv"

    @property
    def _meta(self) -> Path:
        return self.cache_dir / f"{SERIES}.meta.json"

    def _read_cache(self) -> tuple[pd.Series | None, dt.datetime | None]:
        if not self._csv.exists():
            return None, None
        fetched = None
        if self._meta.exists():
            fetched = dt.datetime.fromisoformat(json.loads(self._meta.read_text(encoding="utf-8"))["fetched_utc"])
        return parse_fred_csv(self._csv.read_text(encoding="utf-8")), fetched

    def _fetch(self) -> pd.Series:
        text = self.fetcher()
        s = parse_fred_csv(text)
        if s.empty:
            raise ValueError("FRED returned no observations")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._csv.write_text(text, encoding="utf-8")
        self._meta.write_text(json.dumps({"fetched_utc": self.now().isoformat(), "url": FRED_URL}), encoding="utf-8")
        return s

    def get_rate(self, on: dt.date) -> RateResult:
        """Rate from the latest DTB3 observation on or before ``on``."""
        cached, fetched = self._read_cache()
        fresh = fetched is not None and self.now() - fetched < CACHE_TTL
        final = cached is not None and any(d > on for d in cached.index)  # a later obs exists: value can't change
        series, source = None, "fred"
        if cached is not None and (fresh or final):
            series = cached
        else:
            try:
                series = self._fetch()
            except Exception as exc:  # network, HTTP or parse error
                if cached is not None:
                    log.warning("FRED unreachable (%s); using cached %s", exc, SERIES)
                    series, source = cached, "fred_cache"
                else:
                    log.warning("FRED unreachable (%s) and no cache", exc)
        if series is not None:
            past = series[[d <= on for d in series.index]]
            if not past.empty:
                d = past.index[-1]
                if (on - d).days > STALE_WARN_DAYS:
                    log.warning("latest %s value on or before %s is from %s", SERIES, on, d)
                y = float(past.iloc[-1]) / 100.0
                return RateResult(discount_to_continuous(y), source, d, y)
            log.warning("%s has no observation on or before %s", SERIES, on)
        log.warning("using fallback risk-free rate %.4f (rate_source=fallback)", settings.FALLBACK_RISK_FREE_RATE)
        return RateResult(settings.FALLBACK_RISK_FREE_RATE, "fallback", None, None)
