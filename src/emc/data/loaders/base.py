"""Loader interfaces.

A loader turns a data source into the standard tables in
:mod:`emc.data.schemas`. Subclasses implement the ``_fetch_*`` methods. The
public ``get_*`` methods always validate before returning, so no caller ever
sees a table that breaks the schema.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from emc.data.schemas import validate_earnings_events, validate_option_quotes


class OptionsLoader(ABC):
    """Source of option quotes in the standard option-quotes table."""

    source: str = "unknown"

    def get_option_quotes(
        self, ticker: str, max_days: int = 60, moneyness: float = 0.25
    ) -> pd.DataFrame:
        """Return validated option quotes for ``ticker``.

        Args:
            ticker: underlying symbol, e.g. "AAPL".
            max_days: keep expiries at most this many calendar days ahead.
            moneyness: keep strikes within ``spot * (1 ± moneyness)``.
        """
        return validate_option_quotes(self._fetch_option_quotes(ticker, max_days, moneyness))

    @abstractmethod
    def _fetch_option_quotes(self, ticker: str, max_days: int, moneyness: float) -> pd.DataFrame:
        """Fetch quotes from the source and map them to the standard table."""


class EarningsLoader(ABC):
    """Source of earnings announcements in the standard earnings-events table."""

    source: str = "unknown"

    def get_earnings_events(self, ticker: str) -> pd.DataFrame:
        """Return validated past and upcoming earnings events for ``ticker``."""
        return validate_earnings_events(self._fetch_earnings_events(ticker))

    @abstractmethod
    def _fetch_earnings_events(self, ticker: str) -> pd.DataFrame:
        """Fetch events from the source and map them to the standard table."""
