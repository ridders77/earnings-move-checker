"""WRDS / OptionMetrics loader (stub).

Placeholder until WRDS access is approved. When it is, this loader will read
OptionMetrics IvyDB option prices and map them to the standard tables in
:mod:`emc.data.schemas`. Licensed WRDS data must never be committed.
"""

from __future__ import annotations

import pandas as pd

from emc.data.loaders.base import EarningsLoader, OptionsLoader

_NOTE = "WRDS loader not implemented yet: waiting for WRDS / OptionMetrics access approval."


class WRDSLoader(OptionsLoader, EarningsLoader):
    """Stub: every call raises NotImplementedError."""

    source = "wrds"

    def _fetch_option_quotes(self, ticker: str, max_days: int, moneyness: float) -> pd.DataFrame:
        raise NotImplementedError(_NOTE)

    def _fetch_earnings_events(self, ticker: str) -> pd.DataFrame:
        raise NotImplementedError(_NOTE)
