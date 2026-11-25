"""Loader for the daily snapshots collected in the private ``emc-data`` repo (stage 1)."""

from __future__ import annotations

import pandas as pd

from emc.data.loaders.base import EarningsLoader, OptionsLoader


class SnapshotLoader(OptionsLoader, EarningsLoader):
    """Stub: implemented in stage 1."""

    source = "snapshot"

    def _fetch_option_quotes(self, ticker: str, max_days: int, moneyness: float) -> pd.DataFrame:
        raise NotImplementedError("SnapshotLoader is built in stage 1.")

    def _fetch_earnings_events(self, ticker: str) -> pd.DataFrame:
        raise NotImplementedError("SnapshotLoader is built in stage 1.")
