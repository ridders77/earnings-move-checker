"""Fetch live yfinance data for a few tickers and print a 5-row sample of each table."""

from __future__ import annotations

import logging
import sys

import pandas as pd

from emc.data.loaders.yfinance_loader import YFinanceLoader


def main(tickers: list[str]) -> None:
    logging.basicConfig(level=logging.INFO)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    loader = YFinanceLoader()
    for t in tickers:
        q = loader.get_option_quotes(t, max_days=60, moneyness=0.25)
        e = loader.get_earnings_events(t)
        spot = q["underlying_price"].iloc[0]
        atm = q.iloc[(q["strike"] - spot).abs().argsort()[:5]]
        print(f"\n=== {t}: {len(q)} option rows, {q['expiry'].nunique()} expiries; {len(e)} earnings events ===")
        print(atm.to_string(index=False))
        print(e.tail(5).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or ["AAPL", "MSFT", "NVDA"])
