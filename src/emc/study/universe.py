"""Tickers for the stage 3 study.

36 large US companies with liquid listed options throughout 2010-2025 (META
from its 2012 listing). Chosen for liquidity, so most events pass the 10%
straddle-spread check, and for simple histories (no share-class splits or big
spin-offs that change what the ticker means).

Known bias: this is a list of companies that are still large *today*
(survivorship bias). Firms that shrank, were bought or went bust are missing,
and those are often the ones with the biggest earnings surprises. Results are
for "liquid mega-caps", not "all stocks". See DECISIONS.md.
"""

from __future__ import annotations

UNIVERSE: tuple[str, ...] = (
    # technology
    "AAPL", "MSFT", "AMZN", "NVDA", "META", "NFLX", "INTC", "CSCO", "ORCL", "ADBE", "CRM", "QCOM",
    "TXN", "AMD", "IBM",
    # financials
    "JPM", "BAC", "C", "WFC", "GS",
    # health care
    "JNJ", "PFE", "MRK", "UNH",
    # consumer
    "KO", "PEP", "PG", "WMT", "HD", "MCD", "NKE", "DIS",
    # energy and industrials
    "XOM", "CVX", "CAT", "BA",
)
