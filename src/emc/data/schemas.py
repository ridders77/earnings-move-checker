"""Standard tables and their validation.

Every loader (yfinance, snapshots, WRDS) must return exactly these tables,
so the maths and study code never depend on the data source.

Two tables are defined:

* **Option quotes**: one row per (snapshot, expiry, strike, option type).
* **Earnings events**: one row per (ticker, announcement date).

Validation never repairs data. It collects every problem it finds and raises
a single :class:`SchemaError` that lists them all. Missing values (NaN / None)
are allowed in nullable columns and are left as they are (no zero-filling).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

# ---------------------------------------------------------------------------
# Column specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    """Specification of one column of a standard table.

    kind is one of:
      "str"       text
      "utc_ts"    tz-aware timestamp in UTC
      "date"      calendar date (datetime.date values, no time part)
      "float"     floating point; NaN allowed when nullable
      "count"     non-negative whole number stored as int, or float with NaN
      "bool"      boolean
    """

    name: str
    kind: str
    nullable: bool = False
    allowed: frozenset[str] | None = None  # for enum-like text columns
    non_negative: bool = False


OPTION_QUOTES: tuple[Column, ...] = (
    Column("source", "str"),
    Column("snapshot_ts", "utc_ts"),
    Column("ticker", "str"),
    Column("expiry", "date"),
    Column("strike", "float", non_negative=True),
    Column("option_type", "str", allowed=frozenset({"C", "P"})),
    Column("bid", "float", nullable=True, non_negative=True),
    Column("ask", "float", nullable=True, non_negative=True),
    Column("last", "float", nullable=True, non_negative=True),
    Column("volume", "count", nullable=True),
    Column("open_interest", "count", nullable=True),
    Column("implied_vol", "float", nullable=True, non_negative=True),
    Column("underlying_price", "float", non_negative=True),
)

EARNINGS_EVENTS: tuple[Column, ...] = (
    Column("ticker", "str"),
    Column("announce_date", "date"),
    Column("timing", "str", allowed=frozenset({"BMO", "AMC", "UNKNOWN"})),
    Column("source", "str"),
    Column("confirmed", "bool"),
)

OPTION_QUOTES_COLUMNS: list[str] = [c.name for c in OPTION_QUOTES]
EARNINGS_EVENTS_COLUMNS: list[str] = [c.name for c in EARNINGS_EVENTS]


class SchemaError(ValueError):
    """Raised when a table does not match its standard definition."""

    def __init__(self, table: str, problems: list[str]) -> None:
        self.table = table
        self.problems = problems
        lines = "\n  - ".join(problems)
        super().__init__(f"{table} failed validation ({len(problems)} problem(s)):\n  - {lines}")


# ---------------------------------------------------------------------------
# Column-level checks
# ---------------------------------------------------------------------------


def _check_column(s: pd.Series, col: Column) -> list[str]:
    """Return the problems found in one column (empty list if none)."""
    problems: list[str] = []
    name = col.name
    nulls = s.isna()

    if not col.nullable and nulls.any():
        problems.append(f"'{name}' has {int(nulls.sum())} missing value(s) but is not nullable")
    present = s[~nulls]

    if col.kind == "str":
        if not (ptypes.is_string_dtype(s) or ptypes.is_object_dtype(s)):
            problems.append(f"'{name}' must be text, got dtype {s.dtype}")
        elif not present.map(lambda v: isinstance(v, str)).all():
            problems.append(f"'{name}' contains non-text values")
        elif col.allowed is not None:
            bad = sorted(set(present) - col.allowed)
            if bad:
                problems.append(f"'{name}' has values {bad}; allowed {sorted(col.allowed)}")

    elif col.kind == "utc_ts":
        if not isinstance(s.dtype, pd.DatetimeTZDtype):
            problems.append(f"'{name}' must be a tz-aware UTC timestamp, got dtype {s.dtype}")
        elif str(s.dtype.tz) != "UTC":
            problems.append(f"'{name}' must be in UTC, got timezone {s.dtype.tz}")

    elif col.kind == "date":
        # datetime.datetime is a subclass of datetime.date, so exclude it explicitly.
        ok = present.map(lambda v: isinstance(v, dt.date) and not isinstance(v, dt.datetime))
        if not ok.all():
            problems.append(f"'{name}' must hold datetime.date values (no time part)")

    elif col.kind == "float":
        if not ptypes.is_float_dtype(s):
            problems.append(f"'{name}' must be float, got dtype {s.dtype}")

    elif col.kind == "count":
        if not (ptypes.is_integer_dtype(s) or ptypes.is_float_dtype(s)):
            problems.append(f"'{name}' must be a whole-number count, got dtype {s.dtype}")
        else:
            vals = present.astype(float)
            if not np.all(np.mod(vals, 1) == 0):
                problems.append(f"'{name}' has non-integer values")
            if (vals < 0).any():
                problems.append(f"'{name}' has negative values")

    elif col.kind == "bool":
        if not ptypes.is_bool_dtype(s):
            problems.append(f"'{name}' must be boolean, got dtype {s.dtype}")

    else:  # pragma: no cover - programming error in the spec
        raise ValueError(f"unknown column kind {col.kind!r}")

    if col.non_negative and ptypes.is_numeric_dtype(s) and (present < 0).any():
        n = int((present < 0).sum())
        problems.append(f"'{name}' has {n} negative value(s)")

    return problems


def _validate(df: pd.DataFrame, spec: tuple[Column, ...], table: str) -> list[str]:
    """Check columns (names, types, nullability, ranges). Return problems."""
    if not isinstance(df, pd.DataFrame):
        return [f"expected a pandas DataFrame, got {type(df).__name__}"]

    expected = [c.name for c in spec]
    problems: list[str] = []
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    if missing:
        problems.append(f"missing column(s): {missing}")
    if extra:
        problems.append(f"unexpected column(s): {extra}")

    for col in spec:
        if col.name in df.columns:
            problems.extend(_check_column(df[col.name], col))
    return problems


# ---------------------------------------------------------------------------
# Public validators
# ---------------------------------------------------------------------------


def validate_option_quotes(df: pd.DataFrame) -> pd.DataFrame:
    """Validate an option-quotes table and return it unchanged.

    Checks: exact column names, types, UTC timestamps, option_type in {C, P},
    no negative prices, and bid <= ask on every row where both are present.

    Raises:
        SchemaError: listing every problem found.
    """
    problems = _validate(df, OPTION_QUOTES, "option_quotes")
    if {"bid", "ask"} <= set(df.columns) and ptypes.is_numeric_dtype(df["bid"]) and ptypes.is_numeric_dtype(df["ask"]):
        both = df["bid"].notna() & df["ask"].notna()
        crossed = both & (df["bid"] > df["ask"])
        if crossed.any():
            problems.append(f"bid > ask on {int(crossed.sum())} row(s)")
    if problems:
        raise SchemaError("option_quotes", problems)
    return df


def validate_earnings_events(df: pd.DataFrame) -> pd.DataFrame:
    """Validate an earnings-events table and return it unchanged.

    Checks: exact column names, types, timing in {BMO, AMC, UNKNOWN},
    confirmed is boolean with no missing values.

    Raises:
        SchemaError: listing every problem found.
    """
    problems = _validate(df, EARNINGS_EVENTS, "earnings_events")
    if problems:
        raise SchemaError("earnings_events", problems)
    return df


def empty_option_quotes() -> pd.DataFrame:
    """Return an empty, valid option-quotes table."""
    return pd.DataFrame(
        {
            "source": pd.Series(dtype=object),
            "snapshot_ts": pd.Series(dtype="datetime64[ns, UTC]"),
            "ticker": pd.Series(dtype=object),
            "expiry": pd.Series(dtype=object),
            "strike": pd.Series(dtype=float),
            "option_type": pd.Series(dtype=object),
            "bid": pd.Series(dtype=float),
            "ask": pd.Series(dtype=float),
            "last": pd.Series(dtype=float),
            "volume": pd.Series(dtype=float),
            "open_interest": pd.Series(dtype=float),
            "implied_vol": pd.Series(dtype=float),
            "underlying_price": pd.Series(dtype=float),
        }
    )


def empty_earnings_events() -> pd.DataFrame:
    """Return an empty, valid earnings-events table."""
    return pd.DataFrame(
        {
            "ticker": pd.Series(dtype=object),
            "announce_date": pd.Series(dtype=object),
            "timing": pd.Series(dtype=object),
            "source": pd.Series(dtype=object),
            "confirmed": pd.Series(dtype=bool),
        }
    )
