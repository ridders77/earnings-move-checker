"""Implied earnings move from option quotes: the straddle method and the two-expiry method.

Both methods answer: *how big a move is the options market pricing for the
earnings announcement?* The answer is an **expected absolute move**, as a
fraction of spot (0.05 = the market expects the stock to move about 5%, up or
down, on average).

Shared rules (both methods)
---------------------------
Event window. The options must be priced *before* the news and must still be
alive *after* it:

* AMC on day D (results after the close): the snapshot must be taken on D or
  earlier, before D's close. An eligible expiry is on or after the next
  trading day after D (an option expiring at D's close never sees the news).
* BMO on day D (results before the open): the snapshot must be taken on the
  trading day before D or earlier. An eligible expiry is on or after D.
* UNKNOWN timing: the window is undefined, so refuse.

Freshness. Quotes must be live: an emc-data snapshot must be ``on_schedule``
(14:30-16:00 ET on a full trading day); a live yfinance chain, or WRDS
(OptionMetrics) end-of-day quotes, must be taken during market hours on a
trading day. Anything else is refused as stale.

Quote checks, on every leg used: refuse if a bid or ask is missing, a bid is
<= 0 (no real buyer: the mid is meaningless) or ask < bid (crossed). Refuse
if the straddle's relative spread
``(ask_C + ask_P - bid_C - bid_P) / (mid_C + mid_P)`` exceeds
``settings.MAX_STRADDLE_REL_SPREAD`` (default 0.10).

Every refusal carries a reason, and every intermediate value is kept on the
result so the numbers can be redone by hand.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from emc import settings
from emc.data.calendar import ET, next_trading_day, previous_trading_day, session_close
from emc.data.loaders.snapshot_loader import snapshot_timing
from emc.maths.black_scholes import implied_forward, implied_vol_with_reason
from emc.maths.time import TRADING_DAYS_PER_YEAR, time_to_expiry

log = logging.getLogger(__name__)

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)   # 0.7978846: E|Z| for a standard normal Z
SESSION_OPEN = dt.time(9, 30)


# ---------------------------------------------------------------------------
# Inputs and outputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EarningsEvent:
    """One row of the earnings-events standard table."""

    ticker: str
    announce_date: dt.date
    timing: str          # "BMO", "AMC" or "UNKNOWN"
    source: str
    confirmed: bool

    @classmethod
    def coerce(cls, ev: Any) -> EarningsEvent:
        """Accept an EarningsEvent, a pandas row/Series, a dict or a namedtuple."""
        if isinstance(ev, cls):
            return ev
        get = ev.get if isinstance(ev, dict | pd.Series) else lambda k: getattr(ev, k)
        d = get("announce_date")
        d = d.date() if isinstance(d, dt.datetime | pd.Timestamp) else d
        return cls(str(get("ticker")), d, str(get("timing")), str(get("source")), bool(get("confirmed")))


@dataclass
class Leg:
    """One option quote used in a calculation."""

    expiry: dt.date
    strike: float
    option_type: str
    bid: float
    ask: float
    mid: float
    iv: float = math.nan
    iv_reason: str | None = None


@dataclass
class ExpiryDetail:
    """Everything computed for one expiry."""

    expiry: dt.date
    trading_days: float
    t_trading: float
    t_calendar: float
    forward: float
    forward_strikes: list[float]
    forward_estimates: list[float]
    k_lo: float = math.nan        # two-expiry: strikes bracketing the forward
    k_hi: float = math.nan
    x_lo: float = math.nan        # ln(K/F)
    x_hi: float = math.nan
    iv_lo: float = math.nan       # (call IV + put IV) / 2 at k_lo
    iv_hi: float = math.nan
    atm_iv: float = math.nan      # interpolated to x = 0


@dataclass
class ImpliedMoveResult:
    """Output of one implied-move method for one event, with every intermediate value."""

    ticker: str
    announce_date: dt.date
    timing: str
    method: str                     # "straddle" or "two_expiry"
    status: str = "refused"         # "ok" or "refused"
    refusal_reason: str | None = None
    source: str | None = None
    snapshot_ts: pd.Timestamp | None = None
    date_status: str = "confirmed"  # "confirmed" or "unconfirmed"
    spot: float = math.nan
    rate: float = math.nan
    rate_source: str | None = None
    expiry1: dt.date | None = None
    expiry2: dt.date | None = None
    T1: float = math.nan            # trading time, years
    T2: float = math.nan
    T1_calendar: float = math.nan   # ACT/365, years
    T2_calendar: float = math.nan
    forward1: float = math.nan
    forward2: float = math.nan
    # straddle
    strike: float = math.nan
    call_bid: float = math.nan
    call_ask: float = math.nan
    put_bid: float = math.nan
    put_ask: float = math.nan
    call_mid: float = math.nan
    put_mid: float = math.nan
    straddle_mid: float = math.nan
    rel_spread: float = math.nan
    # two-expiry
    sigma1: float = math.nan
    sigma2: float = math.nan
    s2: float = math.nan
    s: float = math.nan
    E: float = math.nan
    sqrt_E: float = math.nan
    # the answer: expected absolute move as a fraction of spot
    implied_move: float = math.nan
    legs: list[Leg] = field(default_factory=list)
    expiries: list[ExpiryDetail] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def refuse(self, reason: str) -> ImpliedMoveResult:
        self.status, self.refusal_reason = "refused", reason
        self.implied_move = math.nan
        log.info("%s %s %s refused: %s", self.ticker, self.announce_date, self.method, reason)
        return self

    def to_dict(self) -> dict[str, Any]:
        """Flat dict of the scalar fields (legs and per-expiry details left out; flags joined)."""
        d = {k: v for k, v in asdict(self).items() if k not in ("legs", "expiries", "flags")}
        d["flags"] = "; ".join(self.flags)
        return d


@dataclass(frozen=True)
class TermSplit:
    """Result of splitting two total variances into normal-day variance and the earnings jump."""

    sigma1: float
    t1: float
    sigma2: float
    t2: float
    s2: float
    s: float
    E: float
    sqrt_E: float
    expected_abs_move: float
    status: str
    refusal_reason: str | None


# ---------------------------------------------------------------------------
# Pure formulas
# ---------------------------------------------------------------------------


def straddle_implied_move(call_mid: float, put_mid: float, spot: float) -> float:
    """Straddle implied move: ``(call_mid + put_mid) / spot``.

    Why a straddle measures the expected absolute move:

    1. A straddle (long call + long put, same strike K and expiry) pays
       ``|S_T - K|`` at expiry: you profit from a move either way.
    2. At the money (K ~ forward ~ S), its price is the expected absolute
       move of the stock, ``E|S_T - S|`` (ignoring the tiny discounting).
    3. If the move is roughly normal, ``S_T - S ~ N(0, (S sigma sqrt T)^2)``,
       and for a normal variable ``E|X| = sd * sqrt(2/pi)``. So
       ``straddle ~ S sigma sqrt(T) sqrt(2/pi) ~ 0.8 S sigma sqrt(T)``.
       (The exact Black-Scholes ATM straddle is ``S (2N(sigma sqrt T / 2) - 1)``,
       whose Taylor expansion gives the same ``0.798 S sigma sqrt T``.)
    4. Dividing by S gives the expected absolute move as a fraction:
       ``straddle / S = E|return|``. No volatility model needed.

    Caveat: the straddle lives until expiry, so it also prices the ordinary
    days between the snapshot and expiry, not only the earnings day. It
    therefore slightly *overstates* the earnings-only move. The two-expiry
    method removes those days.

    Example: spot 100, call mid 4.10, put mid 3.90 -> (4.10 + 3.90) / 100 = 0.0800,
    an expected move of about 8%.
    """
    return (call_mid + put_mid) / spot


def two_expiry_split(sigma1: float, t1: float, sigma2: float, t2: float) -> TermSplit:
    """Split two ATM implied vols into normal-day variance ``s^2`` and earnings-jump variance ``E``.

    Model: both expiries contain the announcement. Total variance to each
    expiry = ordinary daily variance over the period + one jump of variance E:

        sigma1^2 T1 = s^2 T1 + E        (1)
        sigma2^2 T2 = s^2 T2 + E        (2)

    Two equations, two unknowns:

    1. Subtract (1) from (2): ``sigma2^2 T2 - sigma1^2 T1 = s^2 (T2 - T1)``, so
       ``s^2 = (sigma2^2 T2 - sigma1^2 T1) / (T2 - T1)``. The extra days of the
       longer option contain no earnings, so their variance is pure "normal
       day" variance.
    2. Put s^2 back in (1): ``E = sigma1^2 T1 - s^2 T1``. Simplifying,
       ``E = T1 T2 (sigma1^2 - sigma2^2) / (T2 - T1)``: E > 0 exactly when the
       front expiry has the higher vol (the usual "earnings kink").
    3. ``sqrt(E)`` is the standard deviation of the earnings-day log return.
       If that jump is normal, its expected absolute size is
       ``sqrt(E) * sqrt(2/pi)`` (since ``E|Z| = sqrt(2/pi)`` for Z ~ N(0,1)).
    4. ``s`` is the annualised vol of a normal (non-earnings) trading day.

    Refuse (never clip) if E <= 0 or s^2 <= 0 (the term structure is not
    consistent with the model), or if the expiries are less than one trading
    day apart (step 1 would divide by almost nothing and blow up noise).

    Example: sigma1 = 0.60, T1 = 5/252; sigma2 = 0.45, T2 = 10/252.
    Total variances 1.8/252 and 2.025/252. s^2 = 0.225/252 / (5/252) = 0.045
    (s = 21.2%). E = 1.8/252 - 0.045 * 5/252 = 0.00625. sqrt(E) = 0.0790569
    (a 7.9% standard deviation). Expected |move| = 0.0790569 * 0.7978846 = 0.0630783.
    """
    nan = math.nan
    if not np.isfinite([sigma1, sigma2, t1, t2]).all():
        return TermSplit(sigma1, t1, sigma2, t2, nan, nan, nan, nan, nan, "refused", "non-finite vol or time")
    tot1, tot2 = sigma1 * sigma1 * t1, sigma2 * sigma2 * t2
    dtt = t2 - t1
    if dtt * TRADING_DAYS_PER_YEAR < 1.0 - 1e-9:
        return TermSplit(sigma1, t1, sigma2, t2, nan, nan, nan, nan, nan, "refused",
                         f"T2 - T1 = {dtt * TRADING_DAYS_PER_YEAR:.3f} trading days, less than 1 trading day")
    s2 = (tot2 - tot1) / dtt
    e = tot1 - s2 * t1
    reasons = []
    if e <= 0:
        reasons.append(f"E = {e:.6g} <= 0 (front vol {sigma1:.4f} not above back vol {sigma2:.4f}: no earnings premium)")
    if s2 <= 0:
        reasons.append(f"s^2 = {s2:.6g} <= 0 (normal-day variance would be negative)")
    if reasons:
        return TermSplit(sigma1, t1, sigma2, t2, s2, math.sqrt(s2) if s2 > 0 else nan, e,
                         math.sqrt(e) if e > 0 else nan, nan, "refused", "; ".join(reasons))
    sqrt_e = math.sqrt(e)
    return TermSplit(sigma1, t1, sigma2, t2, s2, math.sqrt(s2), e, sqrt_e, sqrt_e * SQRT_2_OVER_PI, "ok", None)


# ---------------------------------------------------------------------------
# Rules: event window, freshness, quotes
# ---------------------------------------------------------------------------


def eligible_expiries(announce_date: dt.date, timing: str, expiries: list[dt.date]) -> list[dt.date]:
    """Sorted expiries that are still alive after the announcement.

    AMC on D: on or after the next trading day after D. BMO on D: on or after D.
    Example: AMC on Fri 20 Nov 2026 -> first eligible is Mon 23 Nov.
    """
    if timing == "AMC":
        first = next_trading_day(announce_date)
    elif timing == "BMO":
        first = announce_date
    else:
        return []
    return sorted(e for e in set(expiries) if e >= first)


def check_snapshot_window(announce_date: dt.date, timing: str, snapshot_ts: pd.Timestamp) -> str | None:
    """Reason the snapshot is too late for the event, or None if it is in time.

    AMC on D: snapshot before D's close. BMO on D: snapshot on the trading day
    before D or earlier.
    """
    snap = pd.Timestamp(snapshot_ts).tz_convert(ET)
    if timing == "AMC":
        close = session_close(announce_date) or dt.datetime.combine(announce_date, dt.time(16, 0), tzinfo=ET)
        if snap >= close:
            return f"snapshot {snap:%Y-%m-%d %H:%M} ET is after the close of {announce_date} (AMC announcement)"
        return None
    if timing == "BMO":
        last_ok = previous_trading_day(announce_date)
        if snap.date() > last_ok:
            return (f"snapshot {snap:%Y-%m-%d %H:%M} ET is after the last session before the BMO announcement "
                    f"({last_ok})")
        return None
    return f"timing {timing}: event window undefined"


def check_freshness(source: str, ts: pd.Series) -> str | None:
    """Reason the quotes are stale, or None if they are live.

    * ``snapshot``: every quote on schedule (14:30-16:00 ET, full trading day).
    * ``yfinance`` (live chain) and ``wrds`` (OptionMetrics end-of-day quotes,
      stamped 1 minute before the close): every quote taken during market hours
      of a trading day.
    * any other source: no freshness rule yet, so refuse.
    """
    ts = pd.to_datetime(pd.Series(ts), utc=True)
    if source == "snapshot":
        t = snapshot_timing(ts)
        if not t["on_schedule"].all():
            first = t["snapshot_et"].min()
            return f"stale: snapshot taken {first:%Y-%m-%d %H:%M} ET is off schedule"
        return None
    if source in ("yfinance", "wrds"):
        what = "live chain" if source == "yfinance" else "WRDS quotes"
        for x in ts.dt.tz_convert(ET):
            d = x.date()
            close = session_close(d)
            if close is None or not (dt.datetime.combine(d, SESSION_OPEN, tzinfo=ET) <= x < close):
                return f"stale: {what} taken {x:%Y-%m-%d %H:%M} ET, outside market hours"
        return None
    return f"stale: no freshness rule for source {source!r}"


def mid_price(bid: float, ask: float) -> float:
    """``(bid + ask) / 2`` for a valid two-sided quote (bid > 0, ask >= bid), else NaN."""
    if not (np.isfinite(bid) and np.isfinite(ask)) or bid <= 0 or ask < bid:
        return math.nan
    return (bid + ask) / 2.0


def _leg_problem(bid: float, ask: float) -> str | None:
    if not (np.isfinite(bid) and np.isfinite(ask)):
        return "missing bid or ask"
    if bid <= 0:
        return f"bid <= 0 (bid {bid:g})"
    if ask < bid:
        return f"ask < bid (bid {bid:g}, ask {ask:g})"
    return None


def check_quote_legs(
    bid_c: float, ask_c: float, bid_p: float, ask_p: float, max_rel_spread: float | None = None
) -> tuple[float, str | None]:
    """Relative straddle spread and the reason to refuse the call/put pair (None if fine).

    ``rel_spread = (ask_C + ask_P - bid_C - bid_P) / (mid_C + mid_P)``: the
    cost of buying the straddle at the ask and selling it at the bid, as a
    share of its mid. Example: call 2.0/2.1, put 1.9/2.0 -> 0.2 / 4.0 = 0.05.
    """
    limit = settings.MAX_STRADDLE_REL_SPREAD if max_rel_spread is None else max_rel_spread
    for name, b, a in (("call", bid_c, ask_c), ("put", bid_p, ask_p)):
        p = _leg_problem(b, a)
        if p:
            return math.nan, f"{name}: {p}"
    straddle_mid = (bid_c + ask_c) / 2 + (bid_p + ask_p) / 2
    rel = (ask_c + ask_p - bid_c - bid_p) / straddle_mid
    if rel > limit:
        return rel, f"straddle relative spread {rel:.4f} > MAX_STRADDLE_REL_SPREAD {limit:.2f}"
    return rel, None


# ---------------------------------------------------------------------------
# Shared preparation
# ---------------------------------------------------------------------------


@dataclass
class _Context:
    event: EarningsEvent
    q: pd.DataFrame
    source: str
    snapshot_ts: pd.Timestamp
    spot: float
    expiries: list[dt.date]


def _prepare(
    event: EarningsEvent, quotes: pd.DataFrame, allow_unconfirmed: bool
) -> tuple[_Context | None, str | None, str | None, pd.Timestamp | None]:
    """Shared checks. Returns (context, refusal_reason, source, snapshot_ts)."""
    q = quotes[quotes["ticker"] == event.ticker].copy() if len(quotes) else quotes
    if q.empty:
        return None, f"no quotes for {event.ticker}", None, None
    sources = sorted(set(q["source"]))
    ts = pd.to_datetime(q["snapshot_ts"], utc=True)
    snap_first = ts.min()
    src = sources[0]
    if len(sources) > 1:
        return None, f"quotes from more than one source {sources}", ",".join(sources), snap_first
    if len({t.date() for t in ts.dt.tz_convert(ET)}) > 1:
        return None, "quotes from more than one snapshot (several ET dates); pass one snapshot", src, snap_first
    if not event.confirmed and not allow_unconfirmed:
        return None, "earnings date unconfirmed (no SEC 8-K yet); pass allow_unconfirmed=True to override", src, snap_first
    if event.timing not in ("AMC", "BMO"):
        return None, f"timing {event.timing}: event window undefined", src, snap_first
    stale = check_freshness(src, ts)
    if stale:
        return None, stale, src, snap_first
    late = check_snapshot_window(event.announce_date, event.timing, ts.max())
    if late:
        return None, late, src, snap_first
    expiries = eligible_expiries(event.announce_date, event.timing, list(q["expiry"]))
    if not expiries:
        return None, "no eligible expiry after the announcement", src, snap_first
    spot = float(np.median(q["underlying_price"].astype(float)))
    return _Context(event, q, src, snap_first, spot, expiries), None, src, snap_first


def _expiry_detail(ctx: _Context, expiry: dt.date, rate: float) -> tuple[ExpiryDetail, str | None]:
    """Time to expiry and the implied forward for one expiry."""
    tt = time_to_expiry(ctx.snapshot_ts, expiry)
    qe = ctx.q[ctx.q["expiry"] == expiry]
    pairs = []
    for k, g in qe.groupby("strike"):
        c, p = g[g["option_type"] == "C"], g[g["option_type"] == "P"]
        if len(c) == 1 and len(p) == 1:
            pairs.append((float(k), mid_price(c["bid"].iloc[0], c["ask"].iloc[0]),
                          mid_price(p["bid"].iloc[0], p["ask"].iloc[0])))
    fr = implied_forward(pairs, ctx.spot, rate, tt.t_calendar)
    det = ExpiryDetail(expiry, tt.trading_days, tt.t_trading, tt.t_calendar, fr.forward, fr.strikes, fr.estimates)
    reason = None if np.isfinite(fr.forward) else f"expiry {expiry}: implied forward unavailable ({fr.reason})"
    return det, reason


def _pair(ctx: _Context, expiry: dt.date, strike: float) -> tuple[pd.Series, pd.Series]:
    g = ctx.q[(ctx.q["expiry"] == expiry) & (ctx.q["strike"] == strike)]
    return g[g["option_type"] == "C"].iloc[0], g[g["option_type"] == "P"].iloc[0]


def _strikes_with_pair(ctx: _Context, expiry: dt.date) -> list[float]:
    """Strikes of ``expiry`` that have exactly one call row and one put row."""
    qe = ctx.q[ctx.q["expiry"] == expiry]
    counts = qe.groupby(["strike", "option_type"]).size().unstack(fill_value=0)
    if not {"C", "P"} <= set(counts.columns):
        return []
    ok = (counts["C"] == 1) & (counts["P"] == 1)
    return sorted(float(k) for k in counts.index[ok])


def _flag_ex_dividend(res: ImpliedMoveResult, ex_div: dt.date | None, last_expiry: dt.date | None) -> None:
    if ex_div is None or last_expiry is None or res.snapshot_ts is None:
        return
    snap_d = res.snapshot_ts.tz_convert(ET).date()
    if snap_d < ex_div <= last_expiry:
        res.flags.append(
            f"ex-dividend {ex_div} before expiry {last_expiry}: European model on an American option "
            "(early-exercise value ignored)"
        )


# ---------------------------------------------------------------------------
# The two methods
# ---------------------------------------------------------------------------


def _straddle(ctx: _Context, res: ImpliedMoveResult, rate: float, max_rel_spread: float | None) -> ImpliedMoveResult:
    """Method A: first eligible expiry, strike nearest the forward (tie -> lower strike)."""
    e1 = ctx.expiries[0]
    det, reason = _expiry_detail(ctx, e1, rate)
    res.expiries = [det]
    res.expiry1, res.T1, res.T1_calendar, res.forward1 = e1, det.t_trading, det.t_calendar, det.forward
    if reason:
        return res.refuse(reason)
    strikes = _strikes_with_pair(ctx, e1)
    k = min(strikes, key=lambda x: (abs(x - det.forward), x))
    c, p = _pair(ctx, e1, k)
    res.strike = k
    res.call_bid, res.call_ask = float(c["bid"]), float(c["ask"])
    res.put_bid, res.put_ask = float(p["bid"]), float(p["ask"])
    res.call_mid, res.put_mid = mid_price(res.call_bid, res.call_ask), mid_price(res.put_bid, res.put_ask)
    res.legs = [Leg(e1, k, "C", res.call_bid, res.call_ask, res.call_mid),
                Leg(e1, k, "P", res.put_bid, res.put_ask, res.put_mid)]
    rel, problem = check_quote_legs(res.call_bid, res.call_ask, res.put_bid, res.put_ask, max_rel_spread)
    res.rel_spread = rel
    if problem:
        return res.refuse(f"expiry {e1} K={k:g}: {problem}")
    res.straddle_mid = res.call_mid + res.put_mid
    res.implied_move = straddle_implied_move(res.call_mid, res.put_mid, ctx.spot)
    res.status = "ok"
    return res


def _atm_iv(ctx: _Context, det: ExpiryDetail, rate: float, max_rel_spread: float | None,
            legs: list[Leg]) -> str | None:
    """ATM implied vol for one expiry, written into ``det``. Returns a refusal reason or None.

    1. Take the two strikes bracketing the forward: ``K_lo <= F < K_hi``.
    2. At each, compute the call IV and the put IV from their mids (with the
       implied forward, so parity holds) and average them.
    3. Interpolate linearly in log-moneyness ``x = ln(K/F)`` to ``x = 0``:
       ``sigma_atm = sigma_lo + (0 - x_lo) / (x_hi - x_lo) * (sigma_hi - sigma_lo)``.
       Log-moneyness is the natural axis: a strike 5% above F and one 5% below
       are about equally far from the money.

    Example: F = 101, K_lo = 100 (IV 0.60), K_hi = 102.5 (IV 0.80):
    x_lo = ln(100/101) = -0.00995, x_hi = ln(102.5/101) = 0.01474,
    weight = 0.00995 / 0.02469 = 0.403, sigma_atm = 0.60 + 0.403 * 0.20 = 0.681.
    """
    strikes = _strikes_with_pair(ctx, det.expiry)
    below = [k for k in strikes if k <= det.forward]
    above = [k for k in strikes if k > det.forward]
    if not below or not above:
        return f"expiry {det.expiry}: no strikes on both sides of the forward {det.forward:.4f}"
    det.k_lo, det.k_hi = below[-1], above[0]
    ivs = []
    for k in (det.k_lo, det.k_hi):
        c, p = _pair(ctx, det.expiry, k)
        b_c, a_c, b_p, a_p = float(c["bid"]), float(c["ask"]), float(p["bid"]), float(p["ask"])
        leg_c = Leg(det.expiry, k, "C", b_c, a_c, mid_price(b_c, a_c))
        leg_p = Leg(det.expiry, k, "P", b_p, a_p, mid_price(b_p, a_p))
        legs += [leg_c, leg_p]
        _, problem = check_quote_legs(b_c, a_c, b_p, a_p, max_rel_spread)
        if problem:
            return f"expiry {det.expiry} K={k:g}: {problem}"
        for leg in (leg_c, leg_p):
            leg.iv, leg.iv_reason = implied_vol_with_reason(
                leg.mid, leg.option_type, det.forward, k, det.t_trading, rate, t_discount=det.t_calendar)
            if leg.iv_reason:
                return f"expiry {det.expiry} K={k:g} {leg.option_type}: implied vol unavailable ({leg.iv_reason})"
        ivs.append((leg_c.iv + leg_p.iv) / 2.0)
    det.iv_lo, det.iv_hi = ivs
    det.x_lo, det.x_hi = math.log(det.k_lo / det.forward), math.log(det.k_hi / det.forward)
    w = (0.0 - det.x_lo) / (det.x_hi - det.x_lo)
    det.atm_iv = det.iv_lo + w * (det.iv_hi - det.iv_lo)
    return None


def _two_expiry(ctx: _Context, res: ImpliedMoveResult, rate: float, max_rel_spread: float | None) -> ImpliedMoveResult:
    """Method B: ATM IVs of the first two eligible expiries, split into s^2 and E."""
    if len(ctx.expiries) < 2:
        return res.refuse(f"need two eligible expiries, found {len(ctx.expiries)}")
    for i, e in enumerate(ctx.expiries[:2], start=1):
        det, reason = _expiry_detail(ctx, e, rate)
        res.expiries.append(det)
        setattr(res, f"expiry{i}", e)
        setattr(res, f"T{i}", det.t_trading)
        setattr(res, f"T{i}_calendar", det.t_calendar)
        setattr(res, f"forward{i}", det.forward)
        if reason:
            return res.refuse(reason)
        problem = _atm_iv(ctx, det, rate, max_rel_spread, res.legs)
        if problem:
            return res.refuse(problem)
        setattr(res, f"sigma{i}", det.atm_iv)
    split = two_expiry_split(res.sigma1, res.T1, res.sigma2, res.T2)
    res.s2, res.s, res.E, res.sqrt_E = split.s2, split.s, split.E, split.sqrt_E
    if split.status != "ok":
        return res.refuse(split.refusal_reason or "two-expiry split refused")
    res.implied_move = split.expected_abs_move
    res.status = "ok"
    return res


METHODS = ("straddle", "two_expiry")


def implied_move_for_event(
    event: Any,
    quotes: pd.DataFrame,
    *,
    rate: float,
    rate_source: str = "given",
    methods: tuple[str, ...] = METHODS,
    allow_unconfirmed: bool = False,
    max_rel_spread: float | None = None,
    ex_dividend_date: dt.date | None = None,
) -> dict[str, ImpliedMoveResult]:
    """Implied earnings move for one event by each method: ``{"straddle": ..., "two_expiry": ...}``.

    Args:
        event: one earnings-events row (EarningsEvent, Series, dict or namedtuple).
        quotes: option-quotes standard table from ONE snapshot (other tickers are ignored).
        rate: continuously compounded risk-free rate; ``rate_source`` says where it came from.
        allow_unconfirmed: compute even if ``event.confirmed`` is False. The
            results are then stamped ``date_status="unconfirmed"``. Needed for
            upcoming events, which cannot have an 8-K yet. Whether an
            unconfirmed result may feed a verdict is decided in stage 4.
        max_rel_spread: overrides ``settings.MAX_STRADDLE_REL_SPREAD``.
        ex_dividend_date: next ex-dividend date, if known. If it falls between
            the snapshot and an expiry used, the result is flagged (not refused).

    Never raises for bad data: every problem becomes ``status="refused"`` with a reason.
    """
    ev = EarningsEvent.coerce(event)
    ctx, reason, src, snap = _prepare(ev, quotes, allow_unconfirmed)
    out: dict[str, ImpliedMoveResult] = {}
    for m in methods:
        if m not in METHODS:
            raise ValueError(f"unknown method {m!r}")
        res = ImpliedMoveResult(
            ticker=ev.ticker, announce_date=ev.announce_date, timing=ev.timing, method=m,
            source=src, snapshot_ts=snap, date_status="confirmed" if ev.confirmed else "unconfirmed",
            rate=rate, rate_source=rate_source,
        )
        if rate_source == "fallback":
            res.flags.append("risk-free rate is the fallback constant (FRED unavailable)")
        if ctx is None:
            out[m] = res.refuse(reason or "refused")
            continue
        res.spot = ctx.spot
        if m == "straddle":
            _straddle(ctx, res, rate, max_rel_spread)
            _flag_ex_dividend(res, ex_dividend_date, res.expiry1)
        else:
            _two_expiry(ctx, res, rate, max_rel_spread)
            _flag_ex_dividend(res, ex_dividend_date, res.expiry2 or res.expiry1)
        out[m] = res
    return out
