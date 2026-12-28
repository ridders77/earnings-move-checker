"""Draw the stage 3 README charts from results/stage3_summary.json (aggregates only, no raw data).

Writes three PNGs to results/charts/:
  1. calibration_straddle.png: mean |realised| move vs mean straddle-implied move in 5 equal-count
     bins, with the y = x line a fairly priced straddle would sit on.
  2. exceedance_by_method.png: share of moves bigger than implied, straddle vs two-expiry,
     train (2010-2017) and test (2018-2025), against the 42.5% normal benchmark P(|Z| > sqrt(2/pi)).
  3. strategy_returns.png: mean return per unit of premium for three trades, at mid and after
     crossing the bid-ask spread.
Every interval is the study's own 95% cluster bootstrap by calendar quarter.

Usage:  python scripts/make_charts.py
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger("make_charts")

REPO = Path(__file__).resolve().parents[1]
SUMMARY = REPO / "results" / "stage3_summary.json"
OUT = REPO / "results" / "charts"

BLUE, ORANGE = "#257de0", "#f47230"   # categorical slots 1 and 2
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _pct(ax: plt.Axes, axis: str = "y") -> None:
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def calibration(s: dict) -> Path:
    bins = s["calibration_straddle"]
    x = [b["mean_implied"] for b in bins]
    y = [b["mean_realised_abs"] for b in bins]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    hi = max(x + y) * 1.1
    ax.plot([0, hi], [0, hi], color=TEXT2, linewidth=1, linestyle="--")
    ax.text(hi * 0.97, hi * 0.92, "fairly priced (y = x)", color=TEXT2, fontsize=9, ha="right")
    ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2)
    for b in bins:
        ax.annotate(f"{b['ratio']:.2f}", (b["mean_implied"], b["mean_realised_abs"]), textcoords="offset points",
                    xytext=(8, -12), fontsize=8, color=TEXT2)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    _pct(ax, "x")
    _pct(ax, "y")
    ax.set_xlabel("Mean straddle-implied move (5 bins of ~425 events)", color=TEXT, fontsize=10)
    ax.set_ylabel("Mean actual move, |close to close|", color=TEXT, fontsize=10)
    ax.set_title("Straddles overstate the earnings move by ~15% at every size\n"
                 "(labels: realised ÷ implied)", color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    return _save(fig, "calibration_straddle.png")


def exceedance(s: dict) -> Path:
    f = s["forecast"]
    periods = [("train", "2010-2017"), ("test", "2018-2025")]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    bench = f["straddle"]["all"]["benchmark"]
    ax.axhline(bench, color=TEXT2, linewidth=1, linestyle="--")
    ax.text(-0.58, bench - 0.012, f"benchmark {bench:.1%}\nif moves were\nnormally distributed", color=TEXT2, fontsize=8, ha="left", va="top")
    for j, (method, label, color) in enumerate([("straddle", "Straddle", BLUE), ("two_expiry", "Two-expiry", ORANGE)]):
        for i, (p, _) in enumerate(periods):
            r = f[method][p]
            xpos = i + (j - 0.5) * 0.28
            ax.errorbar(xpos, r["exceed_rate"], yerr=[[r["exceed_rate"] - r["exceed_lo"]], [r["exceed_hi"] - r["exceed_rate"]]],
                        fmt="o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2,
                        elinewidth=2, capsize=0, label=label if i == 0 else None)
            ax.annotate(f"{r['exceed_rate']:.1%}\nn={r['n']}", (xpos, r["exceed_lo"]), textcoords="offset points",
                        xytext=(0, -26), ha="center", fontsize=8, color=TEXT2)
    ax.set_xticks(range(len(periods)), [f"{p.capitalize()} {y}" for p, y in periods])
    ax.set_xlim(-0.6, 1.65)
    ax.set_ylim(0.2, 0.5)
    _pct(ax)
    ax.set_ylabel("Moves bigger than implied", color=TEXT, fontsize=10)
    ax.set_title("The two-expiry estimate is on the benchmark; the straddle is not", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    return _save(fig, "exceedance_by_method.png")


def strategies(s: dict) -> Path:
    def pick(side: str, pricing: str) -> dict:
        return next(r for r in s["straddle_returns"] if r["entry_offset"] == 0 and r["period"] == "all"
                    and r["exit"] == "reaction_close" and r["side"] == side and r["pricing"] == pricing)

    sig = {r["pricing"]: r for r in s["signal"]["results"] if r["period"] == "test"}
    rows = [
        ("Buy every straddle\n(2010-2025)", pick("long", "mid"), pick("long", "cross")),
        ("Sell every straddle\n(2010-2025)", pick("short", "mid"), pick("short", "cross")),
        ("Cheap/rich signal\n(test 2018-2025)", sig["mid"], sig["cross"]),
    ]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.axhline(0, color=TEXT2, linewidth=1)
    for i, (_, mid, cross) in enumerate(rows):
        for j, (r, label, color) in enumerate([(mid, "At mid price", BLUE), (cross, "After bid-ask costs", ORANGE)]):
            xpos = i + (j - 0.5) * 0.3
            ax.errorbar(xpos, r["mean"], yerr=[[r["mean"] - r["mean_lo"]], [r["mean_hi"] - r["mean"]]], fmt="o",
                        color=color, markersize=8, markeredgecolor="white", markeredgewidth=2, elinewidth=2,
                        capsize=0, label=label if i == 0 else None)
            ax.annotate(f"{r['mean']:+.1%}", (xpos, r["mean_hi"]), textcoords="offset points", xytext=(0, 5),
                        ha="center", fontsize=8, color=TEXT2)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows])
    _pct(ax)
    ax.set_ylabel("Mean return per unit of premium", color=TEXT, fontsize=10)
    ax.set_title("No strategy makes money after the bid-ask spread", color=TEXT, fontsize=11, loc="left")
    ax.set_ylim(-0.09, 0.10)
    ax.set_yticks([x / 100 for x in range(-8, 11, 2)])
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    _style(ax)
    return _save(fig, "strategy_returns.png")


def _save(fig: plt.Figure, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    fig.tight_layout()
    fig.savefig(p, dpi=200, facecolor="white")
    plt.close(fig)
    log.info("wrote %s", p)
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    for draw in (calibration, exceedance, strategies):
        draw(s)


if __name__ == "__main__":
    main()
