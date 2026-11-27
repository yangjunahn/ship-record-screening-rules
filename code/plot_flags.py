#!/usr/bin/env python3
"""Plot the flags of the rule-based screening on a record, one figure per variable.

For each ship, the script reads the record `dataset/{ship}.csv` and the bit mask
`dataset_baseline/{ship}_flags.npz` written by `code/rule_based_screening.py`, and draws every
recorded variable against time. Unflagged readings are grey, and the readings flagged by each
rule type (static limit, spike, rate of change, freezing, relation) are drawn in a separate
colour, so that each flag can be inspected by eye. Berthed periods are shaded.

Usage (from the repository root):
    python code/plot_flags.py --ships "Ship A"
    python code/plot_flags.py --ships "Ship A" --columns "SPEED(STW)" "ME FO FLOW" --every 1

Output: figures/flags/{ship}/{variable}.png and figures/flags/{ship}/flag_counts.csv
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path("dataset")
FLAG_DIR = Path("dataset_baseline")
OUT_DIR = Path("figures/flags")
SKIP = {"UTC", "VESSELCODE", "ShipName", "DGPS EW", "DGPS NS"}
# bit, name, colour, marker size (drawn in this order with decreasing size, so that a reading flagged by two rule types shows both colours)
AXES = [(16, "relation", "#2E8B57", 5.0), (8, "freezing", "#1F77B4", 4.0), (2, "spike", "#8E44AD", 3.4),
        (4, "rate of change", "#E08A00", 2.8), (1, "static limit", "#C0392B", 2.2)]


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def plot_ship(ship: str, columns: list[str] | None, every: int, clip: float) -> None:
    df = pd.read_csv(DATA_DIR / f"{ship}.csv")
    t = pd.to_datetime(df["UTC"], format="%Y-%m-%d %H:%M:%S").to_numpy()
    z = np.load(FLAG_DIR / f"{ship}_flags.npz")
    berth = z["berth"].astype(bool) if "berth" in z.files else np.zeros(len(df), bool)
    cols = [c for c in df.columns if c not in SKIP and pd.api.types.is_numeric_dtype(df[c])]
    if columns:
        cols = [c for c in cols if c in columns]
    out = OUT_DIR / ship
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in cols:
        key = c.replace("/", "_")
        if key not in z.files:
            continue
        x = df[c].to_numpy(dtype=float)
        f = z[key]
        ok = np.isfinite(x)
        fig, ax = plt.subplots(figsize=(11, 3.6))
        base = ok & (f == 0)
        idx = np.flatnonzero(base)[::max(1, every)]
        ax.plot(t[idx], x[idx], ".", ms=1.2, color="#9AA5B1", label=f"not flagged ({int(base.sum()):,})", rasterized=True)
        row = {"ship": ship, "column": c, "recorded": int(ok.sum())}
        # y range: the unflagged readings, widened by at most `clip` ranges to show flagged readings.
        # Flagged readings beyond this range are drawn at the edge of the axes.
        ylo, yhi = None, None
        if base.any():
            lo, hi = np.nanpercentile(x[base], [0.05, 99.95])
            span = max(hi - lo, 1e-9)
            fl = ok & (f > 0)
            if fl.any():
                lo = min(lo, max(np.nanmin(x[fl]), lo - clip * span))
                hi = max(hi, min(np.nanmax(x[fl]), hi + clip * span))
            ylo, yhi = lo - 0.05 * span, hi + 0.05 * span
            ax.set_ylim(ylo, yhi)
        for bit, name, colour, ms in AXES:
            m = ok & ((f & bit) > 0)
            row[name] = int(m.sum())
            if m.any():
                y = x[m] if ylo is None else np.clip(x[m], ylo, yhi)
                ax.plot(t[m], y, "o", ms=ms, mew=0, color=colour, label=f"{name} ({int(m.sum()):,})", rasterized=True, clip_on=False)
        rows.append(row)
        if berth.any():   # shade berthed periods
            d = np.diff(np.r_[0, berth.astype(np.int8), 0])
            for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1):
                ax.axvspan(t[a], t[b], color="#F1E9D2", lw=0, zorder=0)
        ax.set_title(f"{ship}: {c}", loc="left", fontsize=10)
        ax.set_ylabel(c)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=7, ncol=6, frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"{slug(c)}.png", dpi=130)
        plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "flag_counts.csv", index=False)
    print(f"{ship}: {len(rows)} figures -> {out}/")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ships", nargs="+", required=True, help='ship names, e.g. "Ship A"')
    ap.add_argument("--columns", nargs="*", default=None, help="variables to plot (default: all numeric columns)")
    ap.add_argument("--every", type=int, default=5, help="plot one of every N unflagged readings (flagged readings are all plotted)")
    ap.add_argument("--clip", type=float, default=3.0, help="how far beyond the unflagged range the y axis extends, in ranges")
    a = ap.parse_args()
    for s in a.ships:
        plot_ship(s, a.columns, a.every, a.clip)


if __name__ == "__main__":
    main()
