"""Ranking of the 63 raw HIs by Pearson correlation with SOH in ONE dataset x scenario (2026-11-23).

Statistic as in Fig. S1: Pearson r(HI, SOH) inside each cell (>= 10 cycles), |r| averaged over cells.
Bar = cell mean of |r|, whisker = 25-75 % of |r| over cells, colour = HI category. The 63 ranks are
split into two columns so the figure stays close to square.

Run:  python docs/figures/fig_hi_pearson_rank_single.py --ds HUST --scen dis_mid
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig2_hi_anatomy as F2  # noqa: E402

WHISK = "#9AA3AD"


def per_cell_abs_r(df: pd.DataFrame, names: list[str], scen: str) -> pd.DataFrame:
    """|Pearson r(HI, SOH)| per cell (rows) and HI (columns); NaN when a cell has < 10 valid cycles."""
    out = {}
    for cid, g in df.groupby("cell_id"):
        row = {}
        for n in names:
            c = f"{n}_{scen}"
            d = g[[c, "soh"]].astype(float).dropna() if c in g else pd.DataFrame()
            if len(d) >= 10 and d[c].std() > 0 and d.soh.std() > 0:
                row[n] = abs(np.corrcoef(d[c], d.soh)[0, 1])
            else:
                row[n] = np.nan
        out[cid] = row
    return pd.DataFrame.from_dict(out, orient="index")[names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="HUST", choices=["MIT", "HUST", "TJU"])
    ap.add_argument("--scen", default="dis_mid", choices=F2.SCEN_NAMES)
    a = ap.parse_args()

    names = F2.hi_names()
    df = F2.hi_cache(a.ds != "TJU")
    df = df[df.dataset == a.ds]
    R = per_cell_abs_r(df, names, a.scen)
    mean, q1, q3 = R.mean(), R.quantile(0.25), R.quantile(0.75)
    order = mean.fillna(-1).sort_values(ascending=False).index.tolist()
    cats = {n: n.split("_")[0] for n in names}

    half = (len(order) + 1) // 2
    fig, axes = plt.subplots(1, 2, figsize=(150 * F2.MM, 150 * F2.MM), sharex=True)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.905, bottom=0.075, wspace=0.62)
    for k, ax in enumerate(axes):
        sub = order[k * half:(k + 1) * half]
        y = np.arange(len(sub))
        col = [F2.CAT_COLOR[cats[n]] for n in sub]
        ax.hlines(y, q1[sub], q3[sub], color=WHISK, lw=0.6, zorder=3)
        ax.barh(y, mean[sub].fillna(0), height=0.72, color=col, lw=0, zorder=2)
        ax.set_ylim(half - 0.4, -0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{k * half + i + 1}. {n.split('_', 1)[1]}" for i, n in enumerate(sub)], fontsize=5.6)
        for tl, c in zip(ax.get_yticklabels(), col):
            tl.set_color(c)
        ax.tick_params(axis="y", length=0, pad=1.0)
        ax.tick_params(axis="x", labelsize=5.8, length=1.5, pad=1)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.grid(True, color="#E3E6EA", lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("cell-level mean |r(HI, SOH)|", fontsize=6.2, labelpad=1.5)

    chem = "NCM" if a.ds == "TJU" else "LFP"
    fig.suptitle(f"{a.ds} ({chem}), scenario {a.scen.replace('_', ' ')}  -  {len(R)} cells",
                 fontsize=8, fontweight="bold", color=F2.INK, y=0.985)
    hs = [Patch(color=F2.CAT_COLOR[c], label=F2.CAT_NAME[c]) for c in F2.CAT]
    hs.append(plt.Line2D([], [], color=WHISK, lw=0.9, label="25-75 % over cells"))
    fig.legend(handles=hs, loc="upper center", ncol=5, frameon=False, fontsize=6.0,
               bbox_to_anchor=(0.5, 0.95), handlelength=1.2, columnspacing=1.2)

    out = HERE / f"fig_hi_pearson_rank_{a.ds}_{a.scen}"
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    print("saved", out)
    print(pd.DataFrame({"mean": mean[order], "q1": q1[order], "q3": q3[order]}).head(10).round(3).to_string())
    print("NaN HIs:", [n for n in names if np.isnan(mean[n])])


if __name__ == "__main__":
    main()
