"""Ranking of the 63 raw HIs by Pearson correlation with SOH, one panel per dataset (2026-11-23).

Same statistic as Supplementary Fig. S1: Pearson r(HI, SOH) inside each cell, |r| averaged over cells,
for every HI x scenario (F2.cell_level_abs_r). Bar = mean over the six scenarios, whisker = min-max over
the six scenarios, colour = HI category. HIs are sorted independently in each dataset.

Run:  python docs/figures/fig_hi_pearson_rank.py   (LFP_SOH_ESTIMATION env)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig2_hi_anatomy as F2  # noqa: E402

OUT = HERE / "fig_hi_pearson_rank"
DS = (("MIT", "LFP"), ("HUST", "LFP"), ("TJU", "NCM"))


def main():
    names = F2.hi_names()
    lfp_df, ncm_df = F2.hi_cache(True), F2.hi_cache(False)
    src = {"MIT": lfp_df, "HUST": lfp_df, "TJU": ncm_df}
    cats = np.array([n.split("_")[0] for n in names])
    labels = np.array([n.split("_", 1)[1] for n in names])
    n = len(names)

    fig, axes = plt.subplots(1, 3, figsize=(180 * F2.MM, 185 * F2.MM), sharex=True)
    fig.subplots_adjust(left=0.105, right=0.99, top=0.925, bottom=0.05, wspace=0.62)
    y = np.arange(n)
    for ax, (ds, chem) in zip(axes, DS):
        df = src[ds]
        r = F2.cell_level_abs_r(df[df.dataset == ds], names)          # (n_hi, 6)
        mean, lo, hi = np.nanmean(r, 1), np.nanmin(r, 1), np.nanmax(r, 1)
        o = np.argsort(-np.nan_to_num(mean, nan=-1))
        col = [F2.CAT_COLOR[c] for c in cats[o]]
        ax.hlines(y, lo[o], hi[o], color="#9AA3AD", lw=0.45, zorder=1)
        ax.barh(y, mean[o], height=0.72, color=col, lw=0, zorder=2)
        ax.set_ylim(n - 0.4, -0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{k + 1}. {t}" for k, t in enumerate(labels[o])], fontsize=4.3)
        for tl, c in zip(ax.get_yticklabels(), col):
            tl.set_color(c)
        ax.tick_params(axis="y", length=0, pad=1.0)
        ax.tick_params(axis="x", labelsize=5.2, length=1.5, pad=1)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.grid(True, color="#E3E6EA", lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"{ds} ({chem})", fontsize=7, fontweight="bold", color=F2.INK, pad=3)
        ax.set_xlabel("cell-level mean |r(HI, SOH)|", fontsize=5.6, labelpad=1.5)
        top = ", ".join(labels[o][:3])
        print(f"{ds}: top3 = {top} | mean of top10 = {np.nanmean(mean[o][:10]):.3f}")

    hs = [Patch(color=F2.CAT_COLOR[c], label=f"{F2.CAT_NAME[c]} ({(cats == c).sum()})") for c in F2.CAT]
    hs.append(plt.Line2D([], [], color="#9AA3AD", lw=0.8, label="min-max over 6 scenarios"))
    fig.legend(handles=hs, loc="upper center", ncol=5, frameon=False, fontsize=5.6,
               bbox_to_anchor=(0.5, 0.995), handlelength=1.2, columnspacing=1.4)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    fig.savefig(OUT.with_suffix(".pdf"))
    print("saved", OUT)


if __name__ == "__main__":
    main()
