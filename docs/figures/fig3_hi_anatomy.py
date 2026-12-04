"""Figure 2, two-column version (2026-11-19) -- fig2_hi_anatomy.py without column 3 ("Correlations").

The body text no longer refers to the best-versus-worst correlation panel, so this version keeps only
  column 1  "Categorical HI"        one full cycle with the features each category is designed to extract
  column 2  "Cycles and HI values"  the best HI on the second segment of each of the six scenarios
The freed width goes to both columns. All data, picks and caches come from fig2_hi_anatomy.py unchanged
(_cache/fig2_flow_cache.pkl, _cache/fig2_six_cache.pkl), so the two versions show identical values.
Run:  python docs/figures/fig3_hi_anatomy.py   (LFP_SOH_ESTIMATION env)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig2_hi_anatomy as F  # noqa: E402

OUT = HERE / "fig3_hi_anatomy"
# two columns over the same 174 mm width; column 2 keeps about 12 mm for its right HI axis
X1, W1 = 14.0, 58.0
X2, W2 = 84.0, 76.0


ARROW_ALPHA = 0.35


AGING_GREY = "#9A9A9A"


def aging_header(ax):
    """One grey arrow above the panel: aging shortens the cycle, so every track moves to the left."""
    ax.annotate("", xy=(0.40, 1.045), xytext=(0.98, 1.045), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=AGING_GREY, lw=0.8, mutation_scale=6,
                                shrinkA=0, shrinkB=0), annotation_clip=False)
    ax.text(0.39, 1.045, "aging", transform=ax.transAxes, ha="right", va="center", fontsize=5.6,
            color=AGING_GREY, style="italic", clip_on=False)


def aging_arrows(axh, cat, name, six):
    """(not used) Faint arrow per scenario from the BOL end to the aged end of its moving-median track."""
    col = F.CAT_COLOR[cat]
    _, k = F.unit_of(name)
    d = six[np.isfinite(six[name].astype(float))]
    for _, g in d.groupby("scen"):
        g = g.sort_values("cycle")
        tx = pd.Series(g.t_mid.values).rolling(9, center=True, min_periods=3).median().values
        ty = pd.Series(g[name].astype(float).values * k).rolling(9, center=True, min_periods=3).median().values
        ok = np.isfinite(tx) & np.isfinite(ty)
        if ok.sum() < 2:
            continue
        x0, y0, x1, y1 = tx[ok][0], ty[ok][0], tx[ok][-1], ty[ok][-1]
        lo, hi = axh.get_ylim()
        pad = 0.03 * (hi - lo)
        y0, y1 = np.clip([y0, y1], lo + pad, hi - pad)   # tracks that leave the axis keep their arrow inside
        axh.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                      color=col, alpha=ARROW_ALPHA, shrinkA=2, shrinkB=4,
                                      connectionstyle="arc3,rad=0.12", zorder=4, clip_on=True))


def main():
    lfp_df = F.hi_cache(True)
    names = F.hi_names()
    mit = lfp_df[lfp_df.dataset == F.EX["ds"]]
    absr = pd.DataFrame(F.cell_level_abs_r(mit, names), index=names, columns=F.SCEN_NAMES)
    pick = F.best_worst(absr)
    ds = F.EX["ds"]
    F.series(ds)
    flow = F.flow_data([n for cat in F.CAT for n in pick[cat]])   # same call as the 3-column version (cache)
    six = F.six_seg_hi([pick[cat][0] for cat in F.CAT])
    cyc_data = F.full_cycle(ds, F.EX["cyc"])
    bol_data = F.full_cycle(ds, F.EX["ref"])
    st, sv, _, _ = F.segment(ds, F.EX["cyc"], F.EX["d"], F.EX["a"], F.EX["b"], absolute=True)
    seg = ((st[0] - cyc_data[3]) / 60, (st[-1] - cyc_data[3]) / 60, sv.min(), sv.max())

    # no column headers (2026-12-01): drop the top strip that held them
    TOP_CUT = 6.0
    BOTTOM_CUT = 7.0   # empty strip below the legend
    F.H_MM -= TOP_CUT + BOTTOM_CUT
    F.Y0 -= TOP_CUT
    W_MM, H_MM, Y0, ROW, AXH, X_TAB = F.W_MM, F.H_MM, F.Y0, F.ROW, F.AXH, F.X_TAB
    fig = plt.figure(figsize=(W_MM * F.MM, H_MM * F.MM))
    for r, cat in enumerate(F.CAT):
        y = Y0 + r * ROW
        col = F.CAT_COLOR[cat]
        top, hgt = y - 6.0, AXH + 13.2
        fig.patches.append(FancyBboxPatch((7.0 / W_MM, 1 - (top + hgt) / H_MM), 166.0 / W_MM, hgt / H_MM,
                                          boxstyle="round,pad=0,rounding_size=0.006", transform=fig.transFigure,
                                          fc=F.light(col, 0.07), ec="none", zorder=-5))
        fig.patches.append(Rectangle((X_TAB / W_MM, 1 - (top + hgt) / H_MM), 4.6 / W_MM, hgt / H_MM,
                                     transform=fig.transFigure, color=col, lw=0))
        fig.text((X_TAB + 2.3) / W_MM, 1 - (top + hgt / 2) / H_MM, f"({'abcd'[r]})",
                 rotation=90, ha="center", va="center", fontsize=6.6, fontweight="bold", color="white")
        F.approach(F.ax_mm(fig, X1, y, W1, AXH), cat, cyc_data, bol_data, seg)
        F.cycles_hi(fig, F.ax_mm(fig, X2, y, W2, AXH), cat, pick[cat][0], flow, seg, six)
        aging_header(fig.axes[-1])   # fig.axes[-1] = right HI axis of cycles_hi (same box as the V axis)

    # one shared legend without the two linear-fit entries of column 3
    ly = Y0 + 4 * ROW - 1.0
    cax = F.ax_mm(fig, X1 + 10.0, ly + 1.4, 24.0, 1.6)
    cb = fig.colorbar(ScalarMappable(F.SOH_NORM, F.GREYS), cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=5.0, length=1.2, pad=0.6)
    cb.outline.set_linewidth(0.3)
    cb.set_ticks([0.85, 0.90, 0.95, 1.00])
    fig.text((X1 + 9.0) / W_MM, 1 - (ly + 2.2) / H_MM, "cycle V–t\nby SOH", ha="right", va="center",
             fontsize=5.4, linespacing=1.0)
    hs = [Line2D([], [], color=F.INK, lw=0.9), Line2D([], [], color=F.REF_COLOR, lw=0.9, ls=(0, (2.5, 1.2))),
          Rectangle((0, 0), 1, 1, fill=False, ec=F.INK, lw=0.8),
          Line2D([], [], color=F.SUBINK, lw=1.4, marker="o", ms=2.0, mew=0, markevery=[-1]),
          Line2D([], [], ls="", marker="o", ms=3.8, mfc="none", mec=F.INK, mew=0.9)]
    ex = F.EX
    ls = [f"cycle {ex['cyc']} (SOH {F.soh(ds, ex['cyc']):.2f})", f"cycle {ex['ref']} (BOL)",
          f"example segment: {'charge' if ex['d'] == 'chg' else 'discharge'}, SOC {ex['a']:.2f}–{ex['b']:.2f}",
          "best HI, 6 segments per cycle (dot = aged end)", f"HI of cycle {ex['cyc']}"]
    fig.legend(hs, ls, loc="center left", bbox_to_anchor=((X1 + 38.0) / W_MM, 1 - (ly + 3.6) / H_MM),
               ncol=3, frameon=False, handlelength=2.0, columnspacing=1.2, handletextpad=0.5, fontsize=5.8,
               labelspacing=0.45)

    fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT)
    for cat in F.CAT:
        print(f"  {cat}: best {pick[cat][0]} {absr.loc[pick[cat][0], ex['scen']]:.2f}")


if __name__ == "__main__":
    main()
