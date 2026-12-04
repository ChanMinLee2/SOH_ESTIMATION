"""
docs/figures/fig4_kernel_merged.py — Figure 4: synergy grouping and kernel fusion, structure and effect.

2026-11-04: merges the schematic new_fig_3.png (former Figure 4) with the quantitative content of
fig7_synergy.py (former Figure 7). Data: _cache/fig7_synergy_cache.json made by fig7_synergy_cache.py
(132 synergy groups of size >= 2 from MIT 1031_0117 / HUST 1031_0431 / TJU 1031_0938).
All |r| values are on test-cell segments except the growth scores (train partial r from the synergy json)
and the train |r| in panel (f).

(a) schematic of stages 2-4 as two rows (linear, nonlinear) of three steps, with links to the quantitative panels
(b) best member -> linear fit -> kernel HI ladder (half violins, paired lines, medians); the header gives
    K > B and K > L over the kept groups (2026-11-11; before: K > B over all groups incl. the 5 filtered out)
(c) traced example: MIT chg_hi group g8; redrawn 2026-11-09 as SOH scatter of best member, linear fit and
    kernel HI plus member |r| with rank among the 63 raw HIs (_cache/fig4_example_cache.npz)
2026-11-09: the former (b) scatter of kernel |r| against best member |r| is dropped because the ladder (b)
already holds the same B and K values.

2026-11-20 (PAPER_MODIFY #92): panel titles removed (letters only), notation of (a) matched to the text
(survivors/attached without symbols, eq:synergy with HI_j and P_G, eq:kernel with x_G and X_lm, eq:ridge).

Run: python docs/figures/fig4_kernel_merged.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
CACHE = HERE / "_cache" / "fig7_synergy_cache.json"
SCHEMATIC = HERE / "new_fig_3.png"
OUT = HERE / "fig4_kernel_merged"

W_MM = 174.0
A_X0, A_Y0, A_BW, A_HDR = 3.0, 6.0, 56.0, 6.5       # schematic (a): corner, width of one step block, row header
A_STEPS = ((7.0, 31.0), (31.0, 55.0), (55.0, 80.0))  # y extent of steps 1-3 in the drawing coordinates
A_PAD = 3.0                                          # vertical padding per row, sets (a) to 60 % of the former height
A_RH = A_HDR + A_PAD + max(b - a for a, b in A_STEPS)  # height of one row (linear / nonlinear)
A_H = 2 * A_RH + 2.0
VS = 1.2                                             # height scale of the bottom panels (b) and (c)
DY = A_Y0 + A_H + 3.5 - 89.0                         # downward shift of the bottom row against the former layout
H_MM = 150.0 + DY + 46.0 * (VS - 1)
DATASETS = ["MIT", "HUST", "TJU"]
DS_LABEL = {"MIT": "MIT (LFP)", "HUST": "HUST (LFP)", "TJU": "TJU (NCM)"}
DS_COLOR = {"MIT": "#2b6cb0", "HUST": "#2a9d8f", "TJU": "#c8553d"}
DS_MARKER = {"MIT": "o", "HUST": "s", "TJU": "^"}
SCENS = ["chg_lo", "chg_mid", "chg_hi", "dis_hi", "dis_mid", "dis_lo"]
# level colors follow the schematic: light blue survivors, orange dashed linear fit, dark blue kernel HI
C_BEST, C_LIN, C_KER = "#8ec5e6", "#e08a2c", "#164f86"
CAT_COLORS = {"stat": "#4c72b0", "diff": "#dd8452", "lfp": "#55a868", "morph": "#8172b3"}
EXAMPLE = ("MIT", "kernel_chg_hi_g8")
EX_CACHE = HERE / "_cache" / "fig4_example_cache.npz"   # made by fig4_example_cache.py
SEL_THR = 0.9

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7, "legend.fontsize": 6.4, "axes.linewidth": 0.55,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def ax_mm(fig, x0, y0, w, h):
    """Axes from a top-left corner and size in mm."""
    return fig.add_axes([x0 / W_MM, 1 - (y0 + h) / H_MM, w / W_MM, h / H_MM])


def best(r):
    return max(abs(v) for v in r["member_r_test"])


def lin(r):
    return abs(r["linear_r_test"])


def ker(r):
    return abs(r["kernel_r_test"])


def title(ax, tag, text, x=0.0, y=1.0, **kw):
    ax.text(x, y, f"({tag})", transform=ax.transAxes, fontsize=8.5, fontweight="bold",
            va="bottom", ha="left", **kw)
    ax.text(x + 0.075 * kw.pop("scale", 1.0), y, text, transform=ax.transAxes, fontsize=7.6,
            va="bottom", ha="left", **kw)


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e9e9e9", lw=0.4, zorder=0)


def badge(ax, x, y, text, fc="#164f86"):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=7.1, color="white", fontweight="bold",
            ha="center", va="center", zorder=10,
            bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.35", fc=fc, ec="white", lw=0.6))


# ---------------------------------------------------------------------------------------------
def panel_schematic(fig):
    """Vector schematic of stages 2-4 in one scenario (replaces the raster new_fig_3.png).

    The steps are drawn in the coordinates of the former two-column layout (linear x 0-56, nonlinear x 56-112,
    steps at the y extents of A_STEPS, 1 unit = 1 mm). Each step gets its own axes, so the two columns are laid
    out as two rows of three steps that span the full width at the original scale.
    """
    W_A = 3 * A_BW
    frame = ax_mm(fig, A_X0, A_Y0, W_A, A_H)
    frame.set_xlim(0, W_A)
    frame.set_ylim(A_H, 0)
    frame.set_axis_off()
    frame.text(0.0, -1.2, "(a)", fontsize=8.5, fontweight="bold", va="bottom")
    frame.add_patch(FancyBboxPatch((0.4, 0.4), W_A - 0.8, A_H - 0.8, boxstyle="round,pad=0,rounding_size=1.5",
                                   fc="none", ec="#9a9a9a", lw=0.6))
    for c, (t, col) in enumerate((("Synergy grouping (linear)", C_LIN), ("Kernel fusion (nonlinear)", C_KER))):
        yr = 1.0 + c * A_RH
        frame.add_patch(FancyBboxPatch((1.8, yr + 0.8), W_A - 3.6, 4.6, boxstyle="round,pad=0,rounding_size=1.0",
                                       fc=col, ec="none", alpha=0.9))
        frame.text(W_A / 2, yr + 3.1, t, ha="center", va="center", fontsize=7.0, color="white", fontweight="bold")
        for k in (1, 2):
            frame.plot([k * A_BW] * 2, [yr + A_HDR + 1.0, yr + A_RH - 0.5], color="#d0d0d0", lw=0.5)

    def place(x, y):
        """Block (row c, step k) of a drawing coordinate and its mm offset against the figure corner."""
        c = int(x >= 56.0)
        k = 0 if y < A_STEPS[1][0] else 1 if y < A_STEPS[2][0] else 2
        return c, k, A_X0 + k * A_BW - 56.0 * c, A_Y0 + 1.0 + c * A_RH + A_HDR + A_PAD / 2 - A_STEPS[k][0]

    B = {}
    for c in (0, 1):
        for k, (y0, y1) in enumerate(A_STEPS):
            _, _, dx, dy = place(56.0 * c, y0)
            b = ax_mm(fig, dx + 56.0 * c, dy + y0, A_BW, y1 - y0)
            b.set_xlim(56.0 * c, 56.0 * (c + 1))
            b.set_ylim(y1, y0)
            b.set_axis_off()
            B[c, k] = b

    def sub(x, y, w, h):
        _, _, dx, dy = place(x, y)
        return ax_mm(fig, dx + x, dy + y, w, h)
    rng = np.random.default_rng(3)

    def step(x, y, n, t):
        ax.text(x, y, f"{n}", fontsize=6.6, fontweight="bold", va="top",
                bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec="#555555", lw=0.5))
        ax.text(x + 3.4, y + 0.1, t, fontsize=6.4, va="top")

    # ---- L1: linking of highly correlated HIs (text term "link", PAPER_MODIFY #137) ---------------
    ax = B[(0, 0)]
    step(3.0, 9.0, 1, "Link highly correlated HIs")
    n = 6
    C = np.abs(rng.uniform(-0.6, 0.6, (n, n)))
    C = (C + C.T) / 2
    for i, j in ((0, 2), (3, 4)):
        C[i, j] = C[j, i] = 0.95
    np.fill_diagonal(C, 1.0)
    m = sub(5.0, 16.5, 13.0, 13.0)
    m.imshow(C, cmap="Reds", vmin=0, vmax=1.15)
    for i, j in ((0, 2), (2, 0), (3, 4), (4, 3)):
        m.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc="none", ec="black", lw=0.7))
    m.set_xticks([]); m.set_yticks([])
    for sp in m.spines.values():
        sp.set_linewidth(0.4)
    ax.text(11.5, 15.8, "HI–HI", ha="center", va="bottom", fontsize=5.8)
    rs = np.array([0.42, 0.18, 0.31, 0.12, 0.27, 0.08])
    v = sub(20.0, 16.5, 2.4, 13.0)
    v.imshow(rs[:, None], cmap="Blues", vmin=0, vmax=0.5, aspect="auto")
    v.set_xticks([]); v.set_yticks([])
    for sp in v.spines.values():
        sp.set_linewidth(0.4)
    ax.text(21.6, 15.8, "SOH", ha="center", va="bottom", fontsize=5.8)
    ax.annotate("", xy=(29.5, 23.0), xytext=(23.6, 23.0),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#444444", mutation_scale=6))
    sv = [0, 1, 3, 5]
    for k, i in enumerate(sv):
        y = 14.5 + k * 3.2
        ax.add_patch(plt.Rectangle((31.0, y), 2.6, 2.6, fc=plt.cm.Blues(rs[i] / 0.5 * 0.8 + 0.1), ec="#164f86",
                                   lw=0.6))
        ax.text(34.3, y + 1.3, f"HI$_{i + 1}$", fontsize=5.9, va="center")
    for k, (i, host) in enumerate(((2, 0), (4, 3))):
        y = 15.5 + k * 6.0
        ax.add_patch(plt.Rectangle((44.0, y), 2.6, 2.6, fc="white", ec="#164f86", lw=0.6, ls=(0, (1.5, 1))))
        ax.text(47.2, y + 1.3, f"HI$_{i + 1}$", fontsize=5.9, va="center")
        ax.annotate("", xy=(38.6, 14.5 + sv.index(host) * 3.2 + 1.3), xytext=(43.7, y + 1.3),
                    arrowprops=dict(arrowstyle="-|>", lw=0.45, color="#777777", mutation_scale=4,
                                    connectionstyle="arc3,rad=0.25"))
    ax.text(29.5, 29.2, "survivors", fontsize=5.7, va="center")
    ax.text(43.6, 29.2, "attached", fontsize=5.7, va="center")

    # ---- L2: group growth --------------------------------------------------------------------------
    ax = B[(0, 1)]
    step(3.0, 33.0, 2, r"Grow groups by partial correlation with SOH")
    ax.text(4.0, 37.2, r"survivors by $|\rho|$ with SOH", fontsize=5.4, va="center", color="#555555")
    order = [0, 1, 3, 5]
    for k, i in enumerate(order):
        y = 40.2 + k * 3.4
        ax.add_patch(plt.Rectangle((6.0, y), 2.6, 2.6, fc=plt.cm.Blues(rs[i] / 0.5 * 0.8 + 0.1), ec="#164f86",
                                   lw=0.6))
        ax.text(9.3, y + 1.3, f"HI$_{i + 1}$", fontsize=5.9, va="center")
    ax.annotate("", xy=(6.0, 53.5), xytext=(6.0, 41.0),
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color="#9a9a9a", mutation_scale=5))
    ax.text(5.0, 47.0, "rank", fontsize=5.3, rotation=90, ha="center", va="center", color="#777777")
    for gy, mem, lab in ((38.0, [0, 3, 5], "Group 1"), (45.0, [1], "Group 2")):
        ax.add_patch(FancyBboxPatch((25.0, gy), 21.0, 6.0, boxstyle="round,pad=0,rounding_size=1.0", fc="#fbf3ea",
                                    ec=C_LIN, lw=0.6))
        ax.text(46.6, gy + 3.0, lab, fontsize=5.7, va="center", ha="left", color=C_LIN, rotation=0)
        for k, i in enumerate(mem):
            ax.add_patch(plt.Rectangle((26.5 + k * 4.4, gy + 1.7), 2.6, 2.6, fc=plt.cm.Blues(rs[i] / 0.5 * 0.8 + 0.1),
                                       ec="#164f86", lw=0.6))
        for k in range(len(mem), 4):
            ax.add_patch(plt.Rectangle((26.5 + k * 4.4, gy + 1.7), 2.6, 2.6, fc="none", ec="#bdbdbd", lw=0.5,
                                       ls=(0, (1.2, 1))))
    for i_from, gy, ls in ((0, 38.0, "-"), (3, 38.0, "--"), (5, 38.0, "--"), (1, 45.0, "-")):
        y = 40.2 + order.index(i_from) * 3.4 + 1.3
        ax.annotate("", xy=(24.8, gy + 3.0), xytext=(13.5, y),
                    arrowprops=dict(arrowstyle="-|>", lw=0.5, color="#444444", ls=ls, mutation_scale=5))
    ax.text(16.0, 54.6, r"$\mathrm{HI}_{j^\ast} = \arg\max_{\mathrm{HI}_j \in \mathcal{P}_G} |\rho(\mathrm{HI}_j, \mathrm{SOH} \mid G)|$", fontsize=5.6, va="center")

    # ---- L3: partial correlation example --------------------------------------------------------
    ax = B[(0, 2)]
    step(3.0, 57.0, 3, "Credit the information a candidate adds")
    yv = rng.uniform(0.75, 1.0, 400)
    x1 = 0.35 * (yv - 0.875) / 0.07 + rng.normal(0, 1.0, 400)
    x2 = (yv - 0.875) / 0.07 - 0.9 * x1 + rng.normal(0, 0.8, 400)
    rx = x2 - np.polyval(np.polyfit(x1, x2, 1), x1)
    ry = yv - np.polyval(np.polyfit(x1, yv, 1), x1)
    for k, (xa, ya, lab, xl, yl) in enumerate((
            (x1, yv, f"seed: r = {np.corrcoef(x1, yv)[0, 1]:.2f}", r"HI$_1$", "SOH"),
            (rx, ry, f"partial r = {np.corrcoef(rx, ry)[0, 1]:.2f}", r"HI$_2 \mid$ HI$_1$", r"SOH $\mid$ HI$_1$"))):
        s = sub(6.5 + k * 29.0, 62.9, 17.0, 13.0)   # centred in the step block below its title
        s.scatter(xa, ya, s=0.6, color="#5b8fc7", alpha=0.5, lw=0)
        s.plot(np.sort(xa), np.polyval(np.polyfit(xa, ya, 1), np.sort(xa)), color=C_LIN, lw=0.8)
        s.set_xticks([]); s.set_yticks([])
        s.set_xlabel(xl, fontsize=5.6, labelpad=0.5)
        s.set_ylabel(yl, fontsize=5.6, labelpad=0.5)
        s.set_title(lab, fontsize=5.7, pad=1.5)
        for sp in s.spines.values():
            sp.set_linewidth(0.4)
    ax.annotate("", xy=(31.3, 69.4), xytext=(24.4, 69.4),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#444444", mutation_scale=6))
    ax.text(27.8, 68.0, "+ HI$_2$", fontsize=5.6, ha="center", va="bottom")

    # ---- R1: keep groups of two or more ---------------------------------------------------------
    ax = B[(1, 0)]
    step(58.4, 9.0, 1, r"Fuse groups with $|G| \geq 2$ only")
    for k, nm in enumerate((3, 2, 4)):
        gx = 61.0 + k * 10.0
        ax.add_patch(FancyBboxPatch((gx, 15.0), 8.4, 8.4, boxstyle="round,pad=0,rounding_size=1.0", fc="#eef4fa",
                                    ec=C_KER, lw=0.6))
        for q in range(nm):
            ax.add_patch(plt.Rectangle((gx + 1.0 + (q % 2) * 3.4, 16.0 + (q // 2) * 3.4), 2.6, 2.6,
                                       fc=plt.cm.Blues(0.35 + 0.12 * q), ec="#164f86", lw=0.5))
    ax.text(75.4, 25.2, "kernel candidates", fontsize=5.9, ha="center", va="top", color=C_KER)
    ax.add_patch(FancyBboxPatch((95.5, 15.0), 8.4, 8.4, boxstyle="round,pad=0,rounding_size=1.0", fc="#f3f3f3",
                                ec="#9a9a9a", lw=0.6, ls=(0, (1.5, 1))))
    ax.add_patch(plt.Rectangle((96.5, 16.0), 2.6, 2.6, fc=plt.cm.Blues(0.35), ec="#164f86", lw=0.5))
    ax.text(99.7, 25.2, "singleton:\nraw HI only", fontsize=5.6, ha="center", va="top", color="#777777",
            linespacing=1.0)

    # ---- R2: RBF on landmarks -------------------------------------------------------------------
    ax = B[(1, 1)]
    step(58.4, 33.0, 2, r"RBF map to $N_\mathrm{lm}$ landmarks (Nyström)")
    e = sub(60.5, 38.5, 20.0, 13.0)
    pts = rng.normal(0, 1, (500, 2)) * [1.0, 0.7]
    lm = pts[rng.choice(500, 26, replace=False)]
    new = np.array([0.35, 0.15])
    e.scatter(pts[:, 0], pts[:, 1], s=0.6, color="#b5b5b5", lw=0)
    e.scatter(lm[:, 0], lm[:, 1], s=5, marker="D", color=C_KER, lw=0)
    near = np.argsort(((lm - new) ** 2).sum(1))[:3]
    for k in near:
        e.plot([new[0], lm[k, 0]], [new[1], lm[k, 1]], color=C_LIN, lw=0.6)
    e.scatter(*new, s=24, marker="*", color=C_LIN, edgecolor="black", lw=0.3, zorder=5)
    e.set_xticks([]); e.set_yticks([])
    e.set_xlabel("member HI space of $G$", fontsize=5.6, labelpad=0.5)
    for sp in e.spines.values():
        sp.set_linewidth(0.4)
    hs = [Line2D([0], [0], marker="o", ls="", ms=1.8, color="#b5b5b5", label="training"),
          Line2D([0], [0], marker="D", ls="", ms=2.4, color=C_KER, label="landmark"),
          Line2D([0], [0], marker="*", ls="", ms=4.5, color=C_LIN, mec="black", mew=0.3, label="new segment")]
    ax.legend(handles=hs, loc="upper left", bbox_to_anchor=((82.0 - 56.0) / A_BW, 1 - (38.0 - 31.0) / 24.0), frameon=False, fontsize=5.6,
              handletextpad=0.2, labelspacing=0.25, borderaxespad=0)
    ax.text(82.4, 48.2, r"$\phi(\mathbf{x}_G) = K(\mathbf{x}_G, X_\mathrm{lm})$", fontsize=5.6, va="center")
    ax.text(82.4, 51.3, r"$\qquad\quad \times K(X_\mathrm{lm}, X_\mathrm{lm})^{-1/2}$", fontsize=5.6, va="center")

    # ---- R3: ridge to SOH -----------------------------------------------------------------------
    ax = B[(1, 2)]
    step(58.4, 57.0, 3, "Ridge regression to SOH")
    b = sub(61.0, 62.0, 18.0, 13.0)
    k_ = np.arange(14)
    phi = np.exp(-0.5 * ((k_ - 5.5) / 2.2) ** 2) * rng.uniform(0.5, 1.0, 14)
    w = rng.normal(0, 1, 14)
    b.bar(k_, phi * w, color=np.where(w > 0, C_KER, C_LIN), width=0.75)
    b.axhline(0, color="#555555", lw=0.4)
    b.set_xticks([]); b.set_yticks([])
    b.set_xlabel(r"landmark $k$", fontsize=5.6, labelpad=0.5)
    b.set_ylabel(r"$w_k \phi_k$", fontsize=5.6, labelpad=0.5)
    for sp in b.spines.values():
        sp.set_linewidth(0.4)
    ax.annotate("", xy=(87.5, 68.5), xytext=(80.5, 68.5),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#444444", mutation_scale=6))
    ax.text(84.0, 67.6, r"$\Sigma$", fontsize=6.6, ha="center", va="bottom")
    ax.add_patch(FancyBboxPatch((88.0, 65.6), 13.0, 5.8, boxstyle="round,pad=0,rounding_size=1.2", fc=C_KER, ec="none"))
    ax.text(94.5, 68.5, r"$h_\mathrm{ker}(\mathbf{x}_G)$", fontsize=6.2, color="white", ha="center", va="center")
    ax.text(95.0, 75.5, r"$h_\mathrm{ker}(\mathbf{x}_G) = \mathbf{w}^{\ast\top}\phi(\mathbf{x}_G)$",
            fontsize=5.8, ha="center", va="center")
    ax.text(94.5, 62.4, r"kept if partial $r \geq 0.10$", fontsize=5.5, ha="center", va="center", color="#555555")

    # 2026-11-10: the "-> (b)" / "-> (c)" link badges were removed
    return frame, A_H

def half_violin(ax, data, pos, color, side=-1, width=0.42):
    kde_y = np.linspace(0, 1, 200)
    data = np.asarray(data)
    bw = 1.06 * data.std() * len(data) ** (-1 / 5) + 1e-3
    dens = np.exp(-0.5 * ((kde_y[:, None] - data[None, :]) / bw) ** 2).sum(1)
    dens = dens / dens.max() * width
    ax.fill_betweenx(kde_y, pos, pos + side * dens, color=color, alpha=0.55, lw=0, zorder=2)
    ax.plot(pos + side * dens, kde_y, color=color, lw=0.5, zorder=2)


def panel_ladder(fig, rows):
    ax = ax_mm(fig, 13.0, 99.0 + DY, 74.0, 38.0 * VS)
    kept = [r for r in rows if r["status"] == "kept"]
    gap = 3.7
    for di, ds in enumerate(DATASETS):
        rs = [r for r in kept if r["dataset"] == ds]
        vals = np.array([[best(r), lin(r), ker(r)] for r in rs])
        xs = di * gap + np.arange(3) * 1.05
        for v in vals:
            ax.plot(xs, v, color=DS_COLOR[ds], lw=0.25, alpha=0.28, zorder=1)
        for k, c in enumerate((C_BEST, C_LIN, C_KER)):
            half_violin(ax, vals[:, k], xs[k] - 0.05, c, side=-1, width=0.45)
            ax.scatter(np.full(len(vals), xs[k] + 0.09) + np.random.default_rng(k + di).uniform(-0.05, 0.05,
                       len(vals)), vals[:, k], s=1.6, color=c, edgecolor="none", zorder=3, alpha=0.9)
        med = np.median(vals, axis=0)
        ax.plot(xs, med, color="black", lw=0.8, zorder=4)
        ax.scatter(xs, med, marker="D", s=13, color=[C_BEST, C_LIN, C_KER], edgecolor="black", lw=0.5,
                   zorder=5)
        for k in range(3):
            ax.text(xs[k] + 0.17, med[k], f"{med[k]:.2f}", fontsize=5.6, va="center", zorder=6,
                    color="#222222")
        n_up = int((vals[:, 2] > vals[:, 1]).sum())
        n_ub = int((vals[:, 2] > vals[:, 0]).sum())   # 2026-11-11: both counts over the kept groups
        ax.text(xs[1], 1.03, f"K > B  {n_ub}/{len(vals)}\nK > L  {n_up}/{len(vals)}", ha="center", va="bottom",
                fontsize=6.1, color=C_KER, fontweight="bold", linespacing=1.15)
        ax.text(xs[1], -0.108, DS_LABEL[ds], ha="center", va="top", fontsize=6.9, color=DS_COLOR[ds],
                fontweight="bold", transform=ax.get_xaxis_transform())
    ax.set_xticks([di * gap + k * 1.05 for di in range(3) for k in range(3)])
    ax.set_xticklabels(["B", "L", "K"] * 3, fontsize=6.4)
    ax.set_xlim(-0.75, 2 * gap + 2.6)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("|r| with SOH on test cells")
    tidy(ax)
    ax.grid(axis="x", visible=False)
    ax.text(-0.13, 1.142, "(b)", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom")






def _cat(name):
    return name.split("_")[0]


def panel_example(fig, rows):
    """Traced kernel HI (2026-11-09 redraw): SOH against the best member, the linear fit and the kernel HI
    on the test cells (top), and the |r| of every member with its rank among the 63 raw HIs (bottom)."""
    ex = next(r for r in rows if (r["dataset"], r["kernel"]) == EXAMPLE)
    d = np.load(EX_CACHE)
    y0 = 88.0 + DY + 8.5
    xs = -5.0                                    # 2026-11-10: whole panel 5 mm closer to (b) and drawn larger
    fig.text((97.0 + xs) / W_MM, 1 - (y0 - 4.6) / H_MM, "(c)", fontsize=8.5, fontweight="bold", va="bottom")
    soh = d["soh"] * 100
    kb = int(np.argmax([abs(v) for v in ex["member_r_test"]]))
    series = ((d["members"][:, kb], "Best member", abs(ex["member_r_test"][kb]), C_BEST),
              (d["linear"], "Linear fit", lin(ex), C_LIN), (d["kernel"], "Kernel HI", ker(ex), C_KER))
    rng = np.random.default_rng(0)
    pick = rng.choice(len(soh), size=min(5000, len(soh)), replace=False)
    for k, (x, lab, r, c) in enumerate(series):
        ax = ax_mm(fig, 107.0 + xs + 24.5 * k, y0 + 3.5, 19.5, 21.5)
        z = (x - x.mean()) / x.std()
        sgn = np.sign(np.corrcoef(z, soh)[0, 1])
        ax.scatter(sgn * z[pick], soh[pick], s=0.6, color=c, alpha=0.25, edgecolor="none", rasterized=True)
        # least-squares trend of SOH on the standardized HI over all test segments
        xz = sgn * z
        p = np.polyfit(xz, soh, 1)
        xx = np.clip(np.percentile(xz, [1, 99]), -3, 3)
        ax.plot(xx, np.polyval(p, xx), color=c if k else "#3b7fae", lw=1.3, zorder=5,
                path_effects=[pe.withStroke(linewidth=2.3, foreground="white")])
        ax.set_xlim(-3, 3)
        ax.set_ylim(76, 103)
        ax.set_xticks([])
        # own x label per panel (2026-11-11): what is standardized in this panel
        xl = (str(d["member_names"][kb]), "linear fit of members", "kernel HI")[k]
        ax.set_xlabel(xl, fontsize=5.9, labelpad=1.5, color="#444444",
                      family="monospace" if k == 0 else None)
        ax.tick_params(axis="y", labelsize=5.8)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("SOH (%)", fontsize=6.4, labelpad=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0.5, 1.04, f"{lab}\n|r| = {r:.2f}", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=6.0, color=c if k else "#3b7fae", fontweight="bold", linespacing=1.0)
        if k:
            ax.annotate("", xy=(-0.05, 0.5), xytext=(-0.30, 0.5), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#8a8a8a", mutation_scale=5))
    # member list: |r| bar on the test cells and rank among the raw HIs on the training cells
    bx = ax_mm(fig, 130.0 + xs, y0 + 33.5, 29.0, 16.5)
    n = len(ex["members"])
    vals = [abs(v) for v in ex["member_r_test"]] + [lin(ex), ker(ex)]
    cols = [C_BEST] * n + [C_LIN, C_KER]
    labs = list(d["member_names"]) + [f"Linear fit of {n} members", "Kernel HI"]
    ypos = np.arange(len(vals))[::-1]
    bx.barh(ypos, vals, color=cols, height=0.68)
    for k, v in enumerate(vals):
        bx.text(v + 0.02, ypos[k], f"{v:.2f}", va="center", fontsize=5.5)
    for k in range(n):
        bx.text(1.04, ypos[k], f"#{int(d['member_rank'][k])}", va="center", fontsize=5.6,
                transform=bx.get_yaxis_transform(), color="#555555")
    bx.text(1.04, len(vals) - 0.35, f"rank /{int(d['n_raw'])}", va="bottom", fontsize=5.3,
            transform=bx.get_yaxis_transform(), color="#555555")
    med = float(np.median(d["r_all_train"]))
    bx.axvline(med, color="#9a9a9a", lw=0.6, ls=":")
    bx.text(med, len(vals) - 0.35, "median of\nall raw HIs", fontsize=5.0, color="#777777", ha="center",
            va="bottom", linespacing=0.95)
    bx.set_yticks(ypos)
    bx.set_yticklabels(labs, fontsize=5.6)
    for t, k in zip(bx.get_yticklabels(), range(len(vals))):
        if k < n:
            t.set_family("monospace")
    bx.set_xlim(0, 1)
    bx.set_ylim(-0.6, len(vals) - 0.4)
    bx.set_xlabel("|r| with SOH on test cells", fontsize=6.2, labelpad=1)
    bx.tick_params(axis="x", labelsize=5.8)
    bx.tick_params(axis="y", length=0)
    bx.spines[["top", "right"]].set_visible(False)


def legend_block(fig):
    h2 = [plt.Rectangle((0, 0), 1, 1, fc=c, label=l) for c, l in
          ((C_BEST, "B  best single member"), (C_LIN, "L  least-squares fit of members"), (C_KER, "K  kernel HI"))]
    fig.legend(handles=h2, loc="upper left", bbox_to_anchor=(10.0 / W_MM, 1 - (99.0 + 38.0 * VS + 7.5 + DY) / H_MM), ncol=3,
               frameon=False, handlelength=0.9, handletextpad=0.35, labelspacing=0.3, fontsize=6.3,
               title_fontsize=5.6, alignment="left")


def main():
    rows = json.loads(CACHE.read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    ax_a, h_a = panel_schematic(fig)
    panel_ladder(fig, rows)
    panel_example(fig, rows)
    legend_block(fig)
    fig.add_artist(Line2D([4 / W_MM, 170 / W_MM], [1 - (89.0 + DY) / H_MM] * 2, color="#bdbdbd", lw=0.5, ls=(0, (3, 2))))
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    fig.savefig(OUT.with_suffix(".pdf"))
    print("saved", OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
