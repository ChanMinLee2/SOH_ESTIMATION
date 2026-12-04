"""Figure 2 -- the flow from raw cycling data to the HIs of the four categories (fixed 2026-11-11, final
layout; headers "Categorical HI", "Cycles and HI values", "Correlations").

Every row is one category and reads from left to right:
  column 1  one full cycle of the example cell (V-t) with a schematic of the generic approach of the
            category drawn on the curve
              stat  time windows, the histogram of V in every window and its mean
              diff  equal-charge steps (Delta Q at constant current) and the Delta V they produce
              lfp   plateau detection on the CC parts and the length of every plateau
              morph distance between the aged cycle and the BOL cycle
            the box marks the example segment that feeds column 3; a note gives what the category
            usually extracts (APPROACH_TXT)
  column 2  one t axis shared by the cycles and the HI:
              left axis   t-V of every STEP_CURVE-th cycle of the cell (GREYS: dark and more opaque
                          at the aged end, light and almost transparent at BOL); the background
                          shades every other zone of the example cycle (zone_spans)
              right axis  best HI of the category (picked on the example scenario) on six segments
                          per cycle, segment k = 1 of each zone in both directions (SEGS6), every
                          STEP_SIX-th cycle; each point sits at the middle time of its segment, so
                          every segment draws a track that drifts with aging (moving median, dot =
                          aged end); cached in _cache/fig2_six_cache.pkl
  column 3  best and worst HI of the category standardized within the cell (z-score) vs SOH, linear
            fit and Pearson r of each; |r| in a box drawn like its line, legend at the lower left
Example: MIT b1c2, charge low zone, SOC [0.15, 0.35], q_ref = charge of the previous cycle (L = 1, no
noise) as in Section 2.2. Full cycle shown = cycle 1914 (SOH 0.90). BOL reference of morph = cycle 2.
Best and worst = highest and lowest cell-level mean |r(HI, SOH)| of the category in the example
scenario over all MIT cells (HI cache of the training config). Values on 2026-11-10:
  stat  v_mean_cw 0.94 / corr_qi 0.23        diff  dqdv_peak_v 0.95 / dvdq_flat_q 0.22
  lfp   plateau_v_mean 0.90 / inflect_q_frac 0.21   morph vt_dtw 0.97 / vq_frec 0.90
The HI values of columns 2 and 3 are recomputed on the clean segments of the cell and cached in
_cache/fig2_flow_cache.pkl; delete the file to recompute.
Candidates compared on 2026-11-10/11 (scratchpad f2_ideas.py, f2_merged23.py) and the former layouts
(round3_bak/, round4_bak/) are not kept here. panel_e is kept for Supplementary Fig. S1.
Run:  python docs/figures/fig2_hi_anatomy.py   (LFP_SOH_ESTIMATION env)
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize, LinearSegmentedColormap, to_rgb
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Polygon
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpecFromSubplotSpec
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT))
sys.path.insert(2, str(ROOT / "4_hi_analysis" / "tools"))
from data_directories import DATA_4_HI_ROOT  # noqa: E402
from _style import INK, SUBINK, SCEN_NAMES, TJU_COLOR, setup_rcparams  # noqa: E402
import fig2_datasets as f1  # noqa: E402
import hi_compute as H  # noqa: E402

setup_rcparams(6.0)
plt.rcParams.update({"axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.labelsize": 5.6,
                     "ytick.labelsize": 5.6, "axes.labelsize": 6.2, "legend.fontsize": 5.8})

OUT = HERE / "fig2_hi_anatomy"
MM = 1 / 25.4
CAT = ["stat", "diff", "lfp", "morph"]
CAT_COLOR = {"stat": "#3D6E8C", "diff": "#C48F2C", "lfp": "#B14A3C", "morph": "#6B4E8C"}
CAT_NAME = {"stat": "Statistical", "diff": "Differential", "lfp": "LFP-specific", "morph": "Morphological"}
SOH_NORM = Normalize(0.81, 1.0)
# grey cycles of column 2: dark and alpha 0.5 at the aged end, light and alpha 0.04 at BOL
# (the example cycle stays opaque)
GREYS = LinearSegmentedColormap.from_list("soh_grey", [(*to_rgb("#3C3C3C"), 0.5), (*to_rgb("#DCDCDC"), 0.04)])
CACHE = DATA_4_HI_ROOT.parent / "4_hi_analysis"
CFG = "qfref_n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA"
RUNS = {"MIT": "1031_0117", "HUST": "1031_0431", "TJU": "1031_0938"}
STAGES = {"MIT": ("b1c2", [100, 1462, 1914, 2158]), "HUST": ("5-3", [100, 825, 1549, 2002]),
          "TJU": ("CY45-05_1-#24", [50, 63, 201, 398])}
EX = dict(ds="MIT", scen="chg_lo", d="chg", a=0.15, b=0.35, ref=2, cyc=1914)
# protocol-dependent sketch positions of column 1 (MIT b1c2); other cells set them from their own cycle
TANGENT_T, MORPH_T, CC_I_MIN = (0.45, 3.5, 9.0), (30.0, 36.0, 40.0), 3.0
TAG = ""   # optional cell name in the legend
REF_COLOR = "#8C8C8C"
FLOW_CACHE = HERE / "_cache" / "fig2_flow_cache.pkl"
STEP_HI, STEP_CURVE = 2, 12
UNIT = {"stat_v_mean_cw": ("V", 1), "diff_dqdv_peak_v": ("V", 1), "lfp_plateau_v_mean": ("V", 1),
        "morph_vt_dtw": ("mV", 1e3)}


def unit_of(name):
    """(unit, scale) of an HI for axis labels; morph distances are shown in mV."""
    return UNIT.get(name, ("mV", 1e3) if name.startswith("morph_") else ("", 1))
W_MM, H_MM = 174.0, 176.0

_TS: dict = {}
_SOH: dict = {}


# ------------------------------------------------------------------ data --

def series(ds):
    if ds not in _TS:
        _TS[ds] = f1.load_series(ds, STAGES[ds][0])
        c = f1.load_cells(ds)[STAGES[ds][0]]
        _SOH[ds] = dict(zip(c.cycle.astype(int), c.soh))
    return _TS[ds]


def soh(ds, cyc):
    series(ds)
    return float(_SOH[ds][cyc])


def segment(ds, cyc, direction, a, b, absolute=False):
    """(t, V, |I|, SOC) of the points of one cycle whose SOC lies in [a, b]."""
    ts = series(ds)
    part = f1.split(f1.one_cycle(ts, cyc))[0 if direction == "chg" else 1]
    sign = 1 if direction == "chg" else -1
    prev = f1.one_cycle(ts, cyc - 1)
    ref = f1.split(prev)[0 if direction == "chg" else 1] if len(prev) else part
    qref = f1.q_curve(ref, sign)[0][-1]
    i = part.current_A.values * sign
    keep = i > 0.05
    t, v, ii = part.time_s.values[keep], part.voltage_V.values[keep].astype(float), i[keep]
    dt = np.clip(np.diff(t, prepend=t[0]), 0, None)
    dt[dt > 6 * np.median(dt[dt > 0])] = 0.0
    q = np.cumsum(ii * dt) / 3600
    s = q / qref if direction == "chg" else 1 - q / qref
    m = (s >= a) & (s <= b)
    return (t[m] if absolute else t[m] - t[m][0]), v[m], ii[m], s[m]


def window(ds, cyc, direction, a, b):
    t, v, i, s = segment(ds, cyc, direction, a, b)
    return H.W(v, i, t), (t, v, i, s)


def hi_cache(lfp=True):
    name = f"hi_features_{CFG}{'' if lfp else '_ncm'}.pkl"
    df = pd.read_pickle(CACHE / name)
    df = df[df.dataset.isin(["MIT", "HUST", "TJU"])].copy()
    first = df.sort_values("cycle").groupby(["dataset", "cell_id"]).capacity_Ah.transform("first")
    df["soh"] = df.capacity_Ah / first
    return df


def hi_names():
    f = glob.glob(str(ROOT / f"model_lib/results/p1v2_runs/{RUNS['MIT']}*/hi_scenario_interaction*.json"))[0]
    return list(json.load(open(f, encoding="utf-8"))["per_hi"].keys())


def interaction(ds):
    f = glob.glob(str(ROOT / f"model_lib/results/p1v2_runs/{RUNS[ds]}*/hi_scenario_interaction*.json"))[0]
    return json.load(open(f, encoding="utf-8"))["per_hi"]


def cell_level_abs_r(df, names):
    """Mean over cells of |r(HI, SOH)| within each cell, for every HI x scenario column."""
    cols = [f"{n}_{s}" for n in names for s in SCEN_NAMES]
    X = df[cols].astype(float)
    y = df["soh"].astype(float)
    g = df["cell_id"]
    ok = X.notna()
    cnt = ok.groupby(g).transform("sum")
    xm = X.groupby(g).transform("mean")
    ym = pd.DataFrame({c: y for c in cols}).where(ok)
    ymm = ym.groupby(g).transform("mean")
    xd, yd = X - xm, ym - ymm
    sxy = (xd * yd).groupby(g).sum()
    sxx = (xd ** 2).groupby(g).sum()
    syy = (yd ** 2).groupby(g).sum()
    r = sxy / np.sqrt(sxx * syy)
    n = cnt.groupby(g).first()
    r = r.where(n >= 10)
    return r.abs().mean().values.reshape(len(names), len(SCEN_NAMES))


def best_worst(absr):
    """Highest and lowest |r| HI of every category in the example scenario."""
    col = absr[EX["scen"]].dropna()
    out = {}
    for cat in CAT:
        c = col[[n.startswith(cat) for n in col.index]].sort_values()
        out[cat] = (c.index[-1], c.index[0])
    return out


def morph_curves(full):
    t, v, i, _ = full
    return H._seg_morph_curves(v, i, np.clip(np.diff(t, prepend=t[0]), 0, None))


def hi_value(name, w, full, ref):
    if not name.startswith("morph_"):
        return float(H._HI[name](w))
    key = name.split("_", 1)[1]
    k = {"vt": 0, "vq": 1, "ve": 2}[key[:2]]
    a, b = morph_curves(full)[k], ref[k]
    if a is None or b is None:
        return np.nan
    return H._dtw_distance(b, a) if key.endswith("dtw") else H._frechet_distance(b, a)


def flow_data(names):
    """HI values on the example segment of every STEP_HI-th cycle and the V-t curves of every STEP_CURVE-th."""
    if FLOW_CACHE.exists():
        d = pd.read_pickle(FLOW_CACHE)
        if set(names) <= set(d["hi"].columns):
            return d
    ds, dr, a, b = EX["ds"], EX["d"], EX["a"], EX["b"]
    ts = series(ds)
    ref = morph_curves(window(ds, EX["ref"], dr, a, b)[1])
    rows, curves = [], []
    for cyc in sorted(int(c) for c in ts.cycle.unique()):
        if (cyc % STEP_HI and cyc != EX["cyc"]) or cyc not in _SOH[ds]:
            continue
        try:
            w, full = window(ds, cyc, dr, a, b)
        except (IndexError, ValueError):
            continue
        if len(w.v) < 6:
            continue
        rec = {"cycle": cyc, "soh": soh(ds, cyc)}
        for n in names:
            try:
                rec[n] = hi_value(n, w, full, ref)
            except Exception:
                rec[n] = np.nan
        rows.append(rec)
        if cyc % STEP_CURVE == 0 or cyc in (EX["ref"], EX["cyc"]):
            curves.append((cyc, rec["soh"], full[0], full[1]))
    d = {"hi": pd.DataFrame(rows), "curves": curves}
    FLOW_CACHE.parent.mkdir(exist_ok=True)
    pd.to_pickle(d, FLOW_CACHE)
    return d


def full_cycle(ds, cyc):
    """t (min from cycle start), V and I of one cycle, cut 0.8 min after the end of discharge."""
    d = f1.one_cycle(series(ds), cyc)
    t0 = d.time_s.values[0]
    t = (d.time_s.values - t0) / 60
    i, v = d.current_A.values, d.voltage_V.values.astype(float)
    end = np.where(i < -0.5)[0][-1]
    keep = t <= t[end] + 0.8
    return t[keep], v[keep], i[keep], t0


# --------------------------------------------------------------- helpers --

def sty(ax, grid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(pad=1.0)
    if grid:
        ax.grid(color="#ECE9E1", lw=0.35, zorder=0)


def light(c, f=0.5):
    return tuple(1 - (1 - x) * f for x in to_rgb(c))


def ax_mm(fig, x, y, w, h):
    return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])


def short(n):
    return n.split("_", 1)[1]


def runs(mask, min_len):
    """(start, stop) index pairs of the True runs of a mask that are at least min_len long."""
    m = np.r_[False, mask, False].astype(int)
    e = np.flatnonzero(np.diff(m))
    return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a >= min_len]


WHITE_EDGE = [pe.withStroke(linewidth=1.8, foreground="white")]
# column 1 note: what each category reads from the segment and what it extracts (hi_compute.py)
APPROACH_TXT = {"stat": "V level, spread, shape, entropy\nand V–I, Q–I, V–t correlation",
                "diff": "dQ/dV peak, valley, width, area\nand dV/dQ moments, extrema",
                "lfp": "plateau voltage, length, onset,\nslope and V–Q inflection",
                "morph": "DTW and Fréchet distance to BOL\non V–t, V–Q and V–E curves"}


# --------------------------------------------- column 1: category approach --

def approach(ax, cat, cyc_data, bol_data, seg):
    """Full-cycle V-t with the generic approach of the category drawn on it."""
    col = CAT_COLOR[cat]
    t, v, i, _ = cyc_data
    act = np.abs(i) > 0.05
    if cat == "stat":
        t_end = t[act][-1]
        edges = np.linspace(0, t_end, 7)
        bins = np.arange(1.95, 3.71, 0.1)
        for k in range(6):
            if k % 2 == 0:
                ax.axvspan(edges[k], edges[k + 1], color=col, alpha=0.07, lw=0, zorder=0)
            m = (t >= edges[k]) & (t < edges[k + 1]) & act
            cnt, be = np.histogram(v[m], bins=bins)
            ln = 0.82 * (edges[1] - edges[0]) * cnt / cnt.max()
            ax.barh(0.5 * (be[1:] + be[:-1]), ln, left=edges[k] + 0.2, height=0.085, color=col, alpha=0.45,
                    lw=0, zorder=2)
            mu = v[m].mean()
            ax.plot([edges[k] + 0.2, edges[k + 1] - 0.2], [mu, mu], color=col, lw=1.3, zorder=5,
                    solid_capstyle="butt", path_effects=WHITE_EDGE)
        ax.text(edges[1] - 0.35, v[(t >= edges[0]) & (t < edges[1]) & act].mean() - 0.06, "μ", color=col,
                fontsize=6.4, ha="right", va="top", fontweight="bold", zorder=6)
    elif cat == "diff":
        dis = np.flatnonzero(i < -0.5)
        td0, td1 = t[dis[0]], t[dis[-1]]
        tk = np.linspace(td0 + 0.3, td1, 7)
        for k, (ta, tb) in enumerate(zip(tk[:-1], tk[1:])):
            va, vb = np.interp(ta, t, v), np.interp(tb, t, v)
            ax.add_patch(Polygon([(ta, va), (tb, va), (tb, vb)], closed=True, fc=light(col, 0.45), ec=col,
                                 lw=0.6, zorder=3))
        ta, tb = tk[-2], tk[-1]
        va, vb = np.interp(ta, t, v), np.interp(tb, t, v)
        ax.text(0.5 * (ta + tb), va + 0.05, "ΔQ", color=col, fontsize=5.6, ha="center", va="bottom",
                fontweight="bold")
        ax.text(tb + 0.4, 0.5 * (va + vb), "ΔV", color=col, fontsize=5.6, ha="left", va="center",
                fontweight="bold")
        for tc in TANGENT_T:
            m = (np.abs(t - tc) < (0.12 if tc < 1 else 1.0)) & (i > CC_I_MIN)
            sl, b0 = np.polyfit(t[m], v[m], 1)
            hw = 0.35 if tc < 1 else 2.6
            ax.plot([tc - hw, tc + hw], [b0 + sl * (tc - hw), b0 + sl * (tc + hw)], color=col, lw=1.0, zorder=5,
                    solid_capstyle="round", path_effects=WHITE_EDGE)
            ax.plot([tc], [b0 + sl * tc], marker="o", ms=2.2, color=col, mec="white", mew=0.4, zorder=6)
    elif cat == "lfp":
        # uniform 3 s grid, the logger has near-duplicate time stamps
        tu, ku = np.unique(t, return_index=True)
        tg = np.arange(tu[0], tu[-1], 0.05)
        vg, ag = np.interp(tg, tu, v[ku]), np.abs(np.interp(tg, tu, i[ku]))
        slope = np.abs(np.gradient(savgol_filter(vg, 41, 2), tg))
        cc = (ag > 0.5) & (np.abs(ag - pd.Series(ag).rolling(15, center=True, min_periods=1).median().values) < 0.05)
        flat = cc & (slope < 0.025)
        for k0, k1 in runs(flat, 20):
            if tg[k1 - 1] - tg[k0] < 3.0:
                continue
            ta, tb = tg[k0], tg[k1 - 1]
            vm = vg[k0:k1].mean()
            ax.axvspan(ta, tb, color=col, alpha=0.13, lw=0, zorder=0)
            ax.plot([ta, tb], [vm, vm], color=col, lw=0.8, ls=(0, (2.5, 1.2)), zorder=4)
            y = vm - 0.32
            ax.annotate("", xy=(ta, y), xytext=(tb, y),
                        arrowprops=dict(arrowstyle="<->", lw=0.8, color=col, shrinkA=0, shrinkB=0), zorder=6)
            ax.text(0.5 * (ta + tb), y - 0.04, f"{tb - ta:.0f} min", color=col, fontsize=5.4, ha="center",
                    va="top", fontweight="bold")
    else:
        tb_, vb_ = bol_data[0], bol_data[1]
        grid = np.linspace(0, min(t[-1], tb_[-1]), 400)
        va, vr = np.interp(grid, t, v), np.interp(grid, tb_, vb_)
        ax.fill_between(grid, va, vr, color=col, alpha=0.22, lw=0, zorder=1)
        ax.plot(tb_, vb_, color=REF_COLOR, lw=0.9, ls=(0, (2.5, 1.2)), zorder=3)
        for tc in MORPH_T:
            a_, r_ = np.interp(tc, t, v), np.interp(tc, tb_, vb_)
            ax.annotate("", xy=(tc, a_), xytext=(tc, r_),
                        arrowprops=dict(arrowstyle="<->", lw=0.8, color=col, shrinkA=0.5, shrinkB=0.5), zorder=6)
    ax.plot(t, v, color=INK, lw=0.85, zorder=4)
    ts0, ts1, vs0, vs1 = seg
    ax.add_patch(Rectangle((ts0, vs0 - 0.07), ts1 - ts0, vs1 - vs0 + 0.14, fill=False, ec=INK, lw=0.8, zorder=7))
    ax.text(0.45, 0.04, APPROACH_TXT[cat], transform=ax.transAxes, ha="center", va="bottom",
            fontsize=6.0, color=col, fontstyle="italic", linespacing=1.15, zorder=8,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(-0.5, t[-1] + 0.3)
    ax.set_ylim(1.9, 3.75)
    ax.set_xlabel("t (min)", labelpad=1.0)
    ax.set_ylabel("V (V)", labelpad=1.0)
    sty(ax)


# ------------------------------------------- column 2: cycles and best HI --

_FULL: dict = {}
HI_BAND = (0.06, 0.62)   # vertical span of the morph HI data in the panel (axes fraction)
SIX_CACHE = HERE / "_cache" / "fig2_six_cache.pkl"
STEP_SIX = 6
# segment k = 1 of every zone, SOC [0.15, 0.35], [0.475, 0.675], [0.80, 1.00], both directions
_A = {"lo": 0.15, "mid": 0.475, "hi": 0.80}
SEGS6 = [(f"{d}_{z}", _A[z], _A[z] + 0.20) for d in ("chg", "dis")
         for z in (("lo", "mid", "hi") if d == "chg" else ("hi", "mid", "lo"))]


def full(cyc):
    if cyc not in _FULL:
        _FULL[cyc] = full_cycle(EX["ds"], cyc)
    return _FULL[cyc]


def six_seg_hi(names):
    """Best HIs on the first-but-one segment of every zone (six per cycle) of every STEP_SIX-th cycle,
    placed at the middle time of the segment within its cycle."""
    if SIX_CACHE.exists():
        d = pd.read_pickle(SIX_CACHE)
        if all(n in d for n in names):
            return d
    ds = EX["ds"]
    ts = series(ds)
    refs = {sc: morph_curves(window(ds, EX["ref"], sc[:3], a, b)[1]) for sc, a, b in SEGS6}
    rows = []
    for cyc in sorted(int(c) for c in ts.cycle.unique()):
        if (cyc % STEP_SIX and cyc != EX["cyc"]) or cyc not in _SOH[ds]:
            continue
        t0 = f1.one_cycle(ts, cyc).time_s.values[0]
        for sc, a, b in SEGS6:
            try:
                t, _, _, _ = segment(ds, cyc, sc[:3], a, b, absolute=True)
                w, fl = window(ds, cyc, sc[:3], a, b)
            except (IndexError, ValueError):
                continue
            if len(w.v) < 6:
                continue
            rec = {"cycle": cyc, "soh": soh(ds, cyc), "scen": sc, "t_mid": (0.5 * (t[0] + t[-1]) - t0) / 60}
            for n in names:
                try:
                    rec[n] = hi_value(n, w, fl, refs[sc])
                except Exception:
                    rec[n] = np.nan
            rows.append(rec)
    d = pd.DataFrame(rows)
    SIX_CACHE.parent.mkdir(exist_ok=True)
    d.to_pickle(SIX_CACHE)
    return d


ZONE_EDGES = (0.0, 0.325, 0.65, 1.0)   # zone starts lo, mid, hi and the end of the hi zone


def zone_spans():
    """(t_start, t_end) in min of the six zones on the example cycle, in time order
    chg lo, mid, hi, dis hi, mid, lo; SOC of the cycle as in segment()."""
    t0 = full(EX["cyc"])[3]
    out = []
    for d in ("chg", "dis"):
        t, _, _, s = segment(EX["ds"], EX["cyc"], d, -1.0, 2.0, absolute=True)
        tm = (t - t0) / 60
        # first time at which the SOC passes each edge (discharge runs from high to low SOC)
        at = [tm[np.argmax(s >= e)] if d == "chg" else tm[np.argmax(s <= e)] for e in ZONE_EDGES]
        if d == "chg":
            at[0], at[-1] = tm[0], at[-1] if (s >= 1.0).any() else tm[-1]
            out += list(zip(at[:-1], at[1:]))
        else:
            at[-1], at[0] = tm[0], at[0] if (s <= 0.0).any() else tm[-1]
            out += list(zip(at[::-1][:-1], at[::-1][1:]))
    return out


def cycles_hi(fig, ax, cat, name, flow, seg, six):
    """t-V cycles of the cell on the bottom/left axes; the best HI of six segments per cycle at the
    segment middle time on the same t axis, with its own right axis."""
    col = CAT_COLOR[cat]
    for k, (ta, tb) in enumerate(zone_spans()):
        if k % 2 == 0:   # every other zone shaded, only to tell neighbouring zones apart
            ax.axvspan(ta, tb, color=col, alpha=0.07, lw=0, zorder=0)
    for cyc, s, _, _ in sorted(flow["curves"], key=lambda c: -c[1]):
        if cyc == EX["cyc"]:
            continue
        t, v = full(cyc)[:2]
        gap = np.flatnonzero(np.diff(t) > 2.0) + 1   # logging gaps (e.g. cycle 12) are not joined
        ax.plot(np.insert(t, gap, np.nan), np.insert(v, gap, np.nan), color=GREYS(SOH_NORM(s)), lw=0.35,
                zorder=2)
    t, v = full(EX["cyc"])[:2]
    ax.plot(t, v, color=INK, lw=0.8, zorder=3)
    ts0, ts1, vs0, vs1 = seg
    ax.add_patch(Rectangle((ts0, vs0 - 0.07), ts1 - ts0, vs1 - vs0 + 0.14, fill=False, ec=INK, lw=0.8, zorder=7))
    t_end = max(full(c[0])[0][-1] for c in flow["curves"])
    ax.set_xlim(-0.5, 50.0 if t_end <= 51.0 else t_end + 0.3)
    ax.set_ylim(1.95, 3.7)
    ax.set_yticks([2.0, 2.5, 3.0, 3.5])
    ax.set_xlabel("t (min)", labelpad=1.0)
    ax.set_ylabel("V (V)", labelpad=1.0)
    sty(ax, grid=False)

    unit, k = unit_of(name)
    d = six[np.isfinite(six[name].astype(float))].copy()
    d["y"] = d[name].astype(float) * k
    axh = fig.add_axes(ax.get_position(), frameon=False, sharex=ax)
    axh.patch.set_visible(False)
    lo, hi = np.percentile(d["y"], [0.5, 99.5])
    f0, f1_ = HI_BAND if cat == "morph" else (0.04, 0.96)
    span = (hi - lo) / (f1_ - f0)
    axh.set_ylim(lo - f0 * span, lo - f0 * span + span)
    axh.yaxis.tick_right()
    axh.yaxis.set_label_position("right")
    axh.yaxis.set_major_locator(plt.MaxNLocator(5))
    axh.tick_params(axis="y", colors=col, pad=1.0, labelsize=5.2)
    axh.tick_params(axis="x", bottom=False, labelbottom=False)
    for s_ in ("left", "bottom", "top"):
        axh.spines[s_].set_visible(False)
    axh.spines["right"].set_visible(True)
    axh.spines["right"].set_color(col)
    axh.set_ylabel(f"{short(name)} ({unit})" if unit else short(name), color=col, labelpad=1.5)
    for _, g in d.groupby("scen"):
        g = g.sort_values("cycle")
        x, yy = g.t_mid.values, g["y"].values
        axh.scatter(x, yy, s=1.3, color=light(col, 0.55), lw=0, rasterized=True, zorder=5)
        tx = pd.Series(x).rolling(9, center=True, min_periods=3).median().values
        ty = pd.Series(yy).rolling(9, center=True, min_periods=3).median().values
        axh.plot(tx, ty, color=col, lw=1.4, zorder=6, path_effects=WHITE_EDGE)
        ok = np.isfinite(tx)
        axh.plot([tx[ok][-1]], [ty[ok][-1]], marker="o", ms=2.2, color=col, mec="white", mew=0.3, zorder=7)
        e = g[g.cycle == EX["cyc"]]
        if len(e):
            axh.plot(e.t_mid, e["y"], ls="", marker="o", ms=3.6, mfc="none", mec=INK, mew=0.9, zorder=8)


# ------------------------------------------------- column 3: best vs worst --

def contrast(ax, cat, names, flow):
    col = CAT_COLOR[cat]
    d = flow["hi"].sort_values("cycle")
    hs, ls, fits = [], [], []
    for k, n in enumerate(names):
        x, y = d.soh.values[::2], d[n].values[::2].astype(float)
        ok = np.isfinite(y)
        x, y = x[ok], y[ok]
        z = (y - y.mean()) / (y.std() + 1e-12)
        r = float(np.corrcoef(x, z)[0, 1])
        p = np.polyfit(x, z, 1)
        xx = np.array([x.max(), x.min()])
        lc = col if k == 0 else light(col, 0.6)
        ln, = ax.plot(xx, np.polyval(p, xx), color=lc, lw=1.6 if k == 0 else 1.4, ls="-" if k == 0 else (0, (3, 1.2)),
                      zorder=5, path_effects=WHITE_EDGE)
        hs.append(ln)
        ls.append(f"{short(n)}  r = {r:+.2f}" if np.isfinite(r) else f"{short(n)}  r = –")
        fits.append((p, r, lc, "-" if k == 0 else "--"))
    # |r| of each fit in a box drawn like its line: above-left of the upper line and below-right of the
    # lower line at mid SOH, the sides that both rising lines leave free
    xm = 0.5 * (1.0 + d.soh.min())
    ym = [np.polyval(p, xm) for p, *_ in fits]
    for k, (p, r, lc, lsty) in enumerate(fits):
        up = ym[k] >= max(ym)
        ax.annotate(f"|r| = {abs(r):.2f}" if np.isfinite(r) else "|r| = –", xy=(xm, ym[k]),
                    xytext=(-1.5, 3.5) if up else (1.5, -3.5), textcoords="offset points",
                    ha="right" if up else "left",
                    va="bottom" if up else "top", fontsize=5.0, color=lc, zorder=9,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=lc, lw=0.7, ls=lsty))
    ax.set_xlim(1.005, d.soh.min() - 0.005)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.05))
    ax.set_ylim(-2.7, 2.7)
    ax.yaxis.set_major_locator(plt.MultipleLocator(1))
    ax.axhline(0, color=SUBINK, lw=0.4, zorder=1)
    ax.set_xlabel("SOH", labelpad=1.0)
    ax.set_ylabel("z-score", labelpad=1.0)
    lg = ax.legend(hs, ls, loc="lower left", fontsize=5.3, frameon=True, framealpha=0.85, edgecolor="none",
                   handlelength=1.6, handletextpad=0.4, borderaxespad=0.2, borderpad=0.25, labelspacing=0.2)
    lg.set_zorder(8)
    for txt, c in zip(lg.get_texts(), (col, light(col, 0.6))):
        txt.set_color(c)
    sty(ax)


# --------------------------------------------------------------- panel e --

def panel_e(fig, gs_e, names, rmat, dbar, sig):
    sub = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_e, width_ratios=[3.1, 0.13, 1.15], wspace=0.03)
    ax, axc, axb = (fig.add_subplot(sub[0, k]) for k in range(3))
    cats = [n.split("_")[0] for n in names]
    n = len(names)
    cm = LinearSegmentedColormap.from_list("r", ["#FFFFFF", "#E9E4F0", "#9DB4C7", "#3D6E8C", "#1B3347"])
    im = ax.imshow(rmat, cmap=cm, vmin=0, vmax=0.9, aspect="auto", interpolation="nearest")
    for k in (6, 12):
        ax.axvline(k - 0.5, color="white", lw=1.6)
        ax.axvline(k - 0.5, color=SUBINK, lw=0.3)
    edges = [0] + [i for i in range(1, n) if cats[i] != cats[i - 1]] + [n]
    for e in edges[1:-1]:
        for a_ in (ax, axb):
            a_.axhline(e - 0.5, color=INK, lw=0.45)
    ax.set_yticks(range(n))
    ax.set_yticklabels([x.split("_", 1)[1] for x in names], fontsize=4)
    ax.tick_params(axis="y", length=0, pad=0.8)
    ax.set_xticks(range(18))
    ax.set_xticklabels([s.replace("_", " ") for s in SCEN_NAMES] * 3, rotation=90, fontsize=4.3)
    ax.tick_params(axis="x", length=0, pad=0.8)
    for k, ds in enumerate(("MIT", "HUST", "TJU")):
        ax.text(6 * k + 2.5, -1.2, f"{ds} ({'NCM' if ds == 'TJU' else 'LFP'})", ha="center", va="bottom",
                fontsize=5.8, fontweight="bold", color=INK)
    # row max marker per dataset
    for k in range(3):
        blk = rmat[:, 6 * k:6 * k + 6]
        jj = np.nanargmax(np.where(np.isfinite(blk), blk, -1), axis=1)
        ax.scatter(6 * k + jj, np.arange(n), s=0.9, color="#F2C14E", lw=0, zorder=5)
    for s in ax.spines.values():
        s.set_visible(False)

    # category strip
    axc.set_xlim(0, 1)
    axc.set_ylim(n - 0.5, -0.5)
    for a0, a1 in zip(edges[:-1], edges[1:]):
        c = cats[a0]
        axc.add_patch(Rectangle((0, a0 - 0.5), 1, a1 - a0, color=CAT_COLOR[c], lw=0))
        axc.text(0.5, 0.5 * (a0 + a1) - 0.5, f"{CAT_NAME[c]} ({a1 - a0})", rotation=90, ha="center",
                 va="center", fontsize=5.2, color="white", fontweight="bold")
    axc.axis("off")

    # d_bar bars
    axb.set_ylim(n - 0.5, -0.5)
    dcol = {"MIT": "#182E45", "HUST": "#5B7C93", "TJU": TJU_COLOR}
    hgt = 0.27
    for k, ds in enumerate(("MIT", "HUST", "TJU")):
        y = np.arange(n) + (k - 1) * hgt
        axb.barh(y, dbar[:, k], height=hgt, color=dcol[ds], lw=0, alpha=0.85, label=ds)
        m = sig[:, k]
        axb.scatter(dbar[m, k] + 0.025, y[m], s=0.7, color=dcol[ds], lw=0, marker="o")
    axb.axvline(0.2, color="#B3261E", lw=0.5, ls="--")
    axb.text(0.205, -1.1, r"$\tau_{eff}$=0.2", fontsize=4.8, color="#B3261E", va="bottom")
    axb.set_xlim(0, 0.75)
    axb.set_yticks([])
    axb.set_xlabel(r"Scenario spread $\bar D$", fontsize=5.5, labelpad=1)
    axb.tick_params(axis="x", labelsize=4.8, length=1.2, pad=0.6)
    for s in ("top", "right", "left"):
        axb.spines[s].set_visible(False)
    hs, ls = axb.get_legend_handles_labels()
    hs.append(plt.Line2D([], [], marker="o", ls="", ms=1.6, color=SUBINK))
    ls.append("specific")
    axb.legend(hs, ls, loc="lower right", frameon=False, fontsize=4.8, handlelength=0.9, borderaxespad=0.1,
               labelspacing=0.15, handletextpad=0.3)

    pe_ = ax.get_position()
    cax = fig.add_axes([pe_.x0 + 0.02, 0.03, 0.15, 0.007])
    cb = plt.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=4.6, length=1.2, pad=0.6)
    cb.outline.set_linewidth(0.3)
    cb.set_label("cell-level mean |r(HI, SOH)|", fontsize=5.1, labelpad=1)
    fig.text(pe_.x0 + 0.02, 0.05, "● best scenario of the HI in each dataset", fontsize=5.1,
             color="#B08A1E", va="center")
    return ax, axc


# ------------------------------------------------------------------ main --

# layout in mm: row tab, column 1 (full cycle), column 2 (cycles + best HI), column 3 (best vs worst)
X_TAB, X1, X2, X3 = 1.0, 14.0, 66.0, 141.0
W1, W2, W3 = 42.0, 56.0, 31.0
Y0, ROW, AXH = 13.0, 37.0, 28.0


def main():
    lfp_df = hi_cache(True)
    names = hi_names()
    mit = lfp_df[lfp_df.dataset == EX["ds"]]
    absr = pd.DataFrame(cell_level_abs_r(mit, names), index=names, columns=SCEN_NAMES)
    pick = best_worst(absr)
    ds = EX["ds"]
    series(ds)
    flow = flow_data([n for cat in CAT for n in pick[cat]])
    six = six_seg_hi([pick[cat][0] for cat in CAT])
    cyc_data = full_cycle(ds, EX["cyc"])
    bol_data = full_cycle(ds, EX["ref"])
    st, sv, _, _ = segment(ds, EX["cyc"], EX["d"], EX["a"], EX["b"], absolute=True)
    seg = ((st[0] - cyc_data[3]) / 60, (st[-1] - cyc_data[3]) / 60, sv.min(), sv.max())

    fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
    for r, cat in enumerate(CAT):
        y = Y0 + r * ROW
        col = CAT_COLOR[cat]
        top, hgt = y - 6.0, AXH + 13.2
        fig.patches.append(FancyBboxPatch((7.0 / W_MM, 1 - (top + hgt) / H_MM), 166.0 / W_MM, hgt / H_MM,
                                          boxstyle="round,pad=0,rounding_size=0.006", transform=fig.transFigure,
                                          fc=light(col, 0.07), ec="none", zorder=-5))
        fig.patches.append(Rectangle((X_TAB / W_MM, 1 - (top + hgt) / H_MM), 4.6 / W_MM, hgt / H_MM,
                                     transform=fig.transFigure, color=col, lw=0))
        fig.text((X_TAB + 2.3) / W_MM, 1 - (top + hgt / 2) / H_MM, f"({'abcd'[r]}) {CAT_NAME[cat]}",
                 rotation=90, ha="center", va="center", fontsize=6.6, fontweight="bold", color="white")
        approach(ax_mm(fig, X1, y, W1, AXH), cat, cyc_data, bol_data, seg)
        best, worst = pick[cat]
        cycles_hi(fig, ax_mm(fig, X2, y, W2, AXH), cat, best, flow, seg, six)
        contrast(ax_mm(fig, X3, y, W3, AXH), cat, [best, worst], flow)

    # column headers with flow arrows
    hy = 1 - 3.2 / H_MM
    heads = ((X1, X1 + W1, "Categorical HI"),
             (X2, X2 + W2 + 8.0, "Cycles and HI values"),
             (X3, X3 + W3, "Correlations"))
    for k, (x0, x1, txt) in enumerate(heads):
        fig.text(0.5 * (x0 + x1) / W_MM + 0.012, hy, txt, ha="center", va="center", fontsize=7.0,
                 fontweight="bold", color=INK)
        fig.text(x0 / W_MM, hy, str(k + 1), ha="left", va="center", fontsize=6.4, fontweight="bold",
                 color="white", bbox=dict(boxstyle="circle,pad=0.18", fc=INK, ec="none"))
        fig.lines.append(Line2D([x0 / W_MM, x1 / W_MM], [hy - 2.6 / H_MM] * 2, transform=fig.transFigure,
                                color=INK, lw=0.5))
        if k < 2:
            fig.patches.append(FancyArrowPatch(((x1 + 1.0) / W_MM, hy - 2.6 / H_MM),
                                               ((heads[k + 1][0] - 1.5) / W_MM, hy - 2.6 / H_MM),
                                               transform=fig.transFigure, arrowstyle="-|>", mutation_scale=6,
                                               lw=0.6, color=INK))

    # one shared legend
    ly = Y0 + 4 * ROW - 1.0
    cax = ax_mm(fig, X1 + 10.0, ly + 1.4, 24.0, 1.6)
    cb = fig.colorbar(ScalarMappable(SOH_NORM, GREYS), cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=5.0, length=1.2, pad=0.6)
    cb.outline.set_linewidth(0.3)
    cb.set_ticks([0.85, 0.90, 0.95, 1.00])
    fig.text((X1 + 9.0) / W_MM, 1 - (ly + 2.2) / H_MM, "cycle V–t\nby SOH", ha="right", va="center",
             fontsize=5.4, linespacing=1.0)
    hs = [Line2D([], [], color=INK, lw=0.9), Line2D([], [], color=REF_COLOR, lw=0.9, ls=(0, (2.5, 1.2))),
          Rectangle((0, 0), 1, 1, fill=False, ec=INK, lw=0.8),
          Line2D([], [], color=SUBINK, lw=1.4, marker="o", ms=2.0, mew=0, markevery=[-1]),
          Line2D([], [], ls="", marker="o", ms=3.8, mfc="none", mec=INK, mew=0.9),
          Line2D([], [], color=SUBINK, lw=1.6), Line2D([], [], color=light(SUBINK, 0.6), lw=1.4, ls=(0, (3, 1.2)))]
    ls = [f"{TAG}cycle {EX['cyc']} (SOH {soh(ds, EX['cyc']):.2f})", f"cycle {EX['ref']} (BOL)",
          f"example segment: {'charge' if EX['d'] == 'chg' else 'discharge'}, SOC {EX['a']:.2f}–{EX['b']:.2f}",
          "best HI, 6 segments per cycle (dot = aged end)",
          f"HI of cycle {EX['cyc']}", "best HI, linear fit", "worst HI, linear fit"]
    fig.legend(hs, ls, loc="center left", bbox_to_anchor=((X1 + 38.0) / W_MM, 1 - (ly + 3.6) / H_MM),
               ncol=3, frameon=False, handlelength=2.0, columnspacing=1.2, handletextpad=0.5, fontsize=5.8,
               labelspacing=0.45)

    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    fig.savefig(OUT.with_suffix(".pdf"))
    print("saved", OUT)
    for cat in CAT:
        b, w = pick[cat]
        print(f"  {cat}: best {b} {absr.loc[b, EX['scen']]:.2f} | worst {w} {absr.loc[w, EX['scen']]:.2f}")


if __name__ == "__main__":
    main()
