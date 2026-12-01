"""Figure 6 (draft, 2026-11-10) — segment width w_seg against accuracy, HI use and measurement time.

Per-dataset models from run_ds_tune_sweep.py (stage n2: lambda_L0 chosen per dataset by val RMSE,
w_seg = 0.05 ... 0.35, N = ceil(0.35 / w_seg) segments per zone, ckpt rule tiebreak).

(a) Test RMSE against w_seg, one line per dataset.
(b) Scenario-specific raw HIs (solid, stage-1 dependence test) and raw HIs kept by the gates per
    scenario (dashed, mean over the six scenarios), both out of 63.
(c) Charge (solid) and discharge (dashed) RMSE relative to the best width of that dataset and direction
    against the time needed to record one segment of that direction. Grey band: within REL_TOL of the
    best (visual aid only, the selection criterion is not fixed yet). Stars mark w_seg = 0.20.

Sweep runs that do not exist yet are replaced by DUMMY values (hollow markers, watermark), so the
layout can be checked before training ends. The measurement time is real: it is computed from the
clean cycle data (charge CC+CV and discharge step, capacity fraction of the step as in q_frac_ref)
and cached in _cache/fig6_seg_time.json (delete the file to recompute).

Run:  PYTHONPATH=model_lib python docs/figures/fig7_width_tradeoff.py
"""

from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT))
from data_directories import DATA_4_HI_ROOT  # noqa: E402
from _style import INK, SUBINK, FAINT, GRID, DATASET_COLOR, setup_rcparams  # noqa: E402
import run_ds_tune_sweep as sw  # noqa: E402

setup_rcparams(6.4)

DATASETS = ("MIT", "HUST", "TJU")
WIDTHS = sw.N2_GRID
REF = sw.N2_BASE
W_ZONE = 0.35
ZONES = {"lo": (0.0, W_ZONE), "mid": (0.5 - W_ZONE / 2, 0.5 + W_ZONE / 2), "hi": (1.0 - W_ZONE, 1.0)}
REL_TOL = 0.05                     # criterion of panel (c), fixed before the sweep results
TIME_CACHE = HERE / "_cache" / "fig6_seg_time.json"
N_CELLS, CYCLES = 12, (100, 300, 500)   # cells and cycles sampled for the measurement time


# ------------------------------------------------------------ measurement time ----

def _step_time(t, i, sign):
    """Cumulative time and capacity fraction of one charge (sign=+1) or discharge (sign=-1) step."""
    m = sign * i > 0.02
    if m.sum() < 20:
        return None
    t, i = t[m], np.abs(i[m])
    dt = np.diff(t, prepend=t[0])
    dt[dt > 10 * np.median(dt[1:])] = 0.0          # rest gaps and file breaks do not count
    q = np.cumsum(i * dt)
    return np.cumsum(dt), q / q[-1]


def _seg_minutes(tc, qf, w):
    n = math.ceil(W_ZONE / w - 1e-9)
    out = []
    for a, b in ZONES.values():
        starts = np.linspace(a, b - w, n) if n > 1 else [a]
        for s in starts:
            out.append((np.interp(s + w, qf, tc) - np.interp(s, qf, tc)) / 60)
    return out


def measurement_time() -> dict:
    if TIME_CACHE.exists():
        return json.loads(TIME_CACHE.read_text(encoding="utf-8"))
    res = {}
    for ds in DATASETS:
        files = sorted((DATA_4_HI_ROOT / "clean" / ds).glob("*.csv"))
        files = files[:: max(1, len(files) // N_CELLS)][:N_CELLS]
        acc = {d: {f"{w:.2f}": [] for w in WIDTHS} for d in ("chg", "dis")}
        for f in files:
            df = pd.read_csv(f, usecols=["cycle", "time_s", "current_A"])
            for cyc in CYCLES:
                c = df[df.cycle == cyc].sort_values("time_s")
                if len(c) < 50:
                    continue
                t, i = c.time_s.values, c.current_A.values
                for d, sign in (("chg", 1), ("dis", -1)):
                    st = _step_time(t, i, sign)
                    if st is None:
                        continue
                    for w in WIDTHS:
                        acc[d][f"{w:.2f}"] += _seg_minutes(*st, w)
        res[ds] = {d: {k: float(np.median(v)) for k, v in acc[d].items()} for d in acc}
        print(ds, {d: {k: round(v, 1) for k, v in res[ds][d].items()} for d in res[ds]})
    TIME_CACHE.parent.mkdir(exist_ok=True)
    TIME_CACHE.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


# ------------------------------------------------------------------ sweep runs ----

def _lambda(ds: str) -> float:
    try:
        return sw.best_l0(ds)
    except AssertionError:
        return sw.BASE_L0


def _load_run(d: Path) -> dict:
    met = json.loads((d / "metrics" / "metrics.json").read_text(encoding="utf-8"))["test"]["hard"]
    inter = json.loads(Path(glob.glob(str(d / "hi_scenario_interaction_*.json"))[0]).read_text(encoding="utf-8"))
    eff = json.loads((d / "gates" / "regression_effective_HIs.json").read_text(encoding="utf-8"))
    raw = [len(eff[f"seg_{k}_names"]) for k in range(6)]
    p = pd.read_csv(d / "predictions" / "test_predictions_hard.csv", usecols=["seg_name", "soh_true", "soh_pred"])
    e = (p.soh_pred - p.soh_true).values * 100
    chg = p.seg_name.str.startswith("chg").values
    return {"rmse": met["capacity"]["rmse"] * 100, "chg": float(np.sqrt(np.mean(e[chg] ** 2))),
            "dis": float(np.sqrt(np.mean(e[~chg] ** 2))), "spec": inter["n_significant"],
            "sel": float(np.mean(raw)), "dummy": False}


# Dummy shape: anchored at the legacy per-dataset main runs (1031) at w_seg = 0.20.
_ANCHOR = {"MIT": 1.78, "HUST": 2.17, "TJU": 1.56}
_DECAY = {"MIT": 0.9, "HUST": 0.7, "TJU": 0.5}


def _dummy(ds: str, w: float) -> dict:
    g = lambda x, up=0.25: 1 + _DECAY[ds] * np.exp(-(x - 0.05) / 0.06) + up * max(0.0, x - 0.27)
    return {"rmse": _ANCHOR[ds] * g(w) / g(REF),
            "chg": 0.95 * _ANCHOR[ds] * g(w, 0.0) / g(REF, 0.0),
            "dis": 1.05 * _ANCHOR[ds] * g(w, 2.0) / g(REF, 2.0),
            "spec": 63 * (1 - np.exp(-w / 0.09)) * {"MIT": 0.95, "HUST": 0.9, "TJU": 0.8}[ds],
            "sel": 8 + 26 * np.exp(-(w - 0.05) / 0.07) * {"MIT": 1.0, "HUST": 0.9, "TJU": 0.5}[ds],
            "dummy": True}


def collect() -> dict:
    R = {}
    for ds in DATASETS:
        lam = _lambda(ds)
        R[ds] = {}
        for w in WIDTHS:
            d = sw._run_dir(sw._cfg(ds, lam, w))
            ok = d is not None and (d / "metrics" / "metrics.json").exists()
            R[ds][w] = _load_run(d) if ok else _dummy(ds, w)
    return R


# --------------------------------------------------------------------- panels ----

def label(ax, s):
    ax.text(-0.17, 1.04, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")


def _line(ax, x, y, dummy, color, ls="-", marker="o"):
    ax.plot(x, y, color=color, ls=ls, lw=1.0, zorder=2)
    for xi, yi, dm in zip(x, y, dummy):
        ax.plot(xi, yi, marker=marker, ms=3.2, color=color, mfc="white" if dm else color, mew=0.8, zorder=3)


def panel_a(ax, R):
    x = np.array(WIDTHS) * 100
    for ds in DATASETS:
        _line(ax, x, [R[ds][w]["rmse"] for w in WIDTHS], [R[ds][w]["dummy"] for w in WIDTHS], DATASET_COLOR[ds])
    ax.axvline(REF * 100, color=FAINT, lw=0.6, ls=":")
    ax.set_xticks(x)
    ax.set_xlabel(r"Segment width $w_\mathrm{seg}$ (%)")
    ax.set_ylabel("RMSE (%)")
    ax.grid(True, axis="y", color=GRID, lw=0.35)
    ax.legend(handles=[Line2D([], [], color=DATASET_COLOR[d], marker="o", ms=3, lw=1, label=d) for d in DATASETS],
              frameon=False, loc="upper right", fontsize=6)
    label(ax, "(a)")


def panel_b(ax, R):
    x = np.array(WIDTHS) * 100
    for ds in DATASETS:
        dm = [R[ds][w]["dummy"] for w in WIDTHS]
        _line(ax, x, [R[ds][w]["spec"] for w in WIDTHS], dm, DATASET_COLOR[ds])
        _line(ax, x, [R[ds][w]["sel"] for w in WIDTHS], dm, DATASET_COLOR[ds], ls="--", marker="s")
    ax.axvline(REF * 100, color=FAINT, lw=0.6, ls=":")
    ax.set_ylim(0, 63)
    ax.set_xticks(x)
    ax.set_xlabel(r"Segment width $w_\mathrm{seg}$ (%)")
    ax.set_ylabel("Raw HIs (of 63)")
    ax.grid(True, axis="y", color=GRID, lw=0.35)
    ax.legend(handles=[Line2D([], [], color=INK, lw=1, marker="o", ms=3, label="Scenario-specific"),
                       Line2D([], [], color=INK, lw=1, ls="--", marker="s", ms=3, mfc="white",
                              label="Kept per scenario")],
              frameon=False, loc="center right", fontsize=6)
    label(ax, "(b)")


def panel_c(ax, R, T):
    ax.axhspan(100, 100 * (1 + REL_TOL), color=FAINT, alpha=0.18, lw=0)
    ax.text(0.03, 100 * (1 + REL_TOL) + 1, f"within {REL_TOL:.0%} of best", transform=ax.get_yaxis_transform(),
            ha="left", va="bottom", fontsize=5.6, color=SUBINK)
    k_ref = WIDTHS.index(REF)
    for ds in DATASETS:
        dm = [R[ds][w]["dummy"] for w in WIDTHS]
        for d, ls, mk in (("chg", "-", "o"), ("dis", "--", "s")):
            y = np.array([R[ds][w][d] for w in WIDTHS])
            rel = 100 * y / y.min()
            t = np.array([T[ds][d][f"{w:.2f}"] for w in WIDTHS])
            _line(ax, t, rel, dm, DATASET_COLOR[ds], ls=ls, marker=mk)
            ax.plot(t[k_ref], rel[k_ref], marker="*", ms=8, color=DATASET_COLOR[ds], mec="white", mew=0.5, zorder=4)
            ax.annotate(f"{WIDTHS[0] * 100:.0f}%", (t[0], rel[0]), xytext=(3, 2), textcoords="offset points",
                        fontsize=5.0, color=DATASET_COLOR[ds])
    ax.legend(handles=[Line2D([], [], color=INK, lw=1, marker="o", ms=3, mfc="white", label="Charge"),
                       Line2D([], [], color=INK, lw=1, ls="--", marker="s", ms=3, mfc="white", label="Discharge"),
                       Line2D([], [], color=SUBINK, marker="*", ms=7, lw=0, label=r"$w_\mathrm{seg}$ = 20%")],
              frameon=False, loc="upper right", fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("Time to record one segment (min)")
    ax.set_ylabel("RMSE relative to best width (%)")
    ax.grid(True, which="both", axis="x", color=GRID, lw=0.3)
    ax.grid(True, axis="y", color=GRID, lw=0.35)
    label(ax, "(c)")


# ----------------------------------------------------------------------- main ----

def main():
    T = measurement_time()
    R = collect()
    mm = 1 / 25.4
    fig = plt.figure(figsize=(174 * mm, 58 * mm))
    gs = GridSpec(1, 3, figure=fig, wspace=0.36, left=0.06, right=0.985, top=0.9, bottom=0.17)
    panel_a(fig.add_subplot(gs[0]), R)
    panel_b(fig.add_subplot(gs[1]), R)
    panel_c(fig.add_subplot(gs[2]), R, T)
    n_dummy = sum(R[ds][w]["dummy"] for ds in DATASETS for w in WIDTHS)
    if n_dummy:
        fig.text(0.5, 0.5, "DUMMY", fontsize=60, color="red", alpha=0.08, ha="center", va="center",
                 rotation=15, fontweight="bold")
    fig.savefig(HERE / "fig7_width_tradeoff.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / "fig7_width_tradeoff.pdf", bbox_inches="tight", pad_inches=0.02)

    print(f"dummy points: {n_dummy}/{len(DATASETS) * len(WIDTHS)}")
    for ds in DATASETS:
        print(ds, " ".join(f"{w:.2f}:{R[ds][w]['rmse']:.2f}/{R[ds][w]['chg']:.2f}/{R[ds][w]['dis']:.2f}/{R[ds][w]['spec']:.0f}/{R[ds][w]['sel']:.1f}"
                           f"{'*' if R[ds][w]['dummy'] else ''}" for w in WIDTHS))


if __name__ == "__main__":
    main()
