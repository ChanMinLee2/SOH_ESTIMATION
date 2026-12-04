"""Supplementary Fig. S1 -- scenario dependence of all 63 raw HIs (2026-11-09).

Former panel (e) of Figure 2, moved to the supplement when Figure 2 was widened to three columns.
Cell-level mean |r(HI, SOH)| of every raw HI in the six scenarios of each dataset, grouped by category,
with the scenario spread d_bar of the dependence test (run JSONs 1031_0117 / 0431 / 0938) and the
specificity decision (d_bar >= 0.2 and CI > 0). Drawing code: panel_e in fig2_hi_anatomy.py.

Run:  python docs/figures/figS1_hi_scenario_dependence.py   (LFP_SOH_ESTIMATION env)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig2_hi_anatomy as F2  # noqa: E402

OUT = HERE / "figS1_hi_scenario_dependence"


def main():
    names = F2.hi_names()
    lfp_df, ncm_df = F2.hi_cache(True), F2.hi_cache(False)
    rmat = np.hstack([F2.cell_level_abs_r(lfp_df[lfp_df.dataset == "MIT"], names),
                      F2.cell_level_abs_r(lfp_df[lfp_df.dataset == "HUST"], names),
                      F2.cell_level_abs_r(ncm_df[ncm_df.dataset == "TJU"], names)])
    inter = {ds: F2.interaction(ds) for ds in F2.RUNS}
    dbar = np.array([[inter[ds][n]["cell_level_std_r_mean"] for ds in F2.RUNS] for n in names])
    sig = np.array([[bool(inter[ds][n]["significant"]) for ds in F2.RUNS] for n in names])

    fig = plt.figure(figsize=(110 * F2.MM, 190 * F2.MM))
    gs = GridSpec(1, 1, figure=fig, left=0.17, right=0.98, top=0.95, bottom=0.11)
    F2.panel_e(fig, gs[0, 0], names, rmat, dbar, sig)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    fig.savefig(OUT.with_suffix(".pdf"))
    print("saved", OUT)
    print("specific per dataset:", sig.sum(axis=0), "rmat max", np.nanmax(rmat))


if __name__ == "__main__":
    main()
