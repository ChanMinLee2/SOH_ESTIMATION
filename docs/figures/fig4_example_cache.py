"""
docs/figures/fig4_example_cache.py — segment-level data of the traced kernel HI in Figure 4(c).

2026-11-09: Figure 4(c) shows SOH against the best member, the linear fit and the kernel HI of the
example group, so it needs the per-segment values that fig7_synergy_cache.json does not keep.
Reuses one_run's loading of fig7_synergy_cache.py for the MIT run and stores, for the MIT chg_hi
example group g8, the test-cell values of every member, the linear fit and the kernel HI with SOH,
plus the rank of each member among the 63 raw HIs by |r| with SOH on the training cells.

Run with the training env and model_lib on the path:
    PYTHONPATH=model_lib python docs/figures/fig4_example_cache.py
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig7_synergy_cache as C  # noqa: E402

OUT = HERE / "_cache" / "fig4_example_cache.npz"
DS, SEG, GI = "MIT", "chg_hi", 8


def main():
    run_dir = C.RUNS_DIR / C.RUNS[DS]
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    axis = cfg["scenario"]["axis"]
    spec = C.get_segmenter(axis, {axis: cfg["scenario"]["axis_config"]}).get_spec()
    train_ds, _val, test_ds, _norm = C.build_datasets(cfg, spec=spec)
    cols = C.get_hi_cols_for_seg(spec.scenario_names[0])
    keep = np.array([i for i, c in enumerate(cols)
                     if c[: -len(spec.scenario_names[0]) - 1] not in C.LEAK_HIS])
    raw_names = [cols[i][: -len(spec.scenario_names[0]) - 1] for i in keep]
    xtr, ytr, str_ = C._xy(train_ds, keep)
    xte, yte, ste = C._xy(test_ds, keep)
    s = spec.scenario_names.index(SEG)
    mtr, mte = str_ == s, ste == s

    groups = json.loads(next(run_dir.glob("synergy_groups_*.json")).read_text(encoding="utf-8"))
    members = groups[f"seg_{s}_groups"][GI]
    kpkl = pickle.load(open(next(run_dir.glob("kernel_group_features_*_kernel.pkl")), "rb"))
    model = {f["name"]: f for f in kpkl["features"]}[f"kernel_{SEG}_g{GI}"]["model"]
    lin = LinearRegression().fit(xtr[mtr][:, members], ytr[mtr])

    r_all = np.array([abs(C._r(xtr[mtr][:, j], ytr[mtr])) for j in range(xtr.shape[1])])
    rank = {j: int((r_all > r_all[j]).sum()) + 1 for j in members}
    np.savez_compressed(
        OUT, soh=yte[mte], members=xte[mte][:, members],
        member_names=np.array([raw_names[j] for j in members]),
        member_rank=np.array([rank[j] for j in members]), n_raw=len(r_all),
        r_all_train=r_all, linear=lin.predict(xte[mte][:, members]),
        kernel=model.predict(xte[mte][:, members]),
        cell=test_ds.cell_idx.numpy()[mte] if hasattr(test_ds, "cell_idx") else np.zeros(mte.sum()))
    print("saved", OUT, "ranks", [rank[j] for j in members], "n test", int(mte.sum()))


if __name__ == "__main__":
    main()
