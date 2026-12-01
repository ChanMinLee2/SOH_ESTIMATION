"""MIT 메인 run train split에서 chg_hi 시나리오의 예시 HI 열과 SOH, 셀/사이클을 npz로 저장."""
import sys
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(r"C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION")
sys.path.insert(0, str(ROOT))
from datasets.segment_dataset import build_datasets  # noqa: E402
from common.scenario import get_segmenter  # noqa: E402
from utils.hi_schema import get_hi_cols_for_seg  # noqa: E402

RUN = ROOT / "model_lib/results/p1v2_runs/1031_0117_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_mit_seed42"
SEG = "chg_hi"
WANT = ["stat_v_std", "stat_v_iqr", "stat_v_med", "diff_v_trend_slope", "stat_v_detrended_std",
        "lfp_v_flatness", "stat_v_range"]
cfg = yaml.safe_load((RUN / "config.yaml").read_text(encoding="utf-8"))
axis = cfg["scenario"]["axis"]
spec = get_segmenter(axis, {axis: cfg["scenario"]["axis_config"]}).get_spec()
train_ds, _v, _t, norm = build_datasets(cfg, spec=spec)
s = spec.scenario_names.index(SEG)
cols = [c[: -len(spec.scenario_names[0]) - 1] for c in get_hi_cols_for_seg(spec.scenario_names[0])]
X = (train_ds.x_hi * train_ds.nan_mask).numpy()
sel = train_ds.scen_idx.numpy() == s
out = {n: X[sel, cols.index(n)] for n in WANT}
for n in WANT:
    j = cols.index(n)
    out[n + "_raw"] = X[sel, j] * norm.std_[j] + norm.mean_[j]
out["soh"] = train_ds.target.numpy()[sel]
out["cell"] = np.array(train_ds.cell_ids)[sel]
out["cycle"] = np.array(train_ds.cycles)[sel]
np.savez_compressed(Path(__file__).with_name("chg_hi_example.npz"), **out)
print("saved", sel.sum(), "rows, cells", len(np.unique(out["cell"])))
