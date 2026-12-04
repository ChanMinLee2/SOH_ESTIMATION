"""MIT 메인 run(1031_0117)의 synergy 그룹 구성을 단계별로 재실행해 후보/편상관을 기록한다.

6_synergy/synergy.py의 build_groups/_extend_group 로직을 그대로 따라가면서
각 확장 단계의 shortlist(상위 M개) 후보마다 단순 상관, 그룹 멤버와의 상관, 편상관을 남긴다.
재실행한 그룹이 저장된 synergy_groups json과 같은지 확인한다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(r"C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION")
sys.path.insert(0, str(ROOT / "6_synergy"))
sys.path.insert(0, str(ROOT))
from datasets.segment_dataset import build_datasets  # noqa: E402
from common.scenario import get_segmenter  # noqa: E402
from utils.hi_schema import get_hi_cols_for_seg  # noqa: E402
import synergy as SY  # noqa: E402

RUN = ROOT / "model_lib/results/p1v2_runs/1031_0117_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_mit_seed42"
LEAK = ("stat_q_abs", "stat_energy_seg", "diff_dqdv_area")
OUT = Path(__file__).with_name("synergy_trace_MIT.json")

cfg = yaml.safe_load((RUN / "config.yaml").read_text(encoding="utf-8"))
axis = cfg["scenario"]["axis"]
spec = get_segmenter(axis, {axis: cfg["scenario"]["axis_config"]}).get_spec()
train_ds, _v, _t, _n = build_datasets(cfg, spec=spec)
cols0 = get_hi_cols_for_seg(spec.scenario_names[0])
keep = np.array([i for i, c in enumerate(cols0) if c[: -len(spec.scenario_names[0]) - 1] not in LEAK])
X = (train_ds.x_hi * train_ds.nan_mask).numpy()[:, keep]
Y = train_ds.target.numpy()
S = train_ds.scen_idx.numpy()
CID = np.asarray(getattr(train_ds, "cell_id", np.zeros(len(Y))))
saved = json.loads(next(RUN.glob("synergy_groups_*.json")).read_text(encoding="utf-8"))
snap = (RUN / "parameters_snapshot.txt").read_text(encoding="utf-8", errors="ignore")
import re  # noqa: E402
def snapval(key, default):
    m = re.search(rf"{key}\s*=\s*([0-9.]+)", snap)
    return float(m.group(1)) if m else default
MAXG = int(snapval("ACTIVE_MAX_GROUP_SIZE", 4))
THR = snapval("ACTIVE_SYNERGY_REDUNDANCY_THRESHOLD", 0.9)
MINPC = snapval("FIXED_MIN_PARTIAL_CORR", 0.02)
TOPM = int(snapval("FIXED_PREFILTER_TOP_M", 15))
print("params", MAXG, THR, MINPC, TOPM, "| X", X.shape, "target range", Y.min(), Y.max())


def corr(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    c = np.corrcoef(a, b)[0, 1]
    return 0.0 if np.isnan(c) else float(c)


trace = {"params": dict(max_group=MAXG, thr=THR, min_pc=MINPC, top_m=TOPM), "scenarios": {}}
for s, seg in enumerate(spec.scenario_names):
    sel = S == s
    x, y = X[sel], Y[sel]
    names = [c[: -len(seg) - 1] for c in get_hi_cols_for_seg(seg)]
    names = [n for n in names if n not in LEAK]
    n_hi = x.shape[1]
    marg = np.array([corr(x[:, i], y) for i in range(n_hi)])
    raw = np.nan_to_num(np.corrcoef(x, rowvar=False))
    survivors, attach_to = SY._prune_redundant_raw(marg, raw, THR)
    assigned = [False] * n_hi
    for d in attach_to:
        assigned[d] = True
    surv = set(survivors)
    seed_order = [int(i) for i in np.argsort(-np.abs(marg)) if int(i) in surv]
    groups = []
    for seed in seed_order:
        if assigned[seed]:
            continue
        members = [seed]
        assigned[seed] = True
        steps = []
        while len(members) < MAXG:
            eligible = [c for c in range(n_hi) if not assigned[c]]
            if not eligible:
                break
            eligible.sort(key=lambda c: -abs(marg[c]))
            short = eligible[:TOPM]
            gx = x[:, members]
            cand = []
            for c in short:
                pc = SY._partial_corr(y, x[:, c], gx)
                cand.append(dict(idx=int(c), name=names[c], r_y=float(marg[c]),
                                 r_members=[float(raw[c, m]) for m in members], pc=float(pc)))
            best = None
            best_score = MINPC
            for cd in cand:
                if abs(cd["pc"]) > abs(best_score):
                    best_score, best = cd["pc"], cd
            steps.append(dict(members=[names[m] for m in members], candidates=cand,
                              chosen=None if best is None else best["name"]))
            if best is None:
                break
            members.append(best["idx"])
            assigned[best["idx"]] = True
        groups.append(dict(members=[names[m] for m in members], seed_r=float(marg[seed]), steps=steps))
    groups.sort(key=lambda g: -abs(g["seed_r"]))
    saved_names = [[n[: -len(seg) - 1] for n in g] for g in saved.get(f"seg_{s}_group_names", [])]
    match = [g["members"] for g in groups] == saved_names
    trace["scenarios"][seg] = dict(n=int(sel.sum()), n_cells=int(len(np.unique(CID[sel]))), match_saved=match,
                                   attached={names[d]: names[p] for d, p in attach_to.items()},
                                   groups=groups, r_y={names[i]: float(marg[i]) for i in range(n_hi)})
    print(seg, "n", int(sel.sum()), "groups", len(groups), "match saved:", match)

OUT.write_text(json.dumps(trace, indent=1, ensure_ascii=False), encoding="utf-8")
print("saved", OUT)
