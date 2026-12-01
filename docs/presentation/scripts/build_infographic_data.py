"""인포그래픽용 데이터: MIT chg_hi, 시드 A=stat_v_std, B=stat_v_iqr, C=stat_v_med."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
d = np.load(HERE / "chg_hi_example.npz", allow_pickle=True)
tr = json.load(open(HERE / "synergy_trace_MIT.json", encoding="utf-8"))
sc = tr["scenarios"]["chg_hi"]
g = next(g for g in sc["groups"] if g["members"][0] == "stat_v_std")

z = lambda v: (v - v.mean()) / v.std()
y, A, B, C = (z(d[k].astype(float)) for k in ("soh", "stat_v_std", "stat_v_iqr", "stat_v_med"))
r = lambda a, b: float(np.corrcoef(a, b)[0, 1])


def resid(v, ctrl):
    M = np.column_stack([ctrl, np.ones(len(v))])
    return v - M @ np.linalg.lstsq(M, v, rcond=None)[0]


ey, eB, eC = resid(y, A), resid(B, A), resid(C, A)
rAy = r(A, y)
out = {"n": int(len(y)), "n_cells": int(len(np.unique(d["cell"]))), "rAy": rAy,
       "soh_min": float(d["soh"].min()), "soh_max": float(d["soh"].max()),
       "attached_to_A": [k for k, v in sc["attached"].items() if v == "stat_v_std"],
       "r_A_range": r(A, z(d["stat_v_range"].astype(float))), "cand": {}}
for k, x, e in (("B", B, eB), ("C", C, eC)):
    rxy, rxa = r(x, y), r(x, A)
    num = rxy - rxa * rAy
    den = np.sqrt((1 - rxa ** 2) * (1 - rAy ** 2))
    out["cand"][k] = dict(rxy=rxy, rxa=rxa, via=rxa * rAy, num=num, den=float(den), pc_formula=float(num / den),
                          pc_resid=r(e, ey), resid_var=float(1 - rxa ** 2),
                          slope_xy=float(np.polyfit(x, y, 1)[0]), slope_xa=float(np.polyfit(A, x, 1)[0]),
                          slope_res=float(np.polyfit(e, ey, 1)[0]))
step1 = {c["name"]: c for c in g["steps"][0]["candidates"]}
for k, nm in (("B", "stat_v_iqr"), ("C", "stat_v_med")):
    assert abs(out["cand"][k]["pc_formula"] - step1[nm]["pc"]) < 1e-3, (k, out["cand"][k]["pc_formula"], step1[nm]["pc"])
    assert abs(out["cand"][k]["pc_resid"] - out["cand"][k]["pc_formula"]) < 1e-9

# 산점도 표본 (셀 무작위 표본 2000개)
rng = np.random.default_rng(3)
idx = rng.choice(len(y), 2000, replace=False)
rd = lambda v: np.round(v[idx], 3).tolist()
out["pts"] = dict(y=rd(y), A=rd(A), B=rd(B), C=rd(C), ey=rd(ey), eB=rd(eB), eC=rd(eC))
out["sd"] = dict(ey=float(ey.std()), eB=float(eB.std()), eC=float(eC.std()))
out["slopeAy"] = float(np.polyfit(A, y, 1)[0])

# 단계별 후보 (shortlist 15개)
out["steps"] = []
for st in g["steps"]:
    out["steps"].append(dict(members=st["members"], chosen=st["chosen"],
                             cands=[dict(name=c["name"], ry=round(c["r_y"], 4), pc=round(c["pc"], 4),
                                         rm=[round(v, 3) for v in c["r_members"]]) for c in st["candidates"]]))
out["final"] = g["members"]
out["all_match_saved"] = all(v["match_saved"] for v in tr["scenarios"].values())
(HERE / "infographic_data.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k not in ("pts", "steps")}, indent=1, ensure_ascii=False))
