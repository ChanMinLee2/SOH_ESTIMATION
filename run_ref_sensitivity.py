"""run_ref_sensitivity.py — 2026-11-18 기준 용량(Q_ref) 민감도 분석 (리비전 대비).

목적
  주 설정(직전 사이클 기준 용량 + ε 3%)에서 q_ref만 쓴 기준선이 모델보다 정확하다는 점이 확인됐다
  (scratchpad rev_check/, 테스트 셀 기준). 실제 BMS의 기준 용량은 마지막 재보정 시점의 값이라
  오래된 값이므로, 기준 용량이 오래돼도 모델 오차가 유지되는지를 본다.

조건 (CONDS) — 주 설정에서 이것만 바꾼다
  eps3    : 주 설정 그대로(ε 상한 3%, 직전 사이클 기준). seed 변동 폭을 여기서 얻는다.
  eps0    : noise_amp = 0 → bias·drift·offset 모두 0. 기준 용량이 정확한 상한 확인용.
  hold100 : ref_hold_period = 100 → 기준 용량을 100사이클마다 재보정한 값으로 고정(ε 3%는 그대로).
  hold200 : ref_hold_period = 200.
  (ref_hold_period는 common/scenario/q_frac_ref.py, 단위 테스트 3_integrity/test_qfref_hold.py)

seed (SEEDS) — 모델 초기화 시드만 바꾼다. 셀 분할(ACTIVE_SPLIT_SEED)은 42로 고정해
  모든 조건이 같은 테스트 셀을 쓰게 한다(기준선 표와 같은 셀).

주 설정(MAIN) — 본문 메인 결과와 같은 설정이어야 한다. 데이터셋별 λ_L0/n2가 확정되면 MAIN을 고친다.
  기본값은 run_ds_tune_sweep.py n2 단계의 기준점(λ_L0 = 1e-4, n2 = 20%, tiebreak 규칙)이다.
  eps3 + seed 42는 같은 설정의 run_ds_tune_sweep 결과가 있으면 그것을 재사용한다(REUSE).

새 축(eps0/hold*)은 Step 4부터 추출한다(MIT·HUST는 lfp 폴더 하나를 같이 쓰고 TJU는 `_ncm`).
eps3의 추가 seed는 기존 데이터를 쓰므로 base.from_step_for 규칙(LFP 5, NCM 4)을 따른다.

실행 중에는 parameters.py를 패치했다가 끝나면 원복한다(run_ds_tune_sweep.py와 같은 방식).
다른 run_pipeline.py가 돌고 있으면 시작하지 않는다.

실행: python run_ref_sensitivity.py --dry                 # 실행 목록·패치 확인만
      python run_ref_sensitivity.py run                   # 전체 실행(완료된 run은 건너뜀)
      python run_ref_sensitivity.py run hold200 tju       # 조건·데이터셋 골라서
      python run_ref_sensitivity.py report                # 조건별 평균 ± 표준편차
로그: model_lib/results/p1v2_runs/_ref_sens_1118/<태그>_seed<seed>.log
"""

from __future__ import annotations

import json
import re
import sys
import time

import run_ds_tune_sweep as sweep
import run_hi63_union_scen_tr_sweep as base

ROOT, PARAMS_PATH, PYTHON = base.ROOT, base.PARAMS_PATH, base.PYTHON
RUNS_DIR = sweep.RUNS_DIR
OUT_DIR = RUNS_DIR / "_ref_sens_1118"
TIMING_JSON = OUT_DIR / "timing.json"
SINCE = "1118"

DATASETS = ("MIT", "HUST", "TJU")
MAIN = {ds: {"lambda_l0": 1e-4, "n2": 0.20} for ds in DATASETS}   # 본문 메인 설정 확정 후 교체
CONDS = {
    "eps3": {},
    "eps0": {"noise_amp": 0.0},
    "hold100": {"ref_hold_period": 100},
    "hold200": {"ref_hold_period": 200},
}
SEEDS = {"eps3": (42, 43, 44), "eps0": (42,), "hold100": (42, 43, 44), "hold200": (42, 43, 44)}
REUSE = True   # eps3 + seed 42는 같은 설정의 run_ds_tune_sweep run을 재사용


def _cfg(ds: str, cond: str, seed: int) -> dict:
    m = MAIN[ds]
    cfg = sweep._cfg(ds, m["lambda_l0"], m["n2"])
    cfg["sweep_tag"] = cfg["tag"]                 # 재사용 대상(run_ds_tune_sweep 태그)
    cfg["tag"] = f"{cfg['tag']}_refsens-{cond}"
    cfg["cond"], cfg["seed"] = cond, seed
    return cfg


def patch_params(text: str, cfg: dict) -> str:
    text = sweep.patch_params(text, cfg)
    over = CONDS[cfg["cond"]]
    if "noise_amp" in over:
        text = base._sub(text, r'^(\s*)"noise_amp": [0-9.]+,', rf'\g<1>"noise_amp": {over["noise_amp"]},',
                         '"noise_amp"')
    if "ref_hold_period" in over:
        # ACTIVE_AXIS_CONFIG의 offset_amp 줄 바로 뒤에 한 줄 추가(경로 태그에 _hold-N이 붙는다)
        text = base._sub(text, r'^(\s*)("offset_amp": [0-9.]+,.*)$',
                         rf'\g<1>\g<2>\n\g<1>"ref_hold_period": {int(over["ref_hold_period"])},'
                         '  # run_ref_sensitivity.py가 임시 추가', '"offset_amp"')
    text = base._sub(text, r"^ACTIVE_SEED = \S+", f"ACTIVE_SEED = {cfg['seed']}", "ACTIVE_SEED")
    text = base._sub(text, r"^ACTIVE_SPLIT_SEED = \S+", "ACTIVE_SPLIT_SEED = 42", "ACTIVE_SPLIT_SEED")
    return text


def from_step(cfg: dict) -> int:
    return 4 if CONDS[cfg["cond"]] else base.from_step_for(cfg)


def build(conds: list[str], datasets: list[str]) -> list[dict]:
    return [_cfg(ds, c, s) for c in conds for ds in datasets for s in SEEDS[c]]


def _run_dir(cfg: dict):
    pats = [f"*_p1v2_{cfg['tag']}_seed{cfg['seed']}"]
    if REUSE and cfg["cond"] == "eps3" and cfg["seed"] == 42:
        pats.append(f"*_p1v2_{cfg['sweep_tag']}_seed42")
    found = []
    for p in pats:
        found += [d for d in RUNS_DIR.glob(p) if (d / "metrics" / "metrics.json").exists()]
    return sorted(found)[-1] if found else None


def _run(original: str, cfg: dict) -> None:
    fs = from_step(cfg)
    print(f"\n{'=' * 70}\n{cfg['tag']}  seed={cfg['seed']}  from_step={fs}\n{'=' * 70}")
    text = patch_params(original, cfg)
    text = base._sub(text, r"^ACTIVE_FROM_STEP = \d+", f"ACTIVE_FROM_STEP = {fs}", "ACTIVE_FROM_STEP")
    PARAMS_PATH.write_text(text, encoding="utf-8")
    t0 = time.time()
    import run_ablation_kernelroute_ckptrule as abl
    abl._run([PYTHON, str(ROOT / "run_pipeline.py"), str(fs)], OUT_DIR / f"{cfg['tag']}_seed{cfg['seed']}.log")
    timing = json.loads(TIMING_JSON.read_text(encoding="utf-8")) if TIMING_JSON.exists() else {}
    timing[f"{cfg['tag']}_seed{cfg['seed']}"] = round((time.time() - t0) / 60, 1)
    TIMING_JSON.write_text(json.dumps(timing, indent=2), encoding="utf-8")


def report(conds: list[str], datasets: list[str]) -> None:
    import numpy as np
    import pandas as pd
    rmse = lambda x: float(np.sqrt(np.mean(x ** 2)))
    for ds in datasets:
        print(f"\n=== {ds} (λ_L0={MAIN[ds]['lambda_l0']:g}, n2={MAIN[ds]['n2']:.2f}) — test hard RMSE (%) ===")
        print(f"{'cond':<9}{'n':>3}{'mean':>8}{'std':>7}{'chg':>8}{'dis':>8}  runs")
        for c in conds:
            vals, chg, dis, names = [], [], [], []
            for s in SEEDS[c]:
                d = _run_dir(_cfg(ds, c, s))
                if d is None:
                    continue
                p = pd.read_csv(d / "predictions" / "test_predictions_hard.csv")
                e = (p.soh_pred - p.soh_true).to_numpy() * 100
                m = p.seg_name.str.startswith("chg").to_numpy()
                vals.append(rmse(e)); chg.append(rmse(e[m])); dis.append(rmse(e[~m])); names.append(d.name[:9])
            if not vals:
                print(f"{c:<9}  (결과 없음)")
                continue
            sd = np.std(vals, ddof=1) if len(vals) > 1 else float("nan")
            print(f"{c:<9}{len(vals):>3}{np.mean(vals):>8.2f}{sd:>7.2f}{np.mean(chg):>8.2f}{np.mean(dis):>8.2f}"
                  f"  {', '.join(names)}")


def main() -> None:
    args = [a.lower() for a in sys.argv[1:]]
    flags = {a for a in args if a.startswith("--")}
    words = [a for a in args if not a.startswith("--")]
    known = {"run", "report", *CONDS, *(d.lower() for d in DATASETS)}
    unknown = [w for w in words if w not in known] + [f for f in flags if f != "--dry"]
    assert not unknown, f"알 수 없는 인자 {unknown} — run/report, 조건 {list(CONDS)}, 데이터셋 mit/hust/tju, --dry"
    conds = [c for c in CONDS if c in words] or list(CONDS)
    datasets = [d for d in DATASETS if d.lower() in words] or list(DATASETS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    original = PARAMS_PATH.read_text(encoding="utf-8")

    exps = build(conds, datasets)
    for e in exps:   # 실행 전에 패치가 전부 들어맞는지 확인
        txt = patch_params(original, e)
        assert re.search(r"^ACTIVE_SEED = " + str(e["seed"]) + r"\b", txt, flags=re.M)
        if "ref_hold_period" in CONDS[e["cond"]]:
            assert f'"ref_hold_period": {CONDS[e["cond"]]["ref_hold_period"]},' in txt
    todo = [e for e in exps if _run_dir(e) is None]
    print(f"{len(exps)}개 중 {len(todo)}개 실행 예정 (나머지는 완료/재사용)")
    for e in exps:
        d = _run_dir(e)
        print(f"  {'·' if d else '-'} {e['tag']}  seed={e['seed']}  from_step={from_step(e)}"
              + (f"  ← {d.name}" if d else ""))
    if "run" in words and "--dry" not in flags and todo:
        assert not sweep._pipeline_running(), "다른 run_pipeline.py가 실행 중 — 끝난 뒤 시작하세요(parameters.py 충돌)"
        try:
            for e in todo:
                _run(original, e)
        finally:
            PARAMS_PATH.write_text(original, encoding="utf-8")
            print("\nparameters.py 원복 완료(실행 전 상태로 되돌림).")
    if "report" in words or ("run" not in words and "--dry" not in flags):
        report(conds, datasets)


if __name__ == "__main__":
    main()
