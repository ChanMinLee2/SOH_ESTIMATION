"""run_ds_tune_sweep.py — 2026-11-09 데이터셋별 하이퍼파라미터(λ_L0) 튜닝 + n2(세그먼트 폭) 스윕.

목적: 지금까지는 세 데이터셋 모델이 한 세트(λ_L0=2.37e-4, n2=20%)를 같이 썼다. 데이터셋마다 같은
탐색 예산으로 튜닝한 고점과 비교해 (1) 한 세트가 얼마나 손해인지, (2) NCM(TJU)이 설정 때문에
불리했는지, (3) 데이터셋별 n2 트레이드오프(정확도 ↔ 세그먼트 수집 시간)를 본다.

기준 설정 = pooled run 1105_1827(parameters.py 기준, 2026-11-09)을 데이터셋 하나씩으로:
  scen(position_bin) + transformer M + union + warmstart 없음, N_HI=63, FIXED_L0_NORM_CONSTANT=6,
  체크포인트 규칙 tiebreak, MSE, 3토큰(block/mean), SOH 구간 가중 없음.
  본문 메인 run(1031_0117 / 0431 / 0938)은 legacy 규칙이라, 이 스윕의 기준점(λ_L0=2.37e-4, n2=20%) run이
  새 메인 결과가 된다(본문 수치는 스윕 후 교체).
  공통 패치는 run_hi63_union_scen_tr_sweep.patch_params를 그대로 쓴다(데이터셋 그룹·NCM 폴더 처리 포함).

단계 (2026-11-10 순서 변경: n2를 먼저 정하고 그 n2에서 λ_L0를 튜닝)
  n2  : λ_L0 = N2_L0(1e-4, 2026-11-10 결정) 고정, n2 ∈ N2_GRID를 MIT / HUST / TJU 각각.  (7 × 3 run)
        parameters.py 기준값 2.37e-4 대신 1e-4로 n2를 비교한다.
        N(존당 세그먼트 수) = 존 폭 n1(0.35)을 빈틈없이 덮는 최소 개수 = ceil(n1 / n2):
          5%:7  10%:4  15%:3  20%:2  25%:2  30%:2  35%:1(존 중앙 1개 = 존 전체)
        n2가 바뀌면 Step 4부터(축 폴더가 있으면 캐시 재사용, 없으면 추출). LFP는 MIT·HUST가 한 번
        추출한 폴더를 같이 쓰고, TJU는 `<축 폴더>_ncm`에 따로 추출된다.
  l0  : 데이터셋마다 정한 n2에서 λ_L0 ∈ L0_GRID.                (4 × 3 run, 1e-4는 n2 단계 재사용)
        n2는 --n2 값으로 직접 주거나(권장: 정확도↔수집 시간 트레이드오프로 판단), 생략하면
        n2 단계의 val RMSE 최소값을 쓴다. 폭이 넓을수록 val이 낮아지기 쉬우므로 자동 선택은 넓은 쪽으로 쏠린다.
  report: 단계별 표(val RMSE로 선택, test는 보고만).

선택은 전부 val RMSE(선택 체크포인트의 val RMSE)로 하고 test는 마지막에 보고만 한다.
태그 형식은 순서 변경 전과 같아서, 이전 순서로 이미 끝난 run(예: MIT n2=20%의 λ 5개)은 그대로 재사용된다.
이미 끝난 run(같은 태그, SINCE 이후 생성, metrics.json 있음)은 건너뛰므로 중단 후 다시 실행하면 이어서 돈다.

주의: 실행 중에는 parameters.py를 패치했다가 끝나면 원복한다. 다른 스윕(run_pipeline.py)이 돌고 있으면
      parameters.py가 서로 덮이므로 시작하지 않는다.

실행: python run_ds_tune_sweep.py n2 report            # n2 단계 먼저 (7 × 3 run, run당 2~5시간)
      python run_ds_tune_sweep.py l0 mit --n2 0.25     # 데이터셋별로 n2를 정해 λ_L0 튜닝
      python run_ds_tune_sweep.py l0 report            # --n2 생략 시 n2 단계 val 최소값 사용
      python run_ds_tune_sweep.py --dry                # 실행할 목록만 출력
로그: model_lib/results/p1v2_runs/_ds_tune_1109/<태그>.log
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

import run_hi63_union_scen_tr_sweep as base

ROOT, PARAMS_PATH, PYTHON = base.ROOT, base.PARAMS_PATH, base.PYTHON
RUNS_DIR = ROOT / "model_lib" / "results" / "p1v2_runs"
OUT_DIR = RUNS_DIR / "_ds_tune_1109"
TIMING_JSON = OUT_DIR / "timing.json"
SINCE = "1109"   # 이 날짜(MMDD) 이후에 만든 run만 이 스윕 결과로 인정(1031 메인 run과 구분)

DATASETS = ("MIT", "HUST", "TJU")
BASE_L0 = 0.000237   # parameters.py 기준값(참고용)
N2_L0 = 1e-4         # 2026-11-10 n2 단계에서 고정할 λ_L0
L0_GRID = (5e-5, 1e-4, 2.37e-4, 5e-4, 1e-3)   # pooled 스윕에서 1e-2는 크게 나빠져(test 3.10%) 제외
N2_GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35)   # 35% = 존 전체 1개(2026-11-13 세그먼터가 n2 == n1 허용)
N2_BASE = 0.20


def _cfg(ds: str, lam: float, n2: float) -> dict:
    cfg = {**base.BASE, "datasets": [ds], "lambda_l0": lam, "n2": n2, "size": "m"}
    lam_s = f"{lam:.0e}".replace("e-0", "e-")
    cfg["tag"] = f"hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-{lam_s}_n2-{int(round(n2 * 100))}_{ds.lower()}"
    return cfg


def patch_params(text: str, cfg: dict) -> str:
    text = base.patch_params(text, cfg)
    # 1105_1827 기준과 같게 고정(다른 스윕이 기본값을 바꿔 두었어도 영향 없게)
    text = base._sub(text, r'^ACTIVE_CKPT_SELECT_RULE = "[a-z]+"', 'ACTIVE_CKPT_SELECT_RULE = "tiebreak"',
                     "ACTIVE_CKPT_SELECT_RULE")
    text = base._sub(text, r'^ACTIVE_REG_LOSS = "\w+"', 'ACTIVE_REG_LOSS = "mse"', "ACTIVE_REG_LOSS")
    text = base._sub(text, r"^ACTIVE_SOH_BIN_WEIGHT_EDGES = .+$", "ACTIVE_SOH_BIN_WEIGHT_EDGES = None",
                     "ACTIVE_SOH_BIN_WEIGHT_EDGES")
    text = base._sub(text, r"^FIXED_EVAL_ROUTED_KERNEL = (True|False)", "FIXED_EVAL_ROUTED_KERNEL = True",
                     "FIXED_EVAL_ROUTED_KERNEL")
    text = base._sub(text, r'^(\s*)"tr_hi_tokens": "\w+",', r'\1"tr_hi_tokens": "block",', "tr_hi_tokens")
    text = base._sub(text, r'^(\s*)"tr_readout": "\w+",', r'\1"tr_readout": "mean",', "tr_readout")
    text = base._sub(text, r'^(\s*)"tr_attn_off": (True|False),', r'\1"tr_attn_off": False,', "tr_attn_off")
    return text


# ----------------------------------------------------------------- run lookup ----

def _run_dir(cfg: dict):
    runs = [d for d in sorted(RUNS_DIR.glob(f"*_p1v2_{cfg['tag']}_seed*")) if d.name[:4] >= SINCE]
    return runs[-1] if runs else None


def _done(cfg: dict) -> bool:
    d = _run_dir(cfg)
    return d is not None and (d / "metrics" / "metrics.json").exists()


def _selected_row(run_dir):
    import pandas as pd
    f = run_dir / "logs" / "train_log_v2.csv" if run_dir else None
    if f is None or not f.exists():
        return None
    log = pd.read_csv(f)
    sel = log[log.is_selected == 1]
    return sel.iloc[-1] if len(sel) else None


def best_n2(ds: str) -> float:
    vals = {}
    for n2 in N2_GRID:
        row = _selected_row(_run_dir(_cfg(ds, N2_L0, n2)))
        if row is not None:
            vals[n2] = float(row.val_rmse)
    missing = [n2 for n2 in N2_GRID if n2 not in vals]
    assert not missing, f"[{ds}] n2 선택에 필요한 n2 단계 run이 없음: {missing} — n2 단계를 먼저 끝내거나 --n2를 주세요"
    n2 = min(vals, key=vals.get)
    print(f"[{ds}] n2 선택(val RMSE): " + ", ".join(f"{k:.2f}={v:.5f}" for k, v in vals.items()) + f" → {n2:.2f}")
    return n2


def build(stages: list[str], datasets: list[str], n2_fixed: float | None) -> list[dict]:
    exps = []
    if "n2" in stages:
        exps += [_cfg(ds, N2_L0, n2) for ds in datasets for n2 in N2_GRID]
    if "l0" in stages:
        for ds in datasets:
            n2 = n2_fixed if n2_fixed is not None else best_n2(ds)
            exps += [_cfg(ds, lam, n2) for lam in L0_GRID]
    seen, out = set(), []
    for e in exps:   # λ_L0=N2_L0 지점은 n2 단계와 겹치므로 한 번만
        if e["tag"] not in seen:
            seen.add(e["tag"])
            out.append(e)
    return out


# ----------------------------------------------------------------- execution ----

def _pipeline_running() -> bool:
    """다른 스윕의 run_pipeline.py가 돌고 있는지(parameters.py를 서로 덮지 않게)."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "Where-Object { $_.CommandLine -like '*run_pipeline.py*' } | Measure-Object | "
          "Select-Object -ExpandProperty Count")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                             timeout=60).stdout.strip()
        return int(out or 0) > 0
    except Exception as exc:   # 확인 실패 시 막지는 않고 경고만
        print(f"(실행 중 파이프라인 확인 실패: {exc})")
        return False


def _run(original: str, cfg: dict) -> None:
    from_step = base.from_step_for(cfg)
    n = base.n_samples_for(cfg["n2"])
    print(f"\n{'=' * 70}\n{cfg['tag']}  (λ_L0={cfg['lambda_l0']:g}, n2={cfg['n2']:.2f}, N={n}, "
          f"from_step={from_step})\n{'=' * 70}")
    PARAMS_PATH.write_text(patch_params(original, cfg), encoding="utf-8")
    t0 = time.time()
    import run_ablation_kernelroute_ckptrule as abl   # _run: 로그 저장 + 실패 시 중단
    abl._run([PYTHON, str(ROOT / "run_pipeline.py"), str(from_step)], OUT_DIR / f"{cfg['tag']}.log")
    timing = json.loads(TIMING_JSON.read_text(encoding="utf-8")) if TIMING_JSON.exists() else {}
    timing[cfg["tag"]] = round((time.time() - t0) / 60, 1)
    TIMING_JSON.write_text(json.dumps(timing, indent=2), encoding="utf-8")


# ----------------------------------------------------------------- report ----

def _row(cfg: dict) -> dict | None:
    import numpy as np
    import pandas as pd
    d = _run_dir(cfg)
    f = d / "metrics" / "metrics.json" if d else None
    if f is None or not f.exists():
        return None
    t = json.loads(f.read_text(encoding="utf-8"))["test"]
    sel = _selected_row(d)
    p = pd.read_csv(d / "predictions" / "test_predictions_hard.csv")
    e = (p.soh_pred - p.soh_true).values
    chg = p.seg_name.str.startswith("chg").values
    rmse = lambda x: float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")
    return {"val": float(sel.val_rmse) if sel is not None else float("nan"),
            "test": t["hard"]["capacity"]["rmse"], "r2": t["hard"]["capacity"]["r2"],
            "acc": t["hard"]["classification"].get("accuracy", float("nan")),
            "chg": rmse(e[chg]), "dis": rmse(e[~chg]),
            "hi_on": 63 - float(sel.n_hi_off) if sel is not None and "n_hi_off" in sel else float("nan"),
            "ep": int(sel.epoch) if sel is not None else -1, "n_seg": len(p), "run": d.name[:9]}


def _print_table(title: str, rows: list[tuple[str, dict | None]], mark: str | None = None) -> None:
    print(f"\n{title}")
    print(f"{'':<10}{'val':>9}{'test':>9}{'R²':>8}{'chg':>8}{'dis':>8}{'acc':>9}{'HI on':>7}{'ep':>5}"
          f"{'segs':>9}  run")
    for key, r in rows:
        if r is None:
            print(f"{key:<10}  (결과 없음)")
            continue
        star = " *" if key == mark else ""
        print(f"{key:<10}{r['val']:>9.5f}{r['test']:>9.5f}{r['r2']:>8.4f}{r['chg']:>8.5f}{r['dis']:>8.5f}"
              f"{r['acc']:>9.4%}{r['hi_on']:>7.1f}{r['ep']:>5}{r['n_seg']:>9}  {r['run']}{star}")


def report(datasets: list[str], n2_fixed: float | None) -> None:
    timing = json.loads(TIMING_JSON.read_text(encoding="utf-8")) if TIMING_JSON.exists() else {}
    for ds in datasets:
        rows = [(f"{int(round(n2 * 100))}% N{base.n_samples_for(n2)}", _row(_cfg(ds, N2_L0, n2)))
                for n2 in N2_GRID]
        valid = [(n2, r) for n2, (_, r) in zip(N2_GRID, rows) if r is not None]
        best = min(valid, key=lambda kr: kr[1]["val"])[0] if valid else None
        mark = f"{int(round(best * 100))}% N{base.n_samples_for(best)}" if best is not None else None
        _print_table(f"=== {ds}: n2 (λ_L0={N2_L0:g})  * = val 최소 ===", rows, mark)
        n2 = n2_fixed if n2_fixed is not None else (best if best is not None else N2_BASE)
        rows = [(f"{lam:g}", _row(_cfg(ds, lam, n2))) for lam in L0_GRID]
        valid = [(k, r) for k, r in rows if r is not None]
        mark = min(valid, key=lambda kr: kr[1]["val"])[0] if valid else None
        _print_table(f"=== {ds}: λ_L0 (n2={n2:.2f}, N={base.n_samples_for(n2)})  * = val 최소 ===", rows, mark)
    if timing:
        print(f"\n소요 시간(분): 총 {sum(timing.values()):.0f}분, run {len(timing)}개")
    print("\nval/test/chg/dis = RMSE(SOH 비율), HI on = 선택 epoch의 평균 켜진 raw HI 수(63 − n_hi_off), "
          "segs = test 세그먼트 수. 참고(legacy 규칙) 1031 메인 run: MIT 0.01780 / HUST 0.02170 / "
          "TJU 0.01564, pooled tiebreak 1105_1827: 0.01478.")


# ----------------------------------------------------------------- main ----

def main() -> None:
    args = [a.lower() for a in sys.argv[1:]]
    n2_fixed = None
    if "--n2" in args:   # --n2 0.25 : l0 단계에 쓸 n2를 직접 지정
        k = args.index("--n2")
        n2_fixed = float(args[k + 1])
        assert any(abs(n2_fixed - g) < 1e-9 for g in N2_GRID), f"--n2는 {N2_GRID} 중 하나"
        del args[k:k + 2]
    flags = {a for a in args if a.startswith("--")}
    words = [a for a in args if not a.startswith("--")]
    known = {"l0", "n2", "report", "mit", "hust", "tju"}
    unknown = [a for a in words if a not in known] + [f for f in flags if f != "--dry"]
    assert not unknown, f"알 수 없는 인자 {unknown} — 단계 n2/l0/report, 데이터셋 mit/hust/tju, --n2 <값>, --dry"
    stages = [s for s in ("n2", "l0", "report") if s in words] or ["n2", "l0", "report"]
    datasets = [d for d in DATASETS if d.lower() in words] or list(DATASETS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    original = PARAMS_PATH.read_text(encoding="utf-8")
    train_stages = [s for s in stages if s in ("n2", "l0")]
    # l0 단계의 n2 선택은 n2 단계가 끝나야 가능하므로, 둘 다 고르면 n2를 먼저 다 돌리고 l0 목록을 만든다
    for st in train_stages:
        try:
            exps = build([st], datasets, n2_fixed)
        except AssertionError as exc:
            if "--dry" not in flags:
                raise
            print(f"\n({exc} — --dry 목록은 n2={N2_BASE:.2f}로 대신 표시)")
            exps = build([st], datasets, N2_BASE)
        for e in exps:   # 실행 전에 패치가 전부 들어맞는지 먼저 확인
            patch_params(original, e)
        todo = [e for e in exps if not _done(e)]
        print(f"\n[{st}] {len(exps)}개 중 {len(todo)}개 실행 예정 (나머지는 완료됨)")
        for e in exps:
            print(f"  {'·' if _done(e) else '-'} {e['tag']}  (N={base.n_samples_for(e['n2'])}, "
                  f"from_step={base.from_step_for(e)})")
        if "--dry" in flags or not todo:
            continue
        assert not _pipeline_running(), "다른 run_pipeline.py가 실행 중 — 끝난 뒤 시작하세요(parameters.py 충돌)"
        try:
            for e in todo:
                _run(original, e)
        finally:
            PARAMS_PATH.write_text(original, encoding="utf-8")
            print("\nparameters.py 원복 완료(실행 전 상태로 되돌림).")
    if "report" in stages:
        report(datasets, n2_fixed)


if __name__ == "__main__":
    main()
