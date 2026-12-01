"""run_head_ablation.py — 2026-11-07 회귀 헤드 구조·손실 실험(기준: A+B run 1105_1827, scen).

기준 설정(수정 A 라우팅 커널 평가 + 수정 B tiebreak, MSE, 3토큰 transformer, mean 읽기)에서
한 번에 하나씩만 바꾼다. 모델 크기는 전부 약 407k 파라미터로 같다.

  s2 구조   : HI 블록 1토큰 → HI 카테고리 토큰 4개(stat/diff/lfp/morph)
                cat_mean   : 카테고리 토큰 + 평균 읽기
                cat_cls    : 카테고리 토큰 + CLS 읽기
  s3 attention 어블레이션 : 토큰 간 attention 차단(각 토큰이 자기 자신만 봄, 평균 읽기)
                blk_noattn : 기준 3토큰 구조에서 차단  ↔ 기준 run과 비교
                cat_noattn : 카테고리 토큰 구조에서 차단 ↔ cat_mean과 비교
  s4 손실   : MSE → HL-Gauss(칸 폭 0.005, sigma 0.75칸, 범위는 train SOH에서만)
                hl_k001 / hl_k003 / hl_k01 : 손실 배율 κ = 0.01 / 0.03 / 0.1
              구조는 {기준, cat_mean, cat_cls} 중 val RMSE가 가장 낮은 것을 실행 시점에 자동 선택한다
              (s2가 끝나 있어야 함). κ도 val RMSE로 고르고, 선택된 HI 수·분류 정확도를 같이 본다.

모든 선택은 val RMSE(선택 체크포인트의 가중 없는 val RMSE)로 하고 test는 보고만 한다.

실행: python run_head_ablation.py                  # s2 → s3 → s4 → report (약 7 run, run당 4~5시간)
      python run_head_ablation.py s2 report        # 단계·변형 골라서(생략한 쪽은 전부)
      python run_head_ablation.py cat_cls hl_k003  # 변형 이름으로도 지정 가능
로그: model_lib/results/p1v2_runs/_head_1107/<변형>.log
"""

from __future__ import annotations

import json
import sys
import time

import run_ablation_kernelroute_ckptrule as abl

base = abl.base
ROOT, PARAMS_PATH, PYTHON, RUNS_DIR = abl.ROOT, abl.PARAMS_PATH, abl.PYTHON, abl.RUNS_DIR
OUT_DIR = RUNS_DIR / "_head_1107"
TIMING_JSON = OUT_DIR / "timing.json"

BASELINE = RUNS_DIR / "1105_1827_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_seed42"
TAG_FMT = "hi63_scen_trm_union_nowarm_tiebreak_{name}_l0-2e-4_n2-20"
STRUCTS = {   # 구조 이름 → (tr_hi_tokens, tr_readout, tr_attn_off)
    "blk_mean": ("block", "mean", False),      # = 기준 run
    "cat_mean": ("category", "mean", False),
    "cat_cls": ("category", "cls", False),
    "blk_noattn": ("block", "mean", True),
    "cat_noattn": ("category", "mean", True),
}
STAGES = {
    "s2": ["cat_mean", "cat_cls"],
    "s3": ["blk_noattn", "cat_noattn"],
    "s4": ["hl_k001", "hl_k003", "hl_k01"],
}
HL_SCALES = {"hl_k001": 0.01, "hl_k003": 0.03, "hl_k01": 0.1}
S4_CANDIDATES = ("blk_mean", "cat_mean", "cat_cls")
ALL_VARIANTS = [v for vs in STAGES.values() for v in vs]


def patch_params(text: str, tag: str, struct: str, reg_loss: str = "mse", hl_scale: float = 0.03) -> str:
    text = abl.patch_params(text, "scen", tag, True, "tiebreak")
    tokens, readout, attn_off = STRUCTS[struct]
    text = base._sub(text, r'^(\s*)"tr_hi_tokens": "\w+",', rf'\1"tr_hi_tokens": "{tokens}",', "tr_hi_tokens")
    text = base._sub(text, r'^(\s*)"tr_readout": "\w+",', rf'\1"tr_readout": "{readout}",', "tr_readout")
    text = base._sub(text, r'^(\s*)"tr_attn_off": (True|False),', rf'\1"tr_attn_off": {attn_off},', "tr_attn_off")
    text = base._sub(text, r'^ACTIVE_REG_LOSS = "\w+"', f'ACTIVE_REG_LOSS = "{reg_loss}"', "ACTIVE_REG_LOSS")
    text = base._sub(text, r"^ACTIVE_HL_LOSS_SCALE = [0-9.]+", f"ACTIVE_HL_LOSS_SCALE = {hl_scale}",
                     "ACTIVE_HL_LOSS_SCALE")
    text = base._sub(text, r"^ACTIVE_SOH_BIN_WEIGHT_EDGES = \S+", "ACTIVE_SOH_BIN_WEIGHT_EDGES = None",
                     "ACTIVE_SOH_BIN_WEIGHT_EDGES")
    return text


def _trained(name: str):
    if name == "blk_mean":
        return BASELINE
    runs = sorted(RUNS_DIR.glob(f"*_p1v2_{TAG_FMT.format(name=name + '*')}_seed*")) if name.startswith("hl_") \
        else sorted(RUNS_DIR.glob(f"*_p1v2_{TAG_FMT.format(name=name)}_seed*"))
    return runs[-1] if runs else None


def _selected_row(run_dir):
    import pandas as pd
    f = run_dir / "logs" / "train_log_v2.csv" if run_dir else None
    if f is None or not f.exists():
        return None
    log = pd.read_csv(f)
    sel = log[log.is_selected == 1]
    return sel.iloc[-1] if len(sel) else None


def _best_struct() -> str:
    vals = {}
    for s in S4_CANDIDATES:
        row = _selected_row(_trained(s))
        if row is not None:
            vals[s] = float(row.val_rmse)
    missing = [s for s in S4_CANDIDATES if s not in vals]
    assert not missing, f"s4 구조 선택에 필요한 run이 없음: {missing} — s2를 먼저 끝내세요"
    best = min(vals, key=vals.get)
    print("[s4] 구조 선택(val RMSE): " + ", ".join(f"{k}={v:.5f}" for k, v in vals.items()) + f" → {best}")
    return best


def _run_variant(original: str, name: str) -> None:
    if name.startswith("hl_"):
        struct = _best_struct()
        tag = TAG_FMT.format(name=f"{name}-{struct}")
        text = patch_params(original, tag, struct, "hl_gauss", HL_SCALES[name])
    else:
        struct, tag = name, TAG_FMT.format(name=name)
        text = patch_params(original, tag, struct)
    print(f"\n[{name}] {tag}  (구조={struct}{', HL-Gauss κ=' + str(HL_SCALES[name]) if name in HL_SCALES else ''})")
    PARAMS_PATH.write_text(text, encoding="utf-8")
    t0 = time.time()
    abl._run([PYTHON, str(ROOT / "run_pipeline.py"), "5"], OUT_DIR / f"{name}.log")
    timing = json.loads(TIMING_JSON.read_text(encoding="utf-8")) if TIMING_JSON.exists() else {}
    timing[name] = round((time.time() - t0) / 60, 1)
    TIMING_JSON.write_text(json.dumps(timing, indent=2), encoding="utf-8")


def stage_report() -> None:
    import numpy as np
    import pandas as pd

    timing = json.loads(TIMING_JSON.read_text(encoding="utf-8")) if TIMING_JSON.exists() else {}
    rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
    rows = {}
    print(f"\n{'변형':<12}{'val RMSE':>10}{'hard RMSE':>11}{'hard R²':>9}{'acc':>10}{'oracle':>9}"
          f"{'ep':>5}{'HI off':>8}{'<0.90 RMSE/bias':>20}{'≥0.95 RMSE/bias':>20}{'분':>7}")
    for name in ["blk_mean", *ALL_VARIANTS]:
        d = _trained(name)
        f = d / "metrics" / "metrics.json" if d else None
        if f is None or not f.exists():
            print(f"{name:<12}  (결과 없음)")
            continue
        t = json.loads(f.read_text(encoding="utf-8"))["test"]
        h, o = t["hard"], t["oracle"]
        sel = _selected_row(d)
        p = pd.read_csv(d / "predictions" / "test_predictions_hard.csv")
        e = p.soh_pred - p.soh_true
        lo, hi = e[p.soh_true < 0.90], e[p.soh_true >= 0.95]
        rows[name] = {"val": float(sel.val_rmse), "test": h["capacity"]["rmse"]}
        label = name
        if name.startswith("hl_"):
            rest = d.name.split(f"_{name}-")[1]
            label = f"{name}({next(s for s in STRUCTS if rest.startswith(s + '_'))})"
        print(f"{label:<12}{sel.val_rmse:>10.5f}{h['capacity']['rmse']:>11.5f}{h['capacity']['r2']:>9.4f}"
              f"{h['classification']['accuracy']:>10.4%}{o['capacity']['rmse']:>9.5f}{int(sel.epoch):>5}"
              f"{sel.n_hi_off:>8.1f}{rmse(lo):>11.5f}/{lo.mean():+.4f}{rmse(hi):>11.5f}/{hi.mean():+.4f}"
              f"{timing.get(name, ''):>7}")

    print("\n=== attention 효과 (차단 − 켬, + = attention이 도움) ===")
    for off, on in (("blk_noattn", "blk_mean"), ("cat_noattn", "cat_mean")):
        if off in rows and on in rows:
            print(f"{off} − {on}: val {rows[off]['val'] - rows[on]['val']:+.5f}, "
                  f"test {rows[off]['test'] - rows[on]['test']:+.5f}")
    print("\n참고: 노이즈 수준 ΔRMSE ≈ 0.00013(seed 1개). 기준 run 1105_1827 = blk_mean. "
          "HI off = 선택 epoch의 평균 꺼진 raw HI 수(HL-Gauss가 HI 선택을 바꿨는지 확인용).")


def main() -> None:
    args = sys.argv[1:]
    known = set(STAGES) | set(ALL_VARIANTS) | {"report"}
    unknown = [a for a in args if a not in known]
    assert not unknown, f"알 수 없는 인자 {unknown} — 단계 {list(STAGES)} / 변형 {ALL_VARIANTS} / report"
    picked = [v for a in args if a in STAGES for v in STAGES[a]] + [a for a in args if a in ALL_VARIANTS]
    do_report = "report" in args or not args
    if not args:
        picked = ALL_VARIANTS
    assert BASELINE.exists(), f"기준 run 없음: {BASELINE}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    original = PARAMS_PATH.read_text(encoding="utf-8")
    for s in STRUCTS:   # 실행 전에 패치가 전부 들어맞는지 먼저 확인
        patch_params(original, "dry", s, "hl_gauss", 0.03)
    try:
        for name in picked:
            _run_variant(original, name)
    finally:
        PARAMS_PATH.write_text(original, encoding="utf-8")
        print("\nparameters.py 원복 완료(실행 전 상태로 되돌림).")
    if do_report:
        stage_report()


if __name__ == "__main__":
    main()
