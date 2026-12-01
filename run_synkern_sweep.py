"""run_synkern_sweep.py — 2026-11-25 시너지·커널 기준값 + 학습 하이퍼파라미터 민감도 스윕.

기준점 = 본문 메인 설정(데이터셋별, λ_L0 = 1e-4, n2 = 20%, seed 42) = run_ds_tune_sweep.py의
`..._dstune_l0-1e-4_n2-20_<ds>` run. 고정 설정 전체는 docs/phase1_lab/SETTINGS_SNAPSHOT_1125.md.
한 번에 한 축만 바꾸고 나머지는 기준값. 기준값 자체는 다시 돌리지 않고 기존 run을 쓴다.

단계
  probe : 학습 없이 Step 6~7 계산만 (프로세스 안에서, 데이터셋당 수 분).
          축마다 시너지 그룹 구조(그룹 수·크기·커널 수)와 커널의 raw 통제 편상관 분포,
          결합 다중공선성 제거 수를 센다. 기준과 그룹 구조가 완전히 같은 값은
          `_synkern_1125/probe.json`에 identical로 기록되고 train 단계에서 건너뛴다
          (학습 결과가 seed 고정으로 기준 run과 같아지므로).
  pre   : 커널 끔(kernel_off) — 커널 HI와 결합 다중공선성 배제를 모두 끈 상한 확인.  (3 run)
          seed 노이즈 바닥은 run_ref_sensitivity.py eps3 seed 43/44 run을 재사용한다(추가 학습 없음).
  train : 아래 GRID 전체.
  report: 데이터셋별 표(val로 해석, test는 보고). 기준 대비 Δ와 seed 노이즈 바닥(sd)을 같이 출력.

2026-11-27 추가 — 구성요소 매트릭스 (커널 L0가 걸린 현 구조에서 9/11 2×2×2 매트릭스를 다시 세움)
  extract : noscen 데이터(assign none + tile_scope zone) Step 4 강제 재추출. 그룹(lfp/ncm)당 1회.
            기존 `_noscen_tilezone` 폴더는 9/09 추출본이라 다시 뽑는다(step_4_result 있으면 생략).
            이어서 형태 HI 6개(morph_*_dtw/frec)를 scen 값으로 덮어쓴다(방식 B, 2026-11-27).
            형태 HI는 "그 시나리오의 첫 유효 세그먼트"를 BOL 기준 곡선으로 쓰므로(logics.py
            _apply_batched_morph_distances) 라벨을 끄면 존별 기준이 방향별 하나로 바뀌어 위치
            차이가 섞인다. B는 이 6개를 scen과 같게 둬서 게이트·라벨만 다른 비교로 만든다.
            덮어쓴 폴더에는 morph_from_scen.json 표시가 남는다.
  check   : scen/noscen 세그먼트가 라벨 말고 63개 HI 전부 같은지(창 위치·HI 값) 셀 단위로 검사.
  matrix  : 아래 칸 × --seeds. 커널을 켠 칸은 결합 다중공선성 배제 끔(1.01).
              C0 kernel_off   : scen, 커널 없음                         (= pre의 kernel_off)
              C1 comb_red=off : scen, 시너지 그룹 커널                   (= train의 comb_red=off)
              C2 rand_group   : scen, 무작위 그룹 커널(v-ctrl, 크기 분포 유지, 셔플 seed = 모델 seed)
              C3 noscen_off   : noscen, 커널 없음
              C4 noscen_kern  : noscen, 시너지 그룹 커널
            seed는 모델 초기화만 바꾸고 셀 분할은 42 고정(run_ref_sensitivity 관례).

2026-11-28 추가 — K 매트릭스 (9/11 "커널 이득"의 세 후보 원인 분리: 헤드·raw λ·커널 L0)
  (11/30) K12~K14 = 교차 시나리오 커널(FIXED_KERNEL_SCOPE = "cross"): K12 mlp·6.3e-3·L0 없음,
            K13 trm·1e-4·L0 없음, K14 trm·1e-4·L0 있음. 커널 열 xfree/xpen. 실행: `kmatrix k12 k13 k14`.
  kmatrix : 헤드 {trm, mlp} × raw λ {1e-4, 6.3e-3(9/11 auto 값)} × 커널 {끔, 켬+L0, 켬+L0 없음}.
            scen 고정, 커널 켠 칸은 결합 배제 끔(1.01). 커널 L0 없음 = FIXED_KERNEL_L0_SCALE 0.0.
            K0 = C0(kernel_off), K1 = C1(comb_red=off)는 기존 run 재사용 → 데이터셋당 새 run 10개.
            순서는 데이터셋 바깥 루프 MIT → HUST → TJU. 커널 이득 = 같은 헤드·λ의 켬 − 끔.
            K11(mlp, 6.3e-3, 커널 L0 없음)이 9/11 조건 재현 칸.

축(GRID) — 기준값은 괄호
  max_group (4)    : 2, 3, 5, 6           ACTIVE_MAX_GROUP_SIZE
  min_pc    (0.02) : 0, 0.05, 0.10, 0.15  FIXED_MIN_PARTIAL_CORR
  min_rawpc (0.1)  : 0, 0.2, 0.3, 0.4     FIXED_MIN_RAW_PARTIAL_CORR
  comb_red  (0.95) : 0.90, 0.98, off      FIXED_COMBINED_REDUNDANCY_THRESHOLD (off = 1.01, 제거 0건)
  syn_red   (0.9)  : 0.80, 0.95           ACTIVE_SYNERGY_REDUNDANCY_THRESHOLD
  lr        (2e-4) : 5e-5, 1e-4, 5e-4, 1e-3
  wd        (1e-3) : 0, 1e-4, 1e-2, 5e-2  (AdamW라 게이트 log α에도 걸린다)
  dropout   (0.2)  : 0, 0.1, 0.3, 0.5

실행: python run_synkern_sweep.py probe                    # 먼저 (학습 없음)
      python run_synkern_sweep.py pre mit                  # 커널 끔 상한
      python run_synkern_sweep.py train lr dropout mit     # 축·데이터셋 골라서
      python run_synkern_sweep.py train                    # 전체
      python run_synkern_sweep.py report
      python run_synkern_sweep.py train --dry              # 실행 목록·예상 시간만
      python run_synkern_sweep.py extract                  # 매트릭스: noscen 데이터 재추출
      python run_synkern_sweep.py check
      python run_synkern_sweep.py matrix                   # seed 42 (C2~C4 신규)
      python run_synkern_sweep.py matrix --seeds=43,44     # C0~C4 추가 seed
      python run_synkern_sweep.py report matrix
      python run_synkern_sweep.py kmatrix --dry            # K 매트릭스 실행 목록
      python run_synkern_sweep.py kmatrix                  # MIT → HUST → TJU
      python run_synkern_sweep.py report kmatrix
로그: model_lib/results/p1v2_runs/_synkern_1125/<태그>.log
실행 중에는 parameters.py를 패치했다가 끝나면 원복한다. 다른 run_pipeline.py가 돌고 있으면 시작하지 않는다.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

from pathlib import Path

import run_ds_tune_sweep as sweep
import run_hi63_union_scen_tr_sweep as base

ROOT, PARAMS_PATH, PYTHON = base.ROOT, base.PARAMS_PATH, base.PYTHON
RUNS_DIR = ROOT / "model_lib" / "results" / "p1v2_runs"
OUT_DIR = RUNS_DIR / "_synkern_1125"
TIMING_JSON = OUT_DIR / "timing.json"
PROBE_JSON = OUT_DIR / "probe.json"

DATASETS = ("MIT", "HUST", "TJU")
# 명시할 때만 도는 추가 기준점: POOLED = MIT+HUST 합친 모델(1105_1827, λ_L0 2.37e-4, n2 20%)
EXTRA_DATASETS = ("POOLED",)
POOLED_TAG = "hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20"
MAIN_L0, MAIN_N2 = 1e-4, 0.20
# 기준 run 소요 시간(분) — 예상 시간 계산용 (ds_tune timing.json, POOLED는 1105_1827 실측)
MIN_PER_RUN = {"MIT": 130, "HUST": 161, "TJU": 55, "POOLED": 281}

# 축: (parameters.py 정규식, 치환 형식, 기준값, 스윕 값, 그룹 구조에 영향 주는 축인지)
GRID = {
    "max_group": (r"^ACTIVE_MAX_GROUP_SIZE = \d+", "ACTIVE_MAX_GROUP_SIZE = {v}", 4, (2, 3, 5, 6), True),
    "min_pc": (r"^FIXED_MIN_PARTIAL_CORR = [0-9.]+", "FIXED_MIN_PARTIAL_CORR = {v}", 0.02,
               (0.0, 0.05, 0.10, 0.15), True),
    "min_rawpc": (r"^FIXED_MIN_RAW_PARTIAL_CORR = \S+", "FIXED_MIN_RAW_PARTIAL_CORR = {v}", 0.1,
                  (0.0, 0.2, 0.3, 0.4), True),
    "comb_red": (r"^FIXED_COMBINED_REDUNDANCY_THRESHOLD = [0-9.]+", "FIXED_COMBINED_REDUNDANCY_THRESHOLD = {v}",
                 0.95, (0.90, 0.98, 1.01), True),
    "syn_red": (r"^ACTIVE_SYNERGY_REDUNDANCY_THRESHOLD = [0-9.]+", "ACTIVE_SYNERGY_REDUNDANCY_THRESHOLD = {v}",
                0.9, (0.80, 0.95), True),
    "lr": (r'^(\s*)"lr": [0-9.e+-]+,', r'\g<1>"lr": {v!r},', 2e-4, (5e-5, 1e-4, 5e-4, 1e-3), False),
    "wd": (r'^(\s*)"weight_decay": [0-9.e+-]+,', r'\g<1>"weight_decay": {v!r},', 1e-3,
           (0.0, 1e-4, 1e-2, 5e-2), False),
    "dropout": (r'^(\s*)"dropout": [0-9.]+,', r'\g<1>"dropout": {v!r},', 0.2, (0.0, 0.1, 0.3, 0.5), False),
}


# 구성요소 매트릭스 — (C 번호, 축, 값). 축 "matrix"의 값은 아래 MATRIX_CELLS 키
MATRIX_CELLS = {
    "rand_group": {"kernel": True, "assign": None, "shuffle": True},
    "noscen_off": {"kernel": False, "assign": "none", "shuffle": False},
    "noscen_kern": {"kernel": True, "assign": "none", "shuffle": False},
}
MATRIX = (("C0", "kernel_off", 1), ("C1", "comb_red", 1.01), ("C2", "matrix", "rand_group"),
          ("C3", "matrix", "noscen_off"), ("C4", "matrix", "noscen_kern"))
NOSCEN_AXIS = {"assign": "none", "tile_scope": "zone"}

# K 매트릭스 — 칸: (헤드, raw λ, 커널 모드). 커널 모드 off | pen(L0 있음) | free(L0 없음)
STRONG_L0 = 6.3e-3   # 9/11 매트릭스 당시 auto λ
KCELLS = {
    "K0": ("transformer", MAIN_L0, "off"), "K1": ("transformer", MAIN_L0, "pen"),
    "K2": ("transformer", MAIN_L0, "free"),
    "K3": ("transformer", STRONG_L0, "off"), "K4": ("transformer", STRONG_L0, "pen"),
    "K5": ("transformer", STRONG_L0, "free"),
    "K6": ("mlp", MAIN_L0, "off"), "K7": ("mlp", MAIN_L0, "pen"), "K8": ("mlp", MAIN_L0, "free"),
    "K9": ("mlp", STRONG_L0, "off"), "K10": ("mlp", STRONG_L0, "pen"), "K11": ("mlp", STRONG_L0, "free"),
    # 2026-11-30 교차 시나리오 커널(FIXED_KERNEL_SCOPE = "cross", 9/11 방식). x = cross
    "K12": ("mlp", STRONG_L0, "xfree"),            # K11 짝 — 9/11 최근접 재현
    "K13": ("transformer", MAIN_L0, "xfree"),      # K2 짝
    "K14": ("transformer", MAIN_L0, "xpen"),       # K1 짝
}
KREUSE = {"K0": ("kernel_off", 1), "K1": ("comb_red", 1.01)}   # 기존 run과 설정이 같은 칸


def _vstr(v) -> str:
    if isinstance(v, str):
        return v
    if v == 1.01:
        return "off"
    if isinstance(v, float) and v != 0 and (abs(v) < 1e-2):
        return f"{v:.0e}".replace("e-0", "e-")
    return f"{v:g}"


def main_cfg(ds: str) -> dict:
    if ds == "POOLED":
        return {**base.BASE, "datasets": ["MIT", "HUST"], "tag": POOLED_TAG}
    return sweep._cfg(ds, MAIN_L0, MAIN_N2)


def _base(ds: str):
    """기준 run (dir, row). POOLED 기준은 1105라 ds_tune의 SINCE(1109)를 잠시 낮춰 찾는다."""
    old = sweep.SINCE
    sweep.SINCE = "1105" if ds == "POOLED" else old
    try:
        return sweep._run_dir(main_cfg(ds)), sweep._row(main_cfg(ds))
    finally:
        sweep.SINCE = old


def _cfg(ds: str, axis: str, v, seed: int = 42) -> dict:
    cfg = main_cfg(ds)
    cfg["main_tag"] = cfg["tag"]
    cfg["axis"], cfg["value"], cfg["seed"], cfg["ds"] = axis, v, seed, ds
    cfg["tag"] = f"{cfg['tag']}_sk-{axis}-{_vstr(v)}"
    if axis == "kmatrix":
        head, lam, mode = KCELLS[v]
        cfg["lambda_l0"] = lam
        cfg["tag"] = (f"{cfg['main_tag']}_sk-km-{'trm' if head == 'transformer' else head}"
                      f"-l0{'6.3e-3' if lam == STRONG_L0 else _vstr(lam)}-k{mode}")
    return cfg


def _kcfg(ds: str, c: str, seed: int = 42) -> dict:
    """K 칸 → cfg. K0/K1은 기존 축(kernel_off, comb_red=off) 태그를 그대로 써서 run을 재사용."""
    return _cfg(ds, *KREUSE[c], seed) if c in KREUSE else _cfg(ds, "kmatrix", c, seed)


def _ref_groups_json(ds: str) -> Path:
    """무작위 그룹(v-ctrl)이 크기 분포를 빌려 올 시너지 그룹 json = 기준 run의 Step 6 산출물."""
    d, _ = _base(ds)
    return d / f"synergy_groups_{main_cfg(ds)['tag']}_groups.json"


def _patch_noscen(text: str) -> str:
    """ACTIVE_AXIS_CONFIG에 assign none + tile_scope zone을 넣는다. tile_scope를 빼면
    q_frac_wide가 assign none에 full 타일링을 자동으로 붙여 세그먼트 배치까지 바뀐다."""
    m = re.search(r'^(\s*)"offset_amp": [0-9.]+,.*$', text, flags=re.M)
    assert m, "ACTIVE_AXIS_CONFIG offset_amp 라인을 못 찾음"
    extra = "".join(f'\n{m.group(1)}"{k}": "{v}",' for k, v in NOSCEN_AXIS.items())
    return text[:m.end()] + extra + text[m.end():]


def _kernel_off(text: str) -> str:
    # 빈 문자열 = 커널 pkl·결합 다중공선성 json을 학습·평가 모두 쓰지 않음
    # (train.py/test.py가 falsy면 건너뛴다. None이면 자동 경로·레거시 pkl로 폴백하므로 None은 안 됨)
    text = base._sub(text, r"^ACTIVE_KERNEL_FEATURES_PKL = \S+", 'ACTIVE_KERNEL_FEATURES_PKL = ""',
                     "ACTIVE_KERNEL_FEATURES_PKL")
    return base._sub(text, r"^ACTIVE_COMBINED_REDUNDANCY_JSON = \S+", 'ACTIVE_COMBINED_REDUNDANCY_JSON = ""',
                     "ACTIVE_COMBINED_REDUNDANCY_JSON")


def patch_params(text: str, cfg: dict) -> str:
    text = sweep.patch_params(text, cfg)
    text = base._sub(text, r"^ACTIVE_SEED = \S+", f"ACTIVE_SEED = {cfg.get('seed', 42)}", "ACTIVE_SEED")
    text = base._sub(text, r"^ACTIVE_SPLIT_SEED = \S+", "ACTIVE_SPLIT_SEED = 42", "ACTIVE_SPLIT_SEED")
    axis = cfg["axis"]
    if axis == "kernel_off":
        return _kernel_off(text)
    if axis == "matrix":
        cell = MATRIX_CELLS[cfg["value"]]
        if cell["assign"] == "none":
            text = _patch_noscen(text)
        if not cell["kernel"]:
            return _kernel_off(text)
        text = base._sub(text, GRID["comb_red"][0], GRID["comb_red"][1].format(v=1.01), "comb_red")
        if cell["shuffle"]:
            text = base._sub(text, r"^FIXED_SYNERGY_SHUFFLE_FROM = \S+",
                             f"FIXED_SYNERGY_SHUFFLE_FROM = {str(_ref_groups_json(cfg['ds'])).replace(chr(92), '/')!r}",
                             "FIXED_SYNERGY_SHUFFLE_FROM")
            text = base._sub(text, r"^FIXED_SHUFFLE_SEED = \S+", f"FIXED_SHUFFLE_SEED = {cfg.get('seed', 42)}",
                             "FIXED_SHUFFLE_SEED")
        return text
    if axis == "kmatrix":
        head, _lam, mode = KCELLS[cfg["value"]]   # λ는 cfg["lambda_l0"]로 sweep.patch_params가 넣음
        text = base._sub(text, r'("regression_model": )"[a-z_]+"(,)', rf'\g<1>"{head}"\g<2>',
                         '"regression_model"', 0)
        if mode == "off":
            return _kernel_off(text)
        text = base._sub(text, GRID["comb_red"][0], GRID["comb_red"][1].format(v=1.01), "comb_red")
        text = base._sub(text, r"^FIXED_KERNEL_L0_SCALE = \S+",
                         f"FIXED_KERNEL_L0_SCALE = {1.0 if mode in ('pen', 'xpen') else 0.0}", "FIXED_KERNEL_L0_SCALE")
        return base._sub(text, r'^FIXED_KERNEL_SCOPE = "[a-z]+"',
                         f'FIXED_KERNEL_SCOPE = "{"cross" if mode.startswith("x") else "own"}"', "FIXED_KERNEL_SCOPE")
    pat, fmt, *_ = GRID[axis]
    return base._sub(text, pat, fmt.format(v=cfg["value"]), axis)


# ----------------------------------------------------------------- probe ----

def _import_path(name: str, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _data_dirs(ds: str) -> tuple[str, str]:
    import parameters as P
    axis_dir = P.DATA_4_HI_ROOT / "q_frac_ref" / (P._qfref_axis_tag(P.ACTIVE_AXIS_CONFIG)
                                                   + ("_ncm" if ds in base.NCM_DATASETS else ""))
    return str(axis_dir / "cycle").replace("\\", "/"), str(axis_dir / "seg").replace("\\", "/")


def probe(datasets: list[str]) -> None:
    """Step 6~7 계산만 프로세스 안에서 돌려 각 축 값의 구조 변화를 센다."""
    import numpy as np
    from types import SimpleNamespace
    import parameters as P

    # 기준 축 설정이 메인(n2 20%, N 2)과 같은지 확인 — 데이터 폴더가 같아야 한다
    assert abs(P.ACTIVE_AXIS_CONFIG["n2"] - MAIN_N2) < 1e-9 and P.ACTIVE_AXIS_CONFIG["n_samples"] == 2, \
        "parameters.py 축이 메인 설정(n2 0.20, N 2)이 아님"
    os.environ["SOH_EXCLUDE_STAT_LEAK"], os.environ["SOH_EXCLUDE_DQDV_LEAK"] = P.N_HI_TO_ENV[63]
    syn = _import_path("synergy", ROOT / "6_synergy" / "synergy.py")
    ker = _import_path("kernel", ROOT / "7_kernel" / "kernel.py")

    syn_axes = {"max_group": "max_group_size", "min_pc": "min_partial_corr", "syn_red": "redundancy_threshold"}
    base_syn = dict(max_group_size=4, min_partial_corr=0.02, redundancy_threshold=0.9,
                    prefilter_top_m=P.FIXED_PREFILTER_TOP_M)
    out = json.loads(PROBE_JSON.read_text(encoding="utf-8")) if PROBE_JSON.exists() else {}

    for ds in datasets:
        t0 = time.time()
        data_dir, seg_dir = _data_dirs(ds)
        la = SimpleNamespace(data_dir=data_dir, seg_data_dir=seg_dir, datasets=[ds], split_seed=42,
                             axis_config=json.dumps(P.ACTIVE_AXIS_CONFIG), seg_axis=P.FIXED_SEG_AXIS)
        xs, ys, sc, spec, _names, _ = syn._load_all_scenarios(la)
        xk, yk, sck, _, _ = ker._load_train_split(la)
        n_scen = len(spec.scenario_names)
        print(f"\n[{ds}] train 세그먼트 {len(ys):,}, 시나리오 {n_scen}  ({time.time() - t0:.0f}s 로드)", flush=True)

        def groups_for(kw):
            res = {}
            for s in range(n_scen):
                m = sc == s
                g = syn.build_groups(xs[m], ys[m], **kw)
                g.sort(key=lambda d: -abs(d["scores"][0]))
                res[s] = [d["members"] for d in g]
            return res

        def summary(gr):
            sizes = [len(m) for v in gr.values() for m in v]
            return {"n_groups": len(sizes), "n_kernel_cand": sum(1 for z in sizes if z >= 2),
                    "size_hist": np.bincount(sizes, minlength=7).tolist()[1:],
                    "n_members_grown": int(sum(sizes))}

        base_groups = groups_for(base_syn)
        # 재현 확인: 기준 run에 저장된 groups json과 같아야 한다
        ref = sweep._run_dir(main_cfg(ds))
        ref_json = next(ref.glob("synergy_groups_*.json"), None) if ref else None
        if ref_json:
            saved = json.loads(ref_json.read_text(encoding="utf-8"))
            same = all(saved[f"seg_{s}_groups"] == base_groups[s] for s in range(n_scen))
            print(f"[{ds}] 기준 run 그룹 재현: {'일치' if same else '불일치 — 확인 필요'} ({ref.name[:9]})")
        res = {"base": summary(base_groups), "axes": {}}
        print(f"[{ds}] 기준 그룹: {res['base']}")

        for axis, key in syn_axes.items():
            for v in GRID[axis][3]:
                gr = groups_for({**base_syn, key: v})
                ident = all(gr[s] == base_groups[s] for s in range(n_scen))
                res["axes"][f"{axis}={_vstr(v)}"] = {**summary(gr), "identical": ident}
                print(f"  {axis}={_vstr(v):<6} {summary(gr)}  identical={ident}", flush=True)

        # 기준 그룹으로 커널 적합 → raw 통제 편상관, 결합 다중공선성 수
        pcs, r2s, red = [], [], {t: 0 for t in (0.90, 0.95, 0.98)}
        for s in range(n_scen):
            m = sck == s
            x, y = xk[m], yk[m]
            preds = []
            for mem in base_groups[s]:
                if len(mem) < 2:
                    continue
                model, r2 = ker._fit_group_kernel(x[:, mem], y, P.FIXED_KERNEL_ALPHA, P.FIXED_KERNEL_GAMMA,
                                                  P.FIXED_KERNEL_N_COMPONENTS, 42)
                kp = model.predict(x[:, mem])
                pcs.append(abs(ker._raw_conditioned_partial_corr(y, kp, x[:, mem])))
                r2s.append(r2)
                preds.append(kp)
            allx = np.column_stack([x] + preds) if preds else x
            sd = allx.std(0)
            corr = np.nan_to_num(np.corrcoef(allx[:, sd > 1e-12], rowvar=False))
            idx = np.where(sd > 1e-12)[0]
            tc = np.nan_to_num(np.array([abs(np.corrcoef(allx[:, i], y)[0, 1]) for i in idx]))
            n = len(idx)
            for t in red:
                edges = [(i, j) for i in range(n) for j in range(i + 1, n) if abs(corr[i, j]) >= t]
                deg = np.zeros(n)
                for i, j in edges:
                    deg[i] += 1
                    deg[j] += 1
                red[t] += len(ker._resolve_redundancy_losers(edges, deg, tc))
        pcs = np.array(pcs)
        res["kernel"] = {
            "n": int(len(pcs)), "rawpc_min": float(pcs.min()), "rawpc_p10": float(np.percentile(pcs, 10)),
            "rawpc_med": float(np.median(pcs)), "train_r2_med": float(np.median(r2s)),
            "rejected_at": {f"{t:g}": int((pcs < t).sum()) for t in (0.1, 0.2, 0.3, 0.4)},
            "comb_red_removed": {f"{t:g}": v for t, v in red.items()},
        }
        # min_rawpc·comb_red는 그룹 구조를 안 바꾸므로 "기준과 같은 결과"는 탈락 수로 판단
        for v in GRID["min_rawpc"][3]:
            same = int((pcs < v).sum()) == int((pcs < 0.1).sum())
            res["axes"][f"min_rawpc={_vstr(v)}"] = {"rejected": int((pcs < v).sum()), "identical": same}
        print(f"[{ds}] 커널 {res['kernel']}")
        print(f"[{ds}] probe 끝 ({time.time() - t0:.0f}s)", flush=True)
        out[ds] = res
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        PROBE_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nsaved {PROBE_JSON}")


# ----------------------------------------------------------------- build / run ----

def _identical(ds: str, axis: str, v) -> bool:
    if not PROBE_JSON.exists():
        return False
    p = json.loads(PROBE_JSON.read_text(encoding="utf-8")).get(ds, {}).get("axes", {})
    return bool(p.get(f"{axis}={_vstr(v)}", {}).get("identical", False))


def _values(axis: str, only: dict) -> tuple:
    vals = GRID[axis][3]
    return tuple(v for v in vals if _vstr(v) in only[axis]) if axis in only else vals


def build(stages: list[str], axes: list[str], datasets: list[str], only: dict) -> tuple[list[dict], list[dict]]:
    exps, skipped = [], []
    for ds in datasets:
        if "pre" in stages:
            exps.append(_cfg(ds, "kernel_off", 1))
        if "train" in stages:
            for axis in axes:
                for v in _values(axis, only):
                    e = _cfg(ds, axis, v)
                    (skipped if _identical(ds, axis, v) else exps).append(e)
    return exps, skipped


def build_matrix(datasets: list[str], cells: list[str], seeds: list[int]) -> list[dict]:
    """seed가 바깥 루프 — 앞 seed가 전 데이터셋에서 먼저 끝나게."""
    return [_cfg(ds, axis, v, seed) for seed in seeds for ds in datasets
            for c, axis, v in MATRIX if c.lower() in cells]


def build_kmatrix(datasets: list[str], cells: list[str], seeds: list[int]) -> list[dict]:
    """데이터셋 바깥 루프(MIT → HUST → TJU) — 한 데이터셋이 다 끝나야 다음으로."""
    order = [d for d in ("MIT", "HUST", "TJU") if d in datasets]
    return [_kcfg(ds, c, seed) for ds in order for seed in seeds for c in KCELLS if c.lower() in cells]


def _noscen_axis_dir(ds: str) -> Path:
    import parameters as P
    tag = P._qfref_axis_tag({**P.ACTIVE_AXIS_CONFIG, **NOSCEN_AXIS})
    return P.DATA_4_HI_ROOT / "q_frac_ref" / (tag + ("_ncm" if ds in base.NCM_DATASETS else ""))


def _scen_axis_dir(ds: str) -> Path:
    return Path(_data_dirs(ds)[0]).parent


MORPH_COLS = [f"morph_{c}_{k}" for c in ("vt", "vq", "ve") for k in ("dtw", "frec")]
MORPH_MARK = "morph_from_scen.json"
_SEG_KEY = ["cycle", "_dir", "q_frac_lo", "q_frac_hi"]


def _extracted(ds: str) -> bool:
    # step_4_result/는 2026-09-29 이후 Step 4만 남긴다 — 9/09 옛 추출본에는 없다
    return (_noscen_axis_dir(ds) / "step_4_result").is_dir()


def _morph_fixed(ds: str) -> bool:
    f = _noscen_axis_dir(ds) / MORPH_MARK
    return f.exists() and ds in json.loads(f.read_text(encoding="utf-8")).get("datasets", {})


def morph_fix(ds: str) -> None:
    """방식 B — noscen seg pkl의 형태 HI 6개를 같은 세그먼트(사이클·방향·창 위치)의 scen 값으로 교체.
    행 순서·다른 열은 그대로 두고, 1:1 대응이 안 되는 셀이 하나라도 있으면 아무것도 쓰기 전에 멈춘다."""
    import pandas as pd
    a_dir, b_dir = _scen_axis_dir(ds) / "seg" / ds, _noscen_axis_dir(ds) / "seg" / ds
    cells = sorted(f.name for f in b_dir.glob("*.pkl"))
    assert cells and all((a_dir / c).exists() for c in cells), f"[{ds}] scen/noscen 셀 목록 불일치"
    new, changed = {}, 0
    for c in cells:
        a, b = pd.read_pickle(a_dir / c), pd.read_pickle(b_dir / c)
        ka = a.assign(_dir=a.seg_name.str[:3])[_SEG_KEY + MORPH_COLS]
        kb = b.assign(_dir=b.seg_name.str[:3], _row=range(len(b)))[_SEG_KEY + ["_row"]]
        m = kb.merge(ka, on=_SEG_KEY, how="left", validate="one_to_one", indicator=True)
        assert len(a) == len(b) and (m["_merge"] == "both").all(), f"[{ds}/{c}] 세그먼트 1:1 대응 실패"
        m = m.sort_values("_row")
        out = b.copy()
        for k in MORPH_COLS:
            vals = m[k].to_numpy()
            changed += int((~((out[k].to_numpy() == vals) | (pd.isna(out[k].to_numpy()) & pd.isna(vals)))).sum())
            out[k] = vals.astype(out[k].dtype)
        new[c] = out
    for c, out in new.items():   # 전부 대응 확인된 뒤에만 쓴다
        out.to_pickle(b_dir / c)
    f = _noscen_axis_dir(ds) / MORPH_MARK
    mark = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"cols": MORPH_COLS, "datasets": {}}
    mark["datasets"][ds] = {"cells": len(new), "values_changed": changed, "date": time.strftime("%Y-%m-%d %H:%M")}
    f.write_text(json.dumps(mark, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[morph] {ds}: 셀 {len(new)}, 교체된 값 {changed:,}개 → {f.name}")


def extract(original: str, datasets: list[str], dry: bool) -> None:
    """noscen(assign none + tile_scope zone) 데이터를 Step 4만 강제 재추출. 그룹(lfp/ncm)당 1회."""
    reps = {}
    for ds in datasets:
        reps.setdefault("ncm" if ds in base.NCM_DATASETS else "lfp", ds)
    for group, ds in reps.items():
        d = _noscen_axis_dir(ds)
        if _extracted(ds):
            print(f"[extract] {group}: 이미 추출됨 — 생략 ({d.name})")
            continue
        print(f"[extract] {group}: Step 4 강제 재추출 → {d.name}")
        if dry:
            continue
        cfg = _cfg(ds, "matrix", "noscen_off")
        text = patch_params(original, cfg)
        text = base._sub(text, r"^ACTIVE_FROM_STEP = \d+", "ACTIVE_FROM_STEP = 4", "ACTIVE_FROM_STEP")
        text = base._sub(text, r"^ACTIVE_FORCE_EXTRACT = (True|False)", "ACTIVE_FORCE_EXTRACT = True",
                         "ACTIVE_FORCE_EXTRACT")
        PARAMS_PATH.write_text(text, encoding="utf-8")
        t0 = time.time()
        import run_ablation_kernelroute_ckptrule as abl
        abl._run([PYTHON, str(ROOT / "run_pipeline.py"), "4", "--to-step", "4"],
                 OUT_DIR / f"extract_noscen_{group}.log")
        print(f"[extract] {group} 끝 ({(time.time() - t0) / 60:.1f}분)")
        assert _extracted(ds), f"{d}/step_4_result 가 안 생김 — 로그 확인"
    if dry:
        return
    for ds in datasets:
        if _morph_fixed(ds):
            print(f"[morph] {ds}: 이미 교체됨 — 생략")
        else:
            morph_fix(ds)


def check(datasets: list[str]) -> bool:
    """scen/noscen 세그먼트가 라벨(scen·seg_name·zone·segment_id) 말고 전부 같은지 셀마다 비교."""
    import numpy as np
    import pandas as pd
    ok_all = True
    for ds in datasets:
        a_dir, b_dir = _scen_axis_dir(ds) / "seg" / ds, _noscen_axis_dir(ds) / "seg" / ds
        cells = sorted(f.name for f in a_dir.glob("*.pkl"))
        missing = [c for c in cells if not (b_dir / c).exists()]
        bad, max_diff, n_rows = [], 0.0, 0
        for c in cells:
            if c in missing:
                continue
            a, b = pd.read_pickle(a_dir / c), pd.read_pickle(b_dir / c)
            for df in (a, b):
                df["_dir"] = df.seg_name.str[:3]
            key = ["cycle", "_dir", "q_frac_lo", "q_frac_hi"]
            a = a.sort_values(key).reset_index(drop=True)
            b = b.sort_values(key).reset_index(drop=True)
            n_rows += len(a)
            if len(a) != len(b) or not a[["cycle", "_dir"]].equals(b[["cycle", "_dir"]]):
                bad.append(c)
                continue
            cols = [k for k in a.columns if k not in ("scen", "segment_id") and k in b.columns
                    and np.issubdtype(a[k].dtype, np.number)]
            diff = max(float(np.nanmax(np.abs(a[k].to_numpy(float) - b[k].to_numpy(float)), initial=0.0))
                       for k in cols)
            nan_same = all((a[k].isna() == b[k].isna()).all() for k in cols)
            max_diff = max(max_diff, diff)
            if diff > 1e-9 or not nan_same:
                bad.append(c)
        ok = not bad and not missing and _morph_fixed(ds)
        ok_all &= ok
        print(f"[check] {ds}: 셀 {len(cells)}, 행 {n_rows:,}, 누락 {len(missing)}, 불일치 {len(bad)}, "
              f"최대 차이 {max_diff:.2e}, 형태 HI 교체 {'됨' if _morph_fixed(ds) else '안 됨'} → "
              f"{'일치' if ok else '불일치 — ' + ', '.join((missing + bad)[:5]) if (missing or bad) else '불일치(교체 안 됨)'}")
    return ok_all


def _run_dir(cfg: dict):
    runs = [d for d in sorted(RUNS_DIR.glob(f"*_p1v2_{cfg['tag']}_seed{cfg.get('seed', 42)}"))
            if d.name[:4] >= "1125" and (d / "metrics" / "metrics.json").exists()]
    return runs[-1] if runs else None


def _run(original: str, cfg: dict) -> None:
    fs = base.from_step_for(cfg)
    print(f"\n{'=' * 70}\n{cfg['tag']}  ({cfg['axis']}={_vstr(cfg['value'])}, from_step={fs})\n{'=' * 70}")
    text = patch_params(original, cfg)
    text = base._sub(text, r"^ACTIVE_FROM_STEP = \d+", f"ACTIVE_FROM_STEP = {fs}", "ACTIVE_FROM_STEP")
    PARAMS_PATH.write_text(text, encoding="utf-8")
    t0 = time.time()
    import run_ablation_kernelroute_ckptrule as abl   # 로그 저장 + 실패 시 중단
    key = cfg["tag"] + ("" if cfg.get("seed", 42) == 42 else f"_seed{cfg['seed']}")
    abl._run([PYTHON, str(ROOT / "run_pipeline.py"), str(fs)], OUT_DIR / f"{key}.log")
    timing = json.loads(TIMING_JSON.read_text(encoding="utf-8")) if TIMING_JSON.exists() else {}
    timing[key] = round((time.time() - t0) / 60, 1)
    TIMING_JSON.write_text(json.dumps(timing, indent=2), encoding="utf-8")


# ----------------------------------------------------------------- report ----

def report(axes: list[str], datasets: list[str], only: dict) -> None:
    import numpy as np
    for ds in datasets:
        b = _base(ds)[1]
        noise = []   # seed 43/44 (run_ref_sensitivity eps3)
        for s in (43, 44):
            d = sorted(RUNS_DIR.glob(f"*_p1v2_{main_cfg(ds)['tag']}_refsens-eps3_seed{s}"))
            if d:
                t = json.loads((d[-1] / "metrics" / "metrics.json").read_text(encoding="utf-8"))["test"]
                noise.append(t["hard"]["capacity"]["rmse"])
        tests = [b["test"]] + noise if b else noise
        sd = float(np.std(tests, ddof=1)) if len(tests) > 1 else float("nan")
        print(f"\n=== {ds}  기준 val {b['val'] * 100:.3f}% test {b['test'] * 100:.3f}%  "
              f"(seed 노이즈 sd {sd * 100:.3f}%p, n={len(tests)}) ===" if b else f"\n=== {ds} 기준 run 없음 ===")
        print(f"{'axis=value':<20}{'val':>8}{'test':>8}{'Δtest':>8}{'/sd':>6}{'chg':>8}{'dis':>8}{'HI on':>7}{'ep':>5}")
        rows = [("kernel_off", 1)] + [(a, v) for a in axes for v in _values(a, only)]
        for axis, v in rows:
            key = f"{axis}={_vstr(v)}" if axis != "kernel_off" else "kernel_off"
            if axis != "kernel_off" and _identical(ds, axis, v):
                print(f"{key:<20}  (기준과 같은 그룹 구조 — 학습 생략)")
                continue
            d = _run_dir(_cfg(ds, axis, v))
            if d is None:
                print(f"{key:<20}  (결과 없음)")
                continue
            r = sweep._row({"tag": _cfg(ds, axis, v)["tag"]})
            dt = (r["test"] - b["test"]) if b else float("nan")
            print(f"{key:<20}{r['val'] * 100:>8.3f}{r['test'] * 100:>8.3f}{dt * 100:>+8.3f}"
                  f"{(f'{dt / sd:+6.1f}' if sd == sd else '     -')}"
                  f"{r['chg'] * 100:>8.3f}{r['dis'] * 100:>8.3f}{r['hi_on']:>7.1f}{r['ep']:>5}")


def _row_dir(d) -> dict | None:
    """seed≠42 run도 같은 형식으로 — sweep._row는 태그로만 찾으므로 디렉터리 직접 지정판."""
    f = d / "metrics" / "metrics.json"
    if not f.exists():
        return None
    t = json.loads(f.read_text(encoding="utf-8"))["test"]
    sel = sweep._selected_row(d)
    return {"test": t["hard"]["capacity"]["rmse"],
            "val": float(sel.val_rmse) if sel is not None else float("nan"),
            "hi_on": 63 - float(sel.n_hi_off) if sel is not None and "n_hi_off" in sel else float("nan")}


MATRIX_NAMES = {"C0": "scen · 커널 없음", "C1": "scen · 시너지 커널", "C2": "scen · 무작위 그룹 커널",
                "C3": "noscen · 커널 없음", "C4": "noscen · 시너지 커널", "old": "옛 메인 (커널 + 배제 0.95)"}


def report_matrix(datasets: list[str]) -> None:
    """칸별 seed 평균 ± sd. Δ는 C0(scen, 커널 없음) 평균 대비. 참고로 옛 메인(커널 + 배제 0.95)도 같이."""
    import numpy as np
    for ds in datasets:
        stats = {}
        for c, axis, v in MATRIX:
            ds_rows = []
            for seed in (42, 43, 44):
                d = _run_dir(_cfg(ds, axis, v, seed))
                if d is not None:
                    ds_rows.append(_row_dir(d))
            stats[c] = [r for r in ds_rows if r]
        old = [_base(ds)[0]] + [g[-1] for s in (43, 44)
                                for g in [sorted(RUNS_DIR.glob(f"*_p1v2_{main_cfg(ds)['tag']}_refsens-eps3_seed{s}"))]
                                if g]
        stats["old"] = [r for r in (_row_dir(d) for d in old if d is not None) if r]
        ref = np.mean([r["test"] for r in stats["C0"]]) * 100 if stats["C0"] else float("nan")
        print(f"\n=== 매트릭스 {ds}  (test hard RMSE %, seed 평균 ± sd, Δ는 C0 대비) ===")
        print(f"{'칸':<5}{'설정':<24}{'n':>3}{'val':>9}{'test':>9}{'± sd':>8}{'Δtest':>9}{'HI on':>7}")
        for c, rs in stats.items():
            if not rs:
                print(f"{c:<5}{MATRIX_NAMES[c]:<24}  (결과 없음)")
                continue
            t = np.array([r["test"] for r in rs]) * 100
            vv = np.array([r["val"] for r in rs]) * 100
            sd = f"{t.std(ddof=1):.3f}" if len(t) > 1 else "-"
            print(f"{c:<5}{MATRIX_NAMES[c]:<24}{len(t):>3}{vv.mean():>9.3f}{t.mean():>9.3f}{sd:>8}"
                  f"{t.mean() - ref:>+9.3f}{np.mean([r['hi_on'] for r in rs]):>7.1f}")


def _kernel_active(d) -> float:
    """존별 평균 활성 커널 수(게이트 확률 > 0.5)."""
    f = d / "gates" / "regression_kernel_HIs.json"
    if not f.exists():
        return 0.0
    k = json.loads(f.read_text(encoding="utf-8"))
    segs = [x[:-6] for x in k if x.endswith("_probs")]
    return sum(sum(p > 0.5 for p in k[s + "_probs"]) for s in segs) / max(len(segs), 1)


def report_kmatrix(datasets: list[str]) -> None:
    """칸별 test/val/활성 HI 수. 커널 이득 = 같은 헤드·λ의 커널 켬 − 커널 끔 (음수 = 커널이 좋음)."""
    import numpy as np
    for ds in datasets:
        res = {}
        for c in KCELLS:
            res[c] = [r | {"k_on": _kernel_active(d)} for seed in (42, 43, 44)
                      for d in [_run_dir(_kcfg(ds, c, seed))] if d is not None
                      for r in [_row_dir(d)] if r]
        print(f"\n=== K 매트릭스 {ds}  (test hard RMSE %, seed 평균; 커널 이득 = 켬 − 끔, 음수면 커널 이득) ===")
        print(f"{'칸':<5}{'헤드':<6}{'raw λ':>8}{'커널':>7}{'n':>3}{'val':>8}{'test':>8}{'이득':>8}"
              f"{'raw on':>8}{'k on':>6}")
        for c, (head, lam, mode) in KCELLS.items():
            rs = res[c]
            h = "trm" if head == "transformer" else head
            lam_s = "6.3e-3" if lam == STRONG_L0 else _vstr(lam)
            if not rs:
                print(f"{c:<5}{h:<6}{lam_s:>8}{mode:>7}  (결과 없음)")
                continue
            t = np.mean([r["test"] for r in rs]) * 100
            off = next(k for k, v in KCELLS.items() if v[:2] == (head, lam) and v[2] == "off")
            gain = (t - np.mean([r["test"] for r in res[off]]) * 100) if mode != "off" and res[off] else float("nan")
            print(f"{c:<5}{h:<6}{lam_s:>8}{mode:>7}{len(rs):>3}{np.mean([r['val'] for r in rs]) * 100:>8.3f}"
                  f"{t:>8.3f}{(f'{gain:+8.3f}' if gain == gain else '       -')}"
                  f"{np.mean([r['hi_on'] for r in rs]):>8.1f}{np.mean([r['k_on'] for r in rs]):>6.1f}")


# ----------------------------------------------------------------- main ----

def main() -> None:
    args = [a.lower() for a in sys.argv[1:]]
    flags = {a for a in args if a.startswith("--")}
    words = [a for a in args if not a.startswith("--")]
    stages_all = ("probe", "pre", "train", "extract", "check", "matrix", "kmatrix", "report")
    seeds = [42]
    for f in [f for f in flags if f.startswith("--seeds=")]:
        seeds = [int(x) for x in f.split("=", 1)[1].split(",") if x]
    flags = {f for f in flags if not f.startswith("--seeds=")}
    # "축=값" 단어(예: comb_red=off)는 그 축의 해당 값만 돌린다
    only: dict[str, set] = {}
    for w in [w for w in words if "=" in w]:
        a, v = w.split("=", 1)
        assert a in GRID and v in {_vstr(x) for x in GRID[a][3]},             f"알 수 없는 값 {w} — {a} 값은 {[_vstr(x) for x in GRID.get(a, ('?', '?', '?', ()))[3]]}"
        only.setdefault(a, set()).add(v)
    words = [w if "=" not in w else w.split("=", 1)[0] for w in words]
    all_ds = (*DATASETS, *EXTRA_DATASETS)
    cell_words = {c.lower() for c, *_ in MATRIX}
    kcell_words = {c.lower() for c in KCELLS}
    known = {*stages_all, *GRID, *cell_words, *kcell_words, *(d.lower() for d in all_ds)}
    unknown = [w for w in words if w not in known] + [f for f in flags if f != "--dry"]
    assert not unknown, (f"알 수 없는 인자 {unknown} — 단계 {stages_all}, 축 {list(GRID)} (축=값 가능), "
                         f"데이터셋 mit/hust/tju/pooled, 칸 c0~c4 · k0~k11, --dry, --seeds=43,44")
    stages = [s for s in stages_all if s in words] or ["report"]
    for m in ("matrix", "kmatrix"):   # `report matrix` / `report kmatrix` = 표만 (학습 안 함)
        if "report" in stages and m in stages:
            stages.remove(m)
    axes = [a for a in GRID if a in words] or list(GRID)
    datasets = [d for d in all_ds if d.lower() in words] or list(DATASETS)
    cells = [c for c in cell_words if c in words] or sorted(cell_words)
    kcells = [c for c in kcell_words if c in words] or sorted(kcell_words)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    original = PARAMS_PATH.read_text(encoding="utf-8")
    if "extract" in stages or "matrix" in stages or "kmatrix" in stages:
        assert "POOLED" not in datasets, "매트릭스는 데이터셋별(mit/hust/tju)만"
        if "--dry" not in flags:
            assert not sweep._pipeline_running(), "다른 run_pipeline.py가 실행 중 — 끝난 뒤 시작하세요(parameters.py 충돌)"

    if "extract" in stages:
        try:
            extract(original, datasets, "--dry" in flags)
        finally:
            PARAMS_PATH.write_text(original, encoding="utf-8")
    if "check" in stages:
        check(datasets)

    if "probe" in stages:
        probe(datasets)

    if "pre" in stages or "train" in stages or "matrix" in stages or "kmatrix" in stages:
        exps, skipped = build(stages, axes, datasets, only)
        if "matrix" in stages:
            have = {(x["tag"], x.get("seed", 42)) for x in exps}
            exps += [e for e in build_matrix(datasets, cells, seeds) if (e["tag"], e["seed"]) not in have]
            need = {e["ds"] for e in exps if e["axis"] == "matrix" and MATRIX_CELLS[e["value"]]["assign"] == "none"}
            if "--dry" not in flags:
                for ds in need:
                    assert _extracted(ds) and _morph_fixed(ds), \
                        f"[{ds}] noscen 데이터 없음 또는 형태 HI 미교체 — 먼저 `extract` 단계를 실행하세요"
        if "kmatrix" in stages:
            have = {(x["tag"], x.get("seed", 42)) for x in exps}
            exps += [e for e in build_kmatrix(datasets, kcells, seeds) if (e["tag"], e["seed"]) not in have]
        for e in exps:   # 실행 전에 패치가 전부 들어맞는지 확인
            patch_params(original, e)
        for ds in datasets:
            assert _base(ds)[0] is not None, f"[{ds}] 기준 run 없음: {main_cfg(ds)['tag']}"
        todo = [e for e in exps if _run_dir(e) is None]
        mins = sum(MIN_PER_RUN["POOLED" if len(e["datasets"]) > 1 else e["datasets"][0]] for e in todo)
        print(f"{len(exps)}개 중 {len(todo)}개 실행 예정, 기준과 같은 구조라 생략 {len(skipped)}개, "
              f"예상 {mins / 60:.1f}시간 (MIT {MIN_PER_RUN['MIT']}·HUST {MIN_PER_RUN['HUST']}·"
              f"TJU {MIN_PER_RUN['TJU']}분/run 기준)")
        for e in exps:
            d = _run_dir(e)
            print(f"  {'·' if d else '-'} {e['tag']}  seed {e.get('seed', 42)}"
                  + (f"  ← {d.name[:9]}" if d else ""))
        for e in skipped:
            print(f"  = {e['tag']}  (생략: 기준과 같은 구조)")
        if "--dry" not in flags and todo:
            assert not sweep._pipeline_running(), "다른 run_pipeline.py가 실행 중 — 끝난 뒤 시작하세요(parameters.py 충돌)"
            try:
                for e in todo:
                    _run(original, e)
            finally:
                PARAMS_PATH.write_text(original, encoding="utf-8")

    if "report" in stages:
        if "kmatrix" in words:
            report_kmatrix(datasets)
        elif "matrix" in words:
            report_matrix(datasets)
        else:
            report(axes, datasets, only)


if __name__ == "__main__":
    main()
