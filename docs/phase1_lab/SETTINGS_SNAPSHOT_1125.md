# 고정 설정 스냅샷 (2026-11-25)

시너지·커널·학습 하이퍼파라미터 스윕(`run_synkern_sweep.py`) 시작 직전의 기준 설정.
스윕이 끝나면 결과 인포그래픽에 이 표를 같이 싣는다. 값의 출처는 `parameters.py`와
각 스윕 스크립트의 docstring, 근거 run은 `model_lib/results/p1v2_runs/`.

## 본문 메인 설정 (스윕 기준점)

- 데이터셋별 모델 3개: MIT, HUST (LFP), TJU (NCM, `<축 폴더>_ncm`)
- λ_L0 = 1e-4, n2 = 20% (N = 2), seed 42, split seed 42
- 기준 run: `1110_0334_..._mit`, `1110_1506_..._hust`, `1115_0123_..._tju`
  (태그 `hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_<ds>`)
- `run_ref_sensitivity.py`의 MAIN과 같다. 다만 이 스크립트 주석상 "본문 메인 설정 확정 후 교체"로
  남아 있어, 데이터셋별 λ_L0·n2 최종 확정은 아직 열려 있다.

## 데이터 파이프라인

| 항목 | 값 | 정한 곳 / 근거 |
|---|---|---|
| 세그멘테이션 축 | q_frac_ref | FIXED_SEG_AXIS |
| 존 경계 n1 | 0.35 | ACTIVE_AXIS_CONFIG |
| 세그먼트 폭 n2 / 존당 개수 N | 20% / 2 (N = ceil(n1/n2)) | run_ds_tune_sweep.py n2 단계 (5~35%) |
| 시나리오 라벨 | position_bin (6 시나리오) | scen vs noscen 비교 (run_hi63_best_nowarm_sweep, 1029_0347 vs 1029_1119) |
| 기준 용량 | 직전 사이클 (ref_lag 1) | ACTIVE_AXIS_CONFIG |
| 기준 용량 잡음 | ε 3%, OU 200 사이클 | run_ref_sensitivity.py (eps0/hold100/hold200 비교) |
| 센서 재보정 / 오프셋 | 100 사이클 / 5 mA | ACTIVE_AXIS_CONFIG |
| min_pts | 5 | ACTIVE_AXIS_CONFIG |
| raw HI | 63개 (stat·dQdV 누설 HI 제외) | ACTIVE_N_HI = 63 |
| 셀 분할 | train 0.6 / val 0.2 / test 0.2, 셀당 최소 10 사이클 | P1_MODEL_CONFIG.data |

## HI 선별 (Step 5~7)

| 항목 | 값 |
|---|---|
| 상호작용 판정 효과크기 | 0.2 (셀·시나리오당 최소 10 세그먼트) |
| 시너지 raw 다중공선성 | \|r\| ≥ 0.9 사전 가지치기 |
| 시너지 그룹 최대 크기 | 4 |
| 그룹 성장 편상관 하한 | 0.02 |
| 사전 필터 상위 M | 15 |
| 커널 | Nystroem RBF (랜드마크 100, γ = 1/n_features) + Ridge α = 1.0 |
| 커널 raw 통제 편상관 하한 | 0.1 |
| 커널 최대 개수 | 무제한 |
| raw+kernel 결합 다중공선성 | \|r\| ≥ 0.95 (게이트 출력 0 강제) |

## 모델

| 항목 | 값 | 근거 |
|---|---|---|
| 회귀 헤드 | transformer M (d_head 128, 2층, 4 헤드, d_ff 512) | run_reghead_sweep, run_hi63_union_scen_tr_sweep 그룹 3 (S/M/L) |
| HI 토큰 / 읽기 | block 1토큰 / mean | run_head_ablation s2·s3 (카테고리 토큰, CLS, attention 차단 미채택) |
| probe 결합 | union (x·OR(z_probe, z_scen)), drop_probe False | run_hi63_union_nowarm_sweep |
| 분류기 | d_probe 64, 충전·방전 probe top-m 10 | P1_MODEL_CONFIG |
| dropout | 0.2 | 스윕 이력 없음 (이번 스윕 대상) |
| 웜스타트 분기 | 없음 | nowarm 스윕 (warmstart 100 대비) |
| SOC 기준값 회귀 입력 | 없음 | run_socref_sweep |

## 손실

| 항목 | 값 | 근거 |
|---|---|---|
| 회귀 손실 | MSE | run_head_ablation s4 (HL-Gauss κ 0.01/0.03/0.1 미채택) |
| SOH 구간 가중 | 없음 | run_sohbin_weight (p10/p05 미채택) |
| 분류 CE 가중 λ_scen | 0.01 | 스윕 이력 없음 |
| L0 가중 λ_L0 | 1e-4 (데이터셋별), pooled는 2.37e-4 | run_ds_tune_sweep l0 단계, run_hi63_union_scen_tr_sweep 그룹 1 |
| L0 정규화 상수 | 6 | FIXED_L0_NORM_CONSTANT |
| L0 스케줄 | delayed_warmup, warmup 50 + ramp 100 epoch | P1_MODEL_CONFIG.loss |
| HardConcrete β 최소 | 0.1 | train.py 기본값 |
| HI 비용 가중 L0 | 없음 | ACTIVE_HI_COST_WEIGHTED_L0 |

## 학습·선택·평가

| 항목 | 값 | 근거 |
|---|---|---|
| 옵티마이저 | AdamW (게이트 log α 포함 전 파라미터) | train.py:697 |
| lr / weight decay | 2e-4 / 1e-3 | 스윕 이력 없음 (이번 스윕 대상) |
| lr warmup / grad clip | 10 epoch / 1.0 | P1_MODEL_CONFIG.training |
| batch / 최대 epoch / patience | 2048 / 500 / 60 | |
| 체크포인트 선택 | tiebreak (val 개선 ≥ 5e-5, sat은 동률에서만) | run_ablation_kernelroute_ckptrule 수정 B |
| 평가 커널 라우팅 | 예측 시나리오의 커널 HI 사용 | 같은 스크립트 수정 A (누수 수정) |
| 보고 지표 | hard(argmax) test RMSE, 선택은 val RMSE | paper_contribution_scope |

## seed 노이즈 바닥 (메인 설정, seed 42/43/44)

| 데이터셋 | val RMSE 평균 ± sd | test RMSE 평균 ± sd | test 범위 |
|---|---|---|---|
| MIT | 1.764% ± 0.016 | 1.775% ± 0.019 | 0.038%p |
| HUST | 1.518% ± 0.020 | 1.689% ± 0.019 | 0.035%p |
| TJU | 1.666% ± 0.052 | 1.492% ± 0.032 | 0.060%p |

run: seed 42는 위 기준 run, seed 43/44는 `1118_*/1119_*_refsens-eps3_seed4x`.
