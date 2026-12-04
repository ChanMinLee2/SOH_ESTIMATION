# Phase1 독립검증 실험 로그

`exp/phase1-isolated-lab` 브랜치에서 진행하는 Phase1(HI 랭킹) 독립 개선·검증 기록.
설계 배경은 `docs/260816_RESULTS.md` §4-10-2 이슈①(체크포인트 선택 기준과 L0 스케줄의
구조적 충돌 — k=5/15/25 랭킹이 완전히 동일하게 나온 문제)에서 출발한다.

각 실험을 돌린 뒤 아래 형식으로 이 파일에 append하고, 그 커밋에 결과 json/md
(`5_model/experiments/phase1_lab/results/`)도 같이 포함시킨다.

---

## 실험 기록 템플릿 (복사해서 사용)

### YYYY-MM-DD — <실험 태그>

- **목적**:
- **명령어**:
  ```powershell

  ```
- **결과 파일**: `5_model/experiments/phase1_lab/results/...`
- **핵심 수치**:
- **해석 / 다음 액션**:

---

## Stage 0 — 현재 구조 baseline 수렴성 측정

(여기에 첫 실험 결과를 append)

### 2026-08-19 00:37 — convergence_k25_full_N2_baseline

- **목적**: Phase1 랭킹 시드-수렴성 측정 (5개 seed, k=[5, 15, 25])
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\analyze_convergence.py --manifest C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\convergence_manifest_k25_full_N2_baseline.json --k-values 5 15 25
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\convergence_report_k25_full_N2_baseline.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\convergence_report_k25_full_N2_baseline.md`
- **핵심 수치**: 평균 Kendall τ=0.0685, 평균 Jaccard(k=5: 0.524, k=15: 0.599, k=25: 0.658)
- **해석 / 다음 액션**: ⚠ 불안정 — Kendall τ 또는 Jaccard가 0.5 미만인 항목 있음. Stage1(체크포인트 기준)/Stage2(temperature annealing) 적용 후 같은 명령으로 재측정 필요.

---

### 2026-08-19 10:24 — convergence_k25_full_N2_stage12

- **목적**: Phase1 랭킹 시드-수렴성 측정 (5개 seed, k=[5, 15, 25])
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\analyze_convergence.py --manifest C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\convergence_manifest_k25_full_N2_stage12.json --k-values 5 15 25
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\convergence_report_k25_full_N2_stage12.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\convergence_report_k25_full_N2_stage12.md`
- **핵심 수치**: 평균 Kendall τ=0.1188, 평균 Jaccard(k=5: 0.683, k=15: 0.745, k=25: 0.723)
- **해석 / 다음 액션**: ⚠ 불안정 — Kendall τ 또는 Jaccard가 0.5 미만인 항목 있음. Stage1(체크포인트 기준)/Stage2(temperature annealing) 적용 후 같은 명령으로 재측정 필요.

---

### 2026-08-19 10:24 — ensemble_k25_full_N2_ensemble

- **목적**: 다중 시드 앙상블 gates 합성 (Stage6, 5개 seed, Borda count)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\materialize_ensemble_gates.py --manifest C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\convergence_manifest_k25_full_N2_stage12.json --out-tag k25_full_N2_ensemble
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\ensembles\k25_full_N2_ensemble\gates\regression_HIs.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\ensembles\k25_full_N2_ensemble\gates\classification_HIs.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\ensembles\k25_full_N2_ensemble\PROVENANCE.json`
- **핵심 수치**: source_seeds=['0', '7', '42', '123', '2024']
- **해석 / 다음 액션**: Phase2 --gates-from C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\ensembles\k25_full_N2_ensemble 로 바로 사용 가능(가짜 run 디렉터리 — PROVENANCE.json에 출처 기록됨).

---

### 2026-08-19 10:26 — clusters_k25_full_N2_clusters

- **목적**: HI 상관 클러스터링으로 불안정성 재해석 (threshold=|r|>=0.9)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\analyze_hi_clusters.py --manifest C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\convergence_manifest_k25_full_N2_stage12.json --model-config 5_model/config/main_qfref_S_p60.yaml --seg-axis q_frac_ref --axis-config {"n1": 0.35, "n2": 0.20, "ref_lag": 0, "noise_amp": 0.03, "noise_mode": "ou", "noise_period_cycles": 200, "n_samples": 2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --datasets MIT HUST --corr-threshold 0.9 --k-values 5 15 25 --split-seed 42 --tag k25_full_N2_clusters
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\cluster_report_k25_full_N2_clusters.json`
- **핵심 수치**: 평균 raw_jaccard vs cluster_aware_jaccard 격차 = +0.036
- **해석 / 다음 액션**: 평균 Δ(cluster_aware-raw)=+0.036 — 클러스터로 보정해도 격차가 안 줄어듦 — 진짜 불안정성, Stage1/2 재점검 필요.

---

### 2026-08-19 11:16 — full_pipeline_k25_full_N2

- **목적**: Stage0-6 통합 실행 (5개 seed: [42, 0, 123, 7, 2024])
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/run_all_stages.py --model-config 5_model/config/main_qfref_S_p60.yaml --seg-axis q_frac_ref --axis-config {"n1": 0.35, "n2": 0.20, "ref_lag": 0, "noise_amp": 0.03, "noise_mode": "ou", "noise_period_cycles": 200, "n_samples": 2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --scen-k 25 --seeds 42 0 123 7 2024 --beta-min 0.1 --max-epochs 300 --v2-patience 60 --k-values 5 15 25 --synergy-k 15 --tag k25_full_N2 --skip-stages 0 12 3 4
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\convergence_report_k25_full_N2_baseline.md`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\convergence_report_k25_full_N2_stage12.md`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\cluster_report_k25_full_N2_clusters.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\ensembles\k25_full_N2_ensemble`
- **핵심 수치**: 개별 하위 스크립트 로그 항목 참고(위쪽에 각각 자동 기록됨)
- **해석 / 다음 액션**: Stage6 산출물(C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\ensembles\k25_full_N2_ensemble)을 --gates-from으로 Phase2와 비교(§4 A/B/C 실험)로 다음 단계 진행.

---

### 2026-08-19 11:27 — synergy_k25_full_N2_chg_lo

- **목적**: HI 조합 시너지 검증 (scenario=chg_lo, k=15)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/analyze_hi_synergy.py --model-config 5_model/config/main_qfref_S_p60.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --datasets MIT HUST --scenario chg_lo --k 15 --split-seed 42 --tag k25_full_N2_chg_lo
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_report_k25_full_N2_chg_lo.json`
- **핵심 수치**: baseline_val_rmse=0.04457, greedy_val_rmse=0.02749, synergy_gain=+0.01708, 초가법쌍=0/8
- **해석 / 다음 액션**: 시너지 이득 확인(개선폭 +0.01708) — 초가법 쌍 0/8개. 실제 SCRModel(HardConcreteGate)로 재검증 권장.

---

### 2026-08-19 11:30 — synergy_k25_full_N2_chg_mid

- **목적**: HI 조합 시너지 검증 (scenario=chg_mid, k=15)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/analyze_hi_synergy.py --model-config 5_model/config/main_qfref_S_p60.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --datasets MIT HUST --scenario chg_mid --k 15 --split-seed 42 --tag k25_full_N2_chg_mid
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_report_k25_full_N2_chg_mid.json`
- **핵심 수치**: baseline_val_rmse=0.04551, greedy_val_rmse=0.03983, synergy_gain=+0.00568, 초가법쌍=0/8
- **해석 / 다음 액션**: 시너지 이득 확인(개선폭 +0.00568) — 초가법 쌍 0/8개. 실제 SCRModel(HardConcreteGate)로 재검증 권장.

---

### 2026-08-19 11:32 — synergy_k25_full_N2_chg_hi

- **목적**: HI 조합 시너지 검증 (scenario=chg_hi, k=15)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/analyze_hi_synergy.py --model-config 5_model/config/main_qfref_S_p60.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --datasets MIT HUST --scenario chg_hi --k 15 --split-seed 42 --tag k25_full_N2_chg_hi
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_report_k25_full_N2_chg_hi.json`
- **핵심 수치**: baseline_val_rmse=0.04382, greedy_val_rmse=0.03626, synergy_gain=+0.00756, 초가법쌍=0/8
- **해석 / 다음 액션**: 시너지 이득 확인(개선폭 +0.00756) — 초가법 쌍 0/8개. 실제 SCRModel(HardConcreteGate)로 재검증 권장.

---

### 2026-08-19 11:34 — synergy_k25_full_N2_dis_hi

- **목적**: HI 조합 시너지 검증 (scenario=dis_hi, k=15)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/analyze_hi_synergy.py --model-config 5_model/config/main_qfref_S_p60.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --datasets MIT HUST --scenario dis_hi --k 15 --split-seed 42 --tag k25_full_N2_dis_hi
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_report_k25_full_N2_dis_hi.json`
- **핵심 수치**: baseline_val_rmse=0.04180, greedy_val_rmse=0.01684, synergy_gain=+0.02496, 초가법쌍=1/8
- **해석 / 다음 액션**: 시너지 이득 확인(개선폭 +0.02496) — 초가법 쌍 1/8개. 실제 SCRModel(HardConcreteGate)로 재검증 권장.

---

### 2026-08-19 11:37 — synergy_k25_full_N2_dis_mid

- **목적**: HI 조합 시너지 검증 (scenario=dis_mid, k=15)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/analyze_hi_synergy.py --model-config 5_model/config/main_qfref_S_p60.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --datasets MIT HUST --scenario dis_mid --k 15 --split-seed 42 --tag k25_full_N2_dis_mid
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_report_k25_full_N2_dis_mid.json`
- **핵심 수치**: baseline_val_rmse=0.04315, greedy_val_rmse=0.03492, synergy_gain=+0.00823, 초가법쌍=1/8
- **해석 / 다음 액션**: 시너지 이득 확인(개선폭 +0.00823) — 초가법 쌍 1/8개. 실제 SCRModel(HardConcreteGate)로 재검증 권장.

---

### 2026-08-19 11:39 — synergy_k25_full_N2_dis_lo

- **목적**: HI 조합 시너지 검증 (scenario=dis_lo, k=15)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/analyze_hi_synergy.py --model-config 5_model/config/main_qfref_S_p60.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --datasets MIT HUST --scenario dis_lo --k 15 --split-seed 42 --tag k25_full_N2_dis_lo
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_report_k25_full_N2_dis_lo.json`
- **핵심 수치**: baseline_val_rmse=0.04191, greedy_val_rmse=0.02856, synergy_gain=+0.01335, 초가법쌍=0/8
- **해석 / 다음 액션**: 시너지 이득 확인(개선폭 +0.01335) — 초가법 쌍 0/8개. 실제 SCRModel(HardConcreteGate)로 재검증 권장.

---

### 2026-08-19 20:40 — convergence_head_sanity_k25_N2

- **목적**: Phase1 랭킹 시드-수렴성 측정 (3개 seed, k=[5, 15, 25])
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/analyze_convergence.py --manifest 5_model/experiments/phase1_lab/results/p1v2_runs_reg_heads/convergence_manifest_head_sanity_k25_N2_fixed.json --k-values 5 15 25
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\convergence_report_head_sanity_k25_N2.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\convergence_report_head_sanity_k25_N2.md`
- **핵심 수치**: 평균 Kendall τ=0.2030, 평균 Jaccard(k=5: 0.746, k=15: 0.652, k=25: 0.658)
- **해석 / 다음 액션**: ⚠ 불안정 — Kendall τ 또는 Jaccard가 0.5 미만인 항목 있음. Stage1(체크포인트 기준)/Stage2(temperature annealing) 적용 후 같은 명령으로 재측정 필요.

---

### 2026-08-20 15:50 — synergy_groups_k25_full_N2_groups_test

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S_p60.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --split-seed 42 --tag k25_full_N2_groups_test
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_k25_full_N2_groups_test.json`
- **핵심 수치**: 전체 HI 126개 -> 그룹 126개, 평균 그룹 크기 3.14
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-08-20 15:57 — synergy_groups_k25_full_N2_groups_test2

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S_p60.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --split-seed 42 --tag k25_full_N2_groups_test2
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_k25_full_N2_groups_test2.json`
- **핵심 수치**: 전체 HI 126개 -> 그룹 126개, 평균 그룹 크기 3.14
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-08-20 16:23 — synergy_groups_k25_full_N2_groups_noleak

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S_p60.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --split-seed 42 --tag k25_full_N2_groups_noleak
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_k25_full_N2_groups_noleak.json`
- **핵심 수치**: 전체 HI 120개 -> 그룹 120개, 평균 그룹 크기 3.20
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-08-20 17:40 — kernel_group_features_k25_full_N2_kernel

- **목적**: 시너지 그룹을 RBF 커널 릿지로 그룹당 1개 HI로 융합 + 2차 다중공선성 배제(비선형 시너지 캡처)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S_p60.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_k25_full_N2_groups_noleak.json --split-seed 42 --tag k25_full_N2_kernel
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_full_N2_kernel.pkl`
- **핵심 수치**: 후보 120개 -> 최종 64개(+패딩 0) = 64개, 평균 train R^2=0.4546, 시나리오별 개수={'chg_lo': 11, 'chg_mid': 11, 'chg_hi': 11, 'dis_hi': 11, 'dis_mid': 10, 'dis_lo': 10}
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 train/val/test의 x_hi를 커널 융합값으로 대체해서 학습한다(N_HI 폭은 그대로라 모델 구조 무변경). 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호.

---

### 2026-08-21 11:09 — kernel_group_features_k25_full_N2_kernel_v2

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S_p60.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_k25_full_N2_groups_noleak.json --split-seed 42 --tag k25_full_N2_kernel_v2
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_full_N2_kernel_v2.pkl`
- **핵심 수치**: 후보 91개 -> 최종 91개, 평균 train R^2=0.3869, 시나리오별 개수={'chg_lo': 16, 'chg_mid': 15, 'chg_hi': 15, 'dis_hi': 15, 'dis_mid': 15, 'dis_lo': 15}
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호.

---

### 2026-08-26 15:58 — synergy_groups_k25_full_N2_groups_v3

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --split-seed 42 --global-dedup --tag k25_full_N2_groups_v3
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_k25_full_N2_groups_v3.json`
- **핵심 수치**: 전체 HI 150개 -> 그룹 150개, 평균 그룹 크기 2.56
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-08-26 16:00 — synergy_groups_k25_full_N2_groups_vctrl

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --split-seed 42 --shuffle-from 5_model/experiments/phase1_lab/results/synergy_groups_k25_full_N2_groups_noleak.json --shuffle-seed 42 --tag k25_full_N2_groups_vctrl
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_k25_full_N2_groups_vctrl.json`
- **핵심 수치**: 전체 HI 120개 -> 그룹 120개, 평균 그룹 크기 3.20
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-08-26 16:10 — synergy_groups_k25_full_N2_groups_v3

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --split-seed 42 --global-dedup --tag k25_full_N2_groups_v3
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_k25_full_N2_groups_v3.json`
- **핵심 수치**: 전체 HI 82개 -> 그룹 82개, 평균 그룹 크기 4.68
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-08-26 22:37 — synergy_groups_k25_full_N2_groups_v3

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --split-seed 42 --global-dedup --tag k25_full_N2_groups_v3
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_k25_full_N2_groups_v3.json`
- **핵심 수치**: 전체 HI 87개 -> 그룹 87개, 평균 그룹 크기 3.11
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-08-26 22:47 — synergy_groups_k25_full_N2_groups_v3

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --split-seed 42 --global-dedup --tag k25_full_N2_groups_v3
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_k25_full_N2_groups_v3.json`
- **핵심 수치**: 전체 HI 82개 -> 그룹 82개, 평균 그룹 크기 3.05
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-08-27 02:09 — kernel_group_features_k25_full_N2_kernel_v3

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --split-seed 42 --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_k25_full_N2_groups_v3.json --min-raw-partial-corr 0.02 --tag k25_full_N2_kernel_v3
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_full_N2_kernel_v3.pkl`
- **핵심 수치**: 후보 61개 -> 최종 61개, 평균 train R^2=0.3631, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 8, 'dis_mid': 11, 'dis_lo': 11}
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호.

---

### 2026-08-27 14:29 — kernel_group_features_k25_full_N2_kernel_v3

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --split-seed 42 --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_k25_full_N2_groups_v3.json --min-raw-partial-corr 0.02 --tag k25_full_N2_kernel_v3
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_full_N2_kernel_v3.pkl`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3444, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호.

---

### 2026-08-31 08:46 — kernel_group_features_k25_full_N2_kernel_v2

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S.yaml --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_k25_full_N2_groups_noleak.json --split-seed 42 --tag k25_full_N2_kernel_v2
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_full_N2_kernel_v2.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_full_N2_kernel_v2_rejected.json`
- **핵심 수치**: 후보 91개 -> 최종 91개, 평균 train R^2=0.3869, 시나리오별 개수={'chg_lo': 16, 'chg_mid': 15, 'chg_hi': 15, 'dis_hi': 15, 'dis_mid': 15, 'dis_lo': 15}
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호.

---

### 2026-08-31 16:05 — kernel_group_features_k25_full_N2_kernel_vctrl

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S.yaml --split-seed 42 --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_k25_full_N2_groups_vctrl.json --tag k25_full_N2_kernel_vctrl
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_full_N2_kernel_vctrl.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_full_N2_kernel_vctrl_rejected.json`
- **핵심 수치**: 후보 91개 -> 최종 91개, 평균 train R^2=0.3753, 시나리오별 개수={'chg_lo': 16, 'chg_mid': 15, 'chg_hi': 15, 'dis_hi': 15, 'dis_mid': 15, 'dis_lo': 15}
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호.

---

### 2026-08-31 16:26 — synergy_groups_k25_full_N2_groups_v3_check

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S.yaml --split-seed 42 --global-dedup --tag k25_full_N2_groups_v3_check
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_k25_full_N2_groups_v3_check.json`
- **핵심 수치**: 전체 HI 82개 -> 그룹 82개, 평균 그룹 크기 3.05
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-08 00:51 — synergy_groups_mit_only

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S_mit_only.yaml --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --datasets MIT --tag mit_only
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_mit_only.json`
- **핵심 수치**: 전체 HI 153개 -> 그룹 153개, 평균 그룹 크기 2.51
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-08 00:55 — kernel_group_features_mit_only

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S_mit_only.yaml --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --datasets MIT --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_mit_only.json --tag mit_only
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_mit_only.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_mit_only_rejected.json`
- **핵심 수치**: 후보 82개 -> 최종 81개, 평균 train R^2=0.5059, 시나리오별 개수={'chg_lo': 12, 'chg_mid': 14, 'chg_hi': 15, 'dis_hi': 11, 'dis_mid': 14, 'dis_lo': 15}
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호.

---

### 2026-09-08 03:45 — synergy_groups_hust_only

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S_hust_only.yaml --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --datasets HUST --tag hust_only
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_hust_only.json`
- **핵심 수치**: 전체 HI 139개 -> 그룹 139개, 평균 그룹 크기 2.76
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-08 03:51 — kernel_group_features_hust_only

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S_hust_only.yaml --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --datasets HUST --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_hust_only.json --tag hust_only
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_hust_only.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_hust_only_rejected.json`
- **핵심 수치**: 후보 85개 -> 최종 85개, 평균 train R^2=0.5418, 시나리오별 개수={'chg_lo': 10, 'chg_mid': 15, 'chg_hi': 16, 'dis_hi': 14, 'dis_mid': 15, 'dis_lo': 15}
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호.

---

### 2026-09-08 07:48 — synergy_groups_calce_tju

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S_calce_tju.yaml --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --datasets TJU CALCE --tag calce_tju
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_calce_tju.json`
- **핵심 수치**: 전체 HI 115개 -> 그룹 115개, 평균 그룹 크기 3.34
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-08 07:50 — kernel_group_features_calce_tju

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S_calce_tju.yaml --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --datasets TJU CALCE --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_calce_tju.json --tag calce_tju
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_calce_tju.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_calce_tju_rejected.json`
- **핵심 수치**: 후보 93개 -> 최종 92개, 평균 train R^2=0.6210, 시나리오별 개수={'chg_lo': 16, 'chg_mid': 15, 'chg_hi': 16, 'dis_hi': 16, 'dis_mid': 15, 'dis_lo': 14}
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호.

---

### 2026-09-10 15:31 — synergy_groups_tju_only

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S_tju_only.yaml --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --datasets TJU --tag tju_only
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_tju_only.json`
- **핵심 수치**: 전체 HI 159개 -> 그룹 159개, 평균 그룹 크기 2.42
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-10 15:32 — kernel_group_features_tju_only

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S_tju_only.yaml --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --datasets TJU --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_tju_only.json --tag tju_only
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_tju_only.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_tju_only_rejected.json`
- **핵심 수치**: 후보 78개 -> 최종 75개, 평균 train R^2=0.6850, 시나리오별 개수={'chg_lo': 11, 'chg_mid': 13, 'chg_hi': 14, 'dis_hi': 15, 'dis_mid': 14, 'dis_lo': 8}
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호.

---

### 2026-09-11 05:31 — synergy_groups_k25_noscen_zone_N2

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"zone"} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilezone_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilezone_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --datasets MIT HUST --split-seed 42 --tag k25_noscen_zone_N2
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_k25_noscen_zone_N2.json`
- **핵심 수치**: 전체 HI 43개 -> 그룹 43개, 평균 그룹 크기 2.98
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-11 05:37 — kernel_group_features_k25_noscen_zone_N2_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"zone"} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilezone_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilezone_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --datasets MIT HUST --split-seed 42 --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_k25_noscen_zone_N2.json --tag k25_noscen_zone_N2_kernel
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_noscen_zone_N2_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_noscen_zone_N2_kernel_rejected.json`
- **핵심 수치**: 후보 29개 -> 최종 29개, 평균 train R^2=0.2936, 시나리오별 개수={'chg': 14, 'dis': 15}
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호.

---

### 2026-09-11 12:29 — synergy_groups_k25_noscen_full_N2

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_synergy_groups.py --model-config 5_model/config/main_qfref_S.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --datasets MIT HUST --split-seed 42 --tag k25_noscen_full_N2
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_k25_noscen_full_N2.json`
- **핵심 수치**: 전체 HI 42개 -> 그룹 42개, 평균 그룹 크기 3.05
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-11 12:35 — kernel_group_features_k25_noscen_full_N2_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --datasets MIT HUST --split-seed 42 --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_k25_noscen_full_N2.json --tag k25_noscen_full_N2_kernel
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_noscen_full_N2_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_noscen_full_N2_kernel_rejected.json`
- **핵심 수치**: 후보 29개 -> 최종 29개, 평균 train R^2=0.3002, 시나리오별 개수={'chg': 15, 'dis': 14}
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호.

---

### 2026-09-17 16:09 — kernel_group_features_k25_noscen_zone_N2_v2fix

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"zone"} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilezone_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilezone_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --datasets MIT HUST --split-seed 42 --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_k25_noscen_zone_N2.json --tag k25_noscen_zone_N2_v2fix
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_noscen_zone_N2_v2fix.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_noscen_zone_N2_v2fix_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_noscen_zone_N2_v2fix_combined_redundancy.json`
- **핵심 수치**: 후보 29개 -> 최종 29개, 평균 train R^2=0.2936, 시나리오별 개수={'chg': 14, 'dis': 15}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-17 16:26 — kernel_group_features_k25_full_N2_kernel_v2fix

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 5_model/experiments/phase1_lab/build_kernel_group_features.py --model-config 5_model/config/main_qfref_S.yaml --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --split-seed 42 --synergy-groups-json 5_model/experiments/phase1_lab/results/synergy_groups_k25_full_N2_groups_v3.json --min-raw-partial-corr 0.02 --tag k25_full_N2_kernel_v2fix
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_full_N2_kernel_v2fix.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_full_N2_kernel_v2fix_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_k25_full_N2_kernel_v2fix_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3444, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-18 02:02 — synergy_groups_p1v4_scen_g2_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --split-seed 42 --max-group-size 2 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --global-dedup --tag p1v4_scen_g2_groups --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_p1v4_scen_g2_groups.json`
- **핵심 수치**: 전체 HI 137개 -> 그룹 137개, 평균 그룹 크기 1.82
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-18 02:13 — kernel_group_features_p1v4_scen_g2_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_p1v4_scen_g2_groups.json --split-seed 42 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --min-raw-partial-corr 0.02 --tag p1v4_scen_g2_kernel --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_p1v4_scen_g2_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_p1v4_scen_g2_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_p1v4_scen_g2_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 113개 -> 최종 113개, 평균 train R^2=0.1929, 시나리오별 개수={'chg_lo': 16, 'chg_mid': 20, 'chg_hi': 24, 'dis_hi': 14, 'dis_mid': 20, 'dis_lo': 19}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-18 07:52 — synergy_groups_p1v4_scen_g3_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --split-seed 42 --max-group-size 3 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --global-dedup --tag p1v4_scen_g3_groups --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_p1v4_scen_g3_groups.json`
- **핵심 수치**: 전체 HI 98개 -> 그룹 98개, 평균 그룹 크기 2.55
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-18 08:01 — kernel_group_features_p1v4_scen_g3_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_p1v4_scen_g3_groups.json --split-seed 42 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --min-raw-partial-corr 0.02 --tag p1v4_scen_g3_kernel --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_p1v4_scen_g3_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_p1v4_scen_g3_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_p1v4_scen_g3_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 80개 -> 최종 80개, 평균 train R^2=0.2773, 시나리오별 개수={'chg_lo': 11, 'chg_mid': 14, 'chg_hi': 17, 'dis_hi': 10, 'dis_mid': 14, 'dis_lo': 14}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-18 10:21 — synergy_groups_p1v4_scen_g2_verify_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --split-seed 42 --max-group-size 2 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --global-dedup --tag p1v4_scen_g2_verify_groups --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_p1v4_scen_g2_verify_groups.json`
- **핵심 수치**: 전체 HI 137개 -> 그룹 137개, 평균 그룹 크기 1.82
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-18 10:35 — kernel_group_features_p1v4_scen_g2_verify_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":0,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_p1v4_scen_g2_verify_groups.json --split-seed 42 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --min-raw-partial-corr 0.02 --tag p1v4_scen_g2_verify_kernel --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_lag-0_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_p1v4_scen_g2_verify_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_p1v4_scen_g2_verify_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_p1v4_scen_g2_verify_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 113개 -> 최종 113개, 평균 train R^2=0.1929, 시나리오별 개수={'chg_lo': 16, 'chg_mid': 20, 'chg_hi': 24, 'dis_hi': 14, 'dis_mid': 20, 'dis_lo': 19}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-18 17:50 — synergy_groups_p1v4_noscen_lag1full_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --split-seed 42 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_noscen_lag1full_groups --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_p1v4_noscen_lag1full_groups.json`
- **핵심 수치**: 전체 HI 42개 -> 그룹 42개, 평균 그룹 크기 3.05
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-18 17:57 — kernel_group_features_p1v4_noscen_lag1full_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\synergy_groups_p1v4_noscen_lag1full_groups.json --split-seed 42 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_noscen_lag1full_kernel --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_p1v4_noscen_lag1full_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_p1v4_noscen_lag1full_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\kernel_group_features_p1v4_noscen_lag1full_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 29개 -> 최종 29개, 평균 train R^2=0.3002, 시나리오별 개수={'chg': 15, 'dis': 14}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-19 00:30 — synergy_groups_p1v4_scen_lag1zone_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --split-seed 42 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_scen_lag1zone_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0918_2250_p1v2_p1v4_scen_lag1zone_seed42 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0918_2250_p1v2_p1v4_scen_lag1zone_seed42\synergy_groups_p1v4_scen_lag1zone_groups.json`
- **핵심 수치**: 전체 HI 121개 -> 그룹 121개, 평균 그룹 크기 3.17
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-19 00:40 — kernel_group_features_p1v4_scen_lag1zone_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0918_2250_p1v2_p1v4_scen_lag1zone_seed42\synergy_groups_p1v4_scen_lag1zone_groups.json --split-seed 42 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_scen_lag1zone_kernel --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0918_2250_p1v2_p1v4_scen_lag1zone_seed42 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0918_2250_p1v2_p1v4_scen_lag1zone_seed42\kernel_group_features_p1v4_scen_lag1zone_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0918_2250_p1v2_p1v4_scen_lag1zone_seed42\kernel_group_features_p1v4_scen_lag1zone_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0918_2250_p1v2_p1v4_scen_lag1zone_seed42\kernel_group_features_p1v4_scen_lag1zone_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 90개 -> 최종 90개, 평균 train R^2=0.3930, 시나리오별 개수={'chg_lo': 16, 'chg_mid': 15, 'chg_hi': 14, 'dis_hi': 15, 'dis_mid': 15, 'dis_lo': 15}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-19 08:32 — synergy_groups_p1v4_noscen_lag1full_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --split-seed 0 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_noscen_lag1full_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_0826_p1v2_p1v4_noscen_lag1full_seed0 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_0826_p1v2_p1v4_noscen_lag1full_seed0\synergy_groups_p1v4_noscen_lag1full_groups.json`
- **핵심 수치**: 전체 HI 46개 -> 그룹 46개, 평균 그룹 크기 2.78
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-19 08:39 — kernel_group_features_p1v4_noscen_lag1full_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_0826_p1v2_p1v4_noscen_lag1full_seed0\synergy_groups_p1v4_noscen_lag1full_groups.json --split-seed 0 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_noscen_lag1full_kernel --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_0826_p1v2_p1v4_noscen_lag1full_seed0 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_0826_p1v2_p1v4_noscen_lag1full_seed0\kernel_group_features_p1v4_noscen_lag1full_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_0826_p1v2_p1v4_noscen_lag1full_seed0\kernel_group_features_p1v4_noscen_lag1full_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_0826_p1v2_p1v4_noscen_lag1full_seed0\kernel_group_features_p1v4_noscen_lag1full_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 28개 -> 최종 28개, 평균 train R^2=0.3022, 시나리오별 개수={'chg': 14, 'dis': 14}, 결합 다중공선성 배제: raw 24개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-19 10:45 — synergy_groups_p1v4_noscen_lag1full_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --split-seed 123 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_noscen_lag1full_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1039_p1v2_p1v4_noscen_lag1full_seed123 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1039_p1v2_p1v4_noscen_lag1full_seed123\synergy_groups_p1v4_noscen_lag1full_groups.json`
- **핵심 수치**: 전체 HI 41개 -> 그룹 41개, 평균 그룹 크기 3.12
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-19 10:53 — kernel_group_features_p1v4_noscen_lag1full_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1039_p1v2_p1v4_noscen_lag1full_seed123\synergy_groups_p1v4_noscen_lag1full_groups.json --split-seed 123 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_noscen_lag1full_kernel --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1039_p1v2_p1v4_noscen_lag1full_seed123 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1039_p1v2_p1v4_noscen_lag1full_seed123\kernel_group_features_p1v4_noscen_lag1full_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1039_p1v2_p1v4_noscen_lag1full_seed123\kernel_group_features_p1v4_noscen_lag1full_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1039_p1v2_p1v4_noscen_lag1full_seed123\kernel_group_features_p1v4_noscen_lag1full_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 31개 -> 최종 31개, 평균 train R^2=0.2835, 시나리오별 개수={'chg': 16, 'dis': 15}, 결합 다중공선성 배제: raw 26개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-19 18:23 — synergy_groups_p1v4_scen_lag1zone_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --split-seed 0 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_scen_lag1zone_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1817_p1v2_p1v4_scen_lag1zone_seed0 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1817_p1v2_p1v4_scen_lag1zone_seed0\synergy_groups_p1v4_scen_lag1zone_groups.json`
- **핵심 수치**: 전체 HI 114개 -> 그룹 114개, 평균 그룹 크기 3.37
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-19 18:33 — kernel_group_features_p1v4_scen_lag1zone_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1817_p1v2_p1v4_scen_lag1zone_seed0\synergy_groups_p1v4_scen_lag1zone_groups.json --split-seed 0 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_scen_lag1zone_kernel --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1817_p1v2_p1v4_scen_lag1zone_seed0 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1817_p1v2_p1v4_scen_lag1zone_seed0\kernel_group_features_p1v4_scen_lag1zone_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1817_p1v2_p1v4_scen_lag1zone_seed0\kernel_group_features_p1v4_scen_lag1zone_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_1817_p1v2_p1v4_scen_lag1zone_seed0\kernel_group_features_p1v4_scen_lag1zone_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 94개 -> 최종 93개, 평균 train R^2=0.3887, 시나리오별 개수={'chg_lo': 16, 'chg_mid': 15, 'chg_hi': 16, 'dis_hi': 16, 'dis_mid': 15, 'dis_lo': 15}, 결합 다중공선성 배제: raw 77개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-19 23:03 — synergy_groups_p1v4_scen_lag1zone_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --split-seed 123 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_scen_lag1zone_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_2256_p1v2_p1v4_scen_lag1zone_seed123 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_2256_p1v2_p1v4_scen_lag1zone_seed123\synergy_groups_p1v4_scen_lag1zone_groups.json`
- **핵심 수치**: 전체 HI 115개 -> 그룹 115개, 평균 그룹 크기 3.34
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-19 23:13 — kernel_group_features_p1v4_scen_lag1zone_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_2256_p1v2_p1v4_scen_lag1zone_seed123\synergy_groups_p1v4_scen_lag1zone_groups.json --split-seed 123 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_scen_lag1zone_kernel --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_2256_p1v2_p1v4_scen_lag1zone_seed123 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_2256_p1v2_p1v4_scen_lag1zone_seed123\kernel_group_features_p1v4_scen_lag1zone_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_2256_p1v2_p1v4_scen_lag1zone_seed123\kernel_group_features_p1v4_scen_lag1zone_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0919_2256_p1v2_p1v4_scen_lag1zone_seed123\kernel_group_features_p1v4_scen_lag1zone_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 92개 -> 최종 92개, 평균 train R^2=0.4113, 시나리오별 개수={'chg_lo': 15, 'chg_mid': 16, 'chg_hi': 15, 'dis_hi': 16, 'dis_mid': 15, 'dis_lo': 15}, 결합 다중공선성 배제: raw 81개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-20 10:31 — synergy_groups_p1v4_scen_lag1zone_hi63_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --split-seed 42 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_scen_lag1zone_hi63_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1025_p1v2_p1v4_scen_lag1zone_hi63_seed42 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1025_p1v2_p1v4_scen_lag1zone_hi63_seed42\synergy_groups_p1v4_scen_lag1zone_hi63_groups.json`
- **핵심 수치**: 전체 HI 116개 -> 그룹 116개, 평균 그룹 크기 3.26
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-20 10:39 — synergy_groups_p1v4_scen_lag1zone_hi63_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --split-seed 42 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_scen_lag1zone_hi63_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1033_p1v2_p1v4_scen_lag1zone_hi63_seed42 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1033_p1v2_p1v4_scen_lag1zone_hi63_seed42\synergy_groups_p1v4_scen_lag1zone_hi63_groups.json`
- **핵심 수치**: 전체 HI 116개 -> 그룹 116개, 평균 그룹 크기 3.26
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-20 10:49 — kernel_group_features_p1v4_scen_lag1zone_hi63_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1033_p1v2_p1v4_scen_lag1zone_hi63_seed42\synergy_groups_p1v4_scen_lag1zone_hi63_groups.json --split-seed 42 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_scen_lag1zone_hi63_kernel --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1033_p1v2_p1v4_scen_lag1zone_hi63_seed42 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1033_p1v2_p1v4_scen_lag1zone_hi63_seed42\kernel_group_features_p1v4_scen_lag1zone_hi63_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1033_p1v2_p1v4_scen_lag1zone_hi63_seed42\kernel_group_features_p1v4_scen_lag1zone_hi63_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1033_p1v2_p1v4_scen_lag1zone_hi63_seed42\kernel_group_features_p1v4_scen_lag1zone_hi63_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 90개 -> 최종 90개, 평균 train R^2=0.3815, 시나리오별 개수={'chg_lo': 16, 'chg_mid': 15, 'chg_hi': 14, 'dis_hi': 15, 'dis_mid': 16, 'dis_lo': 14}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-20 16:19 — synergy_groups_p1v4_scen_lag1zone_hi66_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --split-seed 42 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_scen_lag1zone_hi66_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1612_p1v2_p1v4_scen_lag1zone_hi66_seed42 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1612_p1v2_p1v4_scen_lag1zone_hi66_seed42\synergy_groups_p1v4_scen_lag1zone_hi66_groups.json`
- **핵심 수치**: 전체 HI 121개 -> 그룹 121개, 평균 그룹 크기 3.17
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-20 16:29 — kernel_group_features_p1v4_scen_lag1zone_hi66_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1612_p1v2_p1v4_scen_lag1zone_hi66_seed42\synergy_groups_p1v4_scen_lag1zone_hi66_groups.json --split-seed 42 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_scen_lag1zone_hi66_kernel --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1612_p1v2_p1v4_scen_lag1zone_hi66_seed42 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1612_p1v2_p1v4_scen_lag1zone_hi66_seed42\kernel_group_features_p1v4_scen_lag1zone_hi66_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1612_p1v2_p1v4_scen_lag1zone_hi66_seed42\kernel_group_features_p1v4_scen_lag1zone_hi66_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0920_1612_p1v2_p1v4_scen_lag1zone_hi66_seed42\kernel_group_features_p1v4_scen_lag1zone_hi66_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 90개 -> 최종 90개, 평균 train R^2=0.3930, 시나리오별 개수={'chg_lo': 16, 'chg_mid': 15, 'chg_hi': 14, 'dis_hi': 15, 'dis_mid': 15, 'dis_lo': 15}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-21 00:42 — synergy_groups_p1v4_scen_lag1zone_hi66_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --split-seed 42 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_scen_lag1zone_hi66_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_0035_p1v2_p1v4_scen_lag1zone_hi66_seed42 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_0035_p1v2_p1v4_scen_lag1zone_hi66_seed42\synergy_groups_p1v4_scen_lag1zone_hi66_groups.json`
- **핵심 수치**: 전체 HI 120개 -> 그룹 120개, 평균 그룹 크기 3.30
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-21 00:53 — kernel_group_features_p1v4_scen_lag1zone_hi66_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_0035_p1v2_p1v4_scen_lag1zone_hi66_seed42\synergy_groups_p1v4_scen_lag1zone_hi66_groups.json --split-seed 42 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_scen_lag1zone_hi66_kernel --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_0035_p1v2_p1v4_scen_lag1zone_hi66_seed42 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_0035_p1v2_p1v4_scen_lag1zone_hi66_seed42\kernel_group_features_p1v4_scen_lag1zone_hi66_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_0035_p1v2_p1v4_scen_lag1zone_hi66_seed42\kernel_group_features_p1v4_scen_lag1zone_hi66_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_0035_p1v2_p1v4_scen_lag1zone_hi66_seed42\kernel_group_features_p1v4_scen_lag1zone_hi66_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 97개 -> 최종 97개, 평균 train R^2=0.4170, 시나리오별 개수={'chg_lo': 17, 'chg_mid': 16, 'chg_hi': 15, 'dis_hi': 16, 'dis_mid': 17, 'dis_lo': 16}, 결합 다중공선성 배제: raw 83개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-21 11:40 — synergy_groups_p1v4_scen_lag1zone_g2_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --split-seed 42 --max-group-size 2 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_scen_lag1zone_g2_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1135_p1v2_p1v4_scen_lag1zone_g2_seed42 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1135_p1v2_p1v4_scen_lag1zone_g2_seed42\synergy_groups_p1v4_scen_lag1zone_g2_groups.json`
- **핵심 수치**: 전체 HI 208개 -> 그룹 208개, 평균 그룹 크기 1.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-21 11:56 — kernel_group_features_p1v4_scen_lag1zone_g2_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1135_p1v2_p1v4_scen_lag1zone_g2_seed42\synergy_groups_p1v4_scen_lag1zone_g2_groups.json --split-seed 42 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_scen_lag1zone_g2_kernel --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1135_p1v2_p1v4_scen_lag1zone_g2_seed42 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1135_p1v2_p1v4_scen_lag1zone_g2_seed42\kernel_group_features_p1v4_scen_lag1zone_g2_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1135_p1v2_p1v4_scen_lag1zone_g2_seed42\kernel_group_features_p1v4_scen_lag1zone_g2_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1135_p1v2_p1v4_scen_lag1zone_g2_seed42\kernel_group_features_p1v4_scen_lag1zone_g2_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 176개 -> 최종 172개, 평균 train R^2=0.2214, 시나리오별 개수={'chg_lo': 31, 'chg_mid': 28, 'chg_hi': 28, 'dis_hi': 30, 'dis_mid': 28, 'dis_lo': 27}, 결합 다중공선성 배제: raw 78개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-21 12:59 — synergy_groups_p1v4_noscen_lag1full_redunfix_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --split-seed 0 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_noscen_lag1full_redunfix_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1253_p1v2_p1v4_noscen_lag1full_redunfix_seed0 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1253_p1v2_p1v4_noscen_lag1full_redunfix_seed0\synergy_groups_p1v4_noscen_lag1full_redunfix_groups.json`
- **핵심 수치**: 전체 HI 46개 -> 그룹 46개, 평균 그룹 크기 2.78
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-21 13:06 — kernel_group_features_p1v4_noscen_lag1full_redunfix_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1253_p1v2_p1v4_noscen_lag1full_redunfix_seed0\synergy_groups_p1v4_noscen_lag1full_redunfix_groups.json --split-seed 0 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_noscen_lag1full_redunfix_kernel --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1253_p1v2_p1v4_noscen_lag1full_redunfix_seed0 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1253_p1v2_p1v4_noscen_lag1full_redunfix_seed0\kernel_group_features_p1v4_noscen_lag1full_redunfix_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1253_p1v2_p1v4_noscen_lag1full_redunfix_seed0\kernel_group_features_p1v4_noscen_lag1full_redunfix_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1253_p1v2_p1v4_noscen_lag1full_redunfix_seed0\kernel_group_features_p1v4_noscen_lag1full_redunfix_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 28개 -> 최종 28개, 평균 train R^2=0.3022, 시나리오별 개수={'chg': 14, 'dis': 14}, 결합 다중공선성 배제: raw 24개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-21 15:08 — synergy_groups_p1v4_noscen_lag1full_redunfix_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --split-seed 42 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_noscen_lag1full_redunfix_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1501_p1v2_p1v4_noscen_lag1full_redunfix_seed42 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1501_p1v2_p1v4_noscen_lag1full_redunfix_seed42\synergy_groups_p1v4_noscen_lag1full_redunfix_groups.json`
- **핵심 수치**: 전체 HI 42개 -> 그룹 42개, 평균 그룹 크기 3.05
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-21 15:15 — kernel_group_features_p1v4_noscen_lag1full_redunfix_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1501_p1v2_p1v4_noscen_lag1full_redunfix_seed42\synergy_groups_p1v4_noscen_lag1full_redunfix_groups.json --split-seed 42 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_noscen_lag1full_redunfix_kernel --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1501_p1v2_p1v4_noscen_lag1full_redunfix_seed42 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1501_p1v2_p1v4_noscen_lag1full_redunfix_seed42\kernel_group_features_p1v4_noscen_lag1full_redunfix_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1501_p1v2_p1v4_noscen_lag1full_redunfix_seed42\kernel_group_features_p1v4_noscen_lag1full_redunfix_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1501_p1v2_p1v4_noscen_lag1full_redunfix_seed42\kernel_group_features_p1v4_noscen_lag1full_redunfix_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 29개 -> 최종 29개, 평균 train R^2=0.3002, 시나리오별 개수={'chg': 15, 'dis': 14}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-21 17:06 — synergy_groups_p1v4_noscen_lag1full_redunfix_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --split-seed 123 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_noscen_lag1full_redunfix_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1700_p1v2_p1v4_noscen_lag1full_redunfix_seed123 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1700_p1v2_p1v4_noscen_lag1full_redunfix_seed123\synergy_groups_p1v4_noscen_lag1full_redunfix_groups.json`
- **핵심 수치**: 전체 HI 41개 -> 그룹 41개, 평균 그룹 크기 3.12
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-21 17:13 — kernel_group_features_p1v4_noscen_lag1full_redunfix_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"n_samples":2,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200.0,"min_pts":5,"calibration_period":100,"offset_amp":0.005,"assign":"none","tile_scope":"full"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1700_p1v2_p1v4_noscen_lag1full_redunfix_seed123\synergy_groups_p1v4_noscen_lag1full_redunfix_groups.json --split-seed 123 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_noscen_lag1full_redunfix_kernel --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1700_p1v2_p1v4_noscen_lag1full_redunfix_seed123 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_minpts5_noscen_tilefull_lag-1_noise-3%_ou-200_calib-100_offA-5mA/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1700_p1v2_p1v4_noscen_lag1full_redunfix_seed123\kernel_group_features_p1v4_noscen_lag1full_redunfix_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1700_p1v2_p1v4_noscen_lag1full_redunfix_seed123\kernel_group_features_p1v4_noscen_lag1full_redunfix_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1700_p1v2_p1v4_noscen_lag1full_redunfix_seed123\kernel_group_features_p1v4_noscen_lag1full_redunfix_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 31개 -> 최종 31개, 평균 train R^2=0.2835, 시나리오별 개수={'chg': 16, 'dis': 15}, 결합 다중공선성 배제: raw 26개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-21 19:59 — synergy_groups_p1v4_scen_lag1zone_redunfix_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_synergy_groups.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --split-seed 0 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_scen_lag1zone_redunfix_groups --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1953_p1v2_p1v4_scen_lag1zone_redunfix_seed0 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1953_p1v2_p1v4_scen_lag1zone_redunfix_seed0\synergy_groups_p1v4_scen_lag1zone_redunfix_groups.json`
- **핵심 수치**: 전체 HI 114개 -> 그룹 114개, 평균 그룹 크기 3.37
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-09-21 20:09 — kernel_group_features_p1v4_scen_lag1zone_redunfix_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\build_kernel_group_features.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --synergy-groups-json C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1953_p1v2_p1v4_scen_lag1zone_redunfix_seed0\synergy_groups_p1v4_scen_lag1zone_redunfix_groups.json --split-seed 0 --alpha 1.0 --n-components 100 --redundancy-threshold 0.9 --combined-redundancy-threshold 0.95 --tag p1v4_scen_lag1zone_redunfix_kernel --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1953_p1v2_p1v4_scen_lag1zone_redunfix_seed0 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config 5_model/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1953_p1v2_p1v4_scen_lag1zone_redunfix_seed0\kernel_group_features_p1v4_scen_lag1zone_redunfix_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1953_p1v2_p1v4_scen_lag1zone_redunfix_seed0\kernel_group_features_p1v4_scen_lag1zone_redunfix_kernel_rejected.json`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\5_model\experiments\phase1_lab\results\p1v2_runs\0921_1953_p1v2_p1v4_scen_lag1zone_redunfix_seed0\kernel_group_features_p1v4_scen_lag1zone_redunfix_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 94개 -> 최종 93개, 평균 train R^2=0.3887, 시나리오별 개수={'chg_lo': 16, 'chg_mid': 15, 'chg_hi': 16, 'dis_hi': 16, 'dis_mid': 15, 'dis_lo': 15}, 결합 다중공선성 배제: raw 77개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 phase1_trainer_v2.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 phase1_trainer_v2.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-09-24 10:27 — synergy_groups_p1v4_scen_lag1zone_redunfix_groups_verify

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe 7_synergy/synergy.py --seg-axis q_frac_ref --axis-config {"n1":0.35,"n2":0.20,"ref_lag":1,"noise_amp":0.03,"noise_mode":"ou","noise_period_cycles":200,"n_samples":2,"tile_scope":"zone"} --split-seed 0 --max-group-size 4 --redundancy-threshold 0.9 --min-partial-corr 0.02 --prefilter-top-m 15 --tag p1v4_scen_lag1zone_redunfix_groups_verify --out-dir model_lib/results/synergy_verify_seed0 --data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/cycle --seg-data-dir D:/chanminLee/LFP_SOH_prediction_v2/_4_data_hi/q_frac_ref/n1-35%_n2-20%_N-2_tilezone_lag-1_noise-3%_ou-200/seg --model-config model_lib/config/main_qfref_S.yaml
  ```
- **결과 파일**:
  - `model_lib\results\synergy_verify_seed0\synergy_groups_p1v4_scen_lag1zone_redunfix_groups_verify.json`
- **핵심 수치**: 전체 HI 114개 -> 그룹 114개, 평균 그룹 크기 3.37
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-01 18:33 — synergy_groups_p1v4_full_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1001_1828_p1v2_p1v4_full_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1001_1828_p1v2_p1v4_full_seed42\synergy_groups_p1v4_full_groups.json`
- **핵심 수치**: 전체 HI 119개 -> 그룹 119개, 평균 그룹 크기 3.23
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-02 01:05 — synergy_groups_p1v4_full_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1002_0101_p1v2_p1v4_full_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1002_0101_p1v2_p1v4_full_seed42\synergy_groups_p1v4_full_groups.json`
- **핵심 수치**: 전체 HI 119개 -> 그룹 119개, 평균 그룹 크기 3.23
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-02 01:15 — kernel_group_features_p1v4_full_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 2차 다중공선성 배제 + 정규화 통계 저장 + 3차 결합(raw+kernel) 다중공선성 배제(시나리오별, 2026-09-18 신규)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1002_0101_p1v2_p1v4_full_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1002_0101_p1v2_p1v4_full_seed42\kernel_group_features_p1v4_full_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1002_0101_p1v2_p1v4_full_seed42\kernel_group_features_p1v4_full_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 90개 -> 최종 90개, 평균 train R^2=0.3980, 시나리오별 개수={'chg_lo': 16, 'chg_mid': 15, 'chg_hi': 15, 'dis_hi': 14, 'dis_mid': 15, 'dis_lo': 15}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-02 15:37 — synergy_groups_refact_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1002_1531_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1002_1531_p1v2_refact_seed42\synergy_groups_refact_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-02 15:41 — kernel_group_features_refact_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1002_1531_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1002_1531_p1v2_refact_seed42\kernel_group_features_refact_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1002_1531_p1v2_refact_seed42\kernel_group_features_refact_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

---

### 2026-10-05 10:09 — synergy_groups_noscenverify_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1005_0957_p1v2_noscenverify_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1005_0957_p1v2_noscenverify_seed42\synergy_groups_noscenverify_groups.json`
- **핵심 수치**: 전체 HI 32개 -> 그룹 32개, 평균 그룹 크기 2.75
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-05 10:14 — kernel_group_features_noscenverify_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1005_0957_p1v2_noscenverify_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1005_0957_p1v2_noscenverify_seed42\kernel_group_features_noscenverify_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1005_0957_p1v2_noscenverify_seed42\kernel_group_features_noscenverify_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 19개 -> 최종 19개, 평균 train R^2=0.2743, 시나리오별 개수={'chg': 10, 'dis': 9}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-05 10:21 — synergy_groups_noscenverify_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1005_1008_p1v2_noscenverify_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1005_1008_p1v2_noscenverify_seed42\synergy_groups_noscenverify_groups.json`
- **핵심 수치**: 전체 HI 32개 -> 그룹 32개, 평균 그룹 크기 2.75
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-05 10:26 — kernel_group_features_noscenverify_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1005_1008_p1v2_noscenverify_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1005_1008_p1v2_noscenverify_seed42\kernel_group_features_noscenverify_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1005_1008_p1v2_noscenverify_seed42\kernel_group_features_noscenverify_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 19개 -> 최종 19개, 평균 train R^2=0.2743, 시나리오별 개수={'chg': 10, 'dis': 9}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-08 01:50 — synergy_groups_refact_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1008_0144_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1008_0144_p1v2_refact_seed42\synergy_groups_refact_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-08 01:54 — kernel_group_features_refact_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1008_0144_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1008_0144_p1v2_refact_seed42\kernel_group_features_refact_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1008_0144_p1v2_refact_seed42\kernel_group_features_refact_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-09 02:05 — synergy_groups_refact_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1009_0200_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1009_0200_p1v2_refact_seed42\synergy_groups_refact_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-09 02:10 — kernel_group_features_refact_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1009_0200_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1009_0200_p1v2_refact_seed42\kernel_group_features_refact_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1009_0200_p1v2_refact_seed42\kernel_group_features_refact_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-09 13:48 — synergy_groups_refact_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1009_1342_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1009_1342_p1v2_refact_seed42\synergy_groups_refact_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-09 13:52 — kernel_group_features_refact_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1009_1342_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1009_1342_p1v2_refact_seed42\kernel_group_features_refact_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1009_1342_p1v2_refact_seed42\kernel_group_features_refact_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-10 06:45 — synergy_groups_refact_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_0639_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_0639_p1v2_refact_seed42\synergy_groups_refact_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-10 06:49 — kernel_group_features_refact_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_0639_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_0639_p1v2_refact_seed42\kernel_group_features_refact_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_0639_p1v2_refact_seed42\kernel_group_features_refact_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-10 11:23 — synergy_groups_refact_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_1118_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_1118_p1v2_refact_seed42\synergy_groups_refact_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-10 11:28 — kernel_group_features_refact_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_1118_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_1118_p1v2_refact_seed42\kernel_group_features_refact_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_1118_p1v2_refact_seed42\kernel_group_features_refact_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-10 17:51 — synergy_groups_refact_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_1727_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_1727_p1v2_refact_seed42\synergy_groups_refact_groups.json`
- **핵심 수치**: 전체 HI 74개 -> 그룹 74개, 평균 그룹 크기 3.36
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-10 17:56 — kernel_group_features_refact_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_1727_p1v2_refact_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_1727_p1v2_refact_seed42\kernel_group_features_refact_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1010_1727_p1v2_refact_seed42\kernel_group_features_refact_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 63개 -> 최종 63개, 평균 train R^2=0.3360, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 11, 'chg_hi': 14, 'dis_hi': 8, 'dis_mid': 11, 'dis_lo': 11}, 결합 다중공선성 배제: raw 76개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-11 01:06 — synergy_groups_warmstart_150_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_0100_p1v2_warmstart_150_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_0100_p1v2_warmstart_150_seed42\synergy_groups_warmstart_150_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-11 01:10 — kernel_group_features_warmstart_150_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_0100_p1v2_warmstart_150_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_0100_p1v2_warmstart_150_seed42\kernel_group_features_warmstart_150_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_0100_p1v2_warmstart_150_seed42\kernel_group_features_warmstart_150_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-11 10:40 — synergy_groups_warmstart_200_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_1035_p1v2_warmstart_200_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_1035_p1v2_warmstart_200_seed42\synergy_groups_warmstart_200_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-11 10:45 — kernel_group_features_warmstart_200_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_1035_p1v2_warmstart_200_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_1035_p1v2_warmstart_200_seed42\kernel_group_features_warmstart_200_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_1035_p1v2_warmstart_200_seed42\kernel_group_features_warmstart_200_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-11 17:22 — synergy_groups_noscen_full_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_1710_p1v2_noscen_full_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_1710_p1v2_noscen_full_seed42\synergy_groups_noscen_full_groups.json`
- **핵심 수치**: 전체 HI 32개 -> 그룹 32개, 평균 그룹 크기 2.75
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-11 17:28 — kernel_group_features_noscen_full_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_1710_p1v2_noscen_full_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_1710_p1v2_noscen_full_seed42\kernel_group_features_noscen_full_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1011_1710_p1v2_noscen_full_seed42\kernel_group_features_noscen_full_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 19개 -> 최종 19개, 평균 train R^2=0.2743, 시나리오별 개수={'chg': 10, 'dis': 9}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-12 02:38 — synergy_groups_base_invertedtransformer_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1012_0233_p1v2_base_invertedtransformer_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1012_0233_p1v2_base_invertedtransformer_seed42\synergy_groups_base_invertedtransformer_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-12 02:43 — kernel_group_features_base_invertedtransformer_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1012_0233_p1v2_base_invertedtransformer_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1012_0233_p1v2_base_invertedtransformer_seed42\kernel_group_features_base_invertedtransformer_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1012_0233_p1v2_base_invertedtransformer_seed42\kernel_group_features_base_invertedtransformer_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-14 16:09 — synergy_groups_no_probe_x_for_reg_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1014_1604_p1v2_no_probe_x_for_reg_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1014_1604_p1v2_no_probe_x_for_reg_seed42\synergy_groups_no_probe_x_for_reg_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-14 16:14 — kernel_group_features_no_probe_x_for_reg_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1014_1604_p1v2_no_probe_x_for_reg_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1014_1604_p1v2_no_probe_x_for_reg_seed42\kernel_group_features_no_probe_x_for_reg_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1014_1604_p1v2_no_probe_x_for_reg_seed42\kernel_group_features_no_probe_x_for_reg_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-15 16:24 — synergy_groups_no_probe_x_for_reg_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1015_1618_p1v2_no_probe_x_for_reg_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1015_1618_p1v2_no_probe_x_for_reg_seed42\synergy_groups_no_probe_x_for_reg_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-15 16:28 — kernel_group_features_no_probe_x_for_reg_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1015_1618_p1v2_no_probe_x_for_reg_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1015_1618_p1v2_no_probe_x_for_reg_seed42\kernel_group_features_no_probe_x_for_reg_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1015_1618_p1v2_no_probe_x_for_reg_seed42\kernel_group_features_no_probe_x_for_reg_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-15 23:08 — synergy_groups_noscen_no_probe_x_for_reg_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1015_2302_p1v2_noscen_no_probe_x_for_reg_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1015_2302_p1v2_noscen_no_probe_x_for_reg_seed42\synergy_groups_noscen_no_probe_x_for_reg_groups.json`
- **핵심 수치**: 전체 HI 32개 -> 그룹 32개, 평균 그룹 크기 2.75
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-15 23:13 — kernel_group_features_noscen_no_probe_x_for_reg_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1015_2302_p1v2_noscen_no_probe_x_for_reg_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1015_2302_p1v2_noscen_no_probe_x_for_reg_seed42\kernel_group_features_noscen_no_probe_x_for_reg_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1015_2302_p1v2_noscen_no_probe_x_for_reg_seed42\kernel_group_features_noscen_no_probe_x_for_reg_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 19개 -> 최종 19개, 평균 train R^2=0.2743, 시나리오별 개수={'chg': 10, 'dis': 9}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-16 10:22 — synergy_groups_no_gate_no_probe_x_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1016_p1v2_no_gate_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1016_p1v2_no_gate_no_probe_x_seed42\synergy_groups_no_gate_no_probe_x_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-16 10:26 — kernel_group_features_no_gate_no_probe_x_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1016_p1v2_no_gate_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1016_p1v2_no_gate_no_probe_x_seed42\kernel_group_features_no_gate_no_probe_x_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1016_p1v2_no_gate_no_probe_x_seed42\kernel_group_features_no_gate_no_probe_x_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-16 12:16 — synergy_groups_no_gate_no_probe_x_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1211_p1v2_no_gate_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1211_p1v2_no_gate_no_probe_x_seed42\synergy_groups_no_gate_no_probe_x_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-16 12:21 — kernel_group_features_no_gate_no_probe_x_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1211_p1v2_no_gate_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1211_p1v2_no_gate_no_probe_x_seed42\kernel_group_features_no_gate_no_probe_x_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1211_p1v2_no_gate_no_probe_x_seed42\kernel_group_features_no_gate_no_probe_x_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-16 19:20 — synergy_groups_warmstart_100_no_probe_x_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1915_p1v2_warmstart_100_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1915_p1v2_warmstart_100_no_probe_x_seed42\synergy_groups_warmstart_100_no_probe_x_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-16 19:24 — kernel_group_features_warmstart_100_no_probe_x_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1915_p1v2_warmstart_100_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1915_p1v2_warmstart_100_no_probe_x_seed42\kernel_group_features_warmstart_100_no_probe_x_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1016_1915_p1v2_warmstart_100_no_probe_x_seed42\kernel_group_features_warmstart_100_no_probe_x_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-17 05:24 — synergy_groups_n2sweep_scen_n2-10_ns4_no_probe_x_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1017_0324_p1v2_n2sweep_scen_n2-10_ns4_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1017_0324_p1v2_n2sweep_scen_n2-10_ns4_no_probe_x_seed42\synergy_groups_n2sweep_scen_n2-10_ns4_no_probe_x_groups.json`
- **핵심 수치**: 전체 HI 90개 -> 그룹 90개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-17 16:51 — synergy_groups_n2sweep_scen_n2-10_ns4_no_probe_x_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1017_1630_p1v2_n2sweep_scen_n2-10_ns4_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1017_1630_p1v2_n2sweep_scen_n2-10_ns4_no_probe_x_seed42\synergy_groups_n2sweep_scen_n2-10_ns4_no_probe_x_groups.json`
- **핵심 수치**: 전체 HI 90개 -> 그룹 90개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-17 16:56 — kernel_group_features_n2sweep_scen_n2-10_ns4_no_probe_x_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1017_1630_p1v2_n2sweep_scen_n2-10_ns4_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1017_1630_p1v2_n2sweep_scen_n2-10_ns4_no_probe_x_seed42\kernel_group_features_n2sweep_scen_n2-10_ns4_no_probe_x_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1017_1630_p1v2_n2sweep_scen_n2-10_ns4_no_probe_x_seed42\kernel_group_features_n2sweep_scen_n2-10_ns4_no_probe_x_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 55개 -> 최종 55개, 평균 train R^2=0.2222, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 9}, 결합 다중공선성 배제: raw 83개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-18 03:10 — synergy_groups_n2sweep_noscen_n2-10_ns4_no_probe_x_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1018_0118_p1v2_n2sweep_noscen_n2-10_ns4_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1018_0118_p1v2_n2sweep_noscen_n2-10_ns4_no_probe_x_seed42\synergy_groups_n2sweep_noscen_n2-10_ns4_no_probe_x_groups.json`
- **핵심 수치**: 전체 HI 32개 -> 그룹 32개, 평균 그룹 크기 2.66
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-18 03:17 — kernel_group_features_n2sweep_noscen_n2-10_ns4_no_probe_x_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1018_0118_p1v2_n2sweep_noscen_n2-10_ns4_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1018_0118_p1v2_n2sweep_noscen_n2-10_ns4_no_probe_x_seed42\kernel_group_features_n2sweep_noscen_n2-10_ns4_no_probe_x_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1018_0118_p1v2_n2sweep_noscen_n2-10_ns4_no_probe_x_seed42\kernel_group_features_n2sweep_noscen_n2-10_ns4_no_probe_x_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 18개 -> 최종 18개, 평균 train R^2=0.1621, 시나리오별 개수={'chg': 9, 'dis': 9}, 결합 다중공선성 배제: raw 26개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-18 11:21 — synergy_groups_n2sweep_scen_n2-5_ns8_no_probe_x_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1018_0755_p1v2_n2sweep_scen_n2-5_ns8_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1018_0755_p1v2_n2sweep_scen_n2-5_ns8_no_probe_x_seed42\synergy_groups_n2sweep_scen_n2-5_ns8_no_probe_x_groups.json`
- **핵심 수치**: 전체 HI 104개 -> 그룹 104개, 평균 그룹 크기 2.46
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-18 11:35 — kernel_group_features_n2sweep_scen_n2-5_ns8_no_probe_x_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1018_0755_p1v2_n2sweep_scen_n2-5_ns8_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1018_0755_p1v2_n2sweep_scen_n2-5_ns8_no_probe_x_seed42\kernel_group_features_n2sweep_scen_n2-5_ns8_no_probe_x_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1018_0755_p1v2_n2sweep_scen_n2-5_ns8_no_probe_x_seed42\kernel_group_features_n2sweep_scen_n2-5_ns8_no_probe_x_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 53개 -> 최종 53개, 평균 train R^2=0.1786, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 10, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 8}, 결합 다중공선성 배제: raw 87개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-19 14:34 — synergy_groups_n2sweep_noscen_n2-5_ns8_no_probe_x_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1019_1116_p1v2_n2sweep_noscen_n2-5_ns8_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1019_1116_p1v2_n2sweep_noscen_n2-5_ns8_no_probe_x_seed42\synergy_groups_n2sweep_noscen_n2-5_ns8_no_probe_x_groups.json`
- **핵심 수치**: 전체 HI 35개 -> 그룹 35개, 평균 그룹 크기 2.40
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-19 14:46 — kernel_group_features_n2sweep_noscen_n2-5_ns8_no_probe_x_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1019_1116_p1v2_n2sweep_noscen_n2-5_ns8_no_probe_x_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1019_1116_p1v2_n2sweep_noscen_n2-5_ns8_no_probe_x_seed42\kernel_group_features_n2sweep_noscen_n2-5_ns8_no_probe_x_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1019_1116_p1v2_n2sweep_noscen_n2-5_ns8_no_probe_x_seed42\kernel_group_features_n2sweep_noscen_n2-5_ns8_no_probe_x_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 17개 -> 최종 17개, 평균 train R^2=0.1352, 시나리오별 개수={'chg': 9, 'dis': 8}, 결합 다중공선성 배제: raw 28개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-20 03:19 — synergy_groups_soc_ref_to_reg_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_0257_p1v2_soc_ref_to_reg_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_0257_p1v2_soc_ref_to_reg_seed42\synergy_groups_soc_ref_to_reg_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-20 03:24 — kernel_group_features_soc_ref_to_reg_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_0257_p1v2_soc_ref_to_reg_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_0257_p1v2_soc_ref_to_reg_seed42\kernel_group_features_soc_ref_to_reg_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_0257_p1v2_soc_ref_to_reg_seed42\kernel_group_features_soc_ref_to_reg_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-20 13:37 — synergy_groups_socref_scen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_1220_p1v2_socref_scen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_1220_p1v2_socref_scen_seed42\synergy_groups_socref_scen_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-20 13:40 — kernel_group_features_socref_scen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_1220_p1v2_socref_scen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_1220_p1v2_socref_scen_seed42\kernel_group_features_socref_scen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_1220_p1v2_socref_scen_seed42\kernel_group_features_socref_scen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-20 18:57 — synergy_groups_socref_noscen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_1753_p1v2_socref_noscen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_1753_p1v2_socref_noscen_seed42\synergy_groups_socref_noscen_groups.json`
- **핵심 수치**: 전체 HI 32개 -> 그룹 32개, 평균 그룹 크기 2.75
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-20 19:01 — kernel_group_features_socref_noscen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_1753_p1v2_socref_noscen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_1753_p1v2_socref_noscen_seed42\kernel_group_features_socref_noscen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1020_1753_p1v2_socref_noscen_seed42\kernel_group_features_socref_noscen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 19개 -> 최종 19개, 평균 train R^2=0.2743, 시나리오별 개수={'chg': 10, 'dis': 9}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-21 00:32 — synergy_groups_reghead_transformer_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0029_p1v2_reghead_transformer_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0029_p1v2_reghead_transformer_seed42\synergy_groups_reghead_transformer_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-21 00:35 — kernel_group_features_reghead_transformer_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0029_p1v2_reghead_transformer_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0029_p1v2_reghead_transformer_seed42\kernel_group_features_reghead_transformer_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0029_p1v2_reghead_transformer_seed42\kernel_group_features_reghead_transformer_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-21 00:52 — synergy_groups_reghead_transformer_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0049_p1v2_reghead_transformer_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0049_p1v2_reghead_transformer_seed42\synergy_groups_reghead_transformer_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-21 00:55 — kernel_group_features_reghead_transformer_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0049_p1v2_reghead_transformer_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0049_p1v2_reghead_transformer_seed42\kernel_group_features_reghead_transformer_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0049_p1v2_reghead_transformer_seed42\kernel_group_features_reghead_transformer_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-21 08:02 — synergy_groups_reghead_itransformer_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0800_p1v2_reghead_itransformer_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0800_p1v2_reghead_itransformer_seed42\synergy_groups_reghead_itransformer_groups.json`
- **핵심 수치**: 전체 HI 78개 -> 그룹 78개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-21 08:05 — kernel_group_features_reghead_itransformer_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0800_p1v2_reghead_itransformer_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0800_p1v2_reghead_itransformer_seed42\kernel_group_features_reghead_itransformer_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_0800_p1v2_reghead_itransformer_seed42\kernel_group_features_reghead_itransformer_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 58개 -> 최종 58개, 평균 train R^2=0.3548, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 11}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-21 17:29 — synergy_groups_reghead_transformer_noscen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_1727_p1v2_reghead_transformer_noscen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_1727_p1v2_reghead_transformer_noscen_seed42\synergy_groups_reghead_transformer_noscen_groups.json`
- **핵심 수치**: 전체 HI 32개 -> 그룹 32개, 평균 그룹 크기 2.75
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-21 17:33 — kernel_group_features_reghead_transformer_noscen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_1727_p1v2_reghead_transformer_noscen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_1727_p1v2_reghead_transformer_noscen_seed42\kernel_group_features_reghead_transformer_noscen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_1727_p1v2_reghead_transformer_noscen_seed42\kernel_group_features_reghead_transformer_noscen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 19개 -> 최종 19개, 평균 train R^2=0.2743, 시나리오별 개수={'chg': 10, 'dis': 9}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-21 23:41 — synergy_groups_hi63_scen_mlp_probe_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_2338_p1v2_hi63_scen_mlp_probe_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_2338_p1v2_hi63_scen_mlp_probe_seed42\synergy_groups_hi63_scen_mlp_probe_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-21 23:44 — kernel_group_features_hi63_scen_mlp_probe_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_2338_p1v2_hi63_scen_mlp_probe_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_2338_p1v2_hi63_scen_mlp_probe_seed42\kernel_group_features_hi63_scen_mlp_probe_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1021_2338_p1v2_hi63_scen_mlp_probe_seed42\kernel_group_features_hi63_scen_mlp_probe_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-22 04:18 — synergy_groups_hi63_noscen_mlp_probe_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_0416_p1v2_hi63_noscen_mlp_probe_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_0416_p1v2_hi63_noscen_mlp_probe_seed42\synergy_groups_hi63_noscen_mlp_probe_groups.json`
- **핵심 수치**: 전체 HI 29개 -> 그룹 29개, 평균 그룹 크기 2.97
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-22 04:23 — kernel_group_features_hi63_noscen_mlp_probe_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_0416_p1v2_hi63_noscen_mlp_probe_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_0416_p1v2_hi63_noscen_mlp_probe_seed42\kernel_group_features_hi63_noscen_mlp_probe_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_0416_p1v2_hi63_noscen_mlp_probe_seed42\kernel_group_features_hi63_noscen_mlp_probe_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 20개 -> 최종 20개, 평균 train R^2=0.2199, 시나리오별 개수={'chg': 10, 'dis': 10}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-22 07:51 — synergy_groups_hi63_scen_transformer_probe_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_0749_p1v2_hi63_scen_transformer_probe_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_0749_p1v2_hi63_scen_transformer_probe_seed42\synergy_groups_hi63_scen_transformer_probe_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-22 07:54 — kernel_group_features_hi63_scen_transformer_probe_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_0749_p1v2_hi63_scen_transformer_probe_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_0749_p1v2_hi63_scen_transformer_probe_seed42\kernel_group_features_hi63_scen_transformer_probe_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_0749_p1v2_hi63_scen_transformer_probe_seed42\kernel_group_features_hi63_scen_transformer_probe_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-22 16:28 — synergy_groups_hi63_noscen_transformer_probe_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_1626_p1v2_hi63_noscen_transformer_probe_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_1626_p1v2_hi63_noscen_transformer_probe_seed42\synergy_groups_hi63_noscen_transformer_probe_groups.json`
- **핵심 수치**: 전체 HI 29개 -> 그룹 29개, 평균 그룹 크기 2.97
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-22 16:33 — kernel_group_features_hi63_noscen_transformer_probe_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_1626_p1v2_hi63_noscen_transformer_probe_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_1626_p1v2_hi63_noscen_transformer_probe_seed42\kernel_group_features_hi63_noscen_transformer_probe_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_1626_p1v2_hi63_noscen_transformer_probe_seed42\kernel_group_features_hi63_noscen_transformer_probe_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 20개 -> 최종 20개, 평균 train R^2=0.2199, 시나리오별 개수={'chg': 10, 'dis': 10}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-22 20:50 — synergy_groups_hi63_scen_mlp_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_2048_p1v2_hi63_scen_mlp_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_2048_p1v2_hi63_scen_mlp_seed42\synergy_groups_hi63_scen_mlp_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-22 20:53 — kernel_group_features_hi63_scen_mlp_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_2048_p1v2_hi63_scen_mlp_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_2048_p1v2_hi63_scen_mlp_seed42\kernel_group_features_hi63_scen_mlp_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_2048_p1v2_hi63_scen_mlp_seed42\kernel_group_features_hi63_scen_mlp_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-22 21:16 — synergy_groups_hi63_scen_mlp_nowarmstart_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_2113_p1v2_hi63_scen_mlp_nowarmstart_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_2113_p1v2_hi63_scen_mlp_nowarmstart_seed42\synergy_groups_hi63_scen_mlp_nowarmstart_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-22 21:19 — kernel_group_features_hi63_scen_mlp_nowarmstart_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_2113_p1v2_hi63_scen_mlp_nowarmstart_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_2113_p1v2_hi63_scen_mlp_nowarmstart_seed42\kernel_group_features_hi63_scen_mlp_nowarmstart_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1022_2113_p1v2_hi63_scen_mlp_nowarmstart_seed42\kernel_group_features_hi63_scen_mlp_nowarmstart_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-23 03:36 — synergy_groups_hi63_noscen_mlp_nowarmstart_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_0334_p1v2_hi63_noscen_mlp_nowarmstart_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_0334_p1v2_hi63_noscen_mlp_nowarmstart_seed42\synergy_groups_hi63_noscen_mlp_nowarmstart_groups.json`
- **핵심 수치**: 전체 HI 29개 -> 그룹 29개, 평균 그룹 크기 2.97
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-23 03:41 — kernel_group_features_hi63_noscen_mlp_nowarmstart_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_0334_p1v2_hi63_noscen_mlp_nowarmstart_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_0334_p1v2_hi63_noscen_mlp_nowarmstart_seed42\kernel_group_features_hi63_noscen_mlp_nowarmstart_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_0334_p1v2_hi63_noscen_mlp_nowarmstart_seed42\kernel_group_features_hi63_noscen_mlp_nowarmstart_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 20개 -> 최종 20개, 평균 train R^2=0.2199, 시나리오별 개수={'chg': 10, 'dis': 10}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-23 07:01 — synergy_groups_hi63_scen_transformer_nowarmstart_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_0659_p1v2_hi63_scen_transformer_nowarmstart_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_0659_p1v2_hi63_scen_transformer_nowarmstart_seed42\synergy_groups_hi63_scen_transformer_nowarmstart_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-23 07:04 — kernel_group_features_hi63_scen_transformer_nowarmstart_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_0659_p1v2_hi63_scen_transformer_nowarmstart_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_0659_p1v2_hi63_scen_transformer_nowarmstart_seed42\kernel_group_features_hi63_scen_transformer_nowarmstart_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_0659_p1v2_hi63_scen_transformer_nowarmstart_seed42\kernel_group_features_hi63_scen_transformer_nowarmstart_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-23 15:24 — synergy_groups_hi63_noscen_transformer_nowarmstart_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_1521_p1v2_hi63_noscen_transformer_nowarmstart_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_1521_p1v2_hi63_noscen_transformer_nowarmstart_seed42\synergy_groups_hi63_noscen_transformer_nowarmstart_groups.json`
- **핵심 수치**: 전체 HI 29개 -> 그룹 29개, 평균 그룹 크기 2.97
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-23 15:28 — kernel_group_features_hi63_noscen_transformer_nowarmstart_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_1521_p1v2_hi63_noscen_transformer_nowarmstart_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_1521_p1v2_hi63_noscen_transformer_nowarmstart_seed42\kernel_group_features_hi63_noscen_transformer_nowarmstart_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_1521_p1v2_hi63_noscen_transformer_nowarmstart_seed42\kernel_group_features_hi63_noscen_transformer_nowarmstart_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 20개 -> 최종 20개, 평균 train R^2=0.2199, 시나리오별 개수={'chg': 10, 'dis': 10}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-23 22:07 — synergy_groups_hi63_scen_mlp_probe_nowarm_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_2204_p1v2_hi63_scen_mlp_probe_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_2204_p1v2_hi63_scen_mlp_probe_nowarm_seed42\synergy_groups_hi63_scen_mlp_probe_nowarm_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-23 22:10 — kernel_group_features_hi63_scen_mlp_probe_nowarm_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_2204_p1v2_hi63_scen_mlp_probe_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_2204_p1v2_hi63_scen_mlp_probe_nowarm_seed42\kernel_group_features_hi63_scen_mlp_probe_nowarm_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1023_2204_p1v2_hi63_scen_mlp_probe_nowarm_seed42\kernel_group_features_hi63_scen_mlp_probe_nowarm_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-24 03:49 — synergy_groups_hi63_noscen_mlp_probe_nowarm_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_0347_p1v2_hi63_noscen_mlp_probe_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_0347_p1v2_hi63_noscen_mlp_probe_nowarm_seed42\synergy_groups_hi63_noscen_mlp_probe_nowarm_groups.json`
- **핵심 수치**: 전체 HI 29개 -> 그룹 29개, 평균 그룹 크기 2.97
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-24 03:54 — kernel_group_features_hi63_noscen_mlp_probe_nowarm_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_0347_p1v2_hi63_noscen_mlp_probe_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_0347_p1v2_hi63_noscen_mlp_probe_nowarm_seed42\kernel_group_features_hi63_noscen_mlp_probe_nowarm_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_0347_p1v2_hi63_noscen_mlp_probe_nowarm_seed42\kernel_group_features_hi63_noscen_mlp_probe_nowarm_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 20개 -> 최종 20개, 평균 train R^2=0.2199, 시나리오별 개수={'chg': 10, 'dis': 10}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-24 06:46 — synergy_groups_hi63_scen_transformer_probe_nowarm_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_0643_p1v2_hi63_scen_transformer_probe_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_0643_p1v2_hi63_scen_transformer_probe_nowarm_seed42\synergy_groups_hi63_scen_transformer_probe_nowarm_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-24 06:49 — kernel_group_features_hi63_scen_transformer_probe_nowarm_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_0643_p1v2_hi63_scen_transformer_probe_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_0643_p1v2_hi63_scen_transformer_probe_nowarm_seed42\kernel_group_features_hi63_scen_transformer_probe_nowarm_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_0643_p1v2_hi63_scen_transformer_probe_nowarm_seed42\kernel_group_features_hi63_scen_transformer_probe_nowarm_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-24 15:25 — synergy_groups_hi63_noscen_transformer_probe_nowarm_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_1522_p1v2_hi63_noscen_transformer_probe_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_1522_p1v2_hi63_noscen_transformer_probe_nowarm_seed42\synergy_groups_hi63_noscen_transformer_probe_nowarm_groups.json`
- **핵심 수치**: 전체 HI 29개 -> 그룹 29개, 평균 그룹 크기 2.97
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-24 15:29 — kernel_group_features_hi63_noscen_transformer_probe_nowarm_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_1522_p1v2_hi63_noscen_transformer_probe_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_1522_p1v2_hi63_noscen_transformer_probe_nowarm_seed42\kernel_group_features_hi63_noscen_transformer_probe_nowarm_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1024_1522_p1v2_hi63_noscen_transformer_probe_nowarm_seed42\kernel_group_features_hi63_noscen_transformer_probe_nowarm_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 20개 -> 최종 20개, 평균 train R^2=0.2199, 시나리오별 개수={'chg': 10, 'dis': 10}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-28 18:16 — synergy_groups_hi63_scen_mlp_union_nowarm_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1028_1813_p1v2_hi63_scen_mlp_union_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1028_1813_p1v2_hi63_scen_mlp_union_nowarm_seed42\synergy_groups_hi63_scen_mlp_union_nowarm_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-28 18:19 — kernel_group_features_hi63_scen_mlp_union_nowarm_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1028_1813_p1v2_hi63_scen_mlp_union_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1028_1813_p1v2_hi63_scen_mlp_union_nowarm_seed42\kernel_group_features_hi63_scen_mlp_union_nowarm_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1028_1813_p1v2_hi63_scen_mlp_union_nowarm_seed42\kernel_group_features_hi63_scen_mlp_union_nowarm_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-29 00:18 — synergy_groups_hi63_noscen_mlp_union_nowarm_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_0015_p1v2_hi63_noscen_mlp_union_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_0015_p1v2_hi63_noscen_mlp_union_nowarm_seed42\synergy_groups_hi63_noscen_mlp_union_nowarm_groups.json`
- **핵심 수치**: 전체 HI 29개 -> 그룹 29개, 평균 그룹 크기 2.97
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-29 00:22 — kernel_group_features_hi63_noscen_mlp_union_nowarm_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_0015_p1v2_hi63_noscen_mlp_union_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_0015_p1v2_hi63_noscen_mlp_union_nowarm_seed42\kernel_group_features_hi63_noscen_mlp_union_nowarm_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_0015_p1v2_hi63_noscen_mlp_union_nowarm_seed42\kernel_group_features_hi63_noscen_mlp_union_nowarm_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 20개 -> 최종 20개, 평균 train R^2=0.2199, 시나리오별 개수={'chg': 10, 'dis': 10}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-29 03:49 — synergy_groups_hi63_scen_transformer_union_nowarm_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_0347_p1v2_hi63_scen_transformer_union_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_0347_p1v2_hi63_scen_transformer_union_nowarm_seed42\synergy_groups_hi63_scen_transformer_union_nowarm_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-29 03:52 — kernel_group_features_hi63_scen_transformer_union_nowarm_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_0347_p1v2_hi63_scen_transformer_union_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_0347_p1v2_hi63_scen_transformer_union_nowarm_seed42\kernel_group_features_hi63_scen_transformer_union_nowarm_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_0347_p1v2_hi63_scen_transformer_union_nowarm_seed42\kernel_group_features_hi63_scen_transformer_union_nowarm_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-29 11:21 — synergy_groups_hi63_noscen_transformer_union_nowarm_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_1119_p1v2_hi63_noscen_transformer_union_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_1119_p1v2_hi63_noscen_transformer_union_nowarm_seed42\synergy_groups_hi63_noscen_transformer_union_nowarm_groups.json`
- **핵심 수치**: 전체 HI 29개 -> 그룹 29개, 평균 그룹 크기 2.97
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-29 11:26 — kernel_group_features_hi63_noscen_transformer_union_nowarm_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_1119_p1v2_hi63_noscen_transformer_union_nowarm_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_1119_p1v2_hi63_noscen_transformer_union_nowarm_seed42\kernel_group_features_hi63_noscen_transformer_union_nowarm_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1029_1119_p1v2_hi63_noscen_transformer_union_nowarm_seed42\kernel_group_features_hi63_noscen_transformer_union_nowarm_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 20개 -> 최종 20개, 평균 train R^2=0.2199, 시나리오별 개수={'chg': 10, 'dis': 10}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-31 01:18 — synergy_groups_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0117_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0117_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_mit_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-31 01:19 — kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0117_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0117_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0117_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-31 04:32 — synergy_groups_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0431_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0431_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_hust_seed42\synergy_groups_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_hust_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-31 04:34 — kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0431_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0431_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0431_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-31 09:54 — synergy_groups_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_tju_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0938_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0938_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_tju_seed42\synergy_groups_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_tju_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-31 09:54 — kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_tju_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0938_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0938_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_tju_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_0938_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_tju_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 154개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-31 11:11 — synergy_groups_hi63_scen_trm_union_nowarm_l0-1e-2_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_1109_p1v2_hi63_scen_trm_union_nowarm_l0-1e-2_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_1109_p1v2_hi63_scen_trm_union_nowarm_l0-1e-2_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_l0-1e-2_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-31 11:14 — kernel_group_features_hi63_scen_trm_union_nowarm_l0-1e-2_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_1109_p1v2_hi63_scen_trm_union_nowarm_l0-1e-2_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_1109_p1v2_hi63_scen_trm_union_nowarm_l0-1e-2_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-1e-2_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_1109_p1v2_hi63_scen_trm_union_nowarm_l0-1e-2_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-1e-2_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-31 15:20 — synergy_groups_hi63_scen_trm_union_nowarm_l0-1e-3_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_1518_p1v2_hi63_scen_trm_union_nowarm_l0-1e-3_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_1518_p1v2_hi63_scen_trm_union_nowarm_l0-1e-3_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_l0-1e-3_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-31 15:23 — kernel_group_features_hi63_scen_trm_union_nowarm_l0-1e-3_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_1518_p1v2_hi63_scen_trm_union_nowarm_l0-1e-3_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_1518_p1v2_hi63_scen_trm_union_nowarm_l0-1e-3_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-1e-3_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_1518_p1v2_hi63_scen_trm_union_nowarm_l0-1e-3_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-1e-3_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-10-31 20:07 — synergy_groups_hi63_scen_trm_union_nowarm_l0-1e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_2005_p1v2_hi63_scen_trm_union_nowarm_l0-1e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_2005_p1v2_hi63_scen_trm_union_nowarm_l0-1e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_l0-1e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-10-31 20:10 — kernel_group_features_hi63_scen_trm_union_nowarm_l0-1e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_2005_p1v2_hi63_scen_trm_union_nowarm_l0-1e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_2005_p1v2_hi63_scen_trm_union_nowarm_l0-1e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-1e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1031_2005_p1v2_hi63_scen_trm_union_nowarm_l0-1e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-1e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-01 04:41 — synergy_groups_hi63_scen_trm_union_nowarm_l0-2e-4_n2-10_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1101_0418_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-10_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1101_0418_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-10_seed42\synergy_groups_hi63_scen_trm_union_nowarm_l0-2e-4_n2-10_groups.json`
- **핵심 수치**: 전체 HI 84개 -> 그룹 84개, 평균 그룹 크기 2.90
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-01 04:46 — kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-10_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1101_0418_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-10_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1101_0418_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-10_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-10_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1101_0418_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-10_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-10_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 55개 -> 최종 55개, 평균 train R^2=0.2029, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 9}, 결합 다중공선성 배제: raw 83개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-01 22:29 — synergy_groups_hi63_scen_trm_union_nowarm_l0-2e-4_n2-30_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1101_2107_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-30_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1101_2107_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-30_seed42\synergy_groups_hi63_scen_trm_union_nowarm_l0-2e-4_n2-30_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 3.49
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-01 22:32 — kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-30_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1101_2107_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-30_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1101_2107_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-30_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-30_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1101_2107_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-30_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-30_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 62개 -> 최종 62개, 평균 train R^2=0.4019, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 11, 'chg_hi': 14, 'dis_hi': 7, 'dis_mid': 12, 'dis_lo': 10}, 결합 다중공선성 배제: raw 75개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-02 04:02 — synergy_groups_hi63_scen_trs_union_nowarm_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1102_0359_p1v2_hi63_scen_trs_union_nowarm_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1102_0359_p1v2_hi63_scen_trs_union_nowarm_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trs_union_nowarm_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-02 04:05 — kernel_group_features_hi63_scen_trs_union_nowarm_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1102_0359_p1v2_hi63_scen_trs_union_nowarm_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1102_0359_p1v2_hi63_scen_trs_union_nowarm_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trs_union_nowarm_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1102_0359_p1v2_hi63_scen_trs_union_nowarm_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trs_union_nowarm_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-02 11:56 — synergy_groups_hi63_scen_trl_union_nowarm_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1102_1153_p1v2_hi63_scen_trl_union_nowarm_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1102_1153_p1v2_hi63_scen_trl_union_nowarm_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trl_union_nowarm_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-02 11:59 — kernel_group_features_hi63_scen_trl_union_nowarm_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1102_1153_p1v2_hi63_scen_trl_union_nowarm_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1102_1153_p1v2_hi63_scen_trl_union_nowarm_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trl_union_nowarm_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1102_1153_p1v2_hi63_scen_trl_union_nowarm_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trl_union_nowarm_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-03 01:04 — synergy_groups_hi63_scen_trm_union_warm100_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_0102_p1v2_hi63_scen_trm_union_warm100_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_0102_p1v2_hi63_scen_trm_union_warm100_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_warm100_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-03 01:07 — kernel_group_features_hi63_scen_trm_union_warm100_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_0102_p1v2_hi63_scen_trm_union_warm100_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_0102_p1v2_hi63_scen_trm_union_warm100_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_warm100_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_0102_p1v2_hi63_scen_trm_union_warm100_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_warm100_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-03 08:45 — synergy_groups_hi63_noscen_trm_union_warm100_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_0843_p1v2_hi63_noscen_trm_union_warm100_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_0843_p1v2_hi63_noscen_trm_union_warm100_l0-2e-4_n2-20_seed42\synergy_groups_hi63_noscen_trm_union_warm100_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 29개 -> 그룹 29개, 평균 그룹 크기 2.97
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-03 08:49 — kernel_group_features_hi63_noscen_trm_union_warm100_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_0843_p1v2_hi63_noscen_trm_union_warm100_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_0843_p1v2_hi63_noscen_trm_union_warm100_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_noscen_trm_union_warm100_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_0843_p1v2_hi63_noscen_trm_union_warm100_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_noscen_trm_union_warm100_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 20개 -> 최종 20개, 평균 train R^2=0.2199, 시나리오별 개수={'chg': 10, 'dis': 10}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-03 17:21 — synergy_groups_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_1718_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_1718_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-03 17:24 — kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_1718_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_1718_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1103_1718_p1v2_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-04 01:22 — synergy_groups_hi63_noscen_trm_union_nowarm_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1104_0119_p1v2_hi63_noscen_trm_union_nowarm_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1104_0119_p1v2_hi63_noscen_trm_union_nowarm_l0-2e-4_n2-20_seed42\synergy_groups_hi63_noscen_trm_union_nowarm_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 29개 -> 그룹 29개, 평균 그룹 크기 2.97
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-04 01:26 — kernel_group_features_hi63_noscen_trm_union_nowarm_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1104_0119_p1v2_hi63_noscen_trm_union_nowarm_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1104_0119_p1v2_hi63_noscen_trm_union_nowarm_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_noscen_trm_union_nowarm_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1104_0119_p1v2_hi63_noscen_trm_union_nowarm_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_noscen_trm_union_nowarm_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 20개 -> 최종 20개, 평균 train R^2=0.2199, 시나리오별 개수={'chg': 10, 'dis': 10}, 결합 다중공선성 배제: raw 25개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-05 18:29 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1105_1827_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1105_1827_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-05 18:33 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1105_1827_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1105_1827_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1105_1827_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-06 00:46 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1106_0044_p1v2_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1106_0044_p1v2_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-06 00:50 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1106_0047_p1v2_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1106_0047_p1v2_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-06 00:53 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1106_0047_p1v2_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1106_0047_p1v2_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1106_0047_p1v2_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p10_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-06 06:36 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p05_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1106_0633_p1v2_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p05_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1106_0633_p1v2_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p05_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p05_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-06 06:39 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p05_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1106_0633_p1v2_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p05_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1106_0633_p1v2_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p05_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p05_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1106_0633_p1v2_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p05_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_sohbin-p05_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-07 13:41 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_cat_mean_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1107_1338_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_mean_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1107_1338_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_mean_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_cat_mean_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-07 13:44 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_cat_mean_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1107_1338_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_mean_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1107_1338_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_mean_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_cat_mean_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1107_1338_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_mean_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_cat_mean_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-07 18:19 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_cat_cls_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1107_1817_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_cls_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1107_1817_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_cls_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_cat_cls_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-07 18:22 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_cat_cls_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1107_1817_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_cls_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1107_1817_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_cls_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_cat_cls_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1107_1817_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_cls_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_cat_cls_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-08 03:21 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_blk_noattn_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_0319_p1v2_hi63_scen_trm_union_nowarm_tiebreak_blk_noattn_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_0319_p1v2_hi63_scen_trm_union_nowarm_tiebreak_blk_noattn_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_blk_noattn_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-08 03:24 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_blk_noattn_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_0319_p1v2_hi63_scen_trm_union_nowarm_tiebreak_blk_noattn_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_0319_p1v2_hi63_scen_trm_union_nowarm_tiebreak_blk_noattn_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_blk_noattn_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_0319_p1v2_hi63_scen_trm_union_nowarm_tiebreak_blk_noattn_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_blk_noattn_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-08 08:40 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_cat_noattn_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_0837_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_noattn_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_0837_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_noattn_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_cat_noattn_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-08 08:43 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_cat_noattn_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_0837_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_noattn_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_0837_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_noattn_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_cat_noattn_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_0837_p1v2_hi63_scen_trm_union_nowarm_tiebreak_cat_noattn_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_cat_noattn_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-08 13:37 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_hl_k001-blk_mean_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_1334_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k001-blk_mean_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_1334_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k001-blk_mean_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_hl_k001-blk_mean_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-08 13:40 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_hl_k001-blk_mean_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_1334_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k001-blk_mean_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_1334_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k001-blk_mean_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_hl_k001-blk_mean_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_1334_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k001-blk_mean_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_hl_k001-blk_mean_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-08 17:56 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_hl_k003-blk_mean_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_1754_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k003-blk_mean_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_1754_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k003-blk_mean_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_hl_k003-blk_mean_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-08 17:59 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_hl_k003-blk_mean_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_1754_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k003-blk_mean_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_1754_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k003-blk_mean_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_hl_k003-blk_mean_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_1754_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k003-blk_mean_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_hl_k003-blk_mean_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-08 22:13 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_hl_k01-blk_mean_l0-2e-4_n2-20_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_2210_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k01-blk_mean_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_2210_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k01-blk_mean_l0-2e-4_n2-20_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_hl_k01-blk_mean_l0-2e-4_n2-20_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-08 22:16 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_hl_k01-blk_mean_l0-2e-4_n2-20_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_2210_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k01-blk_mean_l0-2e-4_n2-20_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_2210_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k01-blk_mean_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_hl_k01-blk_mean_l0-2e-4_n2-20_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1108_2210_p1v2_hi63_scen_trm_union_nowarm_tiebreak_hl_k01-blk_mean_l0-2e-4_n2-20_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_hl_k01-blk_mean_l0-2e-4_n2-20_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-10 01:32 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0131_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0131_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_mit_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-10 01:33 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0131_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0131_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0131_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-10 03:35 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0334_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0334_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-10 03:35 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0334_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0334_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0334_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-10 05:45 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0544_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0544_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_mit_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-10 05:45 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0544_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0544_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0544_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-10 07:35 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0734_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0734_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_mit_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-10 07:36 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0734_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0734_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0734_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-10 09:43 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0942_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0942_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_mit_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-10 09:44 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0942_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0942_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_0942_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-10 11:47 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1145_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1145_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_hust_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_hust_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-10 11:49 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1145_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1145_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1145_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-5_n2-20_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-10 15:08 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1506_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1506_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-10 15:09 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1506_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1506_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1506_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-10 17:49 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1747_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1747_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_hust_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_hust_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-10 17:50 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1747_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1747_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_1747_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-2e-4_n2-20_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-10 20:32 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_2030_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_2030_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_hust_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_hust_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-10 20:33 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_2030_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_2030_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_2030_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-5e-4_n2-20_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-10 23:06 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_2304_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_2304_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_hust_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_hust_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-10 23:07 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_2304_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_2304_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1110_2304_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-3_n2-20_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-11 03:22 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_0020_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_0020_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_groups.json`
- **핵심 수치**: 전체 HI 91개 -> 그룹 91개, 평균 그룹 크기 2.54
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-11 03:25 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_0020_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_0020_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_0020_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.2510, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 10, 'chg_hi': 10, 'dis_hi': 6, 'dis_mid': 8, 'dis_lo': 8}, 결합 다중공선성 배제: raw 105개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-11 10:33 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1011_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1011_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_groups.json`
- **핵심 수치**: 전체 HI 91개 -> 그룹 91개, 평균 그룹 크기 2.54
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-11 10:37 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1011_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1011_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1011_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.2510, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 10, 'chg_hi': 10, 'dis_hi': 6, 'dis_mid': 8, 'dis_lo': 8}, 결합 다중공선성 배제: raw 105개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-11 11:43 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1122_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1122_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_groups.json`
- **핵심 수치**: 전체 HI 91개 -> 그룹 91개, 평균 그룹 크기 2.54
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-11 11:47 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1122_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1122_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1122_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.2510, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 10, 'chg_hi': 10, 'dis_hi': 6, 'dis_mid': 8, 'dis_lo': 8}, 결합 다중공선성 배제: raw 105개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-11 18:13 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1753_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1753_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_mit_groups.json`
- **핵심 수치**: 전체 HI 85개 -> 그룹 85개, 평균 그룹 크기 2.54
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-11 18:15 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1753_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1753_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_1753_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 46개 -> 최종 46개, 평균 train R^2=0.2901, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 10, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 8}, 결합 다중공선성 배제: raw 104개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-11 23:56 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_2220_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_2220_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_mit_groups.json`
- **핵심 수치**: 전체 HI 74개 -> 그룹 74개, 평균 그룹 크기 2.84
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-11 23:58 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_2220_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_2220_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1111_2220_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.3592, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 5, 'dis_mid': 7, 'dis_lo': 7}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-12 04:26 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1112_0310_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1112_0310_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_mit_groups.json`
- **핵심 수치**: 전체 HI 74개 -> 그룹 74개, 평균 그룹 크기 2.91
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-12 04:27 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1112_0310_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1112_0310_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1112_0310_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 50개 -> 최종 50개, 평균 train R^2=0.4548, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 13, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 7}, 결합 다중공선성 배제: raw 108개/kernel 2개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-12 07:06 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1112_0649_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1112_0649_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_mit_groups.json`
- **핵심 수치**: 전체 HI 66개 -> 그룹 66개, 평균 그룹 크기 3.38
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-12 07:07 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1112_0649_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1112_0649_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1112_0649_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 52개 -> 최종 52개, 평균 train R^2=0.5090, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 11, 'chg_hi': 14, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 7}, 결합 다중공선성 배제: raw 102개/kernel 4개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-13 12:42 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_1150_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_1150_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_mit_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_mit_groups.json`
- **핵심 수치**: 전체 HI 80개 -> 그룹 80개, 평균 그룹 크기 2.89
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-13 12:42 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_1150_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_1150_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_1150_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_mit_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 51개 -> 최종 51개, 평균 train R^2=0.5655, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 14, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 5}, 결합 다중공선성 배제: raw 85개/kernel 5개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-13 13:54 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_1333_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_1333_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_hust_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_hust_groups.json`
- **핵심 수치**: 전체 HI 89개 -> 그룹 89개, 평균 그룹 크기 2.48
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-13 14:01 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_1333_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_1333_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_1333_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 46개 -> 최종 46개, 평균 train R^2=0.2518, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 8, 'chg_hi': 10, 'dis_hi': 7, 'dis_mid': 8, 'dis_lo': 7}, 결합 다중공선성 배제: raw 103개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-13 22:36 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_2217_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_2217_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_hust_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_hust_groups.json`
- **핵심 수치**: 전체 HI 83개 -> 그룹 83개, 평균 그룹 크기 2.61
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-13 22:39 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_2217_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_2217_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1113_2217_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 46개 -> 최종 46개, 평균 train R^2=0.2954, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 8, 'chg_hi': 9, 'dis_hi': 6, 'dis_mid': 10, 'dis_lo': 8}, 결합 다중공선성 배제: raw 117개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-14 03:59 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_0341_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_0341_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_hust_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_hust_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.81
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-14 04:02 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_0341_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_0341_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_0341_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 45개 -> 최종 45개, 평균 train R^2=0.3578, 시나리오별 개수={'chg_lo': 4, 'chg_mid': 5, 'chg_hi': 10, 'dis_hi': 7, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 115개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-14 08:06 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_0749_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_0749_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_hust_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_hust_groups.json`
- **핵심 수치**: 전체 HI 69개 -> 그룹 69개, 평균 그룹 크기 2.94
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-14 08:08 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_0749_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_0749_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_0749_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4707, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 10, 'dis_hi': 6, 'dis_mid': 12, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-14 10:52 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1035_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1035_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_hust_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_hust_groups.json`
- **핵심 수치**: 전체 HI 75개 -> 그룹 75개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-14 10:54 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1035_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1035_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1035_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4909, 시나리오별 개수={'chg_lo': 3, 'chg_mid': 6, 'chg_hi': 13, 'dis_hi': 5, 'dis_mid': 12, 'dis_lo': 9}, 결합 다중공선성 배제: raw 110개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-14 15:54 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1538_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1538_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_hust_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_hust_groups.json`
- **핵심 수치**: 전체 HI 75개 -> 그룹 75개, 평균 그룹 크기 3.07
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-14 15:55 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1538_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1538_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1538_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_hust_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 54개 -> 최종 54개, 평균 train R^2=0.5528, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 6, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 12, 'dis_lo': 10}, 결합 다중공선성 배제: raw 94개/kernel 4개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-14 17:49 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_tju_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1716_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1716_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_tju_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_tju_groups.json`
- **핵심 수치**: 전체 HI 80개 -> 그룹 80개, 평균 그룹 크기 2.23
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-14 17:49 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_tju_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1716_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1716_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_tju_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_1716_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-5_tju_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 35개 -> 최종 35개, 평균 train R^2=0.3492, 시나리오별 개수={'chg_lo': 4, 'chg_mid': 6, 'chg_hi': 6, 'dis_hi': 7, 'dis_mid': 7, 'dis_lo': 5}, 결합 다중공선성 배제: raw 158개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-14 22:06 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_tju_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_2142_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_2142_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_tju_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_tju_groups.json`
- **핵심 수치**: 전체 HI 77개 -> 그룹 77개, 평균 그룹 크기 2.39
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-14 22:06 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_tju_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_2142_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_2142_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_tju_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_2142_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-10_tju_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 36개 -> 최종 36개, 평균 train R^2=0.3610, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 8, 'chg_hi': 4, 'dis_hi': 6, 'dis_mid': 7, 'dis_lo': 5}, 결합 다중공선성 배제: raw 150개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-15 00:17 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_tju_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_2357_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_2357_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_tju_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_tju_groups.json`
- **핵심 수치**: 전체 HI 69개 -> 그룹 69개, 평균 그룹 크기 2.61
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-15 00:18 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_tju_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_2357_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_2357_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_tju_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1114_2357_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-15_tju_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 38개 -> 최종 38개, 평균 train R^2=0.3754, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 9, 'chg_hi': 5, 'dis_hi': 7, 'dis_mid': 6, 'dis_lo': 5}, 결합 다중공선성 배제: raw 147개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-15 01:29 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0123_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0123_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-15 01:29 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0123_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0123_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0123_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 154개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-15 02:35 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_tju_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0218_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0218_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_tju_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_tju_groups.json`
- **핵심 수치**: 전체 HI 59개 -> 그룹 59개, 평균 그룹 크기 2.83
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-15 02:35 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_tju_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0218_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0218_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_tju_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0218_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-25_tju_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 36개 -> 최종 36개, 평균 train R^2=0.5042, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 7, 'chg_hi': 6, 'dis_hi': 7, 'dis_mid': 6, 'dis_lo': 4}, 결합 다중공선성 배제: raw 144개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-15 03:40 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_tju_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0323_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0323_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_tju_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_tju_groups.json`
- **핵심 수치**: 전체 HI 65개 -> 그룹 65개, 평균 그룹 크기 2.82
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-15 03:40 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_tju_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0323_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0323_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_tju_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0323_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-30_tju_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 39개 -> 최종 39개, 평균 train R^2=0.5834, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 8, 'chg_hi': 6, 'dis_hi': 6, 'dis_mid': 7, 'dis_lo': 6}, 결합 다중공선성 배제: raw 138개/kernel 3개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-15 04:55 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_tju_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0443_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0443_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_tju_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_tju_groups.json`
- **핵심 수치**: 전체 HI 64개 -> 그룹 64개, 평균 그룹 크기 2.75
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-15 04:55 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_tju_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0443_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0443_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_tju_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1115_0443_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_tju_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-35_tju_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 36개 -> 최종 36개, 평균 train R^2=0.6843, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 7, 'chg_hi': 4, 'dis_hi': 7, 'dis_mid': 7, 'dis_lo': 4}, 결합 다중공선성 배제: raw 127개/kernel 7개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-18 15:26 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1525_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1525_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_seed43\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-18 15:27 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1525_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1525_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1525_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-18 17:13 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1712_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1712_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_seed44\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-18 17:14 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1712_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1712_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1712_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps3_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-18 19:21 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1920_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1920_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_seed43\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-18 19:22 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1920_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1920_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_1920_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-18 21:59 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_2158_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_2158_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_seed44\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-18 22:01 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_2158_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_2158_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1118_2158_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps3_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-19 00:32 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0027_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0027_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_seed43\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-19 00:33 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0027_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0027_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0027_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 154개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-19 01:33 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0127_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0127_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_seed44\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-19 01:33 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0127_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0127_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0127_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps3_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 154개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-19 03:52 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps0_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0236_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps0_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0236_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps0_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps0_groups.json`
- **핵심 수치**: 전체 HI 74개 -> 그룹 74개, 평균 그룹 크기 2.89
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-19 03:53 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps0_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0236_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps0_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0236_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps0_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps0_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0236_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps0_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-eps0_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4303, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 9, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 7, 'dis_lo': 7}, 결합 다중공선성 배제: raw 119개/kernel 2개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-19 06:19 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps0_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0602_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps0_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0602_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps0_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps0_groups.json`
- **핵심 수치**: 전체 HI 67개 -> 그룹 67개, 평균 그룹 크기 3.00
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-19 06:21 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps0_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0602_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps0_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0602_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps0_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps0_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0602_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps0_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-eps0_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 46개 -> 최종 46개, 평균 train R^2=0.4694, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 10, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 117개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-19 09:03 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps0_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0847_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps0_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0847_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps0_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps0_groups.json`
- **핵심 수치**: 전체 HI 56개 -> 그룹 56개, 평균 그룹 크기 2.80
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-19 09:03 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps0_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0847_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps0_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0847_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps0_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps0_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_0847_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps0_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-eps0_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4918, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 7, 'dis_mid': 5, 'dis_lo': 2}, 결합 다중공선성 배제: raw 155개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-19 11:18 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1004_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1004_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.93
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-19 11:19 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1004_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1004_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1004_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4343, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 7}, 결합 다중공선성 배제: raw 110개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-19 13:19 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1302_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1302_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed43\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.93
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-19 13:20 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1302_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1302_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1302_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4343, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 7}, 결합 다중공선성 배제: raw 110개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-19 15:37 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1520_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1520_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed44\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.93
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-19 15:38 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1520_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1520_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1520_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold100_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4343, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 7}, 결합 다중공선성 배제: raw 110개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-19 17:53 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1736_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1736_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-19 17:55 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1736_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1736_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_1736_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 44개 -> 최종 44개, 평균 train R^2=0.4840, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 5, 'chg_hi': 11, 'dis_hi': 5, 'dis_mid': 10, 'dis_lo': 8}, 결합 다중공선성 배제: raw 117개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-19 20:37 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_2020_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_2020_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed43\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-19 20:38 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_2020_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_2020_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_2020_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 44개 -> 최종 44개, 평균 train R^2=0.4840, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 5, 'chg_hi': 11, 'dis_hi': 5, 'dis_mid': 10, 'dis_lo': 8}, 결합 다중공선성 배제: raw 117개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-19 23:34 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_2316_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_2316_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed44\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-19 23:35 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_2316_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_2316_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1119_2316_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold100_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 44개 -> 최종 44개, 평균 train R^2=0.4840, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 5, 'chg_hi': 11, 'dis_hi': 5, 'dis_mid': 10, 'dis_lo': 8}, 결합 다중공선성 배제: raw 117개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-20 02:26 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_0211_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_0211_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_groups.json`
- **핵심 수치**: 전체 HI 64개 -> 그룹 64개, 평균 그룹 크기 2.55
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-20 02:27 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_0211_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_0211_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_0211_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 32개 -> 최종 32개, 평균 train R^2=0.4509, 시나리오별 개수={'chg_lo': 4, 'chg_mid': 7, 'chg_hi': 5, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 4}, 결합 다중공선성 배제: raw 158개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-20 11:30 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1124_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1124_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed43\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_groups.json`
- **핵심 수치**: 전체 HI 64개 -> 그룹 64개, 평균 그룹 크기 2.55
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-20 11:30 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1124_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1124_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1124_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 32개 -> 최종 32개, 평균 train R^2=0.4509, 시나리오별 개수={'chg_lo': 4, 'chg_mid': 7, 'chg_hi': 5, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 4}, 결합 다중공선성 배제: raw 158개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-20 12:31 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1226_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1226_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed44\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_groups.json`
- **핵심 수치**: 전체 HI 64개 -> 그룹 64개, 평균 그룹 크기 2.55
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-20 12:31 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1226_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1226_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1226_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold100_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 32개 -> 최종 32개, 평균 train R^2=0.4509, 시나리오별 개수={'chg_lo': 4, 'chg_mid': 7, 'chg_hi': 5, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 4}, 결합 다중공선성 배제: raw 158개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-20 14:41 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1324_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1324_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_groups.json`
- **핵심 수치**: 전체 HI 77개 -> 그룹 77개, 평균 그룹 크기 2.81
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-20 14:42 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1324_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1324_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1324_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4331, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 7}, 결합 다중공선성 배제: raw 110개/kernel 2개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-20 16:53 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1636_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1636_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed43\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_groups.json`
- **핵심 수치**: 전체 HI 77개 -> 그룹 77개, 평균 그룹 크기 2.81
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-20 16:54 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1636_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1636_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1636_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4331, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 7}, 결합 다중공선성 배제: raw 110개/kernel 2개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-20 19:24 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1907_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1907_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed44\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_groups.json`
- **핵심 수치**: 전체 HI 77개 -> 그룹 77개, 평균 그룹 크기 2.81
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-20 19:25 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1907_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1907_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_1907_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_refsens-hold200_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4331, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 7}, 결합 다중공선성 배제: raw 110개/kernel 2개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-20 21:25 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_2108_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_2108_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_groups.json`
- **핵심 수치**: 전체 HI 75개 -> 그룹 75개, 평균 그룹 크기 2.80
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-20 21:27 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_2108_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_2108_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_2108_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 50개 -> 최종 50개, 평균 train R^2=0.4345, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 9, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 12, 'dis_lo': 7}, 결합 다중공선성 배제: raw 115개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-21 00:03 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_2346_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_2346_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed43\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_groups.json`
- **핵심 수치**: 전체 HI 75개 -> 그룹 75개, 평균 그룹 크기 2.80
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-21 00:05 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_2346_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_2346_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1120_2346_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 50개 -> 최종 50개, 평균 train R^2=0.4345, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 9, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 12, 'dis_lo': 7}, 결합 다중공선성 배제: raw 115개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-21 02:41 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0223_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0223_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed44\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_groups.json`
- **핵심 수치**: 전체 HI 75개 -> 그룹 75개, 평균 그룹 크기 2.80
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-21 02:42 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0223_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0223_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0223_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_refsens-hold200_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 50개 -> 최종 50개, 평균 train R^2=0.4345, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 9, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 12, 'dis_lo': 7}, 결합 다중공선성 배제: raw 115개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-21 05:22 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0506_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0506_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_groups.json`
- **핵심 수치**: 전체 HI 65개 -> 그룹 65개, 평균 그룹 크기 2.63
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-21 05:22 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0506_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0506_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0506_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 36개 -> 최종 36개, 평균 train R^2=0.4157, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 8, 'chg_hi': 6, 'dis_hi': 7, 'dis_mid': 6, 'dis_lo': 4}, 결합 다중공선성 배제: raw 149개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-21 06:09 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0604_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0604_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed43\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_groups.json`
- **핵심 수치**: 전체 HI 65개 -> 그룹 65개, 평균 그룹 크기 2.63
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-21 06:09 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0604_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed43
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0604_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0604_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed43\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 36개 -> 최종 36개, 평균 train R^2=0.4157, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 8, 'chg_hi': 6, 'dis_hi': 7, 'dis_mid': 6, 'dis_lo': 4}, 결합 다중공선성 배제: raw 149개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-21 07:07 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0702_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0702_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed44\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_groups.json`
- **핵심 수치**: 전체 HI 65개 -> 그룹 65개, 평균 그룹 크기 2.63
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-21 07:07 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0702_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed44
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0702_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1121_0702_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_seed44\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_refsens-hold200_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 36개 -> 최종 36개, 평균 train R^2=0.4157, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 8, 'chg_hi': 6, 'dis_hi': 7, 'dis_mid': 6, 'dis_lo': 4}, 결합 다중공선성 배제: raw 149개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-25 22:38 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-kernel_off-1_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1125_2237_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-kernel_off-1_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1125_2237_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-kernel_off-1_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-kernel_off-1_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-25 22:39 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-kernel_off-1_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1125_2237_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-kernel_off-1_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1125_2237_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-kernel_off-1_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-kernel_off-1_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1125_2237_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-kernel_off-1_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-kernel_off-1_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-26 00:28 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-kernel_off-1_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_0026_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-kernel_off-1_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_0026_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-kernel_off-1_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-kernel_off-1_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-26 00:29 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-kernel_off-1_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_0026_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-kernel_off-1_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_0026_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-kernel_off-1_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-kernel_off-1_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_0026_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-kernel_off-1_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-kernel_off-1_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-26 02:51 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-kernel_off-1_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_0246_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-kernel_off-1_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_0246_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-kernel_off-1_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-kernel_off-1_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-26 02:52 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-kernel_off-1_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_0246_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-kernel_off-1_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_0246_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-kernel_off-1_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-kernel_off-1_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_0246_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-kernel_off-1_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-kernel_off-1_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 154개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-26 10:51 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.9_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1050_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.9_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1050_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.9_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.9_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-26 10:51 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.9_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1050_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.9_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1050_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.9_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.9_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1050_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.9_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.9_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 146개/kernel 5개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-26 12:38 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.98_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1238_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.98_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1238_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.98_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.98_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-26 12:39 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.98_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1238_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.98_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1238_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.98_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.98_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1238_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.98_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-0.98_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 82개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-26 14:12 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-off_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1411_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-off_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1411_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-off_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-off_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-26 14:13 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-off_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1411_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-off_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1411_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-off_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-off_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1411_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-off_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-comb_red-off_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-26 16:04 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.9_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1603_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.9_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1603_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.9_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.9_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-26 16:06 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.9_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1603_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.9_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1603_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.9_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.9_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1603_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.9_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.9_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 147개/kernel 2개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-26 18:32 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.98_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1830_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.98_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1830_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.98_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.98_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-26 18:33 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.98_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1830_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.98_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1830_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.98_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.98_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_1830_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.98_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-0.98_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 79개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-26 21:22 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-off_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_2121_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-off_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_2121_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-off_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-off_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-26 21:24 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-off_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_2121_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-off_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_2121_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-off_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-off_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1126_2121_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-off_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-comb_red-off_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-27 00:08 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.9_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0003_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.9_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0003_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.9_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.9_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-27 00:09 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.9_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0003_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.9_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0003_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.9_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.9_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0003_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.9_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.9_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 187개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-27 00:59 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.98_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0054_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.98_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0054_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.98_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.98_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-27 01:00 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.98_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0054_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.98_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0054_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.98_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.98_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0054_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.98_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-0.98_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 121개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-27 02:06 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-off_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0201_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-off_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0201_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-off_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-off_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-27 02:06 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-off_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0201_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-off_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0201_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-off_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-off_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_0201_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-off_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-comb_red-off_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-27 13:59 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-kernel_off-1_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_1356_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-kernel_off-1_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_1356_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-kernel_off-1_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-kernel_off-1_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-27 14:02 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-kernel_off-1_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_1356_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-kernel_off-1_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_1356_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-kernel_off-1_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-kernel_off-1_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_1356_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-kernel_off-1_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-kernel_off-1_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 78개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-27 19:00 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-comb_red-off_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_1857_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-comb_red-off_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_1857_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-comb_red-off_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-comb_red-off_groups.json`
- **핵심 수치**: 전체 HI 76개 -> 그룹 76개, 평균 그룹 크기 3.21
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-27 19:03 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-comb_red-off_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_1857_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-comb_red-off_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_1857_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-comb_red-off_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-comb_red-off_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1127_1857_p1v2_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-comb_red-off_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_l0-2e-4_n2-20_sk-comb_red-off_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 59개 -> 최종 59개, 평균 train R^2=0.3291, 시나리오별 개수={'chg_lo': 9, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-28 10:50 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1049_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1049_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kfree_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-28 10:51 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1049_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1049_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1049_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-28 14:08 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-koff_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1407_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1407_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-koff_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-koff_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-28 14:08 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-koff_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1407_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1407_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-koff_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1407_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-koff_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-28 15:20 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kpen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1519_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1519_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kpen_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kpen_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-28 15:21 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kpen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1519_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1519_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kpen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1519_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kpen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-28 16:56 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1655_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1655_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kfree_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-28 16:57 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1655_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1655_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1655_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l06.3e-3-kfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-28 18:25 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-koff_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1824_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1824_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-koff_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-koff_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-28 18:25 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-koff_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1824_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1824_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-koff_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1824_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-koff_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-28 19:31 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kpen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1930_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1930_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kpen_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kpen_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-28 19:32 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kpen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1930_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1930_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kpen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_1930_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kpen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-28 21:27 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_2126_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_2126_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kfree_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-28 21:27 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_2126_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_2126_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_2126_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l01e-4-kfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-28 23:41 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-koff_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_2340_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_2340_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-koff_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-koff_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-28 23:42 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-koff_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_2340_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_2340_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-koff_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1128_2340_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-koff_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 00:31 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kpen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0030_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0030_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kpen_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kpen_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 00:32 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kpen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0030_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0030_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kpen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0030_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kpen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 01:49 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0148_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0148_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kfree_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 01:50 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0148_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0148_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0148_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 03:00 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0258_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0258_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kfree_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 03:01 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0258_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0258_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0258_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 05:31 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-koff_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0529_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0529_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-koff_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-koff_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 05:32 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-koff_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0529_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0529_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-koff_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0529_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-koff_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 07:08 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kpen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0706_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0706_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kpen_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kpen_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 07:09 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kpen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0706_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0706_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kpen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0706_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kpen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 09:17 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0916_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0916_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kfree_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 09:19 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0916_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0916_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_0916_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l06.3e-3-kfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 12:12 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-koff_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1210_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1210_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-koff_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-koff_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 12:13 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-koff_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1210_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1210_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-koff_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1210_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-koff_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 13:41 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kpen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1339_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1339_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kpen_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kpen_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 13:42 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kpen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1339_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1339_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kpen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1339_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kpen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 15:19 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1518_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1518_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kfree_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 15:20 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1518_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1518_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1518_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l01e-4-kfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 16:57 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-koff_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1656_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1656_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-koff_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-koff_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 16:59 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-koff_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1656_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1656_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-koff_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1656_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-koff_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 18:07 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kpen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1806_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1806_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kpen_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kpen_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 18:09 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kpen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1806_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1806_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kpen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1806_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kpen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 19:47 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1946_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1946_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kfree_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 19:49 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1946_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1946_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_1946_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 21:38 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2132_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2132_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kfree_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 21:38 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2132_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2132_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2132_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 22:35 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-koff_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2230_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2230_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-koff_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-koff_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 22:35 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-koff_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2230_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2230_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-koff_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2230_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-koff_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 154개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 23:03 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kpen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2258_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2258_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kpen_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kpen_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 23:03 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kpen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2258_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2258_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kpen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2258_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kpen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-29 23:38 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2333_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2333_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kfree_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-29 23:38 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2333_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2333_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1129_2333_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l06.3e-3-kfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-30 00:19 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-koff_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0013_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0013_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-koff_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-koff_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-30 00:19 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-koff_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0013_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0013_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-koff_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0013_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-koff_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 154개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-30 00:58 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kpen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0053_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0053_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kpen_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kpen_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-30 00:58 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kpen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0053_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0053_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kpen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0053_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kpen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-30 01:41 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0136_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0136_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kfree_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-30 01:42 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0136_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0136_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0136_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l01e-4-kfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-30 02:25 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-koff_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0219_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0219_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-koff_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-koff_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-30 02:25 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-koff_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0219_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-koff_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0219_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-koff_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0219_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-koff_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-koff_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 154개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-30 02:50 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kpen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0245_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0245_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kpen_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kpen_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-30 02:51 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kpen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0245_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0245_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kpen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0245_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kpen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-30 03:21 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0316_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0316_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kfree_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-30 03:22 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0316_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0316_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_0316_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-30 11:39 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kxfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1138_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kxfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1138_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kxfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kxfree_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-30 11:40 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kxfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1138_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kxfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1138_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kxfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kxfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1138_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kxfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-mlp-l06.3e-3-kxfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-30 13:13 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1312_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1312_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxfree_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-30 13:14 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1312_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1312_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1312_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-30 16:49 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxpen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1648_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1648_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxpen_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxpen_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-30 16:50 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxpen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1648_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1648_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxpen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1648_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_sk-km-trm-l01e-4-kxpen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-30 18:34 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kxfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1832_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kxfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1832_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kxfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kxfree_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-30 18:35 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kxfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1832_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kxfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1832_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kxfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kxfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_1832_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kxfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-mlp-l06.3e-3-kxfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-30 21:09 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_2108_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_2108_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxfree_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-30 21:11 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_2108_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_2108_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_2108_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-11-30 23:46 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxpen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_2345_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_2345_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxpen_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxpen_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-11-30 23:48 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxpen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_2345_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_2345_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxpen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1130_2345_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_sk-km-trm-l01e-4-kxpen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-01 03:16 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kxfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0310_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kxfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0310_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kxfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kxfree_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-01 03:16 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kxfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0310_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kxfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0310_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kxfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kxfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0310_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kxfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-mlp-l06.3e-3-kxfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-01 04:15 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxfree_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0409_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0409_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxfree_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxfree_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-01 04:15 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxfree_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0409_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxfree_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0409_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxfree_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0409_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxfree_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxfree_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-01 05:13 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxpen_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0508_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0508_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxpen_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxpen_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-01 05:14 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxpen_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0508_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxpen_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0508_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxpen_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1201_0508_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxpen_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_sk-km-trm-l01e-4-kxpen_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 0개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-02 03:14 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nz_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0313_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nz_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0313_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nz_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nz_groups.json`
- **핵심 수치**: 전체 HI 26개 -> 그룹 26개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-02 03:16 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nz_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0313_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nz_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0313_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nz_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nz_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0313_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nz_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nz_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 17개 -> 최종 17개, 평균 train R^2=0.3143, 시나리오별 개수={'chg': 9, 'dis': 8}, 결합 다중공선성 배제: raw 33개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-02 04:14 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nz_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0413_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nz_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0413_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nz_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nz_groups.json`
- **핵심 수치**: 전체 HI 25개 -> 그룹 25개, 평균 그룹 크기 3.08
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-02 04:16 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nz_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0413_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nz_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0413_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nz_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nz_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0413_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nz_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nz_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 17개 -> 최종 17개, 평균 train R^2=0.3867, 시나리오별 개수={'chg': 9, 'dis': 8}, 결합 다중공선성 배제: raw 28개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-02 05:40 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nz_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0540_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nz_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0540_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nz_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nz_groups.json`
- **핵심 수치**: 전체 HI 20개 -> 그룹 20개, 평균 그룹 크기 3.15
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-02 05:41 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nz_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0540_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nz_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0540_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nz_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nz_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0540_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nz_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nz_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 15개 -> 최종 15개, 평균 train R^2=0.3918, 시나리오별 개수={'chg': 7, 'dis': 8}, 결합 다중공선성 배제: raw 47개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-02 06:21 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sf_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0620_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sf_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0620_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sf_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sf_groups.json`
- **핵심 수치**: 전체 HI 75개 -> 그룹 75개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-02 06:22 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sf_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0620_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sf_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0620_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sf_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sf_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0620_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sf_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sf_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4123, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 5, 'dis_mid': 7, 'dis_lo': 7}, 결합 다중공선성 배제: raw 120개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-02 07:35 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sf_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0734_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sf_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0734_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sf_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sf_groups.json`
- **핵심 수치**: 전체 HI 74개 -> 그룹 74개, 평균 그룹 크기 2.82
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-02 07:37 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sf_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0734_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sf_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0734_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sf_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sf_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_0734_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sf_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sf_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4840, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 5, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 12, 'dis_lo': 8}, 결합 다중공선성 배제: raw 111개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-02 10:04 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sf_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1004_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sf_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1004_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sf_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sf_groups.json`
- **핵심 수치**: 전체 HI 60개 -> 그룹 60개, 평균 그룹 크기 2.73
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-02 10:05 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sf_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1004_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sf_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1004_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sf_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sf_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1004_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sf_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sf_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 34개 -> 최종 34개, 평균 train R^2=0.5047, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 7, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 152개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-02 10:58 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nf_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1057_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nf_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1057_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nf_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nf_groups.json`
- **핵심 수치**: 전체 HI 26개 -> 그룹 26개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-02 10:59 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nf_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1057_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nf_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1057_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nf_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nf_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1057_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nf_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-nf_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 16개 -> 최종 16개, 평균 train R^2=0.3356, 시나리오별 개수={'chg': 9, 'dis': 7}, 결합 다중공선성 배제: raw 33개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-02 11:56 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nf_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1155_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nf_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1155_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nf_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nf_groups.json`
- **핵심 수치**: 전체 HI 27개 -> 그룹 27개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-02 11:58 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nf_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1155_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nf_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1155_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nf_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nf_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1155_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nf_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-nf_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 17개 -> 최종 17개, 평균 train R^2=0.3688, 시나리오별 개수={'chg': 9, 'dis': 8}, 결합 다중공선성 배제: raw 27개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-02 13:42 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nf_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1342_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nf_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1342_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nf_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nf_groups.json`
- **핵심 수치**: 전체 HI 22개 -> 그룹 22개, 평균 그룹 크기 2.86
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-02 13:43 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nf_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1342_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nf_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1342_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nf_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nf_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1342_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nf_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-nf_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 15개 -> 최종 15개, 평균 train R^2=0.3933, 시나리오별 개수={'chg': 7, 'dis': 8}, 결합 다중공선성 배제: raw 47개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-02 14:26 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit-hust_st-pool_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1423_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit-hust_st-pool_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1423_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit-hust_st-pool_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit-hust_st-pool_groups.json`
- **핵심 수치**: 전체 HI 74개 -> 그룹 74개, 평균 그룹 크기 3.27
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-02 14:29 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit-hust_st-pool_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1423_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit-hust_st-pool_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1423_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit-hust_st-pool_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit-hust_st-pool_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1423_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit-hust_st-pool_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit-hust_st-pool_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 57개 -> 최종 57개, 평균 train R^2=0.3413, 시나리오별 개수={'chg_lo': 8, 'chg_mid': 10, 'chg_hi': 12, 'dis_hi': 7, 'dis_mid': 10, 'dis_lo': 10}, 결합 다중공선성 배제: raw 80개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-02 18:47 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-rn_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1846_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-rn_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1846_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-rn_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-rn_groups.json`
- **핵심 수치**: 전체 HI 86개 -> 그룹 86개, 평균 그룹 크기 2.86
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-02 18:48 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-rn_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1846_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-rn_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1846_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-rn_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-rn_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_1846_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-rn_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-rn_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 56개 -> 최종 56개, 평균 train R^2=0.2520, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 12, 'chg_hi': 13, 'dis_hi': 7, 'dis_mid': 7, 'dis_lo': 10}, 결합 다중공선성 배제: raw 87개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-02 22:18 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-rn_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_2216_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-rn_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_2216_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-rn_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-rn_groups.json`
- **핵심 수치**: 전체 HI 89개 -> 그룹 89개, 평균 그룹 크기 2.76
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-02 22:20 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-rn_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_2216_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-rn_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_2216_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-rn_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-rn_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1202_2216_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-rn_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-rn_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 54개 -> 최종 54개, 평균 train R^2=0.2151, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 8, 'chg_hi': 11, 'dis_hi': 8, 'dis_mid': 11, 'dis_lo': 10}, 결합 다중공선성 배제: raw 75개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-03 02:54 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-rn_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_0253_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-rn_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_0253_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-rn_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-rn_groups.json`
- **핵심 수치**: 전체 HI 85개 -> 그룹 85개, 평균 그룹 크기 2.55
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-03 02:54 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-rn_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_0253_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-rn_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_0253_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-rn_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-rn_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_0253_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-rn_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-rn_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 45개 -> 최종 45개, 평균 train R^2=0.2621, 시나리오별 개수={'chg_lo': 6, 'chg_mid': 9, 'chg_hi': 8, 'dis_hi': 9, 'dis_mid': 8, 'dis_lo': 5}, 결합 다중공선성 배제: raw 102개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-03 09:38 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dc_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_0937_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dc_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_0937_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dc_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dc_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-03 09:39 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dc_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_0937_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dc_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_0937_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dc_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dc_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_0937_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dc_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dc_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-03 10:54 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dc_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1053_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dc_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1053_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dc_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dc_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-03 10:56 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dc_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1053_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dc_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1053_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dc_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dc_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1053_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dc_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dc_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-03 12:46 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dc_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1246_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dc_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1246_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dc_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dc_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-03 12:47 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dc_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1246_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dc_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1246_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dc_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dc_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1246_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dc_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dc_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 154개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-03 13:28 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sh_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1327_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sh_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1327_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sh_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sh_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-03 13:29 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sh_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1327_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sh_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1327_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sh_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sh_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1327_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sh_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-sh_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-03 15:04 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sh_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1502_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sh_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1502_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sh_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sh_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-03 15:05 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sh_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1502_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sh_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1502_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sh_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sh_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1502_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sh_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-sh_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-03 17:14 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sh_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1714_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sh_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1714_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sh_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sh_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-03 17:15 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sh_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1714_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sh_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1714_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sh_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sh_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1714_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sh_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-sh_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 154개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-03 18:06 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dcsh_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1805_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dcsh_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1805_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dcsh_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dcsh_groups.json`
- **핵심 수치**: 전체 HI 73개 -> 그룹 73개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-03 18:07 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dcsh_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1805_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dcsh_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1805_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dcsh_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dcsh_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_1805_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dcsh_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_mit_st-dcsh_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 48개 -> 최종 48개, 평균 train R^2=0.4204, 시나리오별 개수={'chg_lo': 7, 'chg_mid': 11, 'chg_hi': 12, 'dis_hi': 6, 'dis_mid': 6, 'dis_lo': 6}, 결합 다중공선성 배제: raw 118개/kernel 1개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-03 20:04 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dcsh_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_2003_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dcsh_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_2003_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dcsh_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dcsh_groups.json`
- **핵심 수치**: 전체 HI 72개 -> 그룹 72개, 평균 그룹 크기 2.85
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-03 20:06 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dcsh_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_2003_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dcsh_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_2003_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dcsh_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dcsh_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_2003_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dcsh_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_hust_st-dcsh_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 47개 -> 최종 47개, 평균 train R^2=0.4597, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 6, 'chg_hi': 11, 'dis_hi': 6, 'dis_mid': 11, 'dis_lo': 8}, 결합 다중공선성 배제: raw 116개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-03 22:12 — synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dcsh_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_2212_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dcsh_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_2212_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dcsh_seed42\synergy_groups_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dcsh_groups.json`
- **핵심 수치**: 전체 HI 57개 -> 그룹 57개, 평균 그룹 크기 2.77
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-03 22:13 — kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dcsh_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_2212_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dcsh_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_2212_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dcsh_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dcsh_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1203_2212_p1v2_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dcsh_seed42\kernel_group_features_hi63_scen_trm_union_nowarm_tiebreak_dstune_l0-1e-4_n2-20_tju_st-dcsh_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 33개 -> 최종 33개, 평균 train R^2=0.4824, 시나리오별 개수={'chg_lo': 5, 'chg_mid': 7, 'chg_hi': 7, 'dis_hi': 6, 'dis_mid': 5, 'dis_lo': 3}, 결합 다중공선성 배제: raw 154개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-04 03:21 — synergy_groups_x_smoke_noscen_dir_e2e_tju_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0321_p1v2_x_smoke_noscen_dir_e2e_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0321_p1v2_x_smoke_noscen_dir_e2e_tju_seed42\synergy_groups_x_smoke_noscen_dir_e2e_tju_groups.json`
- **핵심 수치**: 전체 HI 22개 -> 그룹 22개, 평균 그룹 크기 2.86
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-04 03:22 — kernel_group_features_x_smoke_noscen_dir_e2e_tju_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0321_p1v2_x_smoke_noscen_dir_e2e_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0321_p1v2_x_smoke_noscen_dir_e2e_tju_seed42\kernel_group_features_x_smoke_noscen_dir_e2e_tju_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0321_p1v2_x_smoke_noscen_dir_e2e_tju_seed42\kernel_group_features_x_smoke_noscen_dir_e2e_tju_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 15개 -> 최종 15개, 평균 train R^2=0.3933, 시나리오별 개수={'chg': 7, 'dis': 8}, 결합 다중공선성 배제: raw 47개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-04 05:47 — synergy_groups_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0546_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0546_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_mit_seed42\synergy_groups_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_mit_groups.json`
- **핵심 수치**: 전체 HI 26개 -> 그룹 26개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-04 05:48 — kernel_group_features_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0546_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0546_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_mit_seed42\kernel_group_features_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0546_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_mit_seed42\kernel_group_features_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 17개 -> 최종 17개, 평균 train R^2=0.3713, 시나리오별 개수={'chg': 10, 'dis': 7}, 결합 다중공선성 배제: raw 30개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-04 06:27 — synergy_groups_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0626_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0626_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_hust_seed42\synergy_groups_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_hust_groups.json`
- **핵심 수치**: 전체 HI 31개 -> 그룹 31개, 평균 그룹 크기 2.58
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-04 06:29 — kernel_group_features_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0626_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0626_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_hust_seed42\kernel_group_features_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0626_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_hust_seed42\kernel_group_features_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 17개 -> 최종 17개, 평균 train R^2=0.4007, 시나리오별 개수={'chg': 9, 'dis': 8}, 결합 다중공선성 배제: raw 26개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-04 07:42 — synergy_groups_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_tju_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0742_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0742_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_tju_seed42\synergy_groups_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_tju_groups.json`
- **핵심 수치**: 전체 HI 20개 -> 그룹 20개, 평균 그룹 크기 3.15
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-04 07:43 — kernel_group_features_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_tju_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0742_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0742_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_tju_seed42\kernel_group_features_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_tju_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0742_p1v2_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_tju_seed42\kernel_group_features_hi63_noscen_dir_trm_l0-3.33e-5_n2-20_k6_tju_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 15개 -> 최종 15개, 평균 train R^2=0.3883, 시나리오별 개수={'chg': 7, 'dis': 8}, 결합 다중공선성 배제: raw 47개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-04 08:03 — synergy_groups_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_mit_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0802_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0802_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_mit_seed42\synergy_groups_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_mit_groups.json`
- **핵심 수치**: 전체 HI 26개 -> 그룹 26개, 평균 그룹 크기 2.92
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-04 08:04 — kernel_group_features_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_mit_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0802_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_mit_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0802_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_mit_seed42\kernel_group_features_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_mit_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0802_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_mit_seed42\kernel_group_features_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_mit_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 17개 -> 최종 17개, 평균 train R^2=0.3713, 시나리오별 개수={'chg': 10, 'dis': 7}, 결합 다중공선성 배제: raw 30개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-04 08:44 — synergy_groups_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_hust_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0842_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0842_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_hust_seed42\synergy_groups_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_hust_groups.json`
- **핵심 수치**: 전체 HI 31개 -> 그룹 31개, 평균 그룹 크기 2.58
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-04 08:45 — kernel_group_features_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_hust_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0842_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_hust_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0842_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_hust_seed42\kernel_group_features_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_hust_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_0842_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_hust_seed42\kernel_group_features_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_hust_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 17개 -> 최종 17개, 평균 train R^2=0.4007, 시나리오별 개수={'chg': 9, 'dis': 8}, 결합 다중공선성 배제: raw 26개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---

### 2026-12-04 10:00 — synergy_groups_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_tju_groups

- **목적**: Phase1 이전 HI 시너지 그룹 사전 구성 (편상관계수 필터 = 다중공선성 배제 + 시너지 발굴 통합)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\6_synergy\synergy.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_1000_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_1000_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_tju_seed42\synergy_groups_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_tju_groups.json`
- **핵심 수치**: 전체 HI 20개 -> 그룹 20개, 평균 그룹 크기 3.15
- **해석 / 다음 액션**: 평균 그룹 크기가 1에 가까우면 대부분 HI가 독립적(다중공선성/시너지 둘 다 약함), 4에 가까우면 대부분 HI가 큰 시너지 그룹으로 묶임 — Stage4 클러스터 개수(39~55/64)와 함께 보면 이 그룹 구조가 타당한지 교차검증 가능.

---

### 2026-12-04 10:00 — kernel_group_features_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_tju_kernel

- **목적**: 시너지 그룹(크기2+)을 RBF 커널로 그룹당 1개 HI로 융합(raw HI는 유지, 추가) + 정규화 통계 저장 + 결합(raw+kernel) 다중공선성 배제(시나리오별)
- **명령어**:
  ```powershell
  C:\Users\ksshin\.conda\envs\LFP_SOH_ESTIMATION\python.exe C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\7_kernel\kernel.py --out-dir C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_1000_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_tju_seed42
  ```
- **결과 파일**:
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_1000_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_tju_seed42\kernel_group_features_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_tju_kernel.pkl`
  - `C:\Users\ksshin\Desktop\ChanminLee\SOH_ESTIMATION\model_lib\results\p1v2_runs\1204_1000_p1v2_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_tju_seed42\kernel_group_features_hi63_noscen_dir_trm_l0-1e-4_n2-20_k6_tju_kernel_combined_redundancy.json`
- **핵심 수치**: 후보 15개 -> 최종 15개, 평균 train R^2=0.3883, 시나리오별 개수={'chg': 7, 'dis': 8}, 결합 다중공선성 배제: raw 47개/kernel 0개
- **해석 / 다음 액션**: 이 pkl은 train.py --kernel-features-pkl로 넘기면 x_hi(raw HI)는 그대로 두고 x_kernel(정규화된 커널 융합값)을 별도 게이트(scen_kernel_gates)로 추가한다 — raw HI와 커널 HI를 동시에 쓰는 게 목적. 평균 train R^2가 각 그룹 멤버 HI 개별 상관보다 뚜렷이 높다면 비선형 시너지가 실제로 존재한다는 신호. _combined_redundancy.json은 train.py --combined-redundancy-json으로 넘기면 시나리오별로 raw+kernel 통틀어 |r|>=0.95인 HI를 전부 그 시나리오에서 배제한다.

---
