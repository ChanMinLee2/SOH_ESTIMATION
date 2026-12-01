# NOTION — 연구 Q&A 메모

연구 진행 중 떠오른 의문점과 답을 짧게 기록. 질문 1개당 답변 300자 미만 유지 —
자세한 근거/코드/실험은 각 답변 끝의 관련 문서를 참고.

---

## Q001. 모델에게 각 세그먼트가 어떤 데이터셋(MIT/HUST/TJU/CALCE) 출신인지 알려줘도 괜찮은가? (배터리 전문가 리뷰어 관점)

**A**: 명시적 dataset_id를 모델 입력으로 주면 안 됨 — 실배포엔 없는 정보라 "화학종
무관 보편성"(§4 주장 A) 주장을 스스로 무너뜨림. 단, 이미 쓰는 cap_init(정격용량)이
데이터셋별 범위가 안 겹쳐서(MIT/HUST/CALCE 1.0~1.4Ah vs TJU 3.2Ah) 사실상 화학종
프록시가 됨 — 실배포엔 정당한 입력이지만 논문엔 한계로 명시 필요.

관련: `docs/260903_RESULTS.md` §4, `5_model/models/scr_model.py`(dataset_id는
평가 breakdown에만 쓰고 모델 입력엔 미사용)

---

## Q002. 지금 모델이 SOH(0~1)를 직접 출력하나, 아니면 용량(Ah)을 출력하고 SOH를 따로 계산하나?

**A**: SOH 비율(0~1)을 직접 출력. `segment_dataset.py`의 target 자체가
`capacity_Ah/cap_init_Ah`이고, `scr_loss.py`의 MSE도 이 SOH 스케일에서 계산됨.
Ah값은 필요할 때만 `SOH_pred × cap_init`으로 사후 역산 — cap_init은 예측값이
아니라 셀별 실측 1사이클 용량(이미 아는 값).

관련: `5_model/datasets/segment_dataset.py`, `5_model/training/scr_loss.py`

---

## Q003. 4개 데이터셋 사용 시 R²는 오르는데 RMSE/MAE 같은 오차 지표는 같이 오르는(나빠지는) 비일관적 모습은 왜 생기나?

**A**: R²=1-Σ(y-ŷ)²/Σ(y-ȳ)²는 **그 test set 자체의 타깃 분산이 분모**인 상대
지표. TJU(3개 온도군이 서로 다르게 열화)·CALCE가 섞이며 test set의 SOH 분산이
LFP만 있을 때보다 커지면, 절대오차(RMSE/MAE)가 같이 늘어도 분산이 더 크게 늘면
R²는 오히려 올라감 — 모순 아님. 구성이 다른 test set 간엔 R² 단독 비교 금지,
RMSE/MAE가 더 신뢰할 기준.

관련: `docs/260907_RESULTS.md` §4-3, §4-6

---

## Q004. 4개 데이터셋(다양한 화학종) 지원을 메인 컨트리뷰션으로 잡으면 차별성이 있나?

**A**: 약함. LFP/NMC/LCO 간 전이학습은 이미 크로우디드한 영역이고, 지금까지 한 건
"단순 풀링"뿐 — 진짜 방법론적 주장(화학종마다 독립적으로 서브셋 재선정해도 동일
방법론이 작동, 주장 A/V3-c)은 아직 미실행. TJU는 기존 공개 데이터셋, CALCE는
유효 13셀뿐이라 데이터 규모도 세일즈 포인트 아님. 메인은 SCR(시나리오별 자동 HI
서브셋 선택) 방법론으로, 화학종 다양성은 그 강건성 지지 증거로 배치 권장.

관련: `docs/260903_RESULTS.md` §4-1(주장 A/B), §4-4(V3-c)

---

## Q005. HI 선택을 데이터셋별로도 비교해야 하나? 게이팅 모듈에 데이터셋 축을 추가하는 건 어떤가?

**A**: 데이터셋별 비교는 필요하지만 게이트에 데이터셋 축 추가는 비추천. 이유: (1)
이미 계획된 V3-c가 "화학종별 완전 독립 모델 4개" 방식이라 아키텍처 변경 없이
`datasets`를 1개로 좁히기만 하면 됨. (2) 시나리오×데이터셋(6×4) 교차는 CALCE처럼
셀 적은 쪽에서 게이트가 불안정해짐. (3) 지금 pooled 모델 게이트는 4개 화학종 평균
신호라 애초에 화학종별 선택을 안 보여줌. (4) 주장 A(방법론이 독립 적용돼도 작동)와
다른 주장이 돼버림.

관련: `docs/260903_RESULTS.md` §4-4(V3-c/V3-d)

---

## Q007. 어블레이션 변수 변경 효과가 시드별 표준편차보다 크면 의미있다고 봐도 되나?

**A**: 방향은 맞지만 1×std는 문턱이 너무 낮음(정규분포 가정 시 우연히도 ~32% 확률로
넘음) — 2~3×std를 권장. 또한 (1) n=2~3으로 계산한 std 자체가 불안정(자유도 낮음,
최소 3시드 필요), (2) 지금 프로젝트 어블레이션 대부분이 baseline만 멀티시드고
어블레이션 쪽은 1시드뿐이라 어블레이션 자체의 불확실성이 안 잡힘 — 양쪽 다
멀티시드 후 효과크기(mean차/pooled std)로 비교하는 게 정석.

관련: `docs/260907_RESULTS.md` §8(멀티시드 std), §5(64→66 HI 효과가 이 기준으로
노이즈 이내임을 확인한 실사례)

---

## Q006. ISU 데이터셋 추가+균형 풀링학습(1번) vs 데이터셋별 독립학습으로 HI 선택
비교(2번, MIT/HUST/CALCE+TJU 3군), 뭘 먼저 해야 하나?

**A**: 2번 먼저. (1) 2번이 이미 합의된 주장 A 본안 검증경로(V3-c/V3-d)를 그대로
실행하는 것 — 1번(풀링 균형화)은 §4-3에서 "예비실험, 주장 A/B 검증 아님"이라 못박은
방식이라 아무리 개선해도 결국 V3-c는 별도로 필요함. (2) 2번은 기존 인프라
(`mit_only` 선례, §7-2) 그대로 재사용해 리스크 0. 1번은 TJU/CALCE 때처럼 새 통합
버그가 나올 가능성 큼. (3) 2번 결과가 나와야 화학종 다양성이 실제 서포팅 근거로
쓸만한지 판가름됨.

관련: `docs/260903_RESULTS.md` §4-1, §4-4(V3-c/V3-d), `docs/260907_RESULTS.md` §7-2

---

## Q008. 실제 BMS는 지금 부분 사이클의 시나리오(방향·SOC 위치)를 이미 알지 않나? 그러면 분류기는 의미가 없나?

**A**: 방향은 전류 부호로 거의 확실히 알지만, SOC 위치는 BMS의 쿨롱 카운팅 SOC에
기대는 값이라 노화된 기준 용량, 센서 offset, 누적 드리프트만큼 틀린다. LFP 평탄
구간에서는 전압 보정도 어려워 수 %p 오차가 흔하다. 분류기는 세그먼트 내용물만
보고 존을 정하므로 라우팅이 SOC 추정 정확도에 기대지 않는다(SOC-free routing).
비용도 작다: 정답 라벨로 라우팅해도 MIT 1.78→1.71%뿐이고 오분류는 존이 겹치는
경계에서만 생긴다. 분류 CE는 게이트 학습을 돕는 보조 과제 역할도 한다. SOC가
신뢰할 만한 시스템이라면 라벨을 직접 넣어도 되는 선택 사항으로 서술하는 게 정직하다.

방어 문장(영문): The classifier assigns each segment to a scenario from its own
voltage and current, so the routing does not depend on the SOC estimate of the BMS,
which drifts as the reference capacity fades and is hard to correct on the flat LFP
plateau.

관련: `docs/writing/main_cas_dc.tex` Fig. 8 / Table 5(true-label routing 비교),
`common/scenario/q_frac_ref.py`(기준 용량 노이즈·OU 드리프트·offset 모사), 메모리
scr_deployment_routing

---

## Q009. 시나리오별 HI 서브셋 선택이 업계에서 주는 이점은? "HI를 다 써도 되지 않나?"에 대한 방어

**A**: HI는 공짜가 아니다. 각 HI는 BMS MCU에서 세그먼트마다 미분(dQ/dV)·평활·
피크 탐색을 돌려야 하고, 짧은 세그먼트에선 정의 안 되거나(피크가 창 밖) 노이즈가
큰 HI가 많다. 라벨이 사이클당 1개로 희소해 셀 수가 적은데 입력이 많으면 과적합과
셀 간 편향이 커진다. 시나리오마다 작은 집합이면 (1) 연산·메모리 절감, (2) 계산
실패·노이즈 HI를 경로에서 제거, (3) 열화 모드와 연결해 엔지니어가 검증 가능
(기능안전 문서화에 유리), (4) 새 셀 적용 시 재검증할 HI가 적다. 실측(n2 = 20%,
선택 근거는 val만 사용, 2026-11-18 수정): λ_L0 5e-5→1e-4에서 MIT는 켜진 HI
22.7→15.7개(−31%)에 val RMSE 1.72→1.78%(+0.06%p), HUST는 val 1.49→1.50%(+0.01%p).
즉 정확도 손실은 작고 입력은 크게 준다. (이전 기록은 test RMSE 1.71→1.75%를
근거로 들었는데, 하이퍼파라미터 선택 근거에 test를 쓰지 않도록 val로 교체함.
λ_L0 = 1e-4는 val 최소가 아니라 HI 수와의 절충이며, val 최소는 MIT·HUST 모두 5e-5.) 단, 63개 전부(λ_L0=0) 기준선 수치가 아직
없어 리뷰 대응용으로 한 run 확보 필요.

방어 문장(영문): Each HI has to be extracted on the BMS for every segment, and many
HIs are undefined or noisy on a short segment, so a small scenario-specific subset
lowers the computing load and removes unreliable inputs at almost no cost in accuracy.

관련: `run_ds_tune_sweep.py` report(λ_L0 표: HI on vs RMSE), `docs/writing/main_cas_dc.tex`
Sec. 3(게이트·L0)

---

## Q010. 기준 용량(q_ref)은 방향별로 잡는데, SOH 라벨은 왜 방전 용량으로만 계산하나?

**A**: 둘의 목적이 다르다. q_ref는 위치용이라 같은 방향 스텝의 총 전하(충전은 CC+CV)로
나눠야 각 스텝 SOC가 정확히 0→1이 되고 충·방전 존 경계가 같은 자리에 놓인다. 충·방전
전하는 쿨롱 효율·CV 꼬리·휴지로 달라서 방전 용량으로 충전을 나누면 SOC가 1을 넘거나
못 미친다(BMS도 방향별로 적산). SOH 라벨은 관례상 방전 용량 기준이고, 세 데이터셋이
사이클별 방전 용량을 직접 주며, 충전 용량은 충전 프로토콜(MIT 급속충전 단계)에 좌우된다.
※ 코드·데이터에서 추정한 이유(명시 문서 없음, 2026-11-17).

방어 문장(영문): The reference follows the direction of the segment, so that the SOC
of each step runs from 0 to 1, whereas the SOH label uses the discharge capacity,
which does not depend on the charging protocol.

관련: `common/scenario/q_frac_ref.py` `_normalizer`(이력 키 (cell, direction), lag=1),
`common/scenario/q_frac_wide.py:519`(충전 CC+CV 주석), `1_convert/convert_unified.py:121`
(방전 capacity_Ah), `docs/writing/main_cas_dc.tex` 식 (2)·(3)

---

## Q011. 공유 HI가 어떤 시나리오(예: chg-mid)의 시너지 그룹에 생존자로 들어가면 다른 시나리오에서도 무조건 켜지나? 그룹이 학습·선택에 영향을 주나?

**A**: 아니다. 생존자·그룹은 시나리오마다 따로 계산되고(`6_synergy/synergy.py` s3, 시나리오별
`build_groups`), 생존자라는 사실은 "커널을 만들 그룹 후보"가 된다는 뜻뿐이다. 켜짐 여부는
학습된 게이트가 정한다. 공유 HI는 공유 게이트 1개(6개 시나리오 공통) ∪ 방향 게이트(방향당 1개)로
열리며, 6개 모두에서 켜지려면 공유 게이트가 학습으로 열려야 한다. 그룹 정보를 학습에 쓰는
장치는 코드에 있으나 현재 설정에서 모두 꺼져 있다(2026-11-20 확인):
- `GroupedHardConcreteGate`(그룹 단위 게이트): 학습 코드가 `scen_group_ids`를 넘기지 않음,
  시각화 도구(`model_lib/tools/visualize_results.py`)에서만 사용.
- 카테고리별 L0 비용: `ACTIVE_HI_COST_WEIGHTED_L0 = False` → 모든 게이트 비용 1.0.
- 분류기용 커널 후보: `ACTIVE_USE_PROBE_KERNEL = False`.
부착 HI도 raw 입력으로 남으므로 생존자/부착 구분은 입력 구성을 바꾸지 않는다. 즉 그룹은 커널
HI를 만드는 데만 쓰이고, 손실과 게이트 구조에는 들어가지 않는다.
단 간접 경로 하나: 커널 HI가 3.4 중복 제거(|r| ≥ 0.95)에 raw HI와 함께 들어가므로, 커널
HI와 고상관인 raw HI가 마스크 r^s로 빠질 수 있다(3.4 P1 "A kernel HI can correlate
strongly with a raw HI…"). 역할 분담: 그룹 = 새 특징 생성, 3.4 = 중복 제거, 게이트 = 선택.

방어 문장(영문): The groups serve only to build kernel HIs, and the selection of HIs is
left to the gates of Section 3.5.

관련: `model_lib/models/scr_model.py:282-298`(shared_gate, GroupedHardConcreteGate 분기),
`model_lib/training/scr_loss.py:192-202`(커널 L0 균일 비용), `parameters.py:60-61`,
`docs/writing/main_cas_dc.tex` Sec. 3.2–3.5

---

## Q012. 왜 방향별 게이트(g^dir)는 분류·회귀 손실 둘 다에서 기울기를 받고, 시나리오 게이트(g^s)는 회귀에서만 받나?

**A**: g^dir가 두 경로에 동시에 놓여 있기 때문이다(`model_lib/models/scr_model.py:630-671`).
① 분류: [g^dir ⊙ x, d] → f_cls(probe_mlp) → p̂ → CE (본문 eq:cls).
② 회귀: 1−(1−g^dir)(1−g^s) 합집합 → u → v → f_reg → SOH^ → MSE (본문 eq:gate).
g^s는 ②에만 있고 분류기 입력에는 없으므로 MSE에서만 기울기를 받는다. L0 항은 두 게이트 모두에 작용한다.
설계 의도(코드 주석 scr_model.py:8-10): 두 과제에 함께 쓸모 있는 HI를 고르기 위함. 분류기는 시나리오를
모르는 상태라 방향 단위 게이트만 쓸 수 있고, 그 게이트를 회귀에도 합집합으로 넣어 존 구분에 쓸모 있는 HI가
회귀에도 기본으로 열리게 했다. 시나리오 게이트는 그 위에 시나리오별로 HI를 더 여는 역할.
부작용: 합집합이라 분류 때문에 열린 HI는 회귀 쪽에서 닫을 수 없다(g^s = 0이어도 g^dir = 1이면 입력됨).
다만 분류 항 가중치 λ_scen = 0.01이 작아 g^dir는 주로 회귀 손실에 끌려간다. (2026-11-20)

방어 문장(영문): The direction-wise gate feeds both the classifier and the regression head, so it
keeps the HIs that help either task, while the small weight of the classification term leaves the
selection driven mainly by the regression error.

관련: `model_lib/models/scr_model.py:8-10, 447-451, 630-671`, `model_lib/training/scr_loss.py:129-176`,
`docs/writing/main_cas_dc.tex` Sec. 3.5–3.6
