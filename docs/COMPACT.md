# 논문 재구성 계획 (COMPACT)

작성 2026-11-28. 이전 압축 계획(2·3장, #135–#159)은 반영이 끝나 삭제함. 변경 이력은 `docs/writing/PAPER_MODIFY.md`에 있음.

## 1. 확정 사항

- 3장은 **Kernel HI generation**: 기존 3.1–3.4(dependence, synergy, kernel, redundancy)
- 4장은 **Model pipeline**: 4.1 Classifier → 4.2 Gates → 4.3 Regressor → 4.4 Training
  - 순서 이유: eq:cls에 $\mathbf{g}^\mathrm{dir}$, eq:reg에 $\bar{\mathbf{g}}^s$와 $\mathbf{g}_\mathrm{ker}^s$가 들어가므로 게이트를 회귀기보다 먼저 정의해야 앞선 참조가 없음. 데이터가 흐르는 순서와도 같음.
  - HardConcrete와 eq:open은 4.2로, 손실·그래디언트·스케줄·$\mathrm{HI}_\mathrm{sel}$은 4.4로 보냄
- 5장 실험은 2→3→4장 빌드업 순서를 따름(§2 표 참고)
- Table 6(scen-vs-noscen): 폭 0.10, 0.30 두 행은 Supplementary로 옮기고 표에는 조건화만 남김
- 여러 위치 평균 문단(Fig. 8(b))은 5.3 끝에 둠
- 용어: "regression head" → "regressor"(8곳), "refinement stage" → "stage"/"preprocess"(3곳)
- 분량: 3장은 약 1,340 → 1,000단어로 줄이고(Nyström 설명은 인용으로 대체, 시너지 절차 압축), 4장은 약 880 → 1,150단어로 늘림(회귀기 토큰과 출력, 분류기 구조, 게이트 종류별 역할)
- 미확정: Fig. 3의 data processing 블록을 뺄지(추천) 2장으로 옮길지

## 2. 재구성 후 전체 흐름

| 장 | 문단 단위 흐름 | 질문과 답 |
|---|---|---|
| 1 서론 | BMS는 부분 세그먼트만 봄 → 위치와 화학계에 따라 정보가 다름 → 혼합 모델 선행연구의 한계 → 기여 두 가지 → 장 구성 | 질문: 위치를 명시적 변수로 두고 HI를 고를 수 있는가 |
| 2.1 | 데이터셋 세 개 → SOH → SOC와 $Q_\mathrm{ref}$(오차 $\varepsilon$) | 라벨과 위치 불확실성 |
| 2.2 | 세그먼트 정의와 실험실 가정 → 곡선 모양이 위치·화학계마다 다름(완화된 주장) → 존과 시나리오 $s$, $N_\mathrm{samp}$ → 배포 시에는 $s$를 세그먼트에서 추정, 한 사이클에 여러 세그먼트 | **질문 ①** 위치마다 정보가 다른가 → 5.3 |
| 2.3 | P1 HI 정의 동기(인용), 63개, 범주 네 개, Fig. 2 안내 → P2 stat·diff(정의와 물리적 의미) → P3 LFP·morph → P4 시나리오에 따라 관계가 다르고 HI끼리 상관이 높으니 시나리오별 서브셋이 필요하며 정의로 추적 가능해야 함 | **질문 ②** 시나리오별 서브셋이 필요한가 → 5.6 |
| 3 Kernel HI generation | 도입(Fig. 3, 흐름만) → 3.1 의존성 검정(sh/sp) → 3.2 시너지 그룹 → 3.3 커널 융합 → 3.4 중복 제거($\mathrm{HI}_\mathrm{reg}^s$, $\mathrm{HI}_\mathrm{cls}^d$), 학습 셀에서만 맞추고 고정 | **질문 ③** 약한 HI를 묶으면 정보가 늘어나는가 → 5.4 |
| 4 Model pipeline | 도입(배포 시 계산 흐름, $Q_0$와 BOL 세그먼트 저장) → 4.1 분류기 $\hat{s}$ → 4.2 게이트, HardConcrete, eq:open → 4.3 회귀기(토큰 세 개, SOH 출력) → 4.4 학습 | **질문 ④** $Q_\mathrm{ref}$ 없이 라우팅이 되는가 → 5.5<br>**질문 ⑤** 게이트가 시나리오별 서브셋을 찾는가 → 5.6 |
| 5.1 Setup | 분할, 모델 크기, 체크포인트, 하드 라우팅, 지표, MIT+HUST 통합 모델 설명(조건화 절에서 옮김) | 평가 조건 |
| 5.2 Accuracy | Table 5 → 선행연구와 규모 비교 → Fig. 5 | 전체 결과 |
| 5.3 Position and width | LFP 위치별 오차(원래 라우팅 P2) → NCM 위치별 오차와 BMS 시사점(원래 라우팅 P3+P4) → 세그먼트 폭(원래 조건화 P3, Fig. 6) → 여러 위치 평균(원래 라우팅 P5) | **답 ①** |
| 5.4 Kernel fusion | 127개 그룹 상관 비교 → Fig. 4(c) 추적 예시 | **답 ③** |
| 5.5 Routing | 라우팅 정확도, 오분류는 인접 존, 실제 라벨 대비 비용, 시나리오별 정확도, NCM 오차의 원인은 회귀 | **답 ④** |
| 5.6 Subsets and conditioning | 선택된 HI 수 → 화학계·Jaccard → 커널 HI 포함과 TJU 미결정 게이트 → 공유 게이트 대비 조건화(원래 조건화 P1+P2) → "A fixed HI subset … would miss" 문장으로 마무리 | **답 ②, ⑤** |
| 6 결론 | 같은 순서로 요약 → 한계 → 향후 연구 | |

**그림·표 번호 변화**(처음 인용되는 순서 기준)

| 그림·표 | 지금 | 바뀐 뒤 |
|---|---|---|
| `fig7_routing_reliability` (5.3에서 처음 인용) | Fig. 8 | Fig. 6 |
| `fig6_width_tradeoff` | Fig. 6 | Fig. 7 |
| `fig6_hi_fate` | Fig. 7 | Fig. 8 |
| 표 | | Performance → Per-scenario → Conditioning |

## 3. 주요 우려 (리뷰어 관점)

| # | 예상 지적 | 근거 | 대응 |
|---|---|---|---|
| M1 | 3장 네 단계의 최종 RMSE 기여가 측정되지 않음. 5.4는 상관만 비교함 | 결론 한계에 "kernel fusion … not isolated by an ablation"이 있음. 3장을 독립 장으로 세우면 이 질문이 더 강해짐 | (a) 커널 HI를 뺀 실험을 추가함(학습 필요, 명령만 제공). (b) 실험을 안 하면 5.4와 3장 도입부를 "상관 수준의 이득"으로 제한하고 한계 문장을 유지함 |
| M2 | 핵심 기여인 시나리오 조건화가 유의하지 않음($p = 0.17$, HUST $0.08$). 통합 모델에서만 측정함 | 재구성하면 5.6이 장 끝에 와서 약점이 마지막에 놓임 | P4를 "consistent in direction"으로 완화하고 Jaccard와 서브셋 차이를 주된 근거로 앞에 둠. 데이터셋별 비교가 있으면 Supplementary에 넣음 |
| M3 | 같은 입력 조건의 베이스라인이 없음(63개 HI 전체 MLP, raw V/I CNN 등) | 2.3 P1의 "HI가 낫다"를 인용으로만 처리하면 직접 보이라는 요구가 나올 수 있음 | 최소 "모든 HI, 게이트 없음" 베이스라인 하나. 어려우면 결론의 "Representative baselines will be trained…"를 유지함 |
| M4 | 5.4의 "groups that pass the partial correlation filter on the test cells" | 테스트 셀로 그룹을 고른 것처럼 읽혀 데이터 누수 의심을 삼 | 필터를 어느 셀에서 적용했는지 코드로 확인한 뒤 표현을 고침 |
| M5 | 결론 수치가 본문과 다름. 결론은 "127 of 132", 5.4는 "124 of 127" | 이전 결과가 남은 것으로 보임 | 5.4 기준으로 결론을 맞춤 |

**부차적 지적(Minor)**
- m1 회귀기: 토큰 세 개에 Transformer를 쓰는 근거가 없음. 헤드 비교 결과("구조와 무관")를 Supplementary에 한 줄 넣음
- m2 5.3에서 쓰는 Fig. 6(a)(원래 Fig. 8)에 실제 라벨 기준 막대가 있는데 라우팅 설명은 5.5에 나옴. 캡션에 라우팅 방식 한 줄을 넣고 본문에는 "classifier routing"만 적음
- m3 TJU 미결정 게이트 12.8%가 5.1, 5.6, 결론 세 곳에 나옴. 해석은 5.6에서 한 번만 함
- m4 2.2의 실험실 가정(IR drop, 메모리 효과)에 대응하는 결과는 없음. 결론 한계의 "field segments…"와 연결해 둠
- m5 5.3 폭 문단에 `[..]` 자리표시자가 남아 있음(스윕 결과 필요)
- m6 서론 기여 문장("refined through…", "regression head")과 장 구성 문장을 3장·4장 새 이름에 맞춤

## 4. 진행 순서

1. 2.3 재구성(메모 6, 10, 11번). 수정 전후 텍스트는 제시했고 적용 대기 중
2. 3·4장 분리, 4장 하위 절 재배치, 도입부 재작성(메모 12, 13번)
3. 분량 조정: 3장을 줄이고 4장을 보강
4. 5장 재배치와 결론 순서 맞춤(메모 5번), M4·M5·m2·m3·m6을 함께 처리
5. Fig. 3을 다시 그림. Fig. 2는 그림 안 제목을 빼고 폭을 넓힘(메모 9번)
