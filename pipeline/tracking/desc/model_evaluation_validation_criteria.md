# 모델 평가 및 검증 (Model Evaluation & Validation) 기준 가이드

실무 머신러닝 파이프라인의 **모델 평가 및 검증(Performance / Quality Gate)** 단계에서는 수학적 예측 정확도뿐만 아니라 비즈니스 효과, 운영 안정성, 데이터 편향성까지 **총 4가지 영역의 기준**을 종합적으로 검사합니다.

---

## 1. 문제 유형별 예측 성능 지표 (Predictive Metrics)

`Test` 데이터셋을 기준으로 모델의 예측력을 채점하는 가장 기본적인 지표입니다.

| 문제 유형 | 핵심 평가 지표 | 실무 선택 기준 및 특징 |
| :--- | :--- | :--- |
| **분류 (Classification)** | • **Accuracy** (정확도)<br>• **Precision** (정밀도) & **Recall** (재현율)<br>• **F1-Score**<br>• **ROC-AUC** & **PR-AUC** | • 데이터가 균형적일 때: `Accuracy`, `ROC-AUC`<br>• 사기 탐지·암 진단 등 불균형 데이터: **`PR-AUC`**, **`F1-Score`**, **`Recall`** |
| **회귀 (Regression)** | • **RMSE** (평균 제곱근 오차)<br>• **MAE** (평균 절대 오차)<br>• **MAPE** (평균 절대 백분율 오차)<br>• **R²** (결정계수) | • 큰 오차에 민감하게 페널티를 줄 때: **`RMSE`**<br>• 이상치(Outlier) 영향을 덜 받고 싶을 때: **`MAE`**<br>• 비즈니스 보고용(오차율 % 표현): **`MAPE`** |
| **추천 / 랭킹 (Ranking)** | • **NDCG@K** (정규화 할인 누적 이득)<br>• **MAP@K** (평균 정밀도)<br>• **Hit Rate / Recall@K** | • 정답 아이템을 얼마나 **상위(Top-K)**에 노출시켰는지가 핵심 |
| **생성형 AI / LLM / NLP** | • **BLEU / ROUGE** (텍스트 유사도)<br>• **BERTScore** (의미적 유사도)<br>• **LLM-as-a-Judge** (심판 모델 채점)<br>• **Hallucination Rate** (환각 발생률) | • 단순 단어 일치보다 문맥적 정확성과 사실 근거(Faithfulness) 검증이 필수 |

---

## 2. 상대 비교 기준 (Relative Comparison Gates)

절대 점수 외에 **"기존 모델이나 단순 규칙보다 진짜 나은가?"**를 판별하는 실무 필수 관문입니다.

* **챔피언 vs 챌린저 비교 (Champion vs. Challenger):** 현재 프로덕션에서 서비스 중인 기존 모델(Champion)과 새로 만든 모델(Challenger)을 동일한 `Test` 데이터로 평가해, **기존 모델 대비 최소 +X% 이상 성능이 향상**되었을 때만 배포를 승인합니다.
* **베이스라인 대비 우위 (Dummy / Heuristic Baseline):** 복잡한 ML 모델이 단순 규칙(예: *"어제와 똑같다고 예측"*, *"무조건 다수 클래스로 예측"*)보다 확실히 높은 점수를 내는지 확인합니다.

---

## 3. 슬라이스 및 공정성 검증 (Slicing & Fairness Criteria)

전체 평균 점수는 높지만 특정 핵심 그룹에서 성능이 급락하는 치명적 결함을 걸러냅니다.

* **데이터 슬라이스별 성능 (Data Slicing):** VIP 고객군, 신규 가입자, 특정 지역/연령대, 야간 시간대 등 **비즈니스 핵심 세그먼트별로 쪼개어** 최소 성능 기준을 모두 통과하는지 검사합니다.
* **편향성 및 공정성 (Bias & Fairness):** 성별, 인종, 연령 등 민감한 속성에 따라 예측 결과나 오탐률이 불공정하게 치우치지 않는지(Demographic Parity 등) 확인합니다.
* **강건성 및 엣지 케이스 (Robustness / Edge Cases):** 결측치가 많거나 극단적인 입력값(Out-of-Distribution)이 들어왔을 때 모델이 에러를 발생시키거나 비정상적인 극단값을 출력하지 않는지 테스트합니다.

---

## 4. 운영 및 시스템 성능 기준 (Operational / Non-Functional Metrics)

예측 정확도가 높더라도 실제 서버 환경에서 느리거나 자원을 과도하게 소모하면 배포를 차단합니다.

* **추론 지연 시간 (Inference Latency):** 1건 예측에 걸리는 시간(특히 **p95, p99** 상위 지연 시간)이 서비스 SLA(예: `50ms` 이내)를 만족하는지 측정합니다.
* **처리량 (Throughput / QPS):** 초당 처리 가능한 요청 건수가 트래픽 피크 타임을 버틸 수 있는지 확인합니다.
* **모델 크기 및 메모리 점유율 (Model Size & Footprint):** 모델 파일 용량과 추론 시 RAM/GPU VRAM 사용량이 배포 컨테이너 스펙을 초과하지 않는지 검사합니다.

---

## 💡 실무 파이프라인 Gate 설계 예시

실제 파이프라인의 `Performance / Quality Gate` 컴포넌트에서는 위 기준들을 조합해 다음과 같은 **Pass/Fail 조건식**으로 코드화합니다.

```text
배포 승인 조건 (모든 조건 충족 시 Pass):
1. Test F1-Score >= 0.85                             (절대 성능 기준 충족)
2. New F1-Score > Current_Prod_F1-Score + 0.005      (기존 운영 모델 대비 개선)
3. VIP_Segment_Recall >= 0.90                        (핵심 세그먼트 성능 보장)
4. Inference_Latency_p99 <= 50ms                     (응답 속도 SLA 충족)
```
