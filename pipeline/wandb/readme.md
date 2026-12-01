
![](https://github.com/gnosia93/kf-llm-finetune/blob/main/images/ml-pipeline-2.jpg)


# End-to-End MLOps 파이프라인 단계별 W&B vs MLflow 역할 및 수집 항목 비교

완성된 **5단계(1. Data Prep ~ 5. Production Deployment) MLOps 파이프라인**에서 **W&B(Weights & Biases)**와 **MLflow**가 각각 어떤 역할을 수행하고, 무엇을 수집하며, 어떤 도구적 차이(특히 HPO 내장 여부 등)가 있는지 정리한 문서입니다.

---

## 1. 파이프라인 전체 흐름 요약

1. **1. Data Preparation (전처리 & 분할)**: 원시 데이터 정제, 피처 엔지니어링 및 `Train / Val / Test` 분할 (데이터 계보 및 전처리기 아티팩트 로깅)
2. **2. Baseline Training (단일 모델 훈련)**: 기본 파라미터로 단일 모델 학습 및 검증
3. **3. 1st Performance Gate (1차 성능 검증)**: 기준 성능(`Threshold`) 통과 시 즉시 배포로 이동, 미달 시 HPO 루프 진입
4. **4. Automated HPO Loop (하이퍼파라미터 튜닝)**: 정해진 탐색 예산(Budget) 내에서 파라미터 조합 탐색 후 최고 성능 모델 선발
5. **4-1. 2nd Performance Gate (2차 성능 검증)**: HPO로 선발된 최적 모델의 최종 기준 통과 여부 심사 (미달 시 파이프라인 중단 및 알림)
6. **5. Production Deployment (프로덕션 적용)**: 모델 레지스트리 등록 및 운영 서빙 API 배포

---

## 2. 단계별 W&B vs MLflow 역할 및 수집 데이터 비교표

| 파이프라인 단계 | 공통 핵심 역할 | W&B (Weights & Biases) 동작 및 수집 항목 | MLflow 동작 및 수집 항목 | 도구 간 결정적 차이점 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Data Preparation**<br>*(전처리 & 분할)* | **데이터 계보 추적**<br>& 전처리기 저장 | • **W&B Artifacts**로 데이터셋 버전(`v0`, `v1`) 및 해시값 자동 생성<br>• 원본 S3 경로, Row 수, 결측치 비율, 피처 분포 통계(Table) 기록<br>• `scaler.pkl`, `encoder.pkl` 아티팩트 업로드 | • `mlflow.data` API로 데이터셋 메타데이터(스키마, 소스 S3 경로, 다이제스트 해시) 로깅<br>• `mlflow.log_artifact()`로 `scaler.pkl` 파일 저장 | **W&B**는 데이터 계보(Lineage) 그래프 시각화와 피처 분포 변화(EDA 테이블) UI가 훨씬 직관적이고 강력함 |
| **2. Baseline Training**<br>*(단일 모델 훈련)* | **실험 추적**<br>(Experiment Tracking) | • `wandb.init()`으로 Run 생성<br>• 기본 하이퍼파라미터(`config`), 학습/검증 Loss & Metric 실시간 스트리밍<br>• **GPU/CPU/메모리 사용률 및 온도 자동 수집** | • `mlflow.start_run()`으로 Run 생성<br>• `log_param()`, `log_metric()`으로 파라미터 및 지표 기록<br>• `autolog()`로 프레임워크별 기본 지표 자동 수집 | **W&B**는 별도 설정 없이도 **하드웨어(GPU/시스템) 모니터링 그래프**를 기본 제공하지만, MLflow는 수동 설정 필요 |
| **3. 1st Performance Gate**<br>*(1차 성능 검증)* | **검증 결과 기록** | • Test 데이터셋 평가 점수(`test_acc` 등) 및 혼동 행렬(Confusion Matrix), ROC 곡선 등 시각화 차트 로깅<br>• 통과 여부에 따라 Run에 `baseline-passed` 태그 부여 | • Test 평가 메트릭 로깅 및 평가 리포트 이미지 저장<br>• `mlflow.set_tag("gate_1", "passed/failed")` 기록 | 기본 메트릭 조회 API는 동일하나, **W&B**가 오답 샘플 이미지/텍스트 분석(Interactive Table)에 강함 |
| **4. Automated HPO Loop**<br>*(하이퍼파라미터 튜닝)* | **탐색 조율 &**<br>**다중 실험 비교** | • **자체 내장 엔진(`W&B Sweeps`) 사용**<br>• W&B 서버가 직접 베이지안/Hyperband 알고리즘으로 다음 파라미터를 추천하고 에이전트(컨테이너)에 할당<br>• 수십 개 Trial의 병렬 좌표 그래프(Parallel Coordinates) 및 파라미터 중요도 자동 분석 | • **자체 HPO 엔진 없음 (수동/외부 연동 필수)**<br>• **Optuna**, Ray Tune, Hyperopt 같은 외부 튜닝 라이브러리를 코드로 감싸서 실행<br>• MLflow는 단지 Optuna가 돌리는 각 시도를 **Parent Run 아래 Nested(중첩) Child Run**으로 받아 적는 '기록장' 역할만 수행 | **가장 큰 차이점:**<br>• **W&B** = 튜닝 엔진 + 기록장 올인원<br>• **MLflow** = 순수 기록장 (Optuna 필수 조합) |
| **4-1. 2nd Performance Gate**<br>*(2차 성능 검증)* | **최적 모델 선별**<br>& 최종 심사 | • Sweep API로 `val_metric` 기준 1등 Run 자동 조회<br>• Test 데이터 최종 검증 후 통과 시 `best-candidate` 태그 부여 (미달 시 Slack Webhook 연동 알림) | • `mlflow.search_runs()`로 Parent Run 하위 중첩 실험 중 1등 Run 조회<br>• Test 검증 후 통과 태그 기록 | 동작 방식 유사 (API로 1등 실험을 쿼리해 최종 합격 여부 판정) |
| **5. Production Deployment**<br>*(프로덕션 적용)* | **모델 레지스트리**<br>& 배포 승격 | • **W&B Model Registry**에 1등 모델 + `scaler.pkl` 번들 등록<br>• 모델 별칭(Alias)을 `@staging` ➔ `@production`으로 승격<br>• **Webhook 트리거**를 발동해 외부 서빙 서버(KServe, GitHub Actions 등)에 자동 배포 신호 전송 | • **MLflow Model Registry**에 모델 등록 (`models:/my-model@production`)<br>• 별칭(Alias) 부여 및 모델 시그니처(입출력 스키마) 검증<br>• 서빙 컨테이너가 레지스트리에서 `@production` 모델을 직접 Pull 하거나 `mlflow models serve`로 배포 | **MLflow**는 표준화된 모델 패키징 포맷(`MLmodel`)과 자체 서빙/클라우드 배포 플러그인 생태계가 매우 탄탄함 |

---

## 3. 도구 선택 가이드 요약

* **W&B를 선택할 때:** 데이터 계보 그래프, GPU 시스템 모니터링, 그리고 **별도 Optuna 세팅 없이 자체 내장된 HPO(`W&B Sweeps`)**까지 올인원 SaaS로 편하게 구축하고 싶을 때 적합합니다.
* **MLflow를 선택할 때:** 오픈소스로 사내 인프라(K8s/S3)에 직접 구축해 비용을 절감하고, **Optuna(튜닝) + MLflow(기록/레지스트리)** 조합으로 표준화된 모델 패키징 및 배포 파이프라인을 구축하고 싶을 때 적합합니다.
