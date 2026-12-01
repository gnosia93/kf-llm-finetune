## ML Pipeline ##

![](https://github.com/gnosia93/kf-llm-finetune/blob/main/images/ml-pipeline-2.jpg)

---

#### [데이터 전처리 (Data Preparation)](https://github.com/gnosia93/kf-llm-finetune/blob/main/pipeline/tracking/desc/data_preparation_tracking_guide.md) ####
수집된 원시 데이터의 결측치·이상치를 정제하고 학습에 적합한 피처(Feature)로 변환한 뒤, 과적합과 데이터 누수를 방지하기 위해 학습(Train)·검증(Validation)·테스트(Test) 세트로 분할합니다. 실험 추적 도구(W&B Artifacts, MLflow 등)를 통해 원본 데이터 출처, 데이터 해시값, 분할 비율 및 전처리기 아티팩트(scaler.pkl 등)를 함께 기록하여 데이터 계보와 재현성을 확보합니다.

#### [모델 학습 (Model Training)](https://github.com/gnosia93/kf-llm-finetune/blob/main/pipeline/tracking/desc/experiment_tracking_items_guide.md) ####
준비된 학습 데이터를 알고리즘(XGBoost, PyTorch 등)에 주입해 가중치와 패턴을 학습시킵니다. 실험 추적 도구(MLflow, Kubeflow Metadata 등)를 통해 코드 버전, 데이터 버전, 학습 파라미터를 함께 기록합니다.

#### [하이퍼파라미터 튜닝 (Hyperparameter Tuning / HPO)](https://github.com/gnosia93/kf-llm-finetune/blob/main/pipeline/tracking/desc/hyperparameter_tuning_guide.md) ####
학습률(Learning Rate), 트리 깊이 등 모델 외부 설정값을 변경하며 최적의 조합을 찾습니다. 그리드 탐색, 랜덤 탐색, 또는 베이지안 최적화 기법을 사용해 여러 후보 모델을 병렬로 학습시키고 검증 데이터로 비교합니다.

#### [모델 평가 및 검증 (Model Evaluation & Validation)](https://github.com/gnosia93/kf-llm-finetune/blob/main/pipeline/tracking/desc/model_evaluation_validation_criteria.md) ####
학습에 전혀 쓰이지 않은 테스트(Test) 데이터로 최종 성능을 측정합니다(Accuracy, F1-score, RMSE 등). 새로 만든 모델(Challenger)이 현재 프로덕션에서 서비스 중인 기존 모델(Champion)보다 성능이 좋고 비즈니스 기준치를 넘는지 검증합니다.

#### [모델 패키징 및 배포 (Model Packaging & Deployment)](https://github.com/gnosia93/kf-llm-finetune/blob/main/pipeline/tracking/desc/model_packaging_deployment_guide.md) ####
검증을 통과한 모델을 모델 레지스트리(Model Registry)에 등록하고 'Production' 상태로 승격시킵니다. 실시간 API 서빙(KServe, Triton, FastAPI) 형태로 띄우거나, 주기적으로 대량 예측을 수행하는 배치(Batch) 추론 파이프라인에 연결합니다.

#### 모니터링 및 지속적 재학습 (Monitoring & Continuous Training) ####
배포 후 응답 지연시간(Latency), 에러율과 함께 입력 데이터 변화(Data Drift) 및 예측 정확도 하락(Concept Drift)을 실시간 감시합니다. 성능이 일정 수준 이하로 떨어지거나 새로운 데이터가 쌓이면 `1.Data Preparation` 단계부터 파이프라인을 자동으로 다시 실행(CT: Continuous Training)합니다.


## 단계별 W&B vs MLflow 역할 비교 ###


| 파이프라인 단계 | 공통 핵심 역할 | W&B (Weights & Biases) 동작 및 수집 항목 | MLflow 동작 및 수집 항목 | 도구 간 결정적 차이점 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Data Preparation**<br>*(전처리 & 분할)* | **데이터 계보 추적**<br>& 전처리기 저장 | • **W&B Artifacts**로 데이터셋 버전(`v0`, `v1`) 및 해시값 자동 생성<br>• 원본 S3 경로, Row 수, 결측치 비율, 피처 분포 통계(Table) 기록<br>• `scaler.pkl`, `encoder.pkl` 아티팩트 업로드 | • `mlflow.data` API로 데이터셋 메타데이터(스키마, 소스 S3 경로, 다이제스트 해시) 로깅<br>• `mlflow.log_artifact()`로 `scaler.pkl` 파일 저장 | **W&B**는 데이터 계보(Lineage) 그래프 시각화와 피처 분포 변화(EDA 테이블) UI가 훨씬 직관적이고 강력함 |
| **2. Baseline Training**<br>*(단일 모델 훈련)* | **실험 추적**<br>(Experiment Tracking) | • `wandb.init()`으로 Run 생성<br>• 기본 하이퍼파라미터(`config`), 학습/검증 Loss & Metric 실시간 스트리밍<br>• **GPU/CPU/메모리 사용률 및 온도 자동 수집** | • `mlflow.start_run()`으로 Run 생성<br>• `log_param()`, `log_metric()`으로 파라미터 및 지표 기록<br>• `autolog()`로 프레임워크별 기본 지표 자동 수집 | **W&B**는 별도 설정 없이도 **하드웨어(GPU/시스템) 모니터링 그래프**를 기본 제공하지만, MLflow는 수동 설정 필요 |
| **3. 1st Performance Gate**<br>*(1차 성능 검증)* | **검증 결과 기록** | • Test 데이터셋 평가 점수(`test_acc` 등) 및 혼동 행렬(Confusion Matrix), ROC 곡선 등 시각화 차트 로깅<br>• 통과 여부에 따라 Run에 `baseline-passed` 태그 부여 | • Test 평가 메트릭 로깅 및 평가 리포트 이미지 저장<br>• `mlflow.set_tag("gate_1", "passed/failed")` 기록 | 기본 메트릭 조회 API는 동일하나, **W&B**가 오답 샘플 이미지/텍스트 분석(Interactive Table)에 강함 |
| **4. Automated HPO Loop**<br>*(하이퍼파라미터 튜닝)* | **탐색 조율 &**<br>**다중 실험 비교** | • **자체 내장 엔진(`W&B Sweeps`) 사용**<br>• W&B 서버가 직접 베이지안/Hyperband 알고리즘으로 다음 파라미터를 추천하고 에이전트(컨테이너)에 할당<br>• 수십 개 Trial의 병렬 좌표 그래프(Parallel Coordinates) 및 파라미터 중요도 자동 분석 | • **자체 HPO 엔진 없음 (수동/외부 연동 필수)**<br>• **Optuna**, Ray Tune, Hyperopt 같은 외부 튜닝 라이브러리를 코드로 감싸서 실행<br>• MLflow는 단지 Optuna가 돌리는 각 시도를 **Parent Run 아래 Nested(중첩) Child Run**으로 받아 적는 '기록장' 역할만 수행 | **가장 큰 차이점:**<br>• **W&B** = 튜닝 엔진 + 기록장 올인원<br>• **MLflow** = 순수 기록장 (Optuna 필수 조합) |
| **4-1. 2nd Performance Gate**<br>*(2차 성능 검증)* | **최적 모델 선별**<br>& 최종 심사 | • Sweep API로 `val_metric` 기준 1등 Run 자동 조회<br>• Test 데이터 최종 검증 후 통과 시 `best-candidate` 태그 부여 (미달 시 Slack Webhook 연동 알림) | • `mlflow.search_runs()`로 Parent Run 하위 중첩 실험 중 1등 Run 조회<br>• Test 검증 후 통과 태그 기록 | 동작 방식 유사 (API로 1등 실험을 쿼리해 최종 합격 여부 판정) |
| **5. Production Deployment**<br>*(프로덕션 적용)* | **모델 레지스트리**<br>& 배포 승격(Deployment Promotion) | • **W&B Model Registry**에 1등 모델 + `scaler.pkl` 번들 등록<br>• 모델 별칭(Alias)을 `@staging` ➔ `@production`으로 승격<br>• **Webhook 트리거**를 발동해 외부 서빙 서버(KServe, GitHub Actions 등)에 자동 배포 신호 전송 | • **MLflow Model Registry**에 모델 등록 (`models:/my-model@production`)<br>• 별칭(Alias) 부여 및 모델 시그니처(입출력 스키마) 검증<br>• 서빙 컨테이너가 레지스트리에서 `@production` 모델을 직접 Pull 하거나 `mlflow models serve`로 배포 | **MLflow**는 표준화된 모델 패키징 포맷(`MLmodel`)과 자체 서빙/클라우드 배포 플러그인 생태계가 매우 탄탄함 |


* **W&B :** 데이터 계보 그래프, GPU 시스템 모니터링, 그리고 **별도 Optuna 세팅 없이 자체 내장된 HPO(`W&B Sweeps`)**까지 올인원 SaaS로 편하게 구축하고 싶을 때 적합
* **MLflow :** 오픈소스로 사내 인프라(K8s/S3)에 직접 구축해 비용을 절감하고, **Optuna(튜닝) + MLflow(기록/레지스트리)** 조합으로 표준화된 모델 패키징 및 배포 파이프라인을 구축하고 싶을 때 적합.


### W&B Run ID 구분 ###

W&B Run ID를 3가지 단위로 나누는 핵심 이유는 "기록의 주체(만들어지는 산출물)가 완전히 다르기 때문" 이다.

![](https://github.com/gnosia93/kf-llm-finetune/blob/main/images/wb-run-id.jpg)

1. 공용 재료 분리 (1단계): 전처리된 데이터는 특정 모델의 소유물이 아니라, 이후 모든 모델이 똑같이 가져다 쓰는 공용 자산이므로 별도로 기록한다.

2. 동일 모델의 이력 통합 (2단계 + 3단계): 기본 모델의 '학습'과 '검증'은 하나의 모델을 완성하는 연속된 과정이므로, 이력이 쪼개지지 않도록 같은 ID로 묶는다.

3. 개별 후보 모델의 독립 비교 (4단계 + 4-1단계): 튜닝 단계에서는 수십 개의 서로 다른 모델이 생성되므로, 각 모델의 성능을 1:1로 정확히 비교하기 위해 모델마다 독립된 ID를 부여한다.

