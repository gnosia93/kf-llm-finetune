## 실험 추적 도구(MLflow / W&B) 기록 항목 가이드 ##

모델 학습(Model Training) 단계에서 **MLflow**나 **W&B(Weights & Biases)** 같은 실험 추적 도구(Experiment Tracker)에 기록하는 정보는 **재현성(Reproducibility), 성능 평가(Evaluation), 시스템/비용 관리(System)**를 위해 크게 **5가지 핵심 영역**으로 나뉩니다.

### 1. 하이퍼파라미터 및 설정값 (Parameters & Config) ###
모델을 100% 동일하게 다시 학습시키기 위해 필요한 모든 입력 설정값입니다.

* **모델 하이퍼파라미터:** `learning_rate`, `batch_size`, `epochs`, `max_depth`, `n_estimators`, `dropout_rate` 등
* **학습 환경 설정:** 옵티마이저 종류(`AdamW`), 손실 함수(`CrossEntropy`), 랜덤 시드(`random_seed=42`), 학습률 스케줄러 설정
* **전처리 기준:** 결측치 대체 방식(Missing value imputation strategy), 피처 선택 목록, 스케일러 종류


### 2. 학습 및 평가 지표 (Metrics) ###
모델의 학습 진행 상황과 최종 성적을 숫자로 기록한 데이터입니다.

* **시계열 학습 곡선 (Step/Epoch별 스트리밍 기록):**
  * `train_loss`, `val_loss` (과적합 발생 시점 파악용)
  * `train_accuracy`, `val_accuracy` (또는 `val_f1`, `val_rmse`)
  * 현재 학습률(`lr`) 변화 추이
* **최종 요약 지표 (Summary Metrics):**
  * 최고 검증 점수(`best_val_f1`), 최종 테스트 점수(`test_roc_auc`), 총 학습 소요 시간(`training_time_sec`)

### 3. 아티팩트 (Artifacts — 실제 파일 결과물) ###
단순 숫자나 텍스트가 아닌, 학습 과정에서 생성된 **실제 파일**들을 S3/GCS 같은 오브젝트 스토리지에 업로드해 버전별로 보관합니다.

* **모델 가중치 및 추론 패키지:** `model.pt`, `model.pkl`, `model.onnx` 및 추론용 전처리기(`scaler.pkl`, `tokenizer`)
* **시각화 및 분석 리포트:** 혼동 행렬(Confusion Matrix) 이미지, ROC/PR 곡선 차트, 피처 중요도(Feature Importance) 그래프
* **오답 분석 데이터:** 모델이 틀린 샘플들의 예측값과 실제 정답을 담은 테이블(CSV 또는 W&B Table)


### 4. 계보 및 환경 메타데이터 (Lineage & Environment) ###
*"이 모델이 정확히 어떤 데이터와 어떤 코드로 만들어졌는가?"*를 역추적하기 위한 정보입니다.

* **코드 버전:** Git 커밋 해시(`git_commit_sha`), 브랜치명, 실행된 스크립트 경로
* **데이터 버전:** 학습에 사용된 S3 데이터 경로(`s3://bucket/v2/train.parquet`), 데이터 해시값(Hash), 데이터 Row/Column 수
* **실행 환경:** Python 버전, 주요 라이브러리 버전(`torch==2.3.0`, `xgboost==2.0.3` 등 `requirements.txt` 스냅샷), OS 정보


### 5. 시스템 및 하드웨어 메트릭 (System & Hardware) ###
인프라 자원 효율성과 병목 구간(Bottleneck)을 파악하기 위한 정보입니다. *(W&B는 기본 자동 수집, MLflow는 옵션 활성화 시 수집)*

* **GPU 지표:** GPU 사용률(Utilization %), GPU 메모리 점유율(VRAM), GPU 온도 및 전력 소모량
* **CPU / 메모리:** 시스템 RAM 사용량, CPU 코어 점유율, 디스크 I/O 및 네트워크 대역폭


### 요약 비교표 ###

| 기록 카테고리 | 주요 기록 항목 예시 | 수집 방식 | 핵심 목적 |
| :--- | :--- | :--- | :--- |
| **1. Parameters & Config** | `lr`, `max_depth`, `batch_size`, `seed` | 수동 로깅 (`log_params`) | 실험 조건 명시 및 재현성 확보 |
| **2. Metrics** | `train_loss`, `val_f1`, `test_roc_auc` | 수동 / 자동 로깅 (`log_metric`) | 학습 수렴 확인 및 모델 성능 비교 |
| **3. Artifacts** | `model.pkl`, `scaler.pkl`, `confusion_matrix.png` | 수동 로깅 (`log_artifact`) | 모델 배포(Serving) 및 심층 오답 분석 |
| **4. Lineage & Env** | `git_commit`, `S3 경로`, `requirements.txt` | **트래커 SDK 자동 수집** + 태그 | 데이터/코드 계보(Lineage) 역추적 |
| **5. System & Hardware** | `GPU 사용률`, `VRAM`, `CPU/RAM` | **트래커 SDK 자동 수집** | 인프라 병목 파악 및 자원 최적화 |


## 실무 로깅 코드 패턴 (MLflow / W&B 공통 구조)

```python
# 1. Config / Parameters 기록
config = {"lr": 0.001, "max_depth": 6, "seed": 42, "data_version": "v2.1"}

# 2. Epoch별 Metrics 스트리밍 기록
for epoch in range(10):
    log_metrics({"train_loss": 0.25, "val_loss": 0.30, "val_f1": 0.88}, step=epoch)

# 3. 최종 요약 지표 & 시각화 이미지 기록
log_metrics({"best_val_f1": 0.89, "test_f1": 0.87})
log_artifact("confusion_matrix.png")

# 4. 최종 모델 및 전처리기 파일 업로드
log_artifact("model.pkl")
log_artifact("scaler.pkl")
```
