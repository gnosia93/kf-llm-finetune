# Data Preparation & Pre-processing 단계의 실험 추적(MLflow / W&B) 기록 가이드

머신러닝 파이프라인의 첫 번째 단계인 **Data Preparation / Pre-processing**에서 실험 추적 도구(**MLflow**, **Weights & Biases**)에 어떤 정보를 기록하고 관리해야 하는지 정리한 문서입니다.

이 단계에서 기록하는 정보의 핵심 목적은 **데이터 계보(Data Lineage) 확보**와 **운영 추론 시 동일한 전처리 재현(Training-Serving Skew 방지)**입니다.

---

## 1. 기록해야 할 4가지 핵심 카테고리 비교표

| 기록 카테고리 | 구체적 수집 정보 | MLflow 기록 방식 | W&B 기록 방식 |
| :--- | :--- | :--- | :--- |
| **1. 데이터 출처 및 지문**<br>*(Data Source & Fingerprint)* | • 원본 데이터 S3 / DB 경로<br>• 데이터 해시값 (`SHA-256` / `MD5`)<br>• 데이터 스냅샷 버전 (`v1.0`) | `mlflow.data.from_pandas()`로 소스 경로와 다이제스트 해시 자동 로깅 | `wandb.Artifact(type="dataset")`에 파일/경로 등록 시 MD5 해시 자동 생성 |
| **2. 정제 및 분할 설정**<br>*(Prep & Split Config)* | • 결측치 대체 방식 (`mean`, `median`)<br>• 이상치 제거 기준 (IQR 등)<br>• Train / Val / Test 분할 비율 및 시드(`seed=42`) | `mlflow.log_params()`로 전처리 규칙과 분할 비율 기록 | `wandb.config`에 전처리 파라미터 딕셔너리 형태로 저장 |
| **3. 데이터 통계 요약**<br>*(Dataset Summary)* | • 전체 및 분할 후 Row / Column 수<br>• 클래스 비율(불균형 정도)<br>• 주요 피처 평균·표준편차 통계 | `mlflow.log_metrics()`로 분할별 Row 수 및 결측치 비율 기록 | `wandb.Table`이나 Artifact `metadata`에 요약 통계량 및 분포 차트 저장 |
| **4. 전처리기 아티팩트**<br>*(Preprocessor Artifacts)* | • 스케일러 객체 (`scaler.pkl`)<br>• 범주형 인코더 (`encoder.pkl`)<br>• 선택된 피처 리스트 (`features.json`) | `mlflow.log_artifact("scaler.pkl")`로 스토리지에 직접 업로드 | `wandb.Artifact(type="preprocessor")`로 버전(`:v0`, `:latest`) 부여해 업로드 |

---

## 2. 실무적 가치 (왜 전처리부터 기록하는가?)

1. **원인 역추적 (Debugging):**
   * 나중에 운영 모델 성능이 갑자기 하락했을 때, 해당 모델의 `Run ID`와 연결된 전처리 기록을 조회하면 **"데이터 Row 수가 급감했는지"**, **"결측치 처리 기준이 변경되었는지"** 즉시 판별할 수 있습니다.
2. **학습-서빙 불일치 차단 (Training-Serving Skew 방지):**
   * 프로덕션 배포 시 학습된 모델 파일 단독이 아니라, 이 단계에서 버전 관리된 전처리기 아티팩트(`scaler.pkl`, `encoder.pkl`)를 정확히 짝지어 함께 패키징할 수 있습니다.
3. **완벽한 재현성 (Reproducibility):**
   * 데이터 해시값과 분할 시드(`random_seed`)를 함께 남겨두면, 과거 특정 시점의 학습 데이터를 100% 동일하게 복원할 수 있습니다.
