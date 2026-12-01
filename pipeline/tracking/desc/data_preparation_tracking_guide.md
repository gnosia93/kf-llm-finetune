## Data Preparation & Pre-processing 단계의 실험 추적(MLflow / W&B) ##

머신러닝 파이프라인의 첫 번째 단계인 **Data Preparation / Pre-processing**에서 실험 추적 도구(**MLflow**, **Weights & Biases**)에 어떤 정보를 기록하고 관리해야 하는지 정리한 문서입니다.

이 단계에서 기록하는 정보의 핵심 목적은 **데이터 계보(Data Lineage) 확보**와 **운영 추론 시 동일한 전처리 재현(Training-Serving Skew 방지)**입니다.


### 1. 기록해야 할 4가지 핵심 카테고리 비교표 ###

| 기록 카테고리 | 구체적 수집 정보 | MLflow 기록 방식 | W&B 기록 방식 |
| :--- | :--- | :--- | :--- |
| **1. 데이터 출처 및 지문**<br>*(Data Source & Fingerprint)* | • 원본 데이터 S3 / DB 경로<br>• 데이터 해시값 (`SHA-256` / `MD5`)<br>• 데이터 스냅샷 버전 (`v1.0`) | `mlflow.data.from_pandas()`로 소스 경로와 다이제스트 해시 자동 로깅 | `wandb.Artifact(type="dataset")`에 파일/경로 등록 시 MD5 해시 자동 생성 |
| **2. 정제 및 분할 설정**<br>*(Prep & Split Config)* | • 결측치 대체 방식 (`mean`, `median`)<br>• 이상치 제거 기준 (IQR 등)<br>• Train / Val / Test 분할 비율 및 시드(`seed=42`) | `mlflow.log_params()`로 전처리 규칙과 분할 비율 기록 | `wandb.config`에 전처리 파라미터 딕셔너리 형태로 저장 |
| **3. 데이터 통계 요약**<br>*(Dataset Summary)* | • 전체 및 분할 후 Row / Column 수<br>• 클래스 비율(불균형 정도)<br>• 주요 피처 평균·표준편차 통계 | `mlflow.log_metrics()`로 분할별 Row 수 및 결측치 비율 기록 | `wandb.Table`이나 Artifact `metadata`에 요약 통계량 및 분포 차트 저장 |
| **4. 전처리기 아티팩트**<br>*(Preprocessor Artifacts)* | • 스케일러 객체 (`scaler.pkl`)<br>• 범주형 인코더 (`encoder.pkl`)<br>• 선택된 피처 리스트 (`features.json`) | `mlflow.log_artifact("scaler.pkl")`로 스토리지에 직접 업로드 | `wandb.Artifact(type="preprocessor")`로 버전(`:v0`, `:latest`) 부여해 업로드 |

### 2. 실무적 가치 (왜 전처리부터 기록하는가?) ###

1. **원인 역추적 (Debugging):**
   * 나중에 운영 모델 성능이 갑자기 하락했을 때, 해당 모델의 `Run ID`와 연결된 전처리 기록을 조회하면 **"데이터 Row 수가 급감했는지"**, **"결측치 처리 기준이 변경되었는지"** 즉시 판별할 수 있습니다.
2. **학습-서빙 불일치 차단 (Training-Serving Skew 방지):**
   * 프로덕션 배포 시 학습된 모델 파일 단독이 아니라, 이 단계에서 버전 관리된 전처리기 아티팩트(`scaler.pkl`, `encoder.pkl`)를 정확히 짝지어 함께 패키징할 수 있습니다.
3. **완벽한 재현성 (Reproducibility):**
   * 데이터 해시값과 분할 시드(`random_seed`)를 함께 남겨두면, 과거 특정 시점의 학습 데이터를 100% 동일하게 복원할 수 있습니다.

## WB 샘플 ##
```
import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import wandb

# 2. 정제 및 분할 설정 (Config) 정의
prep_config = {
    "source_path": "s3://my-ml-bucket/raw/iris_20261201.parquet",
    "imputation_strategy": "drop_na",
    "scaler_type": "StandardScaler",
    "split_ratio": "60:20:20",
    "random_seed": 42,
}

with wandb.init(
    project="iris-data-prep-tracking",
    job_type="data-preparation",
    name="data_preparation_v1",
    config=prep_config,
) as run:
    # 데이터 로드 및 정제/분할
    iris = load_iris()
    raw_df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    raw_df["target"] = iris.target

    clean_df = raw_df.dropna()
    train_val, test_df = train_test_split(
        clean_df, test_size=0.2, random_state=42
    )
    train_df, val_df = train_test_split(
        train_val, test_size=0.25, random_state=42
    )

    # 스케일링 수행
    feature_cols = iris.feature_names
    scaler = StandardScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    val_df[feature_cols] = scaler.transform(val_df[feature_cols])
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])

    # 로컬 임시 저장
    train_df.to_parquet("train.parquet", index=False)
    val_df.to_parquet("val.parquet", index=False)
    test_df.to_parquet("test.parquet", index=False)
    joblib.dump(scaler, "scaler.pkl")

    # ---------------------------------------------------------
    # 1 & 3. 데이터 출처, 지문(자동 MD5 해시), 통계 요약 로깅
    # ---------------------------------------------------------
    dataset_artifact = wandb.Artifact(
        name="iris-processed-dataset",
        type="dataset",
        description="정제 및 분할 완료된 학습/검증/테스트 데이터셋",
        metadata={
            "source_uri": prep_config["source_path"],
            "raw_rows": len(raw_df),
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
        },
    )
    # add_file 시 W&B가 각 파일의 MD5 해시를 자동 계산해 버전 관리
    dataset_artifact.add_file("train.parquet")
    dataset_artifact.add_file("val.parquet")
    dataset_artifact.add_file("test.parquet")
    run.log_artifact(dataset_artifact)

    # 대시보드에서 피처 분포를 바로 눈으로 볼 수 있도록 요약 테이블 기록
    run.log({"data_summary_stats": wandb.Table(dataframe=train_df.describe().reset_index())})

    # ---------------------------------------------------------
    # 4. 전처리기 아티팩트 업로드
    # ---------------------------------------------------------
    scaler_artifact = wandb.Artifact(
        name="iris-standard-scaler",
        type="preprocessor",
        metadata={"scaler_type": "StandardScaler"},
    )
    scaler_artifact.add_file("scaler.pkl")
    run.log_artifact(scaler_artifact)

    print("W&B Data Prep 계보 및 아티팩트 로깅 완료")
```
> [! WARNING]
> 각종 artifact (데이터) 는 WB 클라우드로 올리것이 아니라 로컬 S3 등에 기록하고, 그 메타 정보만 올리게 코드를 수정해야 한다. 


## W&B `wandb.init()` 주요 파라미터 역할 및 실무 작명 가이드 ##

W&B(Weights & Biases)에서 실험(Run)을 초기화할 때 사용하는 `project`, `job_type`, `name` 파라미터는 개발자가 자유롭게 정의할 수 있으며, 체계적인 작명 규칙을 적용하면 대규모 파이프라인의 실험 추적과 계보(Lineage) 관리가 훨씬 수월해집니다.

### 1. 각 파라미터의 역할과 실무 작명 팁 ###

| 파라미터 | 역할 (W&B UI에서의 용도) | 필수 여부 | 실무 추천 작명 규칙 |
| :--- | :--- | :---: | :--- |
| **`project`** | 실험들이 모이는 **최상위 폴더(프로젝트 방)** | 필수 | 서비스나 모델 단위 이름<br>*(예: `fraud-detection-mlops`, `iris-classifier`)* |
| **`job_type`** | 파이프라인 내 **작업의 성격(역할) 분류 태그**<br>*(대시보드에서 그룹화/필터링 및 계보 그래프 단계 구분에 쓰임)* | 선택 | 파이프라인 단계명으로 통일<br>*(예: `data-prep`, `baseline-train`, `hpo-trial`, `evaluation`, `deploy`)* |
| **`name`** | 개별 실행(Run)을 구분하는 **사람이 읽기 좋은 별명**<br>*(안 적으면 W&B가 `crimson-planet-12` 같은 랜덤 이름을 자동 생성함)* | 선택 | `[단계]_[날짜/버전]_[핵심특징]`<br>*(예: `prep_20261201`, `xgb_lr0.01_depth6`)* |


### 2. 실무 파이프라인 단계별 적용 예시 ###
 
`name`은 사람이 직관적으로 식별하기 위한 용도이며, **`job_type`은 대시보드에서 단계별 필터링 및 그룹화 기준으로 활용**되므로 파이프라인 각 단계마다 일관되게 지정하는 것이 좋습니다.

```python
import wandb

# 1. 데이터 준비 단계 (Data Preparation)
wandb.init(
    project="fraud-detection-mlops",
    job_type="data-prep",
    name="prep_20261201_v1"
)

# 2. 기본 모델 학습 단계 (Baseline Training)
wandb.init(
    project="fraud-detection-mlops",
    job_type="baseline-train",
    name="baseline_xgb_20261201"
)

# 3. 하이퍼파라미터 튜닝 단계 (Automated HPO Loop)
wandb.init(
    project="fraud-detection-mlops",
    job_type="hpo-trial",
    name="trial_01_lr0.01_depth6"
)

# 4. 최종 평가 및 배포 단계 (Evaluation & Deployment)
wandb.init(
    project="fraud-detection-mlops",
    job_type="deploy",
    name="deploy_prod_v1.2"
)
```

