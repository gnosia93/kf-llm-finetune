# 모델 패키징 및 배포 (Model Packaging & Deployment): MLflow vs W&B 역할 가이드

검증을 통과한 모델을 모델 레지스트리(Model Registry)에 등록하고 `'Production'` 상태로 승격시켜, 실시간 API 서빙(KServe, Triton, FastAPI) 또는 배치(Batch) 추론 파이프라인에 연결하는 단계에서 **MLflow**와 **W&B**가 수행하는 핵심 역할입니다.

---

## 1. 모델 레지스트리(Model Registry) 등록 및 버전 관리
수백 번의 실험(Run) 결과물 중 Performance Gate를 통과한 최종 후보 모델만 골라 정식 이름을 부여하고 버전을 매깁니다.

* **순차적 버전 관리:** `fraud-detector`라는 모델 이름 아래 `v1`, `v2`, `v3`처럼 버전을 부여하며, 이 모델이 어떤 데이터와 코드로 학습되었는지 계보(Lineage) 링크를 함께 묶어둡니다.
* **번들링(Bundling):** 모델 가중치(`model.pkl`) 단독이 아니라 전처리기(`scaler.pkl`), 피처 목록, 입출력 스키마(Signature)를 하나로 묶어 추론 불일치(Training-Serving Skew)를 방지합니다.

---

## 2. 상태 및 별칭(Alias) 승격 관리 (`@staging` ➔ `@production`)
파일 경로를 서빙 코드에 하드코딩하지 않고, **별칭(Alias)이나 태그**를 통해 운영 서버가 바라볼 모델을 안전하게 교체합니다.

1. **스테이징 검증 (`@staging`):** 새로 등록된 `v3` 모델에 먼저 `@staging`(또는 `@challenger`) 별칭을 붙여 스테이징 환경에서 사전 검증합니다.
2. **프로덕션 승격 (`@production`):** 이상이 없으면 클릭 한 번(또는 API 호출)으로 `@production` 별칭을 기존 `v2`에서 `v3`로 옮깁니다.
3. **1초 무중단 롤백(Rollback):** 배포 후 `v3`에 장애가 발생하면, 다시 `@production` 별칭만 `v2`로 되돌려 즉시 이전 버전으로 복구합니다.

---

## 3. 서빙 파이프라인 트리거 및 연동 (CI/CD 연결)
레지스트리에서 모델이 `@production`으로 승격되는 순간, 실제 서빙 인프라(KServe, FastAPI, GitHub Actions 등)가 새 모델을 자동으로 가져가도록 연결합니다.

| 구분 | MLflow 방식 | W&B 방식 |
| :--- | :--- | :--- |
| **모델 불러오기 (Pull)** | 서빙 코드(FastAPI 등)에서 표준 URI인 `models:/fraud-detector@production`을 호출해 직접 다운로드 | 서빙 코드에서 `api.artifact("fraud-detector:production").download()`를 호출해 다운로드 |
| **자동 배포 트리거 (Push)** | MLflow Registry Webhook 또는 Airflow/Jenkins가 주기적으로 `@production` 버전 변경을 감지해 도커 이미지 빌드/배포 실행 | **W&B Model Registry Webhook**이 내장되어 있어, `@production` 별칭이 붙는 즉시 **GitHub Actions나 KServe API를 직접 호출(Trigger)** |

---

## 4. 추론 환경 및 패키지 규격화 (Packaging)
*"로컬에서는 잘 돌아갔는데 운영 서버에 올리니 라이브러리 버전이 달라 에러가 나는 문제"*를 방지합니다.

* **MLflow (`MLmodel` 포맷):** 모델을 저장할 때 `conda.yaml` / `requirements.txt` 환경 명세와 표준 추론 인터페이스(`pyfunc`)를 함께 패키징합니다. `mlflow models build-docker` 명령어 한 줄로 배포용 도커 이미지를 생성하거나 AWS SageMaker에 즉시 배포할 수 있습니다.
* **W&B (`W&B Artifacts` & `Launch`):** 모델 아티팩트에 환경 메타데이터와 컨테이너 이미지를 연결해, W&B Launch 에이전트가 지정된 Kubernetes나 클라우드 서빙 인프라로 즉시 배포 작업을 전달합니다.

---

## 5. 한눈에 보는 MLflow vs W&B 배포 단계 비교표

| 비교 항목 | MLflow (Model Registry) | W&B (Model Registry) |
| :--- | :--- | :--- |
| **모델 호출 주소** | `models:/모델명@production` | `프로젝트명/모델명:production` |
| **패키징 강점** | **`MLmodel` 표준 포맷** (어떤 모델이든 동일한 `pyfunc` 인터페이스로 감싸서 도커 빌드 및 클라우드 배포 용이) | **아티팩트 번들링** (모델 + 전처리기 + 시각화 리포트까지 한 번에 묶어 관리) |
| **배포 자동화(CD)** | API 폴링 또는 외부 오케스트레이터(Airflow/CI) 연동 중심 | **UI 내장 Webhook 기능**이 강력해 `@production` 승격 즉시 GitHub Actions/Slack 자동 실행 |

> [!TIP]
> **핵심 요약:** 배포 단계에서 MLflow와 W&B는 운영 서버가 복잡한 파일 경로 대신 **`@production`이라는 별칭 하나만 보고 최신 검증 모델을 안전하게 가져가고, 장애 시 즉시 롤백할 수 있게 해주는 중앙 배포 관문** 역할을 합니다.

## 코드 샘플 ##
```
import joblib
import wandb

WANDB_PROJECT = "iris-production-mlops"
REGISTRY_MODEL_NAME = "iris-classifier-prod"

with wandb.init(
    project=WANDB_PROJECT,
    job_type="production-deploy",
    name="deploy_to_production_v1",
) as run:
    # ---------------------------------------------------------
    # 1. 이전 단계에서 검증된 후보 모델과 전처리기 계보 연결
    # ---------------------------------------------------------
    # 실제 데이터 본체는 S3에 두고, 가벼운 모델과 스케일러 파일만 가져옴
    model_art = run.use_artifact("iris-candidate-model:latest")
    scaler_art = run.use_artifact("iris-standard-scaler:latest")

    model_dir = model_art.download()
    scaler_dir = scaler_art.download()

    model = joblib.load(f"{model_dir}/model.pkl")
    scaler = joblib.load(f"{scaler_dir}/scaler.pkl")

    # ---------------------------------------------------------
    # 2. 추론 불일치 방지를 위해 [모델 + 전처리기]를 하나의 번들로 패키징
    # ---------------------------------------------------------
    production_bundle = {
        "model": model,
        "scaler": scaler,
        "feature_names": [
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width",
        ],
    }
    joblib.dump(production_bundle, "production_bundle.pkl")

    # ---------------------------------------------------------
    # 3. W&B Model Registry 등록 및 '@production' 별칭 승격
    # ---------------------------------------------------------
    prod_artifact = wandb.Artifact(
        name=REGISTRY_MODEL_NAME,
        type="model",
        description="Performance Gate를 통과한 프로덕션 서빙용 번들",
        metadata={"test_accuracy": 0.9667, "framework": "scikit-learn"},
    )
    prod_artifact.add_file("production_bundle.pkl")

    # aliases=["production"]을 지정하면 기존 프로덕션 모델에서 새 버전으로 별칭이 자동 이동함
    # (이 순간 W&B Webhook을 연결해 두면 서빙 서버 재배포가 자동 트리거됨)
    run.log_artifact(prod_artifact, aliases=["latest", "production"])

    print(
        f"🚀 등록 완료: {WANDB_PROJECT}/{REGISTRY_MODEL_NAME}:production"
    )
```
