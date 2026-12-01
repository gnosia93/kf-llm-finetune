from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output


# =====================================================================
# 1. Data Preparation (데이터 전처리, 분할 및 MLflow 계보/전처리기 기록)
# =====================================================================
@dsl.component(
    base_image="python:3.9",
    packages_to_install=["scikit-learn", "pandas", "joblib", "mlflow"],
)
def data_preparation(
    mlflow_tracking_uri: str,
    experiment_name: str,
    train_data: Output[Dataset],
    val_data: Output[Dataset],
    test_data: Output[Dataset],
    scaler_artifact: Output[Model],
) -> str:
    import joblib
    import mlflow
    import pandas as pd
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="1_data_preparation") as run:
        # 1) 데이터 로드 (실무에서는 S3 Parquet 로드)
        iris = load_iris()
        df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
        df["target"] = iris.target

        # 2) Train (60%) / Val (20%) / Test (20%) 분할
        train_val_df, test_df = train_test_split(
            df, test_size=0.2, random_state=42
        )
        train_df, val_df = train_test_split(
            train_val_df, test_size=0.25, random_state=42
        )

        # 3) Train 기준 스케일러 Fit 후 Val/Test Transform (데이터 누수 차단)
        feature_cols = iris.feature_names
        scaler = StandardScaler()
        train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
        val_df[feature_cols] = scaler.transform(val_df[feature_cols])
        test_df[feature_cols] = scaler.transform(test_df[feature_cols])

        # 4) KFP 아티팩트 저장
        train_df.to_csv(train_data.path, index=False)
        val_df.to_csv(val_data.path, index=False)
        test_df.to_csv(test_data.path, index=False)
        joblib.dump(scaler, scaler_artifact.path)

        # 5) MLflow 데이터 계보(Lineage) 및 전처리기 로깅
        mlflow.log_param("total_rows", len(df))
        mlflow.log_param(
            "split_ratio",
            f"{len(train_df)}/{len(val_df)}/{len(test_df)}",
        )
        mlflow.log_artifact(scaler_artifact.path, artifact_path="preprocessor")

        return run.info.run_id


# =====================================================================
# 2. Baseline Training & 3. 1st Performance Gate (기본 훈련 및 1차 검증)
# =====================================================================
@dsl.component(
    base_image="python:3.9",
    packages_to_install=["scikit-learn", "pandas", "joblib", "mlflow"],
)
def baseline_train_and_eval(
    mlflow_tracking_uri: str,
    experiment_name: str,
    prep_run_id: str,
    train_data: Input[Dataset],
    val_data: Input[Dataset],
    test_data: Input[Dataset],
    baseline_model: Output[Model],
    metrics: Output[Metrics],
) -> float:
    import joblib
    import mlflow
    import mlflow.sklearn
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score

    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    train_df = pd.read_csv(train_data.path)
    val_df = pd.read_csv(val_data.path)
    test_df = pd.read_csv(test_data.path)

    # 기본 모델은 Train + Val 합쳐서 가볍게 학습
    full_train = pd.concat([train_df, val_df])
    X_train, y_train = full_train.drop(columns=["target"]), full_train["target"]
    X_test, y_test = test_df.drop(columns=["target"]), test_df["target"]

    with mlflow.start_run(run_name="2_baseline_training") as run:
        mlflow.set_tag("parent_prep_run_id", prep_run_id)
        params = {"n_estimators": 10, "max_depth": 2}
        mlflow.log_params(params)

        clf = RandomForestClassifier(**params, random_state=42)
        clf.fit(X_train, y_train)

        test_acc = float(accuracy_score(y_test, clf.predict(X_test)))

        # KFP 및 MLflow 로깅
        joblib.dump(clf, baseline_model.path)
        metrics.log_metric("baseline_test_accuracy", test_acc)
        mlflow.log_metric("test_accuracy", test_acc)
        mlflow.sklearn.log_model(clf, artifact_path="model")

        return test_acc


# =====================================================================
# 4. Automated HPO Loop & 4-1. 2nd Performance Gate (Optuna 튜닝 + 2차 검증)
# =====================================================================
@dsl.component(
    base_image="python:3.9",
    packages_to_install=[
        "scikit-learn",
        "pandas",
        "joblib",
        "mlflow",
        "optuna",
    ],
)
def automated_hpo_and_eval(
    mlflow_tracking_uri: str,
    experiment_name: str,
    prep_run_id: str,
    train_data: Input[Dataset],
    val_data: Input[Dataset],
    test_data: Input[Dataset],
    best_hpo_model: Output[Model],
    metrics: Output[Metrics],
    n_trials: int = 15,
) -> float:
    import joblib
    import mlflow
    import mlflow.sklearn
    import optuna
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score

    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    train_df = pd.read_csv(train_data.path)
    val_df = pd.read_csv(val_data.path)
    test_df = pd.read_csv(test_data.path)

    X_train, y_train = train_df.drop(columns=["target"]), train_df["target"]
    X_val, y_val = val_df.drop(columns=["target"]), val_df["target"]
    X_test, y_test = test_df.drop(columns=["target"]), test_df["target"]

    # Parent Run 아래에 Optuna 각 시도를 Nested(중첩) Run으로 기록
    with mlflow.start_run(run_name="4_automated_hpo_parent") as parent_run:
        mlflow.set_tag("parent_prep_run_id", prep_run_id)

        def objective(trial):
            with mlflow.start_run(
                run_name=f"trial_{trial.number}", nested=True
            ):
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 30, 200),
                    "max_depth": trial.suggest_int("max_depth", 3, 12),
                    "min_samples_split": trial.suggest_int(
                        "min_samples_split", 2, 10
                    ),
                }
                mlflow.log_params(params)

                clf = RandomForestClassifier(**params, random_state=42)
                clf.fit(X_train, y_train)

                val_acc = float(accuracy_score(y_val, clf.predict(X_val)))
                mlflow.log_metric("val_accuracy", val_acc)
                return val_acc

        # 정해진 예산(n_trials)만큼 탐색 루프 실행
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)

        # 최적 파라미터로 Train + Val 통합 재학습 후 Test 데이터로 최종 검증
        best_params = study.best_params
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})

        full_train = pd.concat([train_df, val_df])
        final_clf = RandomForestClassifier(**best_params, random_state=42)
        final_clf.fit(
            full_train.drop(columns=["target"]), full_train["target"]
        )

        test_acc = float(accuracy_score(y_test, final_clf.predict(X_test)))

        joblib.dump(final_clf, best_hpo_model.path)
        metrics.log_metric("hpo_test_accuracy", test_acc)
        mlflow.log_metric("final_test_accuracy", test_acc)
        mlflow.sklearn.log_model(final_clf, artifact_path="best_model")

        return test_acc


# =====================================================================
# 5. Production Deployment (프로덕션 배포 및 레지스트리 승격)
# =====================================================================
@dsl.component(
    base_image="python:3.9",
    packages_to_install=["scikit-learn", "joblib", "mlflow"],
)
def deploy_to_production(
    mlflow_tracking_uri: str,
    model_name: str,
    source_stage: str,
    final_model: Input[Model],
    scaler_artifact: Input[Model],
    prod_bundle: Output[Model],
):
    import joblib
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(mlflow_tracking_uri)

    model = joblib.load(final_model.path)
    scaler = joblib.load(scaler_artifact.path)

    # 모델 + 전처리 스케일러를 하나의 프로덕션 패키지로 결합
    bundle = {"model": model, "scaler": scaler, "source": source_stage}
    joblib.dump(bundle, prod_bundle.path)

    # MLflow Model Registry 등록 및 @production 별칭 승격
    with mlflow.start_run(run_name="5_production_deployment"):
        mlflow.set_tag("deployed_from", source_stage)
        mlflow.log_artifact(prod_bundle.path, artifact_path="prod_bundle")
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="registered_model",
            registered_model_name=model_name,
        )

    print(
        f"🚀 프로덕션 배포 완료! (출처: {source_stage}, 모델명: {model_name})"
    )


# =====================================================================
# [실패 분기] Stop Pipeline & Alert (2차 게이트 미달 시 중단 알림)
# =====================================================================
@dsl.component(base_image="python:3.9")
def stop_and_alert(hpo_accuracy: float, threshold: float):
    msg = (
        f"⚠️ [MLOps Alert] HPO 최고 모델 성능({hpo_accuracy:.4f})이 "
        f"배포 기준({threshold:.4f})에 미달하여 프로덕션 배포를 차단했습니다."
    )
    print(msg)
    # 실무에서는 여기에 Slack Webhook / Email 발송 로직 추가


# =====================================================================
# 전체 Kubeflow 파이프라인 정의 (플로우차트 DAG 연결)
# =====================================================================
@dsl.pipeline(
    name="end-to-end-mlops-flowchart-pipeline",
    description="Data Prep -> Baseline -> 1st Gate -> Optuna HPO -> 2nd Gate -> Deploy",
)
def mlops_pipeline(
    mlflow_tracking_uri: str = "http://mlflow-service.kubeflow:5000",
    experiment_name: str = "iris-production-pipeline",
    registered_model_name: str = "iris-classifier",
    metric_threshold: float = 0.95,
