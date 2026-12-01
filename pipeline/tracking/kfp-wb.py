from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output


# =====================================================================
# 1. Data Preparation (데이터 분할 & W&B Artifacts 계보/전처리기 기록)
# =====================================================================
@dsl.component(
    base_image="python:3.9",
    packages_to_install=["scikit-learn", "pandas", "joblib", "wandb"],
)
def data_preparation(
    wandb_api_key: str,
    wandb_project: str,
    train_data: Output[Dataset],
    val_data: Output[Dataset],
    test_data: Output[Dataset],
    scaler_artifact: Output[Model],
) -> str:
    import joblib
    import pandas as pd
    import wandb
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    wandb.login(key=wandb_api_key)

    with wandb.init(
        project=wandb_project,
        job_type="data-preparation",
        name="1_data_preparation",
    ) as run:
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

        # 3) Train 기준 스케일러 Fit 후 Val/Test Transform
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

        # 5) W&B Artifacts로 데이터셋 & 스케일러 버전 관리 (데이터 계보 시작점)
        dataset_art = wandb.Artifact(
            name="iris-processed-dataset",
            type="dataset",
            metadata={
                "total_rows": len(df),
                "split": f"{len(train_df)}/{len(val_df)}/{len(test_df)}",
            },
        )
        dataset_art.add_file(train_data.path, name="train.csv")
        dataset_art.add_file(val_data.path, name="val.csv")
        dataset_art.add_file(test_data.path, name="test.csv")
        run.log_artifact(dataset_art)

        scaler_art = wandb.Artifact(name="iris-scaler", type="preprocessor")
        scaler_art.add_file(scaler_artifact.path, name="scaler.pkl")
        run.log_artifact(scaler_art)

        # 다음 단계에서 계보를 연결할 수 있도록 아티팩트 이름 반환
        return "iris-processed-dataset:latest"


# =====================================================================
# 2. Baseline Training & 3. 1st Performance Gate (기본 훈련 & 1차 검증)
# =====================================================================
@dsl.component(
    base_image="python:3.9",
    packages_to_install=["scikit-learn", "pandas", "joblib", "wandb"],
)
def baseline_train_and_eval(
    wandb_api_key: str,
    wandb_project: str,
    dataset_artifact_ref: str,
    train_data: Input[Dataset],
    val_data: Input[Dataset],
    test_data: Input[Dataset],
    baseline_model: Output[Model],
    metrics: Output[Metrics],
) -> float:
    import joblib
    import pandas as pd
    import wandb
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score

    wandb.login(key=wandb_api_key)

    train_df = pd.read_csv(train_data.path)
    val_df = pd.read_csv(val_data.path)
    test_df = pd.read_csv(test_data.path)

    full_train = pd.concat([train_df, val_df])
    X_train, y_train = full_train.drop(columns=["target"]), full_train["target"]
    X_test, y_test = test_df.drop(columns=["target"]), test_df["target"]

    params = {"n_estimators": 10, "max_depth": 2}

    with wandb.init(
        project=wandb_project,
        job_type="baseline-train",
        name="2_baseline_training",
        config=params,
    ) as run:
        # W&B 계보(Lineage) 그래프 연결: 이 학습이 어떤 데이터 아티팩트를 썼는지 선언
        run.use_artifact(dataset_artifact_ref)

        clf = RandomForestClassifier(**params, random_state=42)
        clf.fit(X_train, y_train)

        preds = clf.predict(X_test)
        test_acc = float(accuracy_score(y_test, preds))

        joblib.dump(clf, baseline_model.path)
        metrics.log_metric("baseline_test_accuracy", test_acc)

        # W&B에 메트릭, 혼동 행렬(Confusion Matrix), 후보 모델 아티팩트 기록
        run.log({
            "test_accuracy": test_acc,
            "confusion_matrix": wandb.plot.confusion_matrix(
                preds=preds, y_true=y_test.tolist()
            ),
        })

        model_art = wandb.Artifact(
            name="iris-candidate-model",
            type="model",
            metadata={"stage": "baseline", "test_accuracy": test_acc},
        )
        model_art.add_file(baseline_model.path, name="model.pkl")
        run.log_artifact(model_art)

        return test_acc


# =====================================================================
# 4. Automated HPO Loop (W&B Sweeps) & 4-1. 2nd Performance Gate
# =====================================================================
@dsl.component(
    base_image="python:3.9",
    packages_to_install=["scikit-learn", "pandas", "joblib", "wandb"],
)
def automated_hpo_and_eval(
    wandb_api_key: str,
    wandb_project: str,
    dataset_artifact_ref: str,
    train_data: Input[Dataset],
    val_data: Input[Dataset],
    test_data: Input[Dataset],
    best_hpo_model: Output[Model],
    metrics: Output[Metrics],
    n_trials: int = 15,
) -> float:
    import joblib
    import pandas as pd
    import wandb
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score

    wandb.login(key=wandb_api_key)

    train_df = pd.read_csv(train_data.path)
    val_df = pd.read_csv(val_data.path)
    test_df = pd.read_csv(test_data.path)

    X_train, y_train = train_df.drop(columns=["target"]), train_df["target"]
    X_val, y_val = val_df.drop(columns=["target"]), val_df["target"]
    X_test, y_test = test_df.drop(columns=["target"]), test_df["target"]

    # 1) W&B Sweep 탐색 공간 및 베이지안 최적화 정의
    sweep_config = {
        "method": "bayes",
        "metric": {"name": "val_accuracy", "goal": "maximize"},
        "parameters": {
            "n_estimators": {"min": 30, "max": 200},
            "max_depth": {"min": 3, "max": 12},
            "min_samples_split": {"min": 2, "max": 10},
        },
    }
    sweep_id = wandb.sweep(sweep=sweep_config, project=wandb_project)

    # 2) W&B Agent가 호출할 개별 Trial 학습 함수
    def train_trial():
        with wandb.init(job_type="hpo-trial") as run:
            run.use_artifact(dataset_artifact_ref)
            cfg = run.config

            clf = RandomForestClassifier(
                n_estimators=cfg.n_estimators,
                max_depth=cfg.max_depth,
                min_samples_split=cfg.min_samples_split,
                random_state=42,
            )
            clf.fit(X_train, y_train)
            val_acc = float(accuracy_score(y_val, clf.predict(X_val)))
            run.log({"val_accuracy": val_acc})

    # 3) 정해진 예산(count=n_trials)만큼 W&B Sweep 실행
    wandb.agent(sweep_id, function=train_trial, count=n_trials)

    # 4) W&B API로 Sweep 내 최고 성능(1등) Run의 파라미터 자동 조회
    api = wandb.Api()
    sweep = api.sweep(f"{wandb_project}/{sweep_id}")
    best_run = sweep.best_run()
    best_params = {
        "n_estimators": best_run.config["n_estimators"],
        "max_depth": best_run.config["max_depth"],
        "min_samples_split": best_run.config["min_samples_split"],
    }

    # 5) 1등 파라미터로 Train + Val 통합 재학습 후 Test 데이터로 최종 검증
    with wandb.init(
        project=wandb_project,
        job_type="hpo-best-eval",
        name="4-1_hpo_best_evaluation",
        config=best_params,
    ) as eval_run:
        eval_run.use_artifact(dataset_artifact_ref)

        full_train = pd.concat([train_df, val_df])
        final_clf = RandomForestClassifier(**best_params, random_state=42)
        final_clf.fit(
            full_train.drop(columns=["target"]), full_train["target"]
        )

        test_acc = float(accuracy_score(y_test, final_clf.predict(X_test)))

        joblib.dump(final_clf, best_hpo_model.path)
        metrics.log_metric("hpo_test_accuracy", test_acc)
        eval_run.log({"final_test_accuracy": test_acc})

        model_art = wandb.Artifact(
            name="iris-candidate-model",
            type="model",
            metadata={
                "stage": "hpo_best",
                "sweep_id": sweep_id,
                "test_accuracy": test_acc,
            },
        )
        model_art.add_file(best_hpo_model.path, name="model.pkl")
        eval_run.log_artifact(model_art)

        return test_acc


# =====================================================================
# 5. Production Deployment (W&B Model Registry 등록 및 @production 승격)
# =====================================================================
@dsl.component(
    base_image="python:3.9",
    packages_to_install=["scikit-learn", "joblib", "wandb"],
)
def deploy_to_production(
    wandb_api_key: str,
    wandb_project: str,
    registry_model_name: str,
    source_stage: str,
    final_model: Input[Model],
    scaler_artifact: Input[Model],
    prod_bundle: Output[Model],
):
    import joblib
    import wandb

    wandb.login(key=wandb_api_key)

    model = joblib.load(final_model.path)
    scaler = joblib.load(scaler_artifact.path)

    # 모델 + 전처리 스케일러를 하나의 프로덕션 패키지로 결합
    bundle = {"model": model, "scaler": scaler, "source": source_stage}
    joblib.dump(bundle, prod_bundle.path)

    with wandb.init(
        project=wandb_project,
