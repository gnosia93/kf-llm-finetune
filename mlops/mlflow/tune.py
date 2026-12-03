"""Optuna로 하이퍼파라미터를 탐색한다. trial 하나가 MLflow child run 하나가 된다."""

import mlflow
import optuna

from train import DEFAULTS, EXPERIMENT, TRACKING_URI, train

N_TRIALS = 20


def objective(trial):
    # epochs, optimizer(adam), seed는 기본값 그대로 두고 나머지 4개를 탐색한다.
    params = {
        **DEFAULTS,
        "lr": trial.suggest_float("lr", 1e-4, 1e-1, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 128, 256]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
    }
    return train(params, run_name=f"trial-{trial.number:02d}", nested=True)


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    # 부모 run 하나 아래에 trial run들이 자식으로 붙는다.
    with mlflow.start_run(run_name="optuna-tpe", tags={"job_type": "tune"}):
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=0))
        study.optimize(objective, n_trials=N_TRIALS)
        # 가장 좋았던 trial의 값은 부모 run에 따로 남겨 둔다.
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_trial_val_acc", study.best_value)
        print(f"best val_acc={study.best_value:.4f} params={study.best_params}")


if __name__ == "__main__":
    main()
