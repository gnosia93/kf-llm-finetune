"""Model Registry에 있는 모델을 불러와 test 데이터로 평가한다."""

import argparse

import mlflow
import torch
from mlflow.entities import LoggedModelInput
from torch import nn

from train import EXPERIMENT, TRACKING_URI, load_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models:/digits-mlp@champion",
                        help="평가할 모델 URI. 예: models:/digits-mlp@champion, models:/digits-mlp/2")
    args = parser.parse_args()
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    # pyfunc로 불러오면 모델 구조 코드(build_model) 없이 predict()만으로 쓸 수 있다.
    model = mlflow.pyfunc.load_model(args.model)
    model_id = model.metadata.model_id

    X_test, y_test = load_data()["test"]
    test_ds = mlflow.data.from_numpy(X_test, targets=y_test, name="digits-test")

    logits = model.predict(X_test)
    test_acc = float((logits.argmax(axis=1) == y_test).mean())
    test_loss = nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(y_test)).item()

    with mlflow.start_run(run_name="evaluate", tags={"job_type": "evaluate"}):
        mlflow.log_param("model_uri", args.model)
        # 이 run의 입력(test 데이터, 평가한 모델)을 남긴다. lineage가 여기서 생긴다.
        mlflow.log_input(test_ds, context="evaluation")
        mlflow.log_input(model=LoggedModelInput(model_id))
        # model_id와 dataset을 같이 넘기면 이 점수가 모델 페이지에도 붙는다.
        mlflow.log_metrics({"test_loss": test_loss, "test_acc": test_acc},
                           model_id=model_id, dataset=test_ds)
        print(f"{args.model}: test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
