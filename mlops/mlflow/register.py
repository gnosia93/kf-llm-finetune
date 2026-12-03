"""가장 좋은 train run의 모델을 Model Registry에 등록하고 champion alias를 붙인다."""

import argparse

import mlflow
from mlflow import MlflowClient

from train import EXPERIMENT, TRACKING_URI

MODEL_NAME = "digits-mlp"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", help="등록할 run의 ID. 안 주면 val_acc가 가장 높은 train run")
    args = parser.parse_args()
    mlflow.set_tracking_uri(TRACKING_URI)

    run_id = args.run_id
    if run_id is None:
        best = mlflow.search_runs(
            experiment_names=[EXPERIMENT],
            filter_string="tags.job_type = 'train'",
            order_by=["metrics.val_acc DESC", "metrics.val_loss ASC"],  # 동점이면 val_loss가 낮은 쪽
            max_results=1,
            output_format="list",
        )[0]
        run_id = best.info.run_id
        print(f"best run: {best.info.run_name} (val_acc={best.data.metrics['val_acc']:.4f})")

    # run이 log_model로 남긴 모델의 ID를 찾아 등록한다. 등록할 때마다 버전이 1, 2, 3, ... 으로 늘어난다.
    model_id = mlflow.get_run(run_id).outputs.model_outputs[0].model_id
    version = mlflow.register_model(f"models:/{model_id}", MODEL_NAME)

    # alias는 특정 버전을 가리키는 이름표다. 평가와 배포 코드는 버전 번호 대신 alias를 쓴다.
    MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version.version)
    print(f"{MODEL_NAME} version {version.version} 등록, alias 'champion' 지정")


if __name__ == "__main__":
    main()
