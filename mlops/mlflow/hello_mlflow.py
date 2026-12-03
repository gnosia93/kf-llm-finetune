"""1단계: MLflow 최소 예제. 가짜 학습 루프의 loss/acc를 기록한다."""

import math
import os
import random
import sys

import mlflow

# 0단계에서 띄운 tracking server로 기록한다.
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
mlflow.set_experiment("mlflow-hello")

# learning rate를 실행 인자로 받는다. 예: python hello_mlflow.py 0.3
lr = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
params = {"lr": lr, "epochs": 20}

with mlflow.start_run():
    mlflow.log_params(params)
    for epoch in range(1, params["epochs"] + 1):
        # 진짜 학습 대신, lr이 클수록 빨리 줄어드는 loss를 흉내 낸다.
        loss = math.exp(-lr * epoch) + random.uniform(0, 0.05)
        acc = 1 - loss / 2
        mlflow.log_metrics({"loss": loss, "acc": acc}, step=epoch)
        print(f"epoch {epoch:2d} | loss {loss:.4f} | acc {acc:.4f}")
