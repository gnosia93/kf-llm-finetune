"""손글씨 숫자(digits) 분류 MLP를 학습하면서 MLflow로 실험을 기록한다."""

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 그림 파일만 만든다
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_digits
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
EXPERIMENT = "mlflow-tutorial"
DEFAULTS = {
    "lr": 1e-3,
    "batch_size": 64,
    "epochs": 20,
    "hidden_dim": 128,
    "dropout": 0.2,
    "optimizer": "adam",
    "seed": 42,
}

# 시스템 지표(CPU, 메모리)를 1초마다 잰다. 기본은 10초라 10초짜리 학습에서는 거의 안 남는다.
mlflow.set_system_metrics_sampling_interval(1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", default=None, help="MLflow run 이름 (안 주면 자동 생성)")
    parser.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    parser.add_argument("--batch_size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--hidden_dim", type=int, default=DEFAULTS["hidden_dim"])
    parser.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default=DEFAULTS["optimizer"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    return parser.parse_args()


def load_data():
    """8x8 손글씨 숫자 1,797장을 train/val/test = 60/20/20으로 나눈다.

    random_state를 고정해서 모든 실험이 같은 데이터로 비교되게 한다.
    """
    digits = load_digits()
    X = (digits.data / 16.0).astype(np.float32)  # 픽셀 값 0~16 → 0~1
    y = digits.target.astype(np.int64)
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=0
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=0
    )
    return {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}


def make_loader(X, y, batch_size, shuffle=False):
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def build_model(hidden_dim, dropout):
    return nn.Sequential(
        nn.Linear(64, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 10),
    )


def run_epoch(model, loader, loss_fn, optimizer=None):
    """optimizer를 주면 학습, 안 주면 평가만 한다. (평균 loss, 정확도)를 돌려준다."""
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for xb, yb in loader:
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            count += len(yb)
    return total_loss / count, correct / count


def log_predictions(model, X, y):
    """검증 데이터 예측 결과를 표, confusion matrix, 틀린 샘플 그림으로 남긴다."""
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()
    preds = probs.argmax(axis=1)

    mlflow.log_table(
        pd.DataFrame({"label": y, "pred": preds, "confidence": probs.max(axis=1)}),
        artifact_file="val_predictions.json",
    )

    disp = ConfusionMatrixDisplay.from_predictions(y, preds)
    mlflow.log_figure(disp.figure_, "confusion_matrix.png")
    plt.close(disp.figure_)

    wrong = np.flatnonzero(preds != y)[:16]  # 틀린 샘플 최대 16개
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(X[i].reshape(8, 8), cmap="gray_r")
        ax.set_title(f"label {y[i]} / pred {preds[i]}", fontsize=9)
    mlflow.log_figure(fig, "val_misclassified.png")
    plt.close(fig)


def train(params, run_name=None, nested=False):
    """params로 모델을 학습하고 MLflow run 하나를 남긴다. 마지막 epoch의 val_acc를 돌려준다."""
    with mlflow.start_run(run_name=run_name, nested=nested, log_system_metrics=True,
                          tags={"job_type": "train"}):
        mlflow.log_params(params)
        torch.manual_seed(params["seed"])

        data = load_data()
        X_train, y_train = data["train"]
        # 어떤 데이터로 학습했는지 기록한다. UI의 Datasets에 나온다.
        mlflow.log_input(mlflow.data.from_numpy(X_train, targets=y_train, name="digits-train"),
                         context="training")

        train_loader = make_loader(X_train, y_train, batch_size=params["batch_size"], shuffle=True)
        val_loader = make_loader(*data["val"], batch_size=512)

        model = build_model(params["hidden_dim"], params["dropout"])
        loss_fn = nn.CrossEntropyLoss()
        optimizer_cls = torch.optim.Adam if params["optimizer"] == "adam" else torch.optim.SGD
        optimizer = optimizer_cls(model.parameters(), lr=params["lr"])

        best_val_acc = 0.0
        for epoch in range(1, params["epochs"] + 1):
            train_loss, train_acc = run_epoch(model, train_loader, loss_fn, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, loss_fn)
            best_val_acc = max(best_val_acc, val_acc)
            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }, step=epoch)
            print(f"epoch {epoch:2d} | train_loss {train_loss:.4f} | "
                  f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")

        mlflow.log_metric("best_val_acc", best_val_acc)
        log_predictions(model, *data["val"])

        # 모델을 run에 저장한다. input_example로 입력 형태(signature)도 함께 남는다.
        mlflow.pytorch.log_model(model, name="model", input_example=data["val"][0][:5])
        return val_acc


def main():
    params = vars(parse_args())
    run_name = params.pop("run_name")
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    train(params, run_name=run_name)


if __name__ == "__main__":
    main()
