# MLflow 실험 트래킹 따라하기

PyTorch로 손글씨 숫자 분류 모델을 학습하면서 MLflow로 실험을 기록하고, 비교하고, 하이퍼파라미터를 튜닝하고, 모델 버전을 관리해 보는 실습 문서입니다. 위에서부터 순서대로 복사해서 실행하면 됩니다.

상위 폴더의 W&B 가이드(`../README.md`)와 같은 데이터, 같은 모델, 같은 순서로 만들었습니다. 두 도구를 나란히 비교해 볼 수 있고, 맨 아래에 개념 대응표가 있습니다.

- 데이터는 scikit-learn에 들어 있는 digits(8×8 흑백 숫자 이미지 1,797장)를 씁니다. 따로 내려받을 것이 없습니다.
- 학습 1회는 Mac CPU에서 15초 안팎입니다. GPU는 필요 없습니다.
- MLflow는 오픈소스라 계정이 필요 없습니다. 기록 서버(tracking server)를 이 Mac에 직접 띄우고, 모든 기록이 이 폴더 안에 남습니다.
- 전부 따라 하는 데 1시간 정도 걸립니다.
- 작성 기준: Python 3.12, mlflow 3.18.0, torch 2.15.0, optuna 5.1.0, scikit-learn 1.9.1 (2026년 12월)

## 진행 순서

| 단계 | 배우는 것 | 만드는 파일 |
|---|---|---|
| 0. 환경 준비 | 설치, tracking server 띄우기 | |
| 1. 첫 run 기록 | experiment, run, params, metrics | `hello_mlflow.py` |
| 2. 학습 코드에 붙이기 | 메트릭, 시스템 지표, 데이터셋, 그림, 모델 저장 | `train.py` |
| 3. 실험 비교 | runs 표, 차트, 비교 화면, 검색 | |
| 4. 하이퍼파라미터 탐색 | Optuna, 부모/자식 run | `tune.py` |
| 5. Model Registry | 모델 등록, alias, 평가, lineage | `register.py`, `evaluate.py` |
| 6. 서버 없이 쓰기(선택) | 로컬 DB 파일에 바로 기록 | |

다 끝나면 폴더가 이렇게 됩니다.

```text
~/mlops/wb/mlflow/
├── README.md         # 이 문서
├── hello_mlflow.py   # 1단계
├── train.py          # 2~4단계
├── tune.py           # 4단계
├── register.py       # 5단계
├── evaluate.py       # 5단계
├── .venv/            # 가상환경
├── mlflow.db         # 실험 기록 DB (서버가 자동 생성)
├── mlartifacts/      # 그림, 표, 모델 파일 (서버가 자동 생성)
└── local/            # 6단계에서만 생김
```

git으로 관리한다면 `.venv/`, `mlflow.db`, `mlartifacts/`, `local/`은 `.gitignore`에 넣으세요.

---

## 0. 환경 준비

터미널을 두 개 씁니다. **터미널 1**은 tracking server를 띄워 두는 용도이고, **터미널 2**에서 스크립트를 실행합니다.

### 0-1. 가상환경과 패키지 설치

```bash
cd ~/mlops/wb/mlflow
uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install mlflow torch optuna psutil
mlflow --version   # mlflow, version 3.18.x
```

- W&B 가이드의 가상환경(`~/mlops/wb/.venv`)과는 따로 만듭니다. 새 터미널을 열면 `cd ~/mlops/wb/mlflow && source .venv/bin/activate`부터 하세요.
- `--seed`는 가상환경 안에 pip를 같이 깔아 둡니다. 빼면 모델을 저장할 때마다 `Failed to resolve installed pip version` 경고가 납니다(기능에는 문제 없음).
- `psutil`은 CPU, 메모리 같은 시스템 지표를 기록할 때 씁니다. scikit-learn, matplotlib, pandas는 mlflow와 함께 설치됩니다.
- uv 대신 pip를 쓴다면 `python3 -m venv .venv && source .venv/bin/activate && pip install mlflow torch optuna psutil`로 같은 환경을 만들 수 있습니다.

### 0-2. tracking server 띄우기 (터미널 1)

MLflow에서는 스크립트가 tracking server로 기록을 보내고, 같은 서버가 웹 UI도 보여 줍니다.

```bash
cd ~/mlops/wb/mlflow
source .venv/bin/activate
mlflow server --host 127.0.0.1 --port 5001 --backend-store-uri sqlite:///mlflow.db
```

`Uvicorn running on http://127.0.0.1:5001`이 나오면 브라우저로 http://127.0.0.1:5001 을 엽니다. 이 터미널은 가이드를 끝낼 때까지 켜 둡니다.

- run, 파라미터, 메트릭은 `mlflow.db`에, 그림과 모델 파일은 `mlartifacts/`에 쌓입니다. 서버를 껐다 켜도 남아 있습니다. 끌 때는 이 터미널에서 `Ctrl+C`를 누릅니다.
- MLflow 기본 포트는 5000인데, macOS에서는 AirPlay 수신 기능이 5000번을 쓰는 경우가 있어 5001을 씁니다.
- 서버 로그에 `StarletteDeprecationWarning`이 몇 줄 나오는데 무시해도 됩니다.
- 이 가이드의 스크립트는 기본으로 `http://127.0.0.1:5001`에 기록합니다. 다른 주소를 쓰려면 터미널 2에서 `export MLFLOW_TRACKING_URI=<주소>`로 바꿉니다.

> **보안 메모**
> - `--host 127.0.0.1`이라 이 Mac 안에서만 접속됩니다. MLflow 서버에는 기본으로 로그인(인증)이 없으니 `--host 0.0.0.0`으로 열지 마세요. 같은 네트워크의 누구나 기록을 보고 지울 수 있게 됩니다.
> - 다른 기기에서 잠깐 봐야 한다면 포트를 여는 대신 그 기기에서 SSH 포트 포워딩(`ssh -L 5001:127.0.0.1:5001 <사용자>@<이 Mac>`)을 쓰세요.
> - 팀이 같이 쓸 서버는 인증이 있는 구성으로 따로 만드세요. 예를 들어 Amazon SageMaker AI의 관리형 MLflow(IAM으로 접근 제어)나, MLflow의 `--app-name basic-auth`에 HTTPS를 붙인 구성이 있습니다.
> - 실험 기록(run, 메트릭, 그림, 모델)은 이 Mac 안(`mlflow.db`, `mlartifacts/`)에만 저장됩니다. 다만 MLflow는 3.2부터 익명 사용 통계(telemetry)를 기본으로 보냅니다. 공식 문서에 따르면 민감 정보나 개인 정보는 들어가지 않습니다. 끄려면 `~/.zshrc`에 `export MLFLOW_DISABLE_TELEMETRY=true`를 넣고 터미널을 새로 여세요.

---

## 1. 첫 run 기록하기

가짜 학습 루프로 MLflow의 기본 흐름(시작 → 기록 → 종료)부터 봅니다.

**`hello_mlflow.py`**

```python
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
```

터미널 2에서 learning rate를 바꿔 두 번 실행합니다.

```bash
cd ~/mlops/wb/mlflow
source .venv/bin/activate
python hello_mlflow.py 0.1
python hello_mlflow.py 0.3
```

실행이 끝나면 `🏃 View run <run 이름> at: http://127.0.0.1:5001/#/experiments/...` 링크가 나옵니다. 브라우저로 열어 보세요.

**확인할 것**

- Experiments 목록에 `mlflow-hello`가 생기고 run 2개가 들어 있습니다. run 이름(예: `incongruous-swan-554`)은 자동으로 붙습니다.
- runs 표 위의 차트 아이콘을 누르면 차트 화면으로 바뀝니다. `loss`, `acc` 차트에 두 run이 겹쳐 그려지고, lr이 0.3인 run의 loss가 더 빨리 떨어집니다.
- run을 열면 Parameters(lr, epochs)와 Metrics(마지막 값)가 있습니다. metric 이름을 누르면 step별 그래프가 나옵니다.

**핵심 개념**

| 용어 | 뜻 | 코드 |
|---|---|---|
| experiment | run을 모아 두는 단위. 없으면 자동으로 만들어짐 | `mlflow.set_experiment(...)` |
| run | 스크립트 1회 실행, 즉 실험 1개 | `with mlflow.start_run():` |
| params | 실험의 입력값. 문자열로 저장되고, 한 번 기록하면 바꿀 수 없음 | `mlflow.log_params({...})` |
| metrics | 숫자로 된 결과. `step`을 주면 학습 곡선이 되고, 표에는 마지막 값이 나옴 | `mlflow.log_metrics({...}, step=epoch)` |
| tags | run에 붙이는 이름표. 검색과 필터에 씀 | `mlflow.start_run(tags={...})` |
| artifacts | run에 딸린 파일(그림, 표 등) | `mlflow.log_figure(...)`, `mlflow.log_table(...)` |

`with` 블록이 끝나면 run이 FINISHED로 닫힙니다. 블록 안에서 예외가 나면 FAILED로 기록됩니다.

---

## 2. 학습 코드에 MLflow 붙이기

이번에는 진짜 모델을 학습합니다. digits 데이터를 train/val/test(1,077/360/360장)로 나누고 작은 MLP(64 → hidden → 10)를 학습합니다. 학습 부분은 W&B 가이드와 같고, MLflow 관련 코드는 `mlflow.start_run`, `log_params`, `log_input`, `log_metrics`, `log_table`, `log_figure`, `mlflow.pytorch.log_model` 부분입니다.

**`train.py`**

```python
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
```

실행합니다. `--run_name`으로 run 이름을 정할 수 있습니다(안 주면 자동 생성).

```bash
python train.py --run_name baseline
```

첫 실행은 import와 모델 저장 때문에 30~60초쯤 걸리고, 그다음부터는 15초 안팎입니다. 마지막 epoch의 `val_acc`가 0.95 안팎이면 정상입니다.

**확인할 것** (`mlflow-tutorial` experiment의 `baseline` run)

| 위치 | 보이는 것 |
|---|---|
| run의 Overview | Parameters 7개, 마지막 Metrics, Tags의 `job_type: train`, Datasets의 `digits-train`(training) |
| run의 Model metrics | `train_loss`, `val_acc` 등의 epoch별 곡선 |
| run의 System metrics | `system/cpu_utilization_percentage`, 메모리 사용량 등. 1초 간격으로 잰 값입니다 |
| run의 Artifacts | `confusion_matrix.png`, `val_misclassified.png`(틀린 샘플 16개), `val_predictions.json`(정답, 예측, confidence 표) |
| run의 Logged models, experiment의 Models 탭 | 저장된 모델 `model`. 모델 페이지에서 signature(입력 float32 `[-1, 64]`, 출력 `[-1, 10]`)와 requirements 파일을 볼 수 있습니다 |

**코드에서 볼 부분**

- params는 run마다 한 번만 기록합니다. 같은 키를 다른 값으로 다시 쓰면 에러가 납니다. 그래서 시작할 때 `log_params`로 한꺼번에 남깁니다.
- `log_metrics(..., step=epoch)`처럼 `step`을 줘야 차트에 epoch별 곡선이 그려집니다.
- `log_input`은 어떤 데이터로 학습했는지 남깁니다. 데이터 내용으로 digest(해시)를 만들기 때문에, run끼리 같은 데이터를 썼는지 비교할 수 있습니다.
- 데이터 split의 `random_state=0`을 고정했습니다. 모든 run이 같은 val 데이터로 평가되어야 run끼리 비교할 수 있습니다.
- `mlflow.pytorch.log_model`은 모델과 함께 입력/출력 형태(signature)와 필요한 패키지 목록을 저장합니다. MLflow 3은 PyTorch 모델을 기본으로 `pt2`(torch.export) 형식으로 저장하는데, pickle과 달리 불러올 때 임의 코드를 실행하지 않는 대신 `input_example`이 꼭 있어야 합니다.
- 학습을 `train()` 함수로 묶어 두었습니다. 4단계의 `tune.py`가 이 함수를 trial마다 다시 부릅니다.

---

## 3. 여러 실험 돌려서 비교하기

하이퍼파라미터를 하나씩 바꿔 세 번 더 실행합니다.

```bash
python train.py --run_name lr-0.01     --lr 0.01
python train.py --run_name sgd-lr-0.05 --optimizer sgd --lr 0.05
python train.py --run_name h32-no-drop --hidden_dim 32 --dropout 0
```

W&B 가이드와 코드, seed가 같아서 결과 숫자도 같게 나옵니다. 환경에 따라 조금 다를 수 있습니다.

| run | 바꾼 것 | 마지막 val_acc |
|---|---|---|
| baseline | 기본값(Adam, lr 0.001, hidden 128, dropout 0.2) | 0.96 |
| lr-0.01 | lr 0.001 → 0.01 | 0.98 |
| sgd-lr-0.05 | optimizer Adam → SGD, lr 0.05 | 0.93 |
| h32-no-drop | hidden 128 → 32, dropout 0.2 → 0 | 0.92 |

**UI에서 해 볼 것**

1. runs 표: 열 머리글을 눌러 `val_acc`로 정렬해 보세요. 표에 안 보이는 파라미터와 메트릭은 열 설정(Columns)에서 추가합니다.
2. 차트 화면: 4개 run의 `val_acc`, `val_loss` 곡선이 겹쳐 그려집니다. lr-0.01은 빨리 올라가고, SGD는 20 epoch 안에 다 수렴하지 못합니다.
3. run 4개를 체크하고 **Compare**: 파라미터와 메트릭 차이를 표로 보여 주고, parallel coordinates와 scatter 같은 그래프도 그려 줍니다.
4. 검색창에 조건을 넣어 run을 거를 수 있습니다. 예: `metrics.val_acc > 0.97`, `params.optimizer = 'sgd'`, `attributes.run_name LIKE 'trial-%'`(4단계 이후).

---

## 4. Optuna로 하이퍼파라미터 탐색

MLflow에는 W&B Sweeps 같은 탐색 기능이 따로 없어서, 탐색 라이브러리(Optuna)와 같이 씁니다. Optuna가 다음에 시도할 값을 고르고, trial마다 `train()`이 MLflow run 하나를 남깁니다. Optuna 기본 알고리즘(TPE)은 W&B의 `bayes`처럼 앞선 결과를 보고 좋아 보이는 쪽을 더 탐색합니다. 3단계에서 SGD가 확실히 나빴으니 optimizer는 기본값(adam)으로 두고 나머지 4개를 탐색합니다.

**`tune.py`**

```python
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
```

```bash
python tune.py
```

20개 trial에 3분 정도 걸립니다. trial이 끝날 때마다 Optuna가 `Trial 3 finished with value: ...` 한 줄을 찍고, 마지막에 가장 좋은 결과를 출력합니다.

```text
best val_acc=0.9778 params={'lr': 0.0044..., 'batch_size': 32, 'hidden_dim': 256, 'dropout': 0.48...}
```

sampler의 seed를 고정해 두어서 같은 환경이면 같은 trial 순서와 결과가 나옵니다.

**확인할 것**

- runs 표에 `optuna-tpe` run이 하나 생기고, 펼치면 `trial-00`부터 `trial-19`까지 자식 run이 들어 있습니다.
- 자식 run들을 체크하고 **Compare**를 누르면 parallel coordinates에서 lr, batch_size, hidden_dim, dropout과 `val_acc`의 관계를 한눈에 볼 수 있습니다.
- 부모 run의 Parameters에는 `best_lr` 같은 최고 trial의 값이, Metrics에는 `best_trial_val_acc`가 있습니다.

W&B Sweeps와 다른 점: W&B는 서버가 다음 값을 고르고 agent가 스크립트를 실행하지만, 여기서는 `tune.py` 프로세스 하나가 값 고르기와 학습을 모두 합니다.

---

## 5. Model Registry로 모델 관리하고 평가하기

`train.py`는 run마다 모델을 저장했습니다(MLflow는 이것을 logged model이라고 부릅니다). 이 중 가장 좋은 모델을 Model Registry에 `digits-mlp`라는 이름으로 등록하고, `champion` alias를 붙인 뒤, 학습과 튜닝에 한 번도 쓰지 않은 test 데이터로 평가합니다.

**`register.py`**

```python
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
```

**`evaluate.py`**

```python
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
```

등록하고 평가합니다.

```bash
python register.py
python evaluate.py
```

```text
best run: trial-00 (val_acc=0.9778)
digits-mlp version 1 등록, alias 'champion' 지정
models:/digits-mlp@champion: test_acc=0.9722
```

`register.py`는 `job_type=train` 태그가 붙은 run 중 `val_acc`가 가장 높은 run을 고릅니다. 3단계의 `lr-0.01`도 0.9778로 같은데, 동점이면 `val_loss`가 더 낮은 쪽을 고르게 해 두어서 `trial-00`이 뽑힙니다. val 점수로 고른 모델이라 test 점수가 val보다 조금 낮게 나오는 것이 보통입니다.

**확인할 것**

- 왼쪽 메뉴의 **Models**(등록된 모델) → `digits-mlp`: Version 1에 `@champion` alias가 붙어 있습니다. 버전 페이지에서 원본 run(`trial-00`) 링크를 따라가면 어떤 파라미터와 데이터로 만든 모델인지 볼 수 있습니다.
- experiment의 **Models** 탭에서 이 모델을 열면, 평가 run이 남긴 `test_acc`, `test_loss`가 `digits-test` 데이터셋과 함께 붙어 있습니다.
- `evaluate` run의 Overview에는 입력으로 `digits-test` 데이터셋(evaluation)과 평가한 모델이 기록되어 있습니다.

이렇게 학습 데이터(`digits-train`) → 학습 run(`trial-00`) → 모델 → `digits-mlp` v1(`@champion`) → 평가 run(`digits-test`)이 서로 연결됩니다.

알아 둘 것:

- 모델 URI 형식: `models:/digits-mlp@champion`(alias), `models:/digits-mlp/1`(버전 번호), `models:/m-...`(logged model ID).
- 다른 모델로 바꾸려면 `python register.py --run_id <run ID>`를 실행합니다. 새 버전이 생기고 `champion`이 그 버전으로 옮겨 가므로, `evaluate.py`는 고치지 않아도 새 모델을 평가합니다. run ID는 run 페이지에서 확인할 수 있습니다.
- `mlflow.pytorch.load_model`로 불러온 모델(pt2 형식)은 `.train()`이나 `.eval()`을 부를 수 없습니다. 추론만 할 때는 위처럼 `mlflow.pyfunc.load_model(...).predict()`가 편합니다.

---

## 6. (선택) 서버 없이 쓰기

tracking URI에 SQLite 파일 경로를 주면 서버 없이 스크립트가 바로 파일에 기록합니다. 노트북이나 혼자 쓰는 실험에서 많이 쓰는 방식입니다. 5001번 서버의 기록과 섞이지 않게 `local/` 폴더에서 해 봅니다.

```bash
mkdir -p local && cd local
MLFLOW_TRACKING_URI=sqlite:///local.db python ../train.py --run_name local-test
mlflow server --host 127.0.0.1 --port 5002 --backend-store-uri sqlite:///local.db   # 열어 볼 때만
```

- 기록은 `local/local.db`에, 그림과 모델은 `local/mlruns/`에 저장됩니다.
- 볼 때만 서버를 띄우고 http://127.0.0.1:5002 를 엽니다. 다 보면 `Ctrl+C`로 끄고 `cd ..`로 돌아옵니다.
- W&B의 `wandb sync`처럼 나중에 서버로 올리는 명령은 MLflow에 없습니다. 옮기려면 mlflow-export-import 같은 별도 도구를 씁니다.

---

## 7. 자주 막히는 곳

| 증상 | 해결 |
|---|---|
| 스크립트가 아무 출력 없이 멈춤 | tracking server(터미널 1)가 꺼져 있습니다. 재시도 때문에 에러가 나기까지 몇 분 걸립니다. `Ctrl+C`로 멈추고 서버를 띄운 뒤 다시 실행하세요 |
| 서버 시작 시 `Address already in use` | 그 포트를 다른 프로그램이 쓰고 있습니다. `--port 5003`처럼 바꾸고, 터미널 2에서 `export MLFLOW_TRACKING_URI=http://127.0.0.1:5003`도 맞춰 주세요 |
| UI에 run이 안 보임 | 다른 저장소에 기록한 것입니다. 터미널 2의 `echo $MLFLOW_TRACKING_URI`를 확인하세요(6단계의 sqlite 설정이 남아 있을 수 있음) |
| `mlflow: command not found` | 가상환경을 활성화합니다: `source .venv/bin/activate` |
| `Failed to resolve installed pip version` 경고 | 가상환경에 pip가 없어서 나는 경고이고 기능에는 문제 없습니다. 없애려면 `uv pip install pip` |
| `Calling train() is not supported yet` | pt2 형식 모델에 `.train()`/`.eval()`을 부른 경우입니다. `mlflow.pyfunc.load_model(...).predict()`로 추론하세요 |

---

## 8. 다음 단계

- **내 모델에 적용**: 같은 패턴(`start_run` → `log_params` → `log_metrics(step=)` → `log_model`)을 그대로 쓰면 됩니다. scikit-learn, Keras, PyTorch Lightning 등은 `mlflow.<프레임워크>.autolog()` 한 줄로 자동 기록도 됩니다.
- **모델 서빙**: `mlflow models serve`로 등록한 모델을 로컬 REST API로 띄워 볼 수 있습니다.
- **팀 서버**: 여러 명이 쓰려면 DB(PostgreSQL 등)와 오브젝트 스토리지(S3 등)를 붙이고 인증을 켠 서버가 필요합니다. 직접 운영하기 부담스럽다면 Amazon SageMaker AI의 관리형 MLflow를 검토해 보세요.

## W&B와 개념 대응

| W&B | MLflow |
|---|---|
| project | experiment |
| `run.config` | params (문자열, 기록 후 변경 불가) |
| `run.log({...})` | `mlflow.log_metrics({...}, step=)` |
| summary | 표에 나오는 마지막 metric 값 |
| `wandb.Table`, `wandb.Image` | `log_table`, `log_figure`, `log_image` |
| Sweeps(서버가 값 선택, agent가 실행) | Optuna 같은 탐색 라이브러리 + 부모/자식 run |
| Artifact(모델 버전) | logged model + Model Registry(버전, alias) |
| lineage 그래프 | run의 입력/출력(데이터셋, 모델), 모델 버전의 원본 run |
| 클라우드 서비스, 계정 필요 | 직접 띄우는 서버, 계정 없음 |

## 참고 문서

- MLflow Tracking: https://mlflow.org/docs/latest/ml/tracking/
- Tracking server: https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/
- Optuna로 하이퍼파라미터 튜닝: https://mlflow.org/docs/latest/ml/getting-started/hyperparameter-tuning/
- Model Registry: https://mlflow.org/docs/latest/ml/model-registry/
- 데이터셋 기록: https://mlflow.org/docs/latest/ml/dataset/
- 시스템 지표: https://mlflow.org/docs/latest/ml/tracking/system-metrics/
- 서버 네트워크 보안: https://mlflow.org/docs/latest/self-hosting/security/network/
- 기본 인증(basic auth): https://mlflow.org/docs/latest/self-hosting/security/basic-http-auth/
- SageMaker AI 관리형 MLflow: https://docs.aws.amazon.com/sagemaker/latest/dg/mlflow.html
