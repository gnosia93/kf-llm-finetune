# W&B 실험 트래킹 따라하기

PyTorch로 손글씨 숫자 분류 모델을 학습하면서 W&B(Weights & Biases)로 실험을 기록하고, 비교하고, 하이퍼파라미터를 튜닝하고, 모델 버전을 관리해 보는 실습 문서입니다. 위에서부터 순서대로 복사해서 실행하면 됩니다.

- 데이터는 scikit-learn에 들어 있는 digits(8×8 흑백 숫자 이미지 1,797장)를 씁니다. 따로 내려받을 것이 없습니다.
- 학습 1회는 Mac CPU에서 10초 안팎입니다. GPU는 필요 없습니다.
- 전부 따라 하는 데 1시간 정도 걸립니다.
- 작성 기준: Python 3.12, wandb 0.31.3, torch 2.15.0, scikit-learn 1.9.1 (2026년 12월)

> W&B 웹 앱은 현재 CoreWeave Forge 안에 있습니다(https://forge.coreweave.com/wandb). 기존 W&B 계정이 있으면 그대로 로그인할 수 있습니다.

## 진행 순서

| 단계 | 배우는 것 | 만드는 파일 |
|---|---|---|
| 0. 환경 준비 | 설치, 로그인 | |
| 1. 첫 run 기록 | run, config, history, summary | `hello_wandb.py` |
| 2. 학습 코드에 붙이기 | 메트릭, gradient, 예측 Table, 모델 저장 | `train.py` |
| 3. 실험 비교 | Runs 테이블, 차트 비교, baseline | |
| 4. Sweep | 하이퍼파라미터 자동 탐색 | `sweep.yaml` |
| 5. Artifact | 모델 버전 관리, 평가, lineage | `evaluate.py` |
| 6. 오프라인 모드(선택) | 인터넷 없이 기록하고 나중에 올리기 | |

다 끝나면 폴더가 이렇게 됩니다.

```text
~/mlops/wb/
├── README.md        # 이 문서
├── hello_wandb.py   # 1단계
├── train.py         # 2~4단계
├── sweep.yaml       # 4단계
├── evaluate.py      # 5단계
├── .venv/           # 가상환경
├── wandb/           # W&B 로컬 로그 (자동 생성)
├── checkpoints/     # 학습한 모델 파일 (자동 생성)
└── artifacts/       # W&B에서 내려받은 모델 (자동 생성)
```

git으로 관리한다면 `.venv/`, `wandb/`, `checkpoints/`, `artifacts/`는 `.gitignore`에 넣으세요.

---

## 0. 환경 준비

### 0-1. 가상환경과 패키지 설치

```bash
cd ~/mlops/wb
uv venv --python 3.12
source .venv/bin/activate
uv pip install wandb torch scikit-learn pillow
hash -r            # 셸이 기억해 둔 예전 wandb 경로를 비운다
which wandb        # ~/mlops/wb/.venv/bin/wandb 가 나와야 한다
wandb --version    # wandb, version 0.31.x
```

- 이 Mac에는 Anaconda에 예전 wandb 0.16.6(`~/anaconda3/bin/wandb`)이 깔려 있습니다. venv를 활성화하지 않았거나 `hash -r`을 빼먹으면 이 예전 버전이 실행될 수 있으니, `wandb --version`이 0.31.x인지 꼭 확인하세요.
- `pillow`는 이미지를 기록하는 `wandb.Image`가 씁니다. 빠뜨리면 2단계에서 `wandb.Image needs the PIL package` 에러가 납니다.
- 새 터미널을 열면 `source .venv/bin/activate`부터 다시 하세요.
- uv 대신 pip를 쓴다면 `python3 -m venv .venv && source .venv/bin/activate && pip install wandb torch scikit-learn pillow`로 같은 환경을 만들 수 있습니다. 그 뒤의 `hash -r`과 버전 확인은 똑같이 합니다.

### 0-2. 계정 만들고 로그인

1. https://forge.coreweave.com/wandb 에서 가입합니다.
2. 오른쪽 위 계정 메뉴 → **User settings** → **API keys** → **New key**로 API key를 만듭니다. 전체 키는 만들 때 한 번만 보이니 바로 복사해 두세요.
3. 터미널에서 로그인합니다.

   ```bash
   wandb login
   ```

   `Paste your API key and hit enter:`가 나오면 키를 붙여 넣고 Enter를 누릅니다. 입력한 키가 화면에 안 보이는 것이 정상입니다. 키는 `~/.netrc`에 저장되고, 이후 스크립트는 이 키를 자동으로 씁니다.

> **보안 메모**
> - API key를 코드나 git에 넣지 마세요. CI처럼 `wandb login`을 쓸 수 없는 곳에서는 `WANDB_API_KEY` 환경 변수로 넘깁니다.
> - W&B 클라우드는 외부 서비스입니다. 회사 데이터나 코드를 올리기 전에 사내 보안 정책을 먼저 확인하세요. 이 가이드는 공개 데이터셋과 예제 코드만 씁니다.
> - 프로젝트가 생기면(`wb-hello`는 1단계, `wb-tutorial`은 2단계) 각 프로젝트 **Overview** 페이지의 **Project visibility**가 Private(또는 Team)인지 확인하세요. Open이나 Public이면 프로젝트를 아는 누구나 볼 수 있습니다.

---

## 1. 첫 run 기록하기

가짜 학습 루프로 W&B의 기본 흐름(시작 → 기록 → 종료)부터 봅니다.

**`hello_wandb.py`**

```python
"""1단계: W&B 최소 예제. 가짜 학습 루프의 loss/acc를 기록한다."""

import math
import random
import sys

import wandb

# learning rate를 실행 인자로 받는다. 예: python hello_wandb.py 0.3
lr = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
config = {"lr": lr, "epochs": 20}

with wandb.init(project="wb-hello", config=config) as run:
    for epoch in range(1, run.config.epochs + 1):
        # 진짜 학습 대신, lr이 클수록 빨리 줄어드는 loss를 흉내 낸다.
        loss = math.exp(-run.config.lr * epoch) + random.uniform(0, 0.05)
        acc = 1 - loss / 2
        run.log({"epoch": epoch, "loss": loss, "acc": acc})
        print(f"epoch {epoch:2d} | loss {loss:.4f} | acc {acc:.4f}")
```

learning rate를 바꿔 두 번 실행합니다.

```bash
python hello_wandb.py 0.1
python hello_wandb.py 0.3
```

실행하면 터미널에 `🚀 View run at https://...` 링크가 나옵니다. 브라우저로 열어 보세요.

**확인할 것**

- `wb-hello` 프로젝트가 자동으로 생기고 run 2개가 들어 있습니다. run 이름(예: `brisk-sun-2`)은 자동으로 붙습니다.
- Workspace에 `loss`, `acc`, `epoch` 차트가 자동으로 생기고, 두 run이 한 차트에 겹쳐 그려집니다. lr이 0.3인 run의 loss가 더 빨리 떨어집니다.
- run을 열고 **Overview** 탭으로 가면 **Config**(lr, epochs)와 **Summary**(마지막 loss, acc)가 있습니다.

**핵심 개념**

| 용어 | 뜻 | 코드 |
|---|---|---|
| project | run을 모아 두는 단위 | `wandb.init(project=...)` |
| run | 스크립트 1회 실행, 즉 실험 1개 | `with wandb.init(...) as run:` |
| config | 실험의 입력값(하이퍼파라미터) | `config={...}`, `run.config.lr` |
| history | 학습 중에 바뀌는 값. `run.log`를 부를 때마다 step이 1씩 늘어남 | `run.log({...})` |
| summary | run을 대표하는 값. 기본은 마지막으로 log한 값 | `run.summary[...]` |

`with` 블록이 끝나면 run이 종료되고 남은 데이터가 업로드됩니다. 블록 안에서 예외가 나면 run은 실패로 표시됩니다.

---

## 2. 학습 코드에 W&B 붙이기

이번에는 진짜 모델을 학습합니다. digits 데이터를 train/val/test(1,077/360/360장)로 나누고 작은 MLP(64 → hidden → 10)를 학습합니다. W&B 관련 코드는 `wandb.init`, `run.watch`, `run.log`, `run.summary`, `wandb.Table`, `wandb.Artifact` 부분입니다.

**`train.py`**

```python
"""손글씨 숫자(digits) 분류 MLP를 학습하면서 W&B로 실험을 기록한다."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import wandb

PROJECT = "wb-tutorial"


def parse_args():
    # sweep agent는 "--lr=0.003 --batch_size=64" 형태로 인자를 넘긴다.
    # 그래서 sweep.yaml의 parameters 이름과 여기 인자 이름이 같아야 한다.
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_data():
    """8x8 손글씨 숫자 1,797장을 train/val/test = 60/20/20으로 나눈다.
    정규화 (Normalization): 원래 픽셀 밝기 값의 범위는 0 ~ 16입니다.
    이를 최댓값인 16.0으로 나누어 0.0 ~ 1.0 사이의 실수로 스케일링합니다. (신경망의 학습 안정성과 수렴 속도를 높이기 위한 필수 과정입니다.)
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


def log_predictions(run, model, X, y):
    """검증 데이터 예측 결과를 Table과 confusion matrix로 기록한다."""
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()
    preds = probs.argmax(axis=1)

    table = wandb.Table(columns=["image", "label", "pred", "confidence"])
    for img, label, pred, prob in zip(X, y, preds, probs):
        big = np.kron(img.reshape(8, 8), np.ones((8, 8)))  # 8x8은 너무 작아서 64x64로 키운다
        table.add_data(wandb.Image(big), int(label), int(pred), float(prob.max()))

    run.log({
        "val/predictions": table,
        "val/confusion_matrix": wandb.plot.confusion_matrix(
            y_true=y.tolist(),
            preds=preds.tolist(),
            class_names=[str(i) for i in range(10)],
        ),
    })


def main():
    args = parse_args()

    with wandb.init(project=PROJECT, job_type="train", config=vars(args)) as run:
        # 여기부터는 args 대신 run.config를 쓴다. sweep이 정한 값도 run.config에 들어온다.
        cfg = run.config
        torch.manual_seed(cfg.seed)

        data = load_data()
        train_loader = make_loader(*data["train"], batch_size=cfg.batch_size, shuffle=True)
        val_loader = make_loader(*data["val"], batch_size=512)

        model = build_model(cfg.hidden_dim, cfg.dropout)
        loss_fn = nn.CrossEntropyLoss()
        optimizer_cls = torch.optim.Adam if cfg.optimizer == "adam" else torch.optim.SGD
        optimizer = optimizer_cls(model.parameters(), lr=cfg.lr)

        # gradient와 weight 분포(히스토그램)를 50 batch마다 기록한다.
        run.watch(model, log="all", log_freq=50)

        best_val_acc = 0.0
        for epoch in range(1, cfg.epochs + 1):
            train_loss, train_acc = run_epoch(model, train_loader, loss_fn, optimizer)
            val_loss, val_acc = run_epoch(model, val_loader, loss_fn)
            best_val_acc = max(best_val_acc, val_acc)
            run.log({
                "epoch": epoch,
                "train/loss": train_loss,
                "train/acc": train_acc,
                "val/loss": val_loss,
                "val/acc": val_acc,
            })
            print(f"epoch {epoch:2d} | train_loss {train_loss:.4f} | "
                  f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")

        # summary는 run 하나를 대표하는 값이다. 기본값은 마지막으로 log한 값이고, 직접 넣을 수도 있다.
        run.summary["best_val_acc"] = best_val_acc

        log_predictions(run, model, *data["val"])

        # 학습된 모델을 Artifact로 올린다. 버전이 자동으로 붙고, 어떤 run이 만들었는지 기록된다.
        ckpt = Path("checkpoints") / f"{run.id}.pt"
        ckpt.parent.mkdir(exist_ok=True)
        torch.save(model.state_dict(), ckpt)
        artifact = wandb.Artifact(
            name="digits-mlp",
            type="model",
            metadata={"hidden_dim": cfg.hidden_dim, "dropout": cfg.dropout, "val_acc": val_acc},
        )
        artifact.add_file(str(ckpt), name="model.pt")
        run.log_artifact(artifact)


if __name__ == "__main__":
    main()
```

실행합니다. `WANDB_NAME` 환경 변수로 run 이름을 정할 수 있습니다(안 주면 자동 생성).

```bash
WANDB_NAME=baseline python train.py
```

10~30초쯤 걸리고, 마지막 epoch의 `val_acc`가 0.95 안팎이면 정상입니다.

**확인할 것** (`wb-tutorial` 프로젝트의 `baseline` run)

| 위치 | 보이는 것 |
|---|---|
| Workspace의 `train`, `val` 섹션 | 키 이름의 `/` 앞부분으로 차트가 묶입니다 |
| `val/predictions` | 검증 이미지 360장의 정답, 예측, confidence 표. `confidence`로 정렬하면 모델이 헷갈린 샘플이 보입니다 |
| `val/confusion_matrix` | 어떤 숫자끼리 헷갈리는지 |
| `gradients`, `parameters` 섹션 | `run.watch`가 기록한 층별 히스토그램 |
| System 섹션 | CPU, 메모리 사용량. 코드 없이 자동 수집됩니다. 15초 간격이라 이 짧은 학습에서는 점이 한두 개뿐입니다 |
| run의 **Overview** 탭 | Config에 argparse 값 전체, Summary에 `best_val_acc` |
| run의 **Logs** 탭 | `print` 출력 |
| run의 **Artifacts** 탭 | 출력 artifact `digits-mlp:v0`(type `model`). `run_table` 타입도 보이는데, Table을 log하면 W&B가 자동으로 만드는 것입니다 |

**코드에서 볼 부분**

- `config=vars(args)`로 argparse 값을 전부 config에 넣고, 그 뒤로는 `cfg = run.config`만 씁니다. 4단계의 sweep이 `run.config`로 값을 바꿔 넣기 때문에, 이렇게 해 두면 sweep용으로 코드를 고칠 필요가 없습니다.
- 데이터 split의 `random_state=0`을 고정했습니다. 모든 run이 같은 val 데이터로 평가되어야 run끼리 비교할 수 있습니다.
- `run.log`를 epoch마다 한 번 부르므로 차트 x축의 Step은 epoch보다 1 작습니다. 차트의 톱니바퀴(설정) → **Data** 탭에서 x축을 `epoch`로 바꿀 수 있습니다.
- summary에 직접 넣은 `best_val_acc`는 Runs 테이블에서 열로 볼 수 있습니다. 마지막 epoch 값인 `val/acc`보다 많이 높다면 학습 후반에 성능이 떨어졌다는 뜻입니다.
- 모델 파일은 `wandb.Artifact`로 올립니다. 같은 이름(`digits-mlp`)으로 올릴 때 내용이 바뀌었으면 새 버전(v0, v1, …)이 생기고, 어떤 run이 만들었는지도 함께 기록됩니다.

---

## 3. 여러 실험 돌려서 비교하기

하이퍼파라미터를 하나씩 바꿔 세 번 더 실행합니다.

```bash
WANDB_NAME=lr-0.01     python train.py --lr 0.01
WANDB_NAME=sgd-lr-0.05 python train.py --optimizer sgd --lr 0.05
WANDB_NAME=h32-no-drop python train.py --hidden_dim 32 --dropout 0
```

대략 이런 결과가 나옵니다. 환경에 따라 조금 다를 수 있습니다.

| run | 바꾼 것 | 마지막 val/acc |
|---|---|---|
| baseline | 기본값(Adam, lr 0.001, hidden 128, dropout 0.2) | 0.96 |
| lr-0.01 | lr 0.001 → 0.01 | 0.98 |
| sgd-lr-0.05 | optimizer Adam → SGD, lr 0.05 | 0.93 |
| h32-no-drop | hidden 128 → 32, dropout 0.2 → 0 | 0.92 |

**UI에서 해 볼 것**

1. 프로젝트 사이드바의 **Runs**: config와 summary가 열로 나옵니다. `val/acc` 열 머리글을 눌러 정렬해 보세요.
2. **Workspace**의 `val/acc`, `val/loss` 차트: lr-0.01은 빨리 올라가고, SGD는 20 epoch 안에 다 수렴하지 못합니다.
3. `baseline` run의 **…**(action) 메뉴 → **Set as baseline**: 다른 run의 summary 값 옆에 baseline 대비 차이가 표시됩니다.
4. 오른쪽 위 **Add panels** → **Evaluation** → **Run comparer**: run별 config와 메트릭을 나란히 보여 줍니다. **Diff only**를 켜면 서로 다른 값만 남습니다.

run 이름처럼 태그(`WANDB_TAGS=lr-test,adam`)와 메모(`WANDB_NOTES="lr만 올려 봄"`)도 환경 변수로 붙일 수 있습니다.

---

## 4. Sweep으로 하이퍼파라미터 자동 탐색

3단계처럼 손으로 값을 바꾸는 대신, 탐색 범위만 정해 두면 W&B가 시도할 값을 골라 줍니다. `method: bayes`는 앞선 결과를 보고 성능이 좋을 것 같은 쪽을 더 탐색합니다. 3단계에서 SGD가 확실히 나빴으니 optimizer는 기본값(adam)으로 두고 나머지 4개를 탐색합니다.

**`sweep.yaml`**

```yaml
program: train.py
project: wb-tutorial   # sweep run은 이 project에 기록된다
name: digits-mlp-bayes
method: bayes          # grid | random | bayes
metric:
  name: val/acc        # train.py에서 run.log()로 기록하는 키와 정확히 같아야 한다
  goal: maximize
parameters:            # 이름이 train.py의 argparse 인자와 같아야 한다
  lr:
    distribution: log_uniform_values
    min: 0.0001
    max: 0.1
  batch_size:
    values: [32, 64, 128]
  hidden_dim:
    values: [32, 64, 128, 256]
  dropout:
    distribution: uniform
    min: 0.0
    max: 0.5
run_cap: 20            # 이 sweep에서 실행할 최대 run 수
```

동작 방식은 이렇습니다.

1. `wandb sweep`이 W&B 서버에 sweep을 등록합니다. 다음에 시도할 값은 서버가 고릅니다.
2. `wandb agent`가 서버에서 값을 받아 `python train.py --batch_size=128 --dropout=0.21 --hidden_dim=128 --lr=0.036` 같은 명령을 실행합니다. 그래서 `parameters`의 이름이 `train.py`의 argparse 인자 이름과 같아야 합니다.
3. 받은 값은 `run.config`에도 들어갑니다. `train.py`는 이미 `run.config`를 쓰고 있으니 고칠 것이 없습니다.

sweep을 만듭니다.

```bash
wandb sweep sweep.yaml
```

```text
wandb: Creating sweep with ID: abcd1234
wandb: View sweep at: https://...
wandb: Run sweep agent with: wandb agent <entity>/wb-tutorial/abcd1234
```

마지막 줄의 명령으로 agent를 실행합니다. `--count 20`은 이 agent가 실행할 최대 run 수입니다.

```bash
wandb agent --count 20 <entity>/wb-tutorial/abcd1234
```

- 20개 run에 5분 안팎 걸립니다. 더 빨리 끝내려면 다른 터미널을 열어 같은 폴더(`~/mlops/wb`)에서 venv를 활성화하고 같은 명령을 하나 더 실행하세요. 두 agent가 run을 나눠 맡고, 합계가 `run_cap`(20)에 닿으면 sweep이 끝납니다.
- run마다 `WARNING Ignoring project 'wb-tutorial' when running a sweep.`이 나오는데 정상입니다. sweep 중에는 run이 들어갈 project를 sweep이 정하므로 `wandb.init(project=...)` 값은 무시됩니다.
- 도중에 멈추려면 agent 터미널에서 `Ctrl+C`를 누르거나 `wandb sweep --stop <entity>/wb-tutorial/abcd1234`를 실행합니다.

**확인할 것** (프로젝트 사이드바의 **Sweeps**(빗자루 아이콘) → `digits-mlp-bayes`)

- **Parallel coordinates**: 선 하나가 run 하나이고, 세로축들은 하이퍼파라미터와 `val/acc`입니다. `val/acc`가 높은 선들이 다른 축의 어느 값을 지나는지 보세요. `lr` 축은 패널 설정에서 **Log scale**로 바꾸면 보기 편합니다.
- **Parameter importance**: 어떤 하이퍼파라미터가 `val/acc`와 관련이 큰지 보여 줍니다.
- **Scatter plot**: 시간 순서에 따른 `val/acc`입니다. 뒤로 갈수록 좋은 값이 더 자주 나오는지 보세요.
- sweep의 run 목록을 `val/acc`로 정렬하면 최고 run이 맨 위에 옵니다. 0.97~0.98 정도가 나옵니다. 5단계에서 이 run의 모델을 씁니다.

> 학습이 긴 실제 프로젝트라면 `early_terminate`(Hyperband)로 가망 없는 run을 일찍 끊을 수 있습니다. Hyperband는 몇 분 간격으로 판단하기 때문에, run 하나가 10초인 이 예제에서는 효과가 거의 없어서 넣지 않았습니다.
>
> ```yaml
> early_terminate:
>   type: hyperband
>   min_iter: 3
> ```

---

## 5. Artifact로 모델 버전 관리하고 평가하기

`train.py`는 run마다 모델을 `digits-mlp` artifact의 새 버전으로 올렸습니다. 이제 sweep에서 가장 좋았던 버전을 내려받아, 학습과 튜닝에 한 번도 쓰지 않은 test 데이터로 평가합니다.

**`evaluate.py`**

```python
"""W&B에 저장된 모델 Artifact를 내려받아 test 데이터로 평가한다."""

import argparse
from pathlib import Path

import torch
from torch import nn

import wandb
from train import PROJECT, build_model, load_data, make_loader, run_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="digits-mlp:latest",
                        help="평가할 모델. 이름:버전(digits-mlp:v3) 또는 이름:alias(digits-mlp:latest)")
    args = parser.parse_args()

    with wandb.init(project=PROJECT, job_type="evaluate", config={"model": args.model}) as run:
        # use_artifact: 이 run이 이 모델을 입력으로 썼다고 기록한다 (lineage).
        artifact = run.use_artifact(args.model, type="model")
        model_dir = artifact.download()

        model = build_model(artifact.metadata["hidden_dim"], artifact.metadata["dropout"])
        model.load_state_dict(torch.load(Path(model_dir) / "model.pt", map_location="cpu"))

        test_loader = make_loader(*load_data()["test"], batch_size=512)
        test_loss, test_acc = run_epoch(model, test_loader, nn.CrossEntropyLoss())
        run.log({"test/loss": test_loss, "test/acc": test_acc})
        print(f"{artifact.name}: test_acc={test_acc:.4f} "
              f"(학습 때 val_acc={artifact.metadata['val_acc']:.4f})")


if __name__ == "__main__":
    main()
```

1. 평가할 버전을 찾습니다. sweep의 run 목록에서 `val/acc`가 가장 높은 run을 열고 **Artifacts** 탭을 보면 출력 artifact `digits-mlp:vN`이 있습니다.
2. 그 버전으로 평가합니다. 아래의 `v12`는 예시이니 찾은 번호로 바꾸세요.

   ```bash
   python evaluate.py --model digits-mlp:v12
   ```

   ```text
   digits-mlp:v12: test_acc=0.9667 (학습 때 val_acc=0.9750)
   ```

   모델 파일은 `./artifacts/digits-mlp:v12/model.pt`로 내려받습니다. val 점수로 고른 모델이라 test 점수가 val보다 조금 낮게 나오는 것이 보통입니다.
3. lineage를 봅니다. 프로젝트 사이드바의 **Artifacts**에서 `digits-mlp`의 평가한 버전을 고르고 **Lineage** 탭을 엽니다. 학습 run → `digits-mlp:v12` → 평가 run이 화살표로 이어진 그래프가 나옵니다. 모델이 어떤 run(그리고 어떤 config)에서 나왔고 어디에 쓰였는지 따라갈 수 있습니다.

알아 둘 것:

- `digits-mlp:latest`는 가장 최근에 올라간 버전입니다. `--model`을 생략하면 이 버전을 평가합니다.
- 내용이 같은 파일을 다시 올리면 새 버전이 생기지 않습니다. W&B가 체크섬으로 비교합니다.
- 실무에서는 좋은 버전에 `production` 같은 alias를 붙여 두고 `digits-mlp:production`처럼 불러 씁니다. 팀 단위로 모델을 공유하고 관리할 때는 W&B Registry를 씁니다.

---

## 6. (선택) 오프라인 모드

인터넷이 안 되거나 아직 올리고 싶지 않을 때는 로컬에만 기록했다가 나중에 올릴 수 있습니다.

```bash
WANDB_MODE=offline python train.py --lr 0.005   # wandb/offline-run-*에 저장
wandb leet                                       # 로컬 run을 터미널 UI로 보기 (q로 종료)
wandb sync wandb/offline-run-*                   # 나중에 온라인일 때 업로드
```

- `wandb leet`는 로컬 run의 config, summary, 메트릭 차트를 터미널에서 보여 줍니다. 로그인 없이도 됩니다.
- 서버에서 artifact를 받아야 하는 `evaluate.py`는 오프라인에서 `Cannot use artifact when in offline mode.` 에러가 납니다.
- 디버깅할 때처럼 기록 자체를 끄려면 `WANDB_MODE=disabled`를 씁니다.

---

## 7. 자주 막히는 곳

| 증상 | 해결 |
|---|---|
| `wandb: command not found` | 가상환경을 활성화합니다: `source .venv/bin/activate` |
| `wandb --version`이 0.16.6처럼 예전 버전으로 나옴 | Anaconda의 wandb가 먼저 잡힌 것입니다. venv를 활성화하고 `hash -r`을 실행한 뒤 `which wandb`가 `.venv/bin/wandb`인지 확인합니다 |
| `wandb.Image needs the PIL package` | `uv pip install pillow` |
| 실행할 때마다 API key를 물어봄 | `wandb login`을 다시 하고 `wandb status`로 설정을 확인합니다 |
| sweep run이 `unrecognized arguments`로 바로 실패 | `sweep.yaml`의 `parameters` 이름과 `train.py`의 argparse 인자 이름이 다릅니다 |
| sweep run이 `ModuleNotFoundError`나 `env: python: No such file or directory`로 실패 | agent는 PATH에 있는 `python`으로 스크립트를 실행합니다. venv를 활성화한 터미널에서 agent를 실행하세요 |
| sweep run마다 `Ignoring project ... when running a sweep` 경고 | 정상입니다(4단계 참고) |
| `Cannot use artifact when in offline mode.` | `WANDB_MODE` 없이 온라인으로 실행합니다 |

---

## 8. 다음 단계

- **내 모델에 적용**: 같은 패턴(`wandb.init(config=...)` → `run.log` → `wandb.Artifact`)을 그대로 쓰면 됩니다. PyTorch Lightning, Hugging Face Transformers, Keras 같은 프레임워크는 W&B 연동이 내장되어 있어 더 짧게 붙일 수 있습니다.
- **데이터셋 버전 관리**: 데이터도 `type="dataset"` artifact로 올리고 학습 코드에서 `run.use_artifact`로 받으면, lineage가 데이터 → 학습 → 모델 → 평가까지 이어집니다.
- **Reports**: 차트와 설명을 묶어 실험 결과를 문서로 공유합니다.
- **코드로 결과 조회**: `wandb.Api()`로 run 목록, config, summary를 가져와 pandas 등으로 분석할 수 있습니다.

## 참고 문서

- 빠른 시작: https://docs.coreweave.com/models/quickstart
- 실험 기록(Track): https://docs.coreweave.com/products/wandb/track
- Sweep 설정 키: https://docs.coreweave.com/products/wandb/sweeps/sweep-config-keys
- Artifacts: https://docs.coreweave.com/products/wandb/artifacts
- Lineage 그래프: https://docs.coreweave.com/products/wandb/artifacts/explore-and-traverse-an-artifact-graph
- Registry: https://docs.coreweave.com/products/registry
- LEET 터미널 UI: https://docs.coreweave.com/products/wandb/app/leet-tui
