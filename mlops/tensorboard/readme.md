## TensorBoard 사용법 (MNIST 예제) ##

TensorBoard 는 학습 중에 기록한 값(loss, 정확도, 이미지, 가중치 분포 등)을 브라우저에서 그래프로 보여주는 도구다.
학습 코드가 이벤트 파일을 쓰고 TensorBoard 는 그 파일을 읽기만 한다. 그래서 학습 중에도, 학습이 끝난 뒤에도 볼 수 있다.

```
mnist_tb.py ── SummaryWriter ──▶ runs/<run 이름>/events.out.tfevents.*
                                          ▲
                                          └── tensorboard --logdir runs ──▶ 브라우저 http://localhost:6006
```

PyTorch 로 MNIST 손글씨 숫자 분류기를 학습하면서 아래 일곱 가지를 기록하고, TensorBoard 화면에서 읽는 방법을 다룬다.

| 기록 함수 | TensorBoard 탭 | 이 예제에서 기록하는 것 |
|---|---|---|
| `add_scalar` | TIME SERIES, SCALARS | train/val loss, val 정확도 |
| `add_images` | IMAGES | 학습 입력 이미지 32장 |
| `add_graph` | GRAPHS | 모델 구조 |
| `add_histogram` | DISTRIBUTIONS, HISTOGRAMS | 층별 가중치·기울기 분포 |
| `add_pr_curve` | PR CURVES | 숫자(0~9)별 정밀도-재현율 곡선 |
| `add_embedding` | PROJECTOR | 테스트 이미지 1,000장의 특징 벡터 |
| `add_hparams` | HPARAMS | 학습률별 최종 성능 비교표 |

> 확인한 환경: torch 2.15.0, torchvision 0.29.2, tensorboard 2.22.0, Apple M1 Max (MPS).
> 아래 수치는 이 환경에서 나온 값이고 GPU·OS 에 따라 조금씩 다르다.

### 1. 설치 ###

```bash
mkdir tb-mnist && cd tb-mnist
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision tensorboard
```

TensorFlow 는 필요 없다. TensorBoard 를 띄울 때 나오는 `TensorFlow installation not found - running with reduced feature set.` 는 무시해도 된다.

### 2. 학습 코드 ###

아래 코드를 `mnist_tb.py` 로 저장한다. CUDA GPU, Apple Silicon(MPS), CPU 중 쓸 수 있는 장치를 자동으로 고른다.

```python
#!/usr/bin/env python3
"""MNIST 분류기를 학습하면서 TensorBoard 로그를 남긴다.

  python mnist_tb.py                 # → runs/lr0.001_bs64
  python mnist_tb.py --lr 0.01       # 비교용 run 을 하나 더 만든다
  tensorboard --logdir runs          # → http://localhost:6006
"""
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3)          # 28x28 → 26x26
        self.conv2 = nn.Conv2d(32, 64, 3)         # 26x26 → 24x24 → max pool → 12x12
        self.fc1 = nn.Linear(64 * 12 * 12, 128)
        self.fc2 = nn.Linear(128, 10)

    def features(self, x):                        # 128차원 특징 벡터 (PROJECTOR 에서 쓴다)
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return F.relu(self.fc1(torch.flatten(x, 1)))

    def forward(self, x):
        return self.fc2(self.features(x))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss, probs, labels = 0.0, [], []
    for x, y in loader:
        logits = model(x.to(device))
        loss += F.cross_entropy(logits, y.to(device), reduction="sum").item()
        probs.append(logits.softmax(1).cpu())
        labels.append(y)
    probs, labels = torch.cat(probs), torch.cat(labels)
    acc = (probs.argmax(1) == labels).float().mean().item()
    return loss / len(labels), acc, probs, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--logdir", default="runs")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    to_tensor = transforms.ToTensor()             # 픽셀을 0~1 로만 바꾼다. 그래서 그대로 이미지로 올릴 수 있다
    train_ds = datasets.MNIST("data", train=True, download=True, transform=to_tensor)
    test_ds = datasets.MNIST("data", train=False, download=True, transform=to_tensor)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=1000)

    # run 하나 = 폴더 하나. 하이퍼파라미터를 폴더 이름에 넣으면 화면에서 run 을 구분하기 쉽다
    writer = SummaryWriter(f"{args.logdir}/lr{args.lr}_bs{args.batch_size}")

    model = Net()
    images, _ = next(iter(train_dl))
    writer.add_images("input/samples", images[:32], 0)            # ① IMAGES: 입력 데이터 확인
    writer.add_graph(model, images)                                # ② GRAPHS: 모델 구조
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_dl:
            loss = F.cross_entropy(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % 20 == 0:
                writer.add_scalar("loss/train", loss.item(), step)     # ③ SCALARS: 20 스텝마다

        val_loss, val_acc, probs, labels = evaluate(model, test_dl, device)
        writer.add_scalar("loss/val", val_loss, step)                 # x 축을 train 과 같은 step 으로 맞춘다
        writer.add_scalar("acc/val", val_acc, step)
        for name, p in model.named_parameters():                      # ④ HISTOGRAMS: 가중치·기울기 분포
            writer.add_histogram(f"weights/{name}", p, step)
            writer.add_histogram(f"grads/{name}", p.grad, step)       # 이번 epoch 마지막 배치의 기울기
        for digit in range(10):                                        # ⑤ PR CURVES: 숫자별 정밀도-재현율
            writer.add_pr_curve(f"pr/{digit}", labels == digit, probs[:, digit], step)
        print(f"epoch {epoch}  step {step}  val_loss {val_loss:.4f}  val_acc {val_acc:.4f}")

    # ⑥ PROJECTOR: 테스트 이미지 1000장의 특징 벡터. 학습이 잘 됐으면 같은 숫자끼리 뭉친다
    x, y = next(iter(test_dl))
    with torch.no_grad():
        feats = model.features(x.to(device)).cpu()
    writer.add_embedding(feats, metadata=y.tolist(), label_img=x, global_step=step, tag="test_features")

    # ⑦ HPARAMS: run 별 하이퍼파라미터와 최종 성능을 표로 비교
    writer.flush()                                # add_hparams 가 새 이벤트 파일을 만들기 전에 지금까지의 기록을 쓴다
    writer.add_hparams({"lr": args.lr, "batch_size": args.batch_size, "epochs": args.epochs},
                       {"hparam/val_acc": val_acc, "hparam/val_loss": val_loss},
                       run_name=".", global_step=step)    # "." = 같은 run 폴더에 쓴다 (안 주면 하위 폴더가 새로 생긴다)
    writer.close()


if __name__ == "__main__":
    main()
```

코드에서 알아 둘 점:

* **run 하나 = 폴더 하나.** `SummaryWriter(log_dir)` 의 폴더가 TensorBoard 에서 run 하나가 된다. 학습률을 바꿔 여러 번 실행하면 run 이 여러 개 생기고, 화면에서 곡선을 겹쳐 비교한다.
* **태그의 `/` 앞부분은 그룹이다.** `loss/train`, `loss/val` 은 `loss` 섹션에, `weights/...` 는 `weights` 섹션에 모인다.
* **세 번째 인자 `step` 이 x 축이다.** epoch 끝에 기록하는 `loss/val` 도 epoch 번호 대신 누적 스텝(938, 1876, 2814)을 넣어서 `loss/train` 과 x 축을 맞췄다.
* **`add_graph` 경고.** 내부에서 `torch.jit.trace` 를 쓰기 때문에 torch 2.15 에서는 `FutureWarning: torch.jit.trace is deprecated` 가 출력된다. 그래프는 정상으로 기록된다.
* **`add_hparams(..., run_name=".")`.** `run_name` 을 주지 않으면 run 폴더 안에 타임스탬프 이름의 하위 폴더가 생겨서 run 목록에 run 이 하나씩 더 보인다.
* **`writer.close()`.** 기록은 백그라운드 스레드가 파일에 쓴다. `close()` 없이 프로세스가 끝나면 마지막 기록이 빠질 수 있다.

### 3. 학습 실행 ###

학습률만 바꿔서 세 번 실행한다. 처음 실행할 때 MNIST(약 12MB)를 `data/` 에 내려받는다. M1 Max 에서는 첫 run 이 다운로드 포함 약 40초 걸렸다.

```bash
.venv/bin/python mnist_tb.py                # lr 0.001 (기본값)
.venv/bin/python mnist_tb.py --lr 0.01      # 너무 큰 학습률
.venv/bin/python mnist_tb.py --lr 0.0001    # 너무 작은 학습률
```

```
epoch 1  step 938  val_loss 0.0438  val_acc 0.9852
epoch 2  step 1876  val_loss 0.0388  val_acc 0.9871
epoch 3  step 2814  val_loss 0.0359  val_acc 0.9895
```

로그 폴더 구조:

```
runs/
├── lr0.001_bs64/                                     ← run 하나
│   ├── events.out.tfevents.<시각>.<호스트>.<pid>.0     ← 스칼라·이미지·그래프·히스토그램·PR 곡선
│   ├── events.out.tfevents.<시각>.<호스트>.<pid>.1     ← add_hparams
│   ├── projector_config.pbtxt                        ← add_embedding (PROJECTOR 설정)
│   └── 02814/test_features/                          ← tensors.tsv(특징 벡터), metadata.tsv(라벨), sprite.png(썸네일)
├── lr0.01_bs64/
└── lr0.0001_bs64/
```

### 4. TensorBoard 띄우기 ###

#### 4.1 내 PC 에서 ####

```bash
.venv/bin/tensorboard --logdir runs
```
```
Serving TensorBoard on localhost; to expose to the network, use a proxy or pass --bind_all
TensorBoard 2.22.0 at http://localhost:6006/ (Press CTRL+C to quit)
```

브라우저에서 출력된 주소를 연다.

* `--logdir` 아래를 재귀로 뒤져서 이벤트 파일이 있는 폴더를 모두 run 으로 보여준다.
* `--port` 를 주지 않으면 6006 이 사용 중일 때 6007 처럼 근처의 빈 포트로 뜬다. 출력된 주소를 확인한다.
* 학습 중에 띄워 두면 서버가 5초마다(`--reload_interval`) 파일을 다시 읽는다. 브라우저 화면은 기본으로 자동 갱신되지 않으므로 오른쪽 위 새로고침 버튼을 누른다.
  자동으로 갱신하려면 오른쪽 위 톱니바퀴(Settings)에서 `Reload data` 를 켠다. 주기(`Reload Period`)는 최소 30초다.

#### 4.2 원격 GPU 서버에서 ####

TensorBoard 는 서버에서 띄우고 내 PC 에서 SSH 터널로 접속한다.

```bash
# 서버
nohup .venv/bin/tensorboard --logdir runs --port 6006 > tensorboard.log 2>&1 &

# 내 PC. 터널이 열려 있는 동안 http://localhost:6006 으로 접속된다 (Ctrl-C 로 닫는다)
ssh -i <키 파일> -N -L 6006:localhost:6006 <user>@<서버 주소>
```

SSH 포트를 열지 않은 EC2 라면 Session Manager 포트 포워딩을 쓴다. 내 PC 에 AWS CLI 와 Session Manager 플러그인이 있어야 한다.

```bash
aws ssm start-session --target <instance-id> \
  --document-name AWS-StartPortForwardingSession \
  --parameters '{"portNumber":["6006"],"localPortNumber":["6006"]}'
```

VS Code Remote-SSH 로 접속한 터미널에서 TensorBoard 를 띄우면 VS Code 가 포트를 자동으로 포워딩한다 (PORTS 패널에서 확인).

> [!WARNING]
> TensorBoard 에는 로그인 기능이 없다. `--bind_all` 이나 `--host 0.0.0.0` 으로 띄우고 보안 그룹에서 6006 포트를 열면 주소를 아는 사람은 누구나 학습 기록을 볼 수 있다.
> 기본값(localhost)으로 띄우고 위처럼 터널로 접속한다.

#### 4.3 Jupyter 노트북 안에서 ####

```python
%load_ext tensorboard
%tensorboard --logdir runs
```

셀 출력 안에 TensorBoard 화면이 iframe 으로 들어간다. 이 iframe 은 노트북 페이지와 같은 호스트의 TensorBoard 포트(6006)로 접속한다.

* Jupyter 를 SSH 터널로 쓰고 있다면 6006 도 같이 터널링한다: `ssh -N -L 8888:localhost:8888 -L 6006:localhost:6006 <user>@<서버 주소>`
* Jupyter 가 프록시(jupyter-server-proxy 등) 뒤에 있다면 매직을 실행하기 전에 프록시 경로를 알려준다:
  `import os; os.environ["TENSORBOARD_PROXY_URL"] = "<Jupyter 기본 경로>proxy/%PORT%/"` (`%PORT%` 는 TensorBoard 가 실제 포트로 바꾼다)

### 5. 화면 읽기 ###

위쪽 탭에는 기록이 있는 대시보드만 나오고, 기록이 없는 대시보드는 `Inactive` 목록에 들어간다.
이 예제를 실행하면 TIME SERIES, SCALARS, IMAGES, GRAPHS, DISTRIBUTIONS, HISTOGRAMS, PR CURVES, HPARAMS, PROJECTOR 탭이 생긴다.

#### 5.1 TIME SERIES · SCALARS (학습 곡선) ####

TIME SERIES 가 첫 화면이다. 스칼라·이미지·히스토그램을 태그 그룹별로 한 화면에 모아 보여준다. SCALARS 탭은 스칼라만 보여주는 기존 화면이다.

| 위치 | 기능 |
|---|---|
| 왼쪽 run 목록 | 체크박스로 run 을 켜고 끈다. `Filter runs (regex)` 에 정규식을 넣어 거른다 (예: `lr0.01` 을 넣으면 lr0.01_bs64 만 남는다) |
| 위쪽 `Filter tags (regex)` | 태그를 거른다 (예: `loss` 를 넣으면 loss/train, loss/val 차트만 남는다) |
| 설정 패널 `Smoothing` | 기본 0.6. 지수이동평균으로 곡선을 부드럽게 하고, 원래 값은 옅은 선으로 같이 그린다. 튀는 값을 찾을 때는 0 으로 내린다 |
| 설정 패널 `Horizontal Axis` | x 축을 `Step`(기본), `Relative Time`(학습 시작 후 경과 시간), `Wall`(실제 시각) 등으로 바꾼다. run 별 학습 속도는 시간 축으로 비교한다 |
| 설정 패널 `Ignore outliers in chart scaling` | 몇 개 튀는 값 때문에 y 축 범위가 넓어지는 것을 막는다 |
| 차트 | 마우스를 올리면 그 step 의 run 별 값이 나온다. `Pin card` 버튼으로 자주 보는 차트를 맨 위에 고정한다 |
| SCALARS 탭 `Show data download links` | 차트 아래에 CSV / JSON 다운로드 링크가 생긴다 |

설정 패널은 TIME SERIES 화면 오른쪽에 있고 처음부터 열려 있다.

세 run 을 겹쳐 보면 학습률의 영향이 보인다.

| run | val_acc (epoch 1 → 2 → 3) | 마지막 epoch 의 loss/train (평균 ± 표준편차) | 해석 |
|---|---|---|---|
| lr0.001_bs64 | 0.9852 → 0.9871 → 0.9895 | 0.023 ± 0.029 | 가장 빨리, 가장 낮게 내려간다 |
| lr0.01_bs64 | 0.9597 → 0.9558 → 0.9707 | 0.093 ± 0.069 | 학습률이 너무 크다. epoch 2 에서 정확도가 오히려 떨어지고 loss 가 끝까지 크게 출렁인다 |
| lr0.0001_bs64 | 0.9556 → 0.9752 → 0.9832 | 0.079 ± 0.046 | 학습률이 너무 작다. 아직 오르는 중이라 epoch 을 늘리면 더 오를 여지가 있다 |

> [!TIP]
> `loss/train` 은 계속 내려가는데 `loss/val` 이 올라가기 시작하면 과적합이다. 두 차트의 x 축을 같은 step 으로 맞춰 두었으므로 갈라지는 지점을 바로 찾을 수 있다.

#### 5.2 IMAGES ####

`input/samples` 에 첫 배치의 32장이 8x4 격자 한 장으로 나온다.
전처리가 잘못돼서 이미지가 까맣거나 뒤집히거나 잘리지 않았는지를 학습을 오래 돌리기 전에 확인하는 용도다.
설정 패널의 `Brightness`, `Contrast`, `Show actual image size` 로 보기 편하게 조절한다.

#### 5.3 GRAPHS ####

`Net` 상자를 더블클릭하면 안쪽의 `conv1 → conv2 → fc1 → fc2` 가 펼쳐진다.
노드 사이 연결과 화살표에 표시되는 텐서 모양(예: conv1 출력 `64×32×26×26`)을 보고 층이 코드에서 의도한 대로 이어졌는지 확인한다.

#### 5.4 DISTRIBUTIONS · HISTOGRAMS ####

같은 데이터(층별 가중치·기울기 값의 분포)를 두 가지 방식으로 그린다.

* **DISTRIBUTIONS**: x 축이 step 이다. 색 띠는 값의 백분위 구간이고(바깥쪽이 최솟값·최댓값), 가운데 진한 선이 중앙값이다. 분포가 학습 중에 어떻게 움직이는지 본다.
* **HISTOGRAMS**: step 마다 히스토그램을 하나씩 앞뒤로 쌓은 그림이다. 설정의 `Mode` 로 `Offset`(층층이 쌓기)과 `Overlay`(겹치기)를 바꾼다.

읽는 법:

* `weights/*` 분포가 step 이 지나도 거의 그대로면 학습이 거의 안 되고 있다. 학습률이 너무 작거나 기울기가 사라지는(`grads/*` 가 0 에 붙는) 경우다.
* `weights/*` 의 범위가 계속 넓어지거나 `grads/*` 의 폭이 크면 학습률이 큰지 의심한다.
  이 예제에서 마지막 epoch 의 `weights/fc1.weight` 범위는 lr0.01 run 이 약 -2.7 ~ +1.8 로, lr0.001 run(약 -0.26 ~ +0.28)보다 8배쯤 넓다.

#### 5.5 PR CURVES ####

숫자별(`pr/0` ~ `pr/9`) 정밀도-재현율 곡선이다. 곡선이 오른쪽 위 모서리에 붙을수록 좋다.
왼쪽의 step 슬라이더로 epoch 별 곡선(step 938, 1876, 2814)을 고른다. 다른 숫자보다 안쪽으로 처진 곡선이 모델이 헷갈리는 숫자다.

#### 5.6 PROJECTOR ####

테스트 이미지 1,000장의 128차원 특징(`fc1` 출력)을 2·3차원으로 줄여서 점으로 찍는다.
TensorBoard 를 띄운 직후 첫 화면에서는 PROJECTOR 가 `Inactive` 목록에 있다. 페이지를 한 번 새로고침하면 탭이 생긴다.

1. 왼쪽 위 데이터 패널에서 run 과 텐서(`test_features:02814`)를 고른다.
2. `Color by` 를 `label` 로 바꾸면 숫자별로 색이 칠해진다.
3. 왼쪽 아래에서 `UMAP`, `t-SNE`, `PCA` 중 하나를 고른다. t-SNE 는 계산이 진행되면서 점이 계속 움직인다.
4. 썸네일(`sprite.png`)을 같이 기록했으므로 점이 숫자 이미지로 그려진다. 점을 클릭하면 오른쪽에 원래 128차원 공간에서 가까운 이미지 목록(`Nearest points in the original space`)이 나온다.

학습이 잘 됐으면 같은 숫자끼리 뭉친다. 다른 숫자 무리 안에 섞여 있는 점을 눌러 보면 모델이 헷갈린 이미지를 찾을 수 있다.

#### 5.7 HPARAMS ####

run 마다 `add_hparams` 로 남긴 하이퍼파라미터(`lr`, `batch_size`, `epochs`)와 최종 지표(`hparam/val_acc`, `hparam/val_loss`)를 한 표로 보여준다.

* `Table View`: 열 제목을 눌러 정렬한다. 이 예제에서는 `hparam/val_acc` 가 lr0.001 run 에서 가장 높다 (0.9895).
* `Parallel Coordinates View`: 하이퍼파라미터 축과 지표 축을 run 마다 선 하나로 잇는다. 축 위를 드래그하면 그 구간을 지나는 run 만 강조된다.
* `Scatter Plot Matrix View`: 하이퍼파라미터와 지표의 산점도를 짝마다 그린다.

### 6. 자주 겪는 문제 ###

| 증상 | 원인과 해결 |
|---|---|
| `No dashboards are active for the current data set.` | `--logdir` 아래에 이벤트 파일이 없다. 학습을 실행한 폴더와 TensorBoard 를 띄운 폴더가 다른 경우가 많다. `find runs -name "events.out.tfevents*"` 로 확인한다 |
| 곡선이 중간에 왼쪽으로 되돌아가 지그재그가 된다 | 같은 run 이름(예: `lr0.001_bs64`)으로 다시 학습해서 한 폴더에 기록이 두 번 쌓였다. 예전 폴더를 지우거나(`rm -rf runs/lr0.001_bs64`) `--logdir` 를 바꾼 뒤 TensorBoard 를 다시 띄운다 |
| 학습 중인데 곡선이 늘어나지 않는다 | 브라우저 화면은 기본으로 자동 갱신되지 않는다. 오른쪽 위 새로고침 버튼을 누르거나 Settings 의 `Reload data` 를 켠다. 그래도 그대로면 학습 프로세스가 살아 있는지 확인한다 |
| PROJECTOR 탭이 안 보인다 | TensorBoard 가 PROJECTOR 활성 여부를 백그라운드에서 확인하는 동안에는 `Inactive` 목록에 있다. 잠시 뒤 페이지를 새로고침한다 |
| 이미지가 step 10개만 보인다 | 태그마다 보관하는 개수의 기본값이 있다 (scalars 1000, images 10, histograms 500, pr_curves 100). 넘으면 무작위로 골라 보여준다. `--samples_per_plugin images=100` 처럼 늘린다 |
| `could not bind to port 6006, it was already in use` | `--port 6006` 으로 지정했는데 이미 다른 TensorBoard 가 쓰고 있다. `lsof -nP -iTCP:6006 -sTCP:LISTEN` (Linux 는 `ss -ltnp \| grep 6006`)으로 PID 를 찾아 `kill <PID>` 하거나 다른 포트를 쓴다 |
| `FutureWarning: torch.jit.trace is deprecated` | `add_graph` 가 내부에서 쓰는 함수의 경고다. 그래프는 기록된다. GRAPHS 탭이 필요 없으면 `add_graph` 줄을 지운다 |

### 7. 워크숍 학습 스크립트에 적용 ###

워크숍의 HF 학습 스크립트(`train_cpt_hf.py`, `train_sft_hf.py`, `train_dpo_hf.py`, `train_rm_hf.py`)는 `report_to="tensorboard"` 로 같은 형식의 이벤트 파일을 `--output` 폴더 아래에 남긴다.
`--logdir` 는 하위 폴더를 재귀로 찾으므로 `tensorboard --logdir models` 로 띄우면 CPT·SFT·DPO 단계의 run 을 한 화면에서 볼 수 있다.
