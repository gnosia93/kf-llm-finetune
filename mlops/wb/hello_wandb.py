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
