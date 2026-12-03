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
