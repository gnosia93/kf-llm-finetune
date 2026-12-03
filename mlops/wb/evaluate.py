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
