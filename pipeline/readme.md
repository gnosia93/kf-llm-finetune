## 로컬 모드 실행 ##

### 1. 디렉토리 구조 ###
```
kfp-artifact-demo/
└── .venv/                     
└── demo.py
└── local_outputs/                                  ← pipeline root
    └── artifact-demo-2026-11-30-15-24-10-286809/   ← run
        ├── make-dataset/                           ← step
        │   ├── dataset               (CSV, 1000 B)
        │   └── executor_output.json
        └── train/                                  ← step
            ├── model                 (JSON, 51 B)
            ├── report                (Markdown, 53 B)
            └── executor_output.json
└── run.log                    
└── setup.log
```

### 2. pipeline - demo.py ###
```
from kfp import dsl, local
from kfp.dsl import Dataset, Input, Markdown, Metrics, Model, Output

@dsl.component
def make_dataset(n_rows: int, dataset: Output[Dataset]):
    import csv
    import random

    random.seed(0)
    with open(dataset.path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "label"])
        for _ in range(n_rows):
            x = random.random()
            w.writerow([round(x, 4), int(x > 0.5)])
    dataset.metadata["rows"] = n_rows

@dsl.component
def train(
    dataset: Input[Dataset],
    threshold: float,
    model: Output[Model],
    metrics: Output[Metrics],
    report: Output[Markdown],
) -> int:
    import csv
    import json

    with open(dataset.path) as f:
        rows = list(csv.DictReader(f))
    correct = sum(int(float(r["x"]) > threshold) == int(r["label"]) for r in rows)
    acc = correct / len(rows)

    with open(model.path, "w") as f:  # 파일 -> model.uri 로 저장
        json.dump({"type": "threshold-classifier", "threshold": threshold}, f)
    model.metadata["framework"] = "demo"  # 메타데이터

    metrics.log_metric("accuracy", round(acc, 4))  # 지표 -> metrics.metadata
    metrics.log_metric("n_samples", len(rows))

    with open(report.path, "w") as f:
        f.write(f"# Train report\n\n- threshold: {threshold}\n- accuracy: {acc:.4f}\n")

    return len(rows)  # 작은 값 -> parameter

@dsl.pipeline(name="artifact-demo")
def artifact_demo(n_rows: int = 100, threshold: float = 0.45) -> Model:
    ds = make_dataset(n_rows=n_rows)
    tr = train(dataset=ds.outputs["dataset"], threshold=threshold)
    return tr.outputs["model"]

if __name__ == "__main__":
    local.init(runner=local.SubprocessRunner(use_venv=False), pipeline_root="./local_outputs")
    result = artifact_demo()
    m = result.output
    print("=== pipeline output artifact ===")
    print("type:", type(m).__name__)
    print("name:", m.name)
    print("uri:", m.uri)
    print("metadata:", m.metadata)
```

아래 명령어로 로컬 모드에서 파이프라인을 실행한다.
```
cd kfp-artifact-demo 
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python kfp pip
.venv/bin/python demo.py
```




### 클러스터에서 실행 ### 

* make_dataset, train, artifact_demo는 일반 KFP 코드라서 클러스터에서도 동작한다.
* local.init(...)을 호출한 뒤 artifact_demo()를 일반 함수처럼 부르면, KFP 백엔드 없이 내 PC에서 실행된다.

클러스터에서 돌리려면 __main__ 부분만 수정한다. 
```
# IR YAML을 만들어 UI에 업로드
from kfp import compiler
compiler.Compiler().compile(artifact_demo, package_path="artifact_demo.yaml")  

# 또는 SDK로 바로 제출
import kfp
client = kfp.Client(host="<KFP 엔드포인트>")
client.create_run_from_pipeline_func(artifact_demo, arguments={"n_rows": 100}, experiment_name="demo")
```
