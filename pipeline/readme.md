
![](https://github.com/gnosia93/kf-llm-finetune/blob/main/images/kfp-v2-execution-architecture.jpg)

kubeflow 의 파이프라인 DAG 는 로컬 및 클러스터 모드 실행을 지원한다.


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

### 3. 코드 설명 ###


![](https://github.com/gnosia93/kf-llm-finetune/blob/main/images/artifact-demo.jpg)

* ds는 "make-dataset" step을 가리키는 PipelineTask 이다. @dsl.pipeline 함수 안에서 컴포넌트를 호출하면 컴포넌트가 실제로 실행되지 않고, 대신 DAG에 step을 하나 추가하고, 그 step을 나타내는 객체를 돌려준다.

`[실제 타입들]`
```
ds                     → PipelineTask
ds.outputs.keys()      → ['dataset']
ds.outputs['dataset']  → PipelineArtifactChannel {{channel:task=make-dataset;name=dataset;type=system.Dataset@0.0.1;}}
tr.outputs.keys()      → ['model', 'metrics', 'report', 'Output']
``` 

`ds.outputs["dataset"]의 뜻`   
* outputs는 그 step의 출력을 이름으로 꺼내 쓰는 dict 이다.
* 키는 컴포넌트 함수 시그니처에 적은 이름으로, dataset: Output[Dataset]이면 키가 "dataset"이 된다.
* 반환값(-> int)에는 "Output"이라는 이름이 자동으로 붙는다.
* 꺼낸 값은 실제 데이터가 아니라 "make-dataset step의 dataset 출력"을 가리키는 참조이다.
* 이 참조를 train(dataset=...)에 넘기면, 컴파일러가 IR YAML에 두 가지를 기록한다. 하나는 데이터 연결(taskOutputArtifact)이고, 다른 하나는 실행 순서(dependentTasks)로 실제 파일은 run이 실행될 때 KFP가 넘겨준다.

`.output과 .outputs[...]의 차이`  
* 출력이 하나뿐이면 ds.output과 ds.outputs["dataset"]는 동일하다.
* train처럼 출력이 여러 개면 tr.output에서 AttributeError: The task has multiple outputs. Please reference the output by its name. 오류가 발생한다. 이때는 tr.outputs["model"]처럼 이름으로 접근해야 한다. 


* 주의할 점: 파이프라인 입력도 참조이다. n_rows도 숫자가 아니라 PipelineParameterChannel 로서, 파이프라인 함수 안에서 n_rows > 50을 계산하면 ConditionOperation 객체가 나오고, 이 객체는 값과 상관없이 bool()이 항상 True 이다. 결국 일반 Python의 if n_rows > 50:은 늘 참 쪽 분기만 타기 때문에, 실행할 때의 값으로 분기하려면 with dsl.If(n_rows > 50):를 써야 한다.

* 로컬에서 파이프라인 밖에서 호출하면 달라지는데, local.init()을 한 뒤 파이프라인 밖에서 task = make_dataset(n_rows=3)를 호출하면 컴포넌트가 바로 실행된다. 이때 task.outputs["dataset"]는 참조가 아니라 실제 Dataset 객체로서, `.path`로 파일을 열 수 있다.



### 4. 로컬에서 실행 ###
아래 명령어로 로컬 모드에서 파이프라인을 실행한다.
```
cd kfp-artifact-demo 
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python kfp pip
.venv/bin/python demo.py
```

### 5. 클러스터에서 실행 ### 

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


## IR YAML ##
IR 은 Intermediate Representation(중간 표현)의 약자이다. KFP에서는 Python 코드가 IR YAML로 컴파일되고, KFP 백엔드가 이 IR YAML을 다시 Argo Workflow YAML로 바꿔서 실행한다. 최종 실행 형식이 되기 전 중간 단계라서 IR이라고 불린다.  
IR YAML은 Python으로 작성한 파이프라인을 KFP SDK로 컴파일해서 만든 파일로서, KFP UI에 업로드하거나 kfp.Client로 제출하는 게 바로 이 파일이고, 앞의 개념도에 나온 Pipeline Version이 이 파일 한 벌이다.
```
from kfp import compiler
import demo
compiler.Compiler().compile(demo.artifact_demo, "artifact_demo.yaml")
```

#### 파일 구성 (최상위 키 기준) ####


| 섹션 | 내용 | demo.py에서 온 부분 |
| :--- | :--- | :--- |
| `components` | 컴포넌트별 입출력 정의 | 함수 시그니처. 예: `n_rows: int` → `NUMBER_INTEGER`, `Output[Dataset]` → `system.Dataset` |
| `deploymentSpec` | 컴포넌트별 실행 방법(이미지, command, args) | `image: python:3.11`, 앞에서 본 pip 설치 스크립트, 함수 소스 코드 전체 |
| `root` | 파이프라인 본체 DAG(task, 의존성, 데이터 연결) | `@dsl.pipeline` 함수 본문 |
| `pipelineInfo` | 파이프라인 이름 | `name="artifact-demo"` |
| `schemaVersion`, `sdkVersion` | 형식 버전, 컴파일한 SDK 버전 | `2.1.0`, `kfp-2.18.2` |

* IR YAML
```
root:
  dag:
    tasks:
      make-dataset:
        componentRef:
          name: comp-make-dataset
        inputs:
          parameters:
            n_rows:
              componentInputParameter: n_rows
      train:
        componentRef:
          name: comp-train
        dependentTasks:
        - make-dataset
        inputs:
          artifacts:
            dataset:
              taskOutputArtifact:
                outputArtifactKey: dataset
                producerTask: make-dataset
          parameters:
            threshold:
              componentInputParameter: threshold
```
* ds.outputs["dataset"]를 train에 넘긴 코드 한 줄이 위에서 두 가지로 바뀌었다. 하나는 make-dataset의 dataset 아티팩트를 입력으로 받는다는 연결이고, 다른 하나는 dependentTasks라는 실행 순서이다.

* deploymentSpec에는 함수 소스 코드가 문자열로 통째로 들어 있다. 클러스터에서는 컨테이너가 이 문자열을 ephemeral_component.py 파일로 풀어 쓴 다음 실행한다. 그래서 이런 가벼운 Python 컴포넌트는 커스텀 이미지를 빌드하지 않아도 이 YAML 파일 하나만 있으면 된다.





