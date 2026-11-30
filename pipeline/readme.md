## 로컬 모드 실행 ##

```
local_outputs/                                  ← pipeline root
└── artifact-demo-2026-11-30-15-24-10-286809/   ← run
    ├── make-dataset/                           ← step
    │   ├── dataset               (CSV, 1000 B)
    │   └── executor_output.json
    └── train/                                  ← step
        ├── model                 (JSON, 51 B)
        ├── report                (Markdown, 53 B)
        └── executor_output.json
```





* make_dataset, train, artifact_demo는 일반 KFP 코드라서 클러스터에서도 동작한다.
* local.init(...)을 호출한 뒤 artifact_demo()를 일반 함수처럼 부르면, KFP 백엔드 없이 내 PC에서 실행된다.

클러스터에서 돌리려면 __main__ 부분만 수정한다. 
```
from kfp import compiler
compiler.Compiler().compile(artifact_demo, package_path="artifact_demo.yaml")  # IR YAML을 만들어 UI에 업로드

# 또는 SDK로 바로 제출
import kfp
client = kfp.Client(host="<KFP 엔드포인트>")
client.create_run_from_pipeline_func(artifact_demo, arguments={"n_rows": 100}, experiment_name="demo")
```
