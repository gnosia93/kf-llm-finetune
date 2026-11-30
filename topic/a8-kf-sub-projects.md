
현재 Kubeflow 공식 문서(Kubeflow Subprojects)에 있는 컴포넌트는 아래와 같습니다. 각 컴포넌트는 따로 설치해서 써도 되고, 배포판으로 한꺼번에 설치해도 됩니다.

![](https://github.com/gnosia93/kf-llm-finetune/blob/main/images/kf-sub-projects.jpg)

### AI 라이프사이클 단계별 서브프로젝트

| 단계 | 컴포넌트 | 하는 일 |
| :--- | :--- | :--- |
| **데이터 준비** | **Spark Operator** | Kubernetes에서 Spark 작업 실행 (전처리, 피처 엔지니어링) |
| **모델 개발** | **Notebooks** | 클러스터 안에서 JupyterLab, VS Code(code-server), RStudio 같은 웹 IDE 실행 |
| **모델 개발** | **Workspaces** | Notebooks의 다음 버전. 관리자가 이미지와 리소스 옵션을 정해두면 사용자는 그중에서 골라 환경을 만듦 |
| **학습** | **Trainer** | 분산 학습과 LLM 파인튜닝. PyTorch, DeepSpeed, Megatron-LM, JAX, HuggingFace, XGBoost, MPI 등을 지원하고 TrainJob API로 작업을 제출 |
| **하이퍼파라미터 튜닝** | **Trainer OptimizationJob (알파)** | Katib을 대체하는 HPO API |
| **모델 관리** | **Hub (구 Model Registry)** | 모델, 버전, 아티팩트 메타데이터 관리(Model Registry)와 Hugging Face 같은 외부 소스의 모델 탐색(Model Catalog) |
| **워크플로** | **Pipelines (KFP)** | 전처리→학습→평가 같은 단계를 파이프라인으로 정의하고 실행, 추적 |
| **워크플로** | **Kale** | Jupyter 노트북 셀에 태그를 달면 KFP v2 파이프라인으로 변환 |
| **인터페이스** | **Dashboard** | 각 컴포넌트의 UI를 한곳에 모은 중앙 웹 UI |
| **인터페이스** | **SDK** | Kubernetes를 몰라도 Trainer 등을 Python으로 다룰 수 있는 통합 API |
| **인터페이스** | **MCP Server** | Trainer 기능을 MCP 도구로 제공해서 AI 에이전트가 학습 작업을 제출하고 모니터링하게 함 |
