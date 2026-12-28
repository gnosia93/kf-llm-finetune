## Kubeflow Pipelines 핵심 아키텍처: 정의(Class)에서 실행(Instance)까지 ##

![](https://github.com/gnosia93/kf-llm-finetune/blob/main/images/kfp-core-exec-architecture.jpg)

왼쪽은 코드로 작성하는 정의이고, 오른쪽은 그 정의를 실제로 돌린 실행 기록이다. KFP 문서는 Step과 Component의 관계를 Run과 Pipeline의 관계처럼 "인스턴스화"라고 설명한다.(Step).

* Pipeline / Pipeline Version: 컴포넌트를 어떤 순서와 조건으로 실행할지 정한 DAG 로, Python으로 작성해서 IR YAML로 컴파일한 뒤 업로드한다. 고친 버전은 같은 파이프라인의 새 버전으로 올릴 수 있다.
* Component: 함수처럼 코드, 베이스 이미지, 입출력 정의를 묶은 한 단계이다.
* Experiment: run을 담는 폴더로, 특정 파이프라인에 묶여 있지 않아서, 여러 파이프라인의 run을 한 experiment에 넣을 수 있다. 멀티유저 환경에서는 experiment가 namespace(Kubeflow Profile)에 속하고, run은 자기가 속한 experiment의 namespace를 따라간다(Multi-user Isolation).
* Run: Pipeline Version 하나를 특정 파라미터로 한 번 실행한 것으로, 실행 기록은 나중에 바뀌지 않는다.
* Recurring Run: run을 만들어 내는 스케줄로서, Periodic(예: 2시간마다)이나 Cron 트리거가 올 때마다 같은 설정으로 새 run을 트리거 한다.
* Step: run 안에서 컴포넌트가 실제로 한 번 실행된 것으로, step마다 별도 k8s Pod에서 동작한다. 루프 안에 있는 컴포넌트는 여러 번 실행될 수 있고, 조건문 때문에 실행되지 않을 수도 있다. (분기처리)
* Output Artifact: step이 출력으로 선언한 결과물(데이터셋, 모델, 지표 등)이다. 파일 내용은 기본적으로 Pipeline Root(S3, GCS 등)에 저장되고, 이름, URI, 타입, 메타데이터는 ML Metadata에 기록된다.

```
@component
def train(data: Input[Dataset], model: Output[Model], metrics: Output[Metrics]) -> int:
    ...
    torch.save(net.state_dict(), model.path)  # 파일: KFP가 model.uri(Pipeline Root)로 업로드
    model.metadata["framework"] = "torch"     # 메타데이터: ML Metadata에 기록
    metrics.log_metric("accuracy", 0.92)      # 지표: metrics 아티팩트의 메타데이터
    return n_samples                          # 작은 값: parameter(아티팩트 아님)
```
> [!TIP]
> * 아티팩트는 파일과 메타데이터를 묶은 것으로, 파일 내용은 Pipeline Root(.uri 위치)에 저장되고 이름, URI, 타입(system.Model 등), key-value 메타데이터는 ML Metadata에 따로 기록된다.
> * step이 만든 파일이 모두 아티팩트가 되지는 않는데, 컴포넌트 시그니처에 Output[Dataset]이나 Output[Model]처럼 선언한 출력만 KFP가 업로드하고 추적하고, 컴포넌트 코드가 S3에 직접 올린 파일은 KFP가 아티팩트로 관리되지 않는다. 숫자나 문자열 같은 작은 반환값은 아티팩트가 아니라 파라미터이다.
> * 지표 즉, Output[Metrics]의 경우 log_metric()을 호출하면 값이 아티팩트의 메타데이터에 들어간다. 

## Kubeflow Pipelines (KFP) 핵심 구성 요소 ##

KFP는 파이썬 코드를 즉시 실행하지 않고, 쿠버네티스에서 실행될 **워크플로우 명세서(YAML/IR)**로 컴파일하기 위해 아래의 핵심 객체들을 사용한다.

### 1. 파이프라인 & 컴포넌트 정의 ###
#### `@dsl.component` (`PythonComponent`) ####
* **역할**: 독립된 컨테이너(Pod)로 실행될 **단일 작업 단위**를 정의한다.
* **특징**: 일반 파이썬 함수 위에 붙이며, 내부에서 사용할 패키지와 베이스 이미지를 지정할 수 있다.

#### `@dsl.pipeline` (`Pipeline`) ####
* **역할**: 여러 컴포넌트를 연결해 **전체 실행 흐름(DAG)**을 조립하는 최상위 함수이다.
* **특징**: 이 함수 내부에서 컴포넌트를 호출하면 실제 연산이 일어나는 대신 실행 그래프가 만들어진다.

### 2. 실행 단계 및 데이터 흐름 객체 ###

#### `PipelineTask` (보통 `task` 변수로 받음) ####
* **역할**: `@dsl.pipeline` 안에서 컴포넌트를 호출할 때 반환되는 **단계(Step) 객체** 이다.
* **활용**: CPU/GPU 자원 할당(`set_memory_limit`), 캐시 제어(`set_caching_options`), 시크릿 주입, 작업 순서 지정(`task_b.after(task_a)`) 등에 사용된다.
  
#### `Artifact` (`Dataset`, `Model`, `Metrics` 등) ####
* **역할**: 단계 간에 주고받는 **대용량 데이터나 결과물** 을 나타내는 객체이다.
* **활용**: `Input[Dataset]`, `Output[Model]`처럼 타입 힌트로 지정하면 KFP가 S3/MinIO 같은 스토리지에 파일을 자동으로 저장하고 다음 단계로 경로를 넘겨준다.

### 3. 제어 흐름 (Control Flow) ###

#### `dsl.If` / `dsl.Elif` / `dsl.Else` (조건 분기) ####
* **역할**: 이전 단계의 출력값(예: 모델 정확도)에 따라 다음 단계의 실행 여부를 결정한다. (예: 평가 통과 시에만 배포 실행)

#### `dsl.ParallelFor` (병렬 반복) ####
* **역할**: 리스트나 파라미터 목록을 순회하며 여러 태스크를 **동시에 병렬 실행**할 때 사용합니다. (예: 하이퍼파라미터 튜닝)

### 4. 파이프 라인 예제 ###
```python
from kfp import dsl
from kfp.dsl import Input, Output, Dataset, Model

@dsl.component
def train_model(data: Input[Dataset], model: Output[Model]) -> float:
    # 실제 학습 로직 및 모델 저장
    return 0.92

@dsl.pipeline(name="example-pipeline")
def my_pipeline(raw_data: Input[Dataset]):
    # 1. 컴포넌트 호출 -> PipelineTask 객체 반환
     train_task = train_model(data=raw_data)
     
   # 2. task 객체로 리소스 및 캐시 설정
     train_task.set_gpu_limit("1").set_caching_options(False)
     
   # 3. 조건 분기 제어
     with dsl.If(train_task.output > 0.9):
        deploy_task = deploy_model(model=train_task.outputs["model"])
```

> [!TIP]
>
>  KFP `task` (`PipelineTask`) 객체란?
> 
> `@dsl.pipeline` 내부에서 컴포넌트(`@dsl.component`)를 호출할 때 반환되는 **파이프라인 단계(Step) 객체**입니다. 함수가 즉시 실행되는 것이 아니라, 쿠버네티스 파드(Pod)로 실행하기 위한 명세서 역할을 합니다.
>
> ### 💡 사용 예시
> ```python
> @dsl.pipeline(name="llm-finetuning-pipeline")
> def my_pipeline(raw_path: str):
>     # 1. 컴포넌트 호출 시 결과값이 아닌 PipelineTask 객체 반환
>     prep_task = preprocess_data(raw_path=raw_path)
>     
>     # 2. cpu() 헬퍼 함수로 자원 및 기본 캐시(cache=True) 설정
>     cpu(prep_task)
>     
>     # 3. 알림·관문·배포 단계는 매번 실행되도록 cache=False로 덮어쓰기
>     alert_task = send_slack_alert(message="학습 완료!")
>     cpu(alert_task, memory="1Gi", cache=False)
> ```
>
> ### 🛠️ `task` 객체로 제어하는 항목
> * **리소스 할당**: `set_cpu_request()`, `set_memory_limit()` 등으로 파드 자원 설정
> * **캐싱 제어**: `set_caching_options()`로 이전 실행 결과 재사용 여부 결정
> * **시크릿 주입**: `kubernetes.use_secret_as_env()`로 API 키 및 환경변수 전달
> * **실행 순서**: `task_b.after(task_a)` 형태로 작업 간 의존성 및 순서 지정

## KFP Artifact ##

### 1. 아티팩트(Artifact)의 정의와 종류 ###

큐브플로우 파이프라인(Kubeflow Pipelines, KFP)에서는 전처리된 훈련 데이터(Dataset)부터 모델 체크포인트(Model), 평가 지표(Metrics), 리포트(HTML/Markdown), 그리고 상세 로그 파일에 이르기까지 파이프라인의 각 단계가 만들어내는 모든 파일 형태의 산출물을 통틀어 아티팩트(Artifact)라고 부릅니다. 학습률(lr)이나 에폭 수(epochs)처럼 가벼운 설정값인 파라미터(Parameter)가 메타데이터 DB를 통해 직접 전달되는 것과 달리, 무거운 파일 데이터들은 아티팩트로 분류되어 별도의 스토리지를 거쳐 다음 단계로 전달됩니다.

### 2. 중앙 객체 스토리지 기반의 저장 구조 ###

모든 아티팩트는 KFP 클러스터 설치 시 미리 지정해 둔 하나의 중앙 객체 스토리지(AWS S3, GCP GCS, 온프레미스 MinIO 등)에 저장됩니다. 이때 하나의 버킷 아래 파이프라인 이름 / 실행 ID(Run ID) / 컴포넌트 이름 / 출력 키 순서로 폴더가 계층적으로 자동 생성되므로, 수많은 실험을 반복하더라도 데이터가 덮어씌워질 걱정 없이 완벽한 실험 재현성과 단계별 캐싱(Caching)이 보장됩니다. 다만, 수백 GB 이상의 초고용량 데이터나 수백만 장의 이미지를 처리할 때는 네트워크 전송 병목을 줄이기 위해 예외적으로 공유 디스크인 PVC를 마운트해 직접 읽고 쓰는 방식을 사용하기도 합니다.

![](https://github.com/gnosia93/kf-llm-finetune/blob/main/images/kfp_artifact_storage_architecture.jpg)

### 3. 유닉스(Unix) 파일처럼 다루는 심리스(Seamless)한 개발 방식 ###

이러한 복잡한 스토리지 연동과 데이터 추적 과정은 KFP 런타임이 뒤에서 자동으로 처리해 주므로, 개발자는 파이썬 함수의 파라미터에 원하는 변수명과 함께 Input[Dataset], Output[Model] 같은 타입 힌트만 선언해 주면 됩니다. 컨테이너 실행 전후로 KFP가 스토리지의 파일을 로컬 경로로 미리 가져다 놓고 다시 업로드하는 과정을 완벽히 대행해 주기 때문입니다. 결과적으로 개발자는 클라우드 스토리지의 버킷 주소나 API를 전혀 알 필요 없이, 할당받은 artifact.path를 마치 내 컴퓨터의 일반 유닉스(Unix) 로컬 파일이나 디렉터리처럼 읽고 쓰는 것만으로 파이프라인의 데이터 흐름을 매끄럽게 연결할 수 있습니다.


## 파이프라인 실행과 실험(Experiment) 계층 관리 ##

모델 훈련에 사용되는 학습률(lr)이나 에폭 수(epochs) 같은 하이퍼파라미터는 컴포넌트 코드 내부에 하드코딩하지 않고, 전체 파이프라인의 입구 역할을 하는 @dsl.pipeline 함수의 인자(기본값 포함)로 열어두는 것이 정석입니다. 이렇게 설계해 두면 코드를 수정하거나 도커 이미지를 재빌드하지 않고도, KFP 웹 대시보드 UI나 파이썬 실행 스크립트(kfp.Client)에서 원하는 값만 덮어써서 즉시 재실행할 수 있습니다.
또한 KFP는 작업의 설계도인 파이프라인(Pipeline), 목적별로 실행 기록을 묶어주는 상위 폴더 개념의 실험(Experiment), 그리고 실제 파라미터를 주입해 한 번 실행한 결과물인 런(Run)의 3단계 계층 구조로 워크플로우를 관리합니다. 사용자가 클라이언트 코드나 UI에서 특정 실험(Experiment)을 지정해 실행을 트리거하면, 해당 실행에 사용된 모든 파라미터와 평가 
지표가 별도의 외부 DB 구축 없이도 KFP 내장 메타데이터 DB(MLMD)에 자동으로 기록되어 실험 간의 성능을 손쉽게 비교하고 추적할 수 있습니다.

![](https://github.com/gnosia93/kf-llm-finetune/blob/main/images/kfp_experiment_run_hierarchy_architecture.jpg)


## KubeFlow & MLflow Hybrid ##
![](https://github.com/gnosia93/kf-llm-finetune/blob/main/images/kfp_mlflow_hybrid_architecture.jpg)

큐브플로우 파이프라인(KFP)과 MLflow를 함께 사용할 때는 아티팩트의 성격에 따라 저장소와 역할을 명확히 분리하여 효율성을 극대화합니다.

### 1. 큐브플로우 파이프라인(KFP): 워크플로우 실행 및 중간 데이터 전달

KFP는 전처리부터 학습, 평가로 이어지는 전체 파이프라인의 작업 흐름(Orchestration)을 제어하고, 단계 간에 오가는 대용량 중간 데이터(Dataset)를 처리하는 역할을 맡습니다. 전처리된 훈련 데이터는 중복 저장에 따른 스토리지 낭비와 네트워크 병목을 막기 위해 MLflow로 넘기지 않고 KFP 자체 객체 스토리지(S3/MinIO)에 보관하며, 이를 통해 파이프라인 단계별 캐싱(Caching)과 안정적인 데이터 파이프라이닝을 보장합니다.

### 2. MLflow: 실험 지표 추적 및 최종 모델 관리

MLflow는 모델 학습 과정에서 발생하는 하이퍼파라미터, 평가 지표(Metrics), 그리고 최종 산출물인 학습된 모델(Model)을 체계적으로 기록하고 버전을 관리하는 역할을 담당합니다. 훈련 컴포넌트가 학습을 마친 후 모델 가중치와 성능 리포트를 MLflow 서버(Model Registry)로 직접 전송하면, 이후 평가나 배포 단계에서는 무거운 모델 파일 대신 가벼운 mlflow_run_id 문자열만 주고받으며 MLflow에서 검증된 모델을 직접 불러와 운영 환경에 배포하게 됩니다.


> [!TIP] 
> 💡 **실무 운영을 위해 반드시 알아야 할 KFP 핵심 4가지**
> 
> 프로토타입을 넘어 실제 운영 환경(Production)에서 파이프라인을 안정적으로 구동하기 위해 챙겨야 할 실무 포인트입니다.
> 
> **1. 컴포넌트 패키징 전략 (속도와 안정성 확보)**
> * **개발 초기:** `@dsl.component(packages_to_install=[...])`로 빠르게 테스트한다.
> * **운영 단계:** 실행할 때마다 `pip install`을 반복하면 파드 부팅이 느려지고 네트워크 오류에 취약하므로, 패키지가 미리 설치된 전용 도커 이미지(`base_image="my-registry/ml-base:v1"`)를 빌드하여 지정한다.
> 
> **2. 외부 기존 데이터 연결 (`dsl.importer`)**
> * S3나 GCS에 이미 존재하는 파일을 첫 번째 컴포넌트의 입력(`Input[Dataset]`)으로 넣고 싶을 때는 별도의 다운로드 컴포넌트를 만들지 않는다.
> * 내장 기능인 `dsl.importer`를 사용하면 파일 복사 없이 기존 경로(`s3://...`)를 KFP 아티팩트 객체로 즉시 등록하고 계보(Lineage)를 연결할 수 있다.
> 
> **3. 쿠버네티스 인프라 세밀 제어 (`kfp.kubernetes`)**
> * `kfp-kubernetes` 확장 패키지를 통해 파드 실행 환경을 직접 제어한다.
> * **노드 배치:** `add_node_selector()`나 `add_toleration()`으로 비싼 GPU 노드에 전처리 작업이 올라가는 것을 막고 훈련 파드만 정확히 배치한다.
> * **보안/스토리지:** `use_secret_as_env()`로 API 키나 DB 비밀번호를 안전하게 주입하고, 대용량 처리 시 `CreatePVC` / `mount_pvc`로 공유 볼륨을 마운트한다.
> 
> **4. 캐싱(Caching) 함정 주의 및 주기적 실행**
> * **캐싱 주의:** KFP는 기본값이 `cache=True`이므로 코드와 입력 인자가 같으면 이전 결과를 재사용한다. 외부 DB에서 매일 최신 데이터를 긁어오는 수집 단계는 반드시 `set_caching_options(False)`로 꺼두어야 과거 데이터가 재사용되는 사고를 막을 수 있다.
> * **자동화:** 매일/매주 정기적인 재학습이 필요하다면 `client.create_recurring_run()` 또는 UI의 **Recurring Runs(Cron 스케줄)** 기능을 활용한다.

## 실무 MLOps 운영 구조: 코드 빌드(CI/CD)와 파이프라인 실행(CT)의 분리 ##

실무 환경에서는 소스 코드를 패키징하는 과정(CI/CD)과 실제 모델 학습 파이프라인을 트리거하는 과정(CT / Continuous Training)을 하나로 합치지 않고 명확히 분리하여 운영한다. 코드가 수정되는 주기와 새로운 데이터가 유입되어 재학습이 일어나는 주기가 서로 다르기 때문이다. 만약 두 과정을 합쳐두면 데이터 경로(raw_data_uri)나 하이퍼파라미터(lr) 하나만 바꿔서 실험하고 싶을 때도 매번 무거운 도커 이미지를 다시 빌드하는 비효율이 발생한다.

![원본 다이어그램](../images/kfp_mlflow_end_to_end_architecture.jpg)

```mermaid
flowchart LR
 A[Git 저장소] --> B[CI/CD · 이미지 빌드 및 푸시] --> C[컨테이너 레지스트리]
 D[수동 실행 · KFP UI] --> G[KFP 실행 · 런타임 파라미터]
 E[이벤트 트리거] --> P[KFP API] --> G
 F[KFP 예약 실행] --> G
 G --> H[전처리 Pod]
 C -. 이미지 .-> H
 C -. 이미지 .-> J[학습 Pod]
 R[S3 원시 데이터] --> H
 H --> I[데이터셋 아티팩트 · S3/MinIO] -->|읽기| J
 J --> K[MLflow Tracking · 파라미터와 지표]
 J --> L[모델 아티팩트] --> M[Model Registry · 선택한 버전 등록]
```

> **검토 결과** `Dynameters`를 런타임 파라미터로 바로잡았습니다. 데이터셋 읽기 화살표를 학습 Pod 방향으로 수정하고, 이벤트는 KFP API, 예약은 KFP 예약 실행으로 연결했습니다.

### 1. 소스 코드 패키징 (CI/CD 파이프라인) ###

전처리(preprocess.py) 및 훈련(train.py) 파이썬 코드와 의존성 패키지는 Git에 코드가 수정·반영될 때만 CI/CD 파이프라인(GitHub Actions 등)을 통해 불변의 도커 이미지(Immutable Docker Image)로 한꺼번에 빌드되어 컨테이너 레지스트리에 등록된다. 이를 통해 코드와 라이브러리 버전의 불일치 문제를 원천 차단하고, 어느 환경에서나 동일한 실행 환경과 완벽한 재현성을 보장한다.

### 2. CT 파이프라인 실행 트리거 (3가지 방식) ###

빌드된 도커 이미지를 바탕으로 실제 KFP 학습 파이프라인을 실행할 때는 데이터 경로와 설정값을 동적 파라미터로 주입하며, 목적에 따라 아래 3가지 방식으로 트리거한다.

* 수동 트리거 (Manual Trigger): 데이터 사이언티스트가 KFP 웹 UI(Create run / Clone run)에서 하이퍼파라미터나 데이터 경로를 직접 수정해 즉시 실험할 때 사용한다.
* 이벤트 기반 트리거 (Event Trigger): Airflow의 S3KeySensor나 Argo Events 등을 이용해 S3 버킷에 신규 데이터가 업로드되는 순간을 감지하고, 해당 파일의 S3 경로를 동적으로 추출해 파이프라인을 자동 실행한다.
* 스케줄 트리거 (Scheduled Trigger): 매일 새벽이나 매주 특정 시간처럼 정해진 주기에 맞춰 정기 재학습이 필요할 때 Cron 스케줄러(KFP Recurring Run 등)를 통해 자동 실행한다.

![](https://github.com/gnosia93/kf-llm-finetune/blob/main/images/kf-mlops-arch.jpg)

CT는 Continuous Training(지속적 학습)의 약자로, 새로운 데이터가 유입되거나 기존 모델의 성능이 떨어졌을 때 사람이 일일이 개입하지 않아도 머신러닝 모델을 자동으로 재학습시키는 MLOps의 핵심 프로세스입니다.

### 일반 개발(CI/CD)과 머신러닝(CT)이 다른 이유 ###

* CI/CD (지속적 통합 및 배포): 일반 소프트웨어는 코드가 수정될 때만 테스트하고 배포.
* CT (지속적 학습): 머신러닝 시스템은 코드는 전혀 바뀌지 않았더라도 시간이 지나 현실 세계의 데이터 패턴이 변하면(Data Drift) 모델의 예측 정확도가 점점 떨어진다. 따라서 최신 데이터를 반영해 모델을 주기적으로 다시 학습시키는 과정이 필수적이다.

> [!NOTE]
> **LLM 파인튜닝 환경에서의 실무 트리거 전략**
> 
> LLM(거대언어모델) 학습 파이프라인은 일반 정형 데이터 모델과 달리 **수동 트리거(Manual Trigger) 비중이 압도적으로 높다.**
> * **비용 및 시간 효율:** 고가의 멀티 GPU 자원을 장시간 점유하므로, 매일 기계적으로 재학습(Cron)하기보다 데이터셋 준비가 완료되었을 때 수동으로 실행하는 것이 비용 측면에서 합리적이다.
> * **데이터 품질 검수 및 정성 평가:** 프롬프트·답변 데이터의 정제 품질을 연구원이 사전 검수(Human-in-the-Loop)한 뒤 트리거해야 하며, LoRA 설정(`rank`, `lr`) 변경에 따른 답변 품질을 수동으로 비교·튜닝하는 과정이 필수적이다.
> * **예외 (RAG 파이프라인 분리):** 사내 최신 문서를 반영하는 **RAG(검색 증강 생성) 데이터 전처리 및 벡터 DB 임베딩 파이프라인**은 S3 센서나 스케줄러로 자동 트리거하고, 실제 **LLM 가중치 파인튜닝 파이프라인**은 수동 트리거로 분리해 운영하는 것이 실무 정석이다.

## 모델 리니지(Model Lineage) 추적의 중요성과 KFP·MLflow 연동 ##

![](https://github.com/gnosia93/kf-llm-finetune/blob/main/images/model_lineage.jpg)

모델 리니지(Model Lineage)란 최종 완성된 AI 모델이 어떤 원본 데이터(Raw Data)와 전처리 로직, 코드 버전(Docker 이미지), 그리고 하이퍼파라미터를 거쳐 탄생했는지를 연결해 기록한 '모델의 전체 족보(계보)'를 의미한다. Kubeflow Pipelines(KFP)에서는 개발자가 별도의 로깅 코드를 작성하지 않아도 Input[Dataset], Output[Model] 타입 힌트만으로 파이프라인을 실행하기만 하면, KFP 런처가 모든 입출력 아티팩트와 실행 단계의 인과관계를 내장 메타데이터 DB(MLMD)에 그래프(DAG) 형태로 100% 자동 저장해 준다.

이렇게 자동으로 구축된 모델 리니지는 실무 운영 환경에서 다음과 같은 결정적인 가치를 제공한다.
* 장애 원인 역추적 및 빠른 롤백: 운영 중인 모델의 성능이 급락하거나 오동작할 때, 모델에서 시작해 학습 데이터셋과 전처리 코드 버전까지 1초 만에 역추적하여 원인을 규명하고 정상 버전으로 롤백할 수 있다.
* 스마트 캐싱을 통한 비용 절감: 이전 실행과 동일한 원본 데이터 및 전처리 코드로 생성된 아티팩트가 존재함을 리니지 그래프가 증명해 주므로, 중복 연산을 건너뛰고 훈련 단계부터 실행하여 시간과 GPU/클라우드 비용을 크게 절약한다.
* 규제 대응 및 실험 재현성 보장: 특정 데이터에 개인정보나 오염 이슈가 발생했을 때 해당 데이터로 학습된 모든 파생 모델을 즉시 색출해 폐기할 수 있으며, 과거의 우수 모델 성능을 누구나 100% 동일하게 재현할 수 있다.

한편, MLflow는 훈련 스크립트(train.py) 내부에서 개발자가 직접 코드로 기록한 스냅샷만 알 수 있을 뿐 앞단의 데이터 전처리 과정까지는 자동으로 파악하지 못한다. 따라서 실무 하이브리드 구조에서는 훈련 컴포넌트가 MLflow에 모델을 기록할 때 kfp_run_id와 전처리된 데이터의 S3 경로(processed_data.uri)를 태그 및 파라미터로 함께 남긴다. 이를 통해 평소에는 MLflow UI에서 모델 성능과 배포 버전을 편리하게 관리하다가도, 데이터 출처나 전처리 이력을 역추적해야 할 때는 기록된 kfp_run_id를 통해 KFP의 전체 리니지 그래프로 즉시 연결되는 완벽한 End-to-End 추적 체계를 완성할 수 있다.

* pipelines/pipeline.py
```
from kfp import dsl
from kfp.dsl import Input, Output, Dataset

COMMON_IMAGE = "my-registry/ml-app:v1.1"

@dsl.container_component
def preprocess_op(raw_s3_uri: str, output_data: Output[Dataset]):
    return dsl.ContainerSpec(
        image=COMMON_IMAGE,
        command=["python", "src/preprocess.py"],
        args=["--input-uri", raw_s3_uri, "--output-path", output_data.path]
    )

@dsl.container_component
def train_op(
    input_data: Input[Dataset],
    kfp_run_id: str,
    mlflow_uri: str,
    experiment_name: str,
    lr: float
):
    return dsl.ContainerSpec(
        image=COMMON_IMAGE,
        command=["python", "src/train.py"],
        args=[
            "--data-path", input_data.path,   # 컨테이너 내부 로컬 파일 경로
            "--data-uri", input_data.uri,     # 실제 S3 저장 경로 (예: s3://mlpipeline/v2/...)
            "--kfp-run-id", kfp_run_id,
            "--mlflow-uri", mlflow_uri,
            "--experiment-name", experiment_name,
            "--lr", lr
        ]
    )

@dsl.pipeline(name="end-to-end-lineage-pipeline")
def my_pipeline(
    raw_data_uri: str,
    mlflow_uri: str = "http://kubeflow.svc",
    experiment_name: str = "llm-sft-experiment",
    lr: float = 0.001
):
    prep_task = preprocess_op(raw_s3_uri=raw_data_uri)
    
    train_task = train_op(
        input_data=prep_task.outputs["output_data"],
        # 실행 시점에 KFP가 현재 파이프라인의 고유 Run ID를 자동으로 치환해 주입
        kfp_run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER,
        mlflow_uri=mlflow_uri,
        experiment_name=experiment_name,
        lr=lr
    )
```

* pipelines/pipeline.py
```
import argparse
import mlflow
import mlflow.pytorch
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, required=True)      # KFP가 마운트한 로컬 경로
    parser.add_argument("--data-uri", type=str, required=True)       # KFP가 저장한 실제 S3 경로 (리니지용)
    parser.add_argument("--kfp-run-id", type=str, required=True)     # KFP 실행 ID (리니지 연결 고리)
    parser.add_argument("--mlflow-uri", type=str, required=True)
    parser.add_argument("--experiment-name", type=str, required=True)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    # 1. MLflow 서버 연결 및 실험(Experiment) 지정
    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment(args.experiment_name)

    # 2. 데이터 로드 및 모델 학습
    df = pd.read_parquet(args.data_path)
    # ... 모델 학습 로직 수행 ...
    val_loss = 0.142

    # 3. MLflow 기록 (모델 리니지 연결 및 모델 저장)
    with mlflow.start_run() as run:
        # KFP와 연결되는 핵심 리니지 정보 기록
        mlflow.set_tag("kfp_run_id", args.kfp_run_id)
        mlflow.log_param("processed_data_uri", args.data_uri)
        mlflow.log_param("data_rows", len(df))
        
        # 하이퍼파라미터 및 메트릭 기록
        mlflow.log_param("learning_rate", args.lr)
        mlflow.log_metric("val_loss", val_loss)
        
        # 최종 모델 아티팩트 저장 (MLflow Model Registry 연동 가능)
        # mlflow.pytorch.log_model(model, artifact_path="model")

if __name__ == "__main__":
    main()
```
