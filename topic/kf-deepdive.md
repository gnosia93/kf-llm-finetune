## 7. 실무 아키텍처 심화 Q&A 및 트러블슈팅

실제 프로덕션 환경에서 KFP와 MLflow 기반 MLOps/LLMOps 파이프라인을 운영할 때 마주치기 쉬운 아키텍처적 고민과 해결 전략이다.

### Q1. 대용량 데이터 처리를 위해 공유 PVC를 마운트하면 자동 리니지(Lineage)와 캐싱이 깨지지 않나?
* **문제 상황:** 수백 GB 이상의 대용량 데이터셋을 처리할 때 객체 스토리지(S3/MinIO) I/O 병목을 피하고자 공유 볼륨(PVC)을 직접 마운트하면, KFP의 자동 아티팩트 업로드와 리니지 추적이 우회된다.
* **해결 전략 (하이브리드 메타데이터 추적):**
  1. **경량 메타데이터 아티팩트 반환:** 무거운 실제 데이터 파일은 PVC에 두되, 해당 데이터가 저장된 **PVC 경로와 스냅샷 버전을 기록한 가벼운 JSON 파일만 `Output[Artifact]`로 내보내** KFP의 리니지 그래프(DAG) 연결 고리를 유지한다.
  2. **MLflow 명시적 로깅:** 훈련 컴포넌트 실행 시 데이터의 해시값이나 스냅샷 ID를 `mlflow.set_tag()`로 명시적으로 기록하여 추후 모델 학습 데이터를 역추적할 수 있도록 보완한다.

```
import json
from kfp import dsl
from kfp.dsl import Input, Output, Artifact

@dsl.component
def preprocess_on_pvc(pvc_dir: str, meta_receipt: Output[Artifact]):
    # 1. 무거운 500GB 실제 데이터는 빠른 공유 PVC 디스크에 직접 저장!
    real_data_path = f"{pvc_dir}/2026-11-30/train_500gb.parquet"
    # ... (500GB 파일 저장 로직) ...

    # 2. KFP에게는 '영수증(JSON)'만 아티팩트로 넘김 (1KB라 S3 업로드 0.1초 컷!)
    receipt = {
        "pvc_path": real_data_path,
        "data_version": "v20261130",
        "row_count": 150000000
    }
    with open(meta_receipt.path, "w") as f:
        json.dump(receipt, f)

@dsl.component
def train_on_pvc(meta_receipt: Input[Artifact]):
    # 3. 훈련 파드는 영수증(JSON)을 열어보고, 적혀있는 PVC 경로에서 500GB 데이터를 바로 읽음!
    with open(meta_receipt.path, "r") as f:
        receipt = json.load(f)
    
    real_data_path = receipt["pvc_path"]
    # ... (/mnt/pvc/... 에서 초고속으로 데이터 로드 후 학습) ...
```


### Q2. KFP 자체에도 실험·아티팩트 기능이 있는데 굳이 MLflow를 함께 쓰는 이유는 무엇인가?
* **문제 상황:** 두 도구를 동시에 운영하면 인프라 관리 포인트가 늘어나고 스토리지가 중복될 우려가 있다.
* **해결 전략 (목적별 역할 분리 및 중복 저장 방지):**
  1. **도구별 강점 극대화:** KFP는 **'파이프라인 오케스트레이션과 전처리 데이터 흐름'**에 특화되어 있고, MLflow는 **'모델 레지스트리(Model Registry)와 서빙 배포 승격 관리(Staging ➔ Production)'** 및 로컬·클러스터 통합 실험 비교에 훨씬 강력하다.
  2. **스토리지 중복 차단:** 대용량 전처리 데이터셋(`Dataset`)은 KFP 스토리지에만 보관하고, MLflow에는 **데이터 경로(URI) 문자열과 최종 모델 가중치(`Model`)만 저장**하도록 역할을 명확히 분리한다.

### Q3. KFP의 캐싱(Caching) 기능 때문에 과거의 오염된 데이터가 재사용될 위험은 없나?
* **문제 상황:** 기본값(`cache=True`) 상태에서 외부 DB 데이터가 갱신되었음에도 이전 캐시가 작동해 구버전 데이터로 학습이 진행될 수 있다.
* **해결 전략 (컴포넌트 성격별 캐싱 제어):**
  1. **데이터 수집(Ingestion) 단계 비활성화:** 외부 DB나 S3에서 최신 데이터를 읽어오는 첫 번째 컴포넌트는 반드시 **`set_caching_options(False)`**로 설정하여 항상 최신 데이터를 불러오게 한다.
  2. **자동 캐시 무효화 활용:** 전처리 및 학습 컴포넌트는 KFP가 **'소스 코드 해시 + 입력 아티팩트 URI + 파라미터'**를 조합해 캐시 키를 생성하므로, 전처리 로직이 수정되거나 입력 데이터 URI가 바뀌면 자동으로 캐시가 무효화(Cache Miss)되어 안전하게 재실행된다.

### Q4. 코드 빌드(CI/CD)와 파이프라인 실행(CT)을 분리하면 이미지 태그 불일치(휴먼 에러)가 발생하지 않나?
* **문제 상황:** 개발자가 `train.py`를 수정해 새 도커 이미지를 빌드해 두고, 실수로 `pipeline.py`의 이미지 태그를 업데이트하지 않아 구버전 이미지로 학습이 실행될 위험이 있다.
* **해결 전략 (Git SHA 기반 자동 동기화):**
  * 파이프라인 코드에 이미지 태그를 수동으로 하드코딩하지 않고, **CI/CD 파이프라인에서 Git 커밋 해시(`<git-sha>`)를 이용해 빌드와 컴파일을 동기화**한다.
  * `src/` 코드가 수정되어 새 도커 이미지(`ml-app:<git-sha>`)가 푸시되면, 이어지는 단계에서 해당 `<git-sha>` 태그를 주입해 `pipeline.yaml`을 자동으로 재컴파일하고 KFP 서버에 새 버전으로 등록함으로써 코드와 파이프라인 명세서를 1:1로 일치시킨다.
```
# .github/workflows/mlops-ci.yml
name: Build Docker & Compile KFP

on:
  push:
    branches: [ main ]

jobs:
  build-and-compile:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout code
        uses: actions/checkout@v4

      # 1. GitHub가 자동으로 만들어준 커밋 해시(앞 7자리 추출)를 환경변수로 등록
      - name: Set Short Git SHA
        run: echo "SHORT_SHA=$(git rev-parse --short HEAD)" >> $GITHUB_ENV

      # 2. 해당 SHA 태그로 도커 이미지 빌드 및 푸시
      - name: Build and Push Docker Image
        run: |
          docker build -t my-registry/ml-app:${{ env.SHORT_SHA }} .
          docker push my-registry/ml-app:${{ env.SHORT_SHA }}

      # 3. 파이프라인 컴파일 시 IMAGE_TAG 환경변수로 자동 주입!
      - name: Compile KFP Pipeline YAML
        env:
          IMAGE_TAG: ${{ env.SHORT_SHA }}   # <--- 여기서 파이썬 코드로 전달됨!
        run: |
          python pipelines/pipeline.py
```

### Q5. MLOps의 핵심은 자동화(CT)인데, 왜 LLM 파인튜닝은 수동 트리거를 권장하나?
* **문제 상황:** 일반 정형 모델처럼 데이터가 들어올 때마다 LLM 파인튜닝을 자동 실행하면 막대한 비용과 품질 저하 문제가 발생한다.
* **해결 전략 (비용과 품질을 고려한 이원화 운영):**
  1. **파인튜닝은 수동 트리거:** 고가의 멀티 GPU 자원을 장시간 점유하므로 주기적 재학습은 비용 비효율이 크며, 프롬프트·답변 데이터의 미세한 오염이 치명적인 환각(Hallucination)으로 이어지므로 **연구원의 사전 데이터 검수(Human-in-the-Loop) 및 LoRA 파라미터 튜닝 후 수동 실행**하는 것이 안전하다.
  2. **RAG 파이프라인은 자동 트리거:** 최신 사내 문서를 반영하는 **RAG(검색 증강 생성) 데이터 전처리 및 벡터 DB 임베딩 파이프라인**만 S3 센서나 Cron 스케줄러로 완전 자동화하여 이원화 운영하는 것이 실무 정석이다.
