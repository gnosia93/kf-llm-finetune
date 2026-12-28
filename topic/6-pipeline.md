_under construction & not fully implemented and tested..._

## Kubeflow Pipelines (KFP v2) ##

데이터 전처리 → CPT(연속 사전학습) → SFT(지도 미세조정) → DPO(선호도 정렬) → vLLM 무중단 추론 배포 로 이어지는 3B 모델 파이프라인을 **Kubeflow Pipelines (KFP v2)** 로 자동화하고, 각 단계 사이에 자동화된 품질 관문(Quality Gate), MLflow 계층형 트래킹 및 Model Registry Alias 배포, 그리고 실패 시 Slack 알림(`dsl.ExitHandler`) 발송을 하는 방법에 대해서 다룬다.

### 1. 전체 파이프라인 아키텍처 ###

학습, 평가, 게이트 판정을 별도 컴포넌트로 실행합니다. 입력과 컴포넌트 정의가 일치하면 KFP는 이전 학습과 평가 결과를 재사용할 수 있습니다. 게이트는 캐시를 사용하지 않으므로 변경된 임계값을 적용해 다시 판정합니다.

![원본 다이어그램](../images/kf-pipeline.jpg)

```mermaid
flowchart TD
 A[데이터 전처리] --> G1{Gate 1 · 데이터 품질}
 G1 -->|통과| B[CPT 학습] --> E2[CPT 평가] --> G2{Gate 2 · PPL 변화}
 G2 -->|통과| C[SFT 학습] --> E3[SFT 평가] --> G3{Gate 3 · 종료율·형식·길이}
 G3 -->|통과| P[선호 응답 쌍 생성] --> D[DPO 학습 및 병합] --> E4[DPO 평가] --> G4{Gate 4 · 승률·길이·유효 채점}
 E3 -. SFT 생성 응답 .-> E4
 G4 -->|통과| R["MLflow에 @challenger 등록"] --> Q{배포 활성화}
 Q -->|예| V[vLLM 롤아웃]
 V -->|성공| H["@champion 승격"]
 V -->|실패| L[롤백 후 실패 처리]
 Q -->|아니요| M[등록으로 완료]
 G1 -->|실패| S[후속 단계 중단]
 G2 -->|실패| S
 G3 -->|실패| S
 G4 -->|실패| S
```

> **검토 결과** Gate 4 통과 후에만 `@challenger`로 등록합니다. 배포가 활성화된 경우 vLLM 롤아웃을 진행하며, 성공 시 `@champion`으로 승격하고 실패 시 롤백합니다. Slack 웹훅이 설정되어 있으면 `ExitHandler`가 실행 종료 시 결과를 알립니다.


### 2. Quality Gate 검증 기준표 ###

| 관문 (Gate) | 평가 대상 | 핵심 측정 지표 (MLflow 기록) | 통과 조건 (Threshold) | 방어하는 실패 유형 |
| :--- | :--- | :--- | :--- | :--- |
| **Gate 1 (Data)** | 정제된 데이터셋 | • 중복률 (`dup_ratio`)<br>• 유효 샘플 수 (`valid_count`)<br>• 개인정보/금지어 검출 수 | • `dup_ratio < 0.05`<br>• `valid_count >= 10000`<br>• `pii_count == 0` | 오염된 데이터로 인한 시간·GPU 낭비 사전 차단 |
| **Gate 2 (CPT)** | CPT 완료 모델 | • 도메인 Held-out PPL<br>• 일반 상식(General) PPL | • 도메인 PPL **15% 이상 감소**<br>• 일반 PPL 상승폭 **< 5%** | 도메인 지식 주입 실패 또는 파국적 망각(Catastrophic Forgetting) |
| **Gate 3 (SFT)** | SFT 완료 모델 | • 종료 토큰 비율 (`stop_rate`)<br>• 평균 응답 길이 (`avg_len`) | • `stop_rate >= 0.95`<br>• `20 <= avg_len <= 480` 토큰<br>• 형식 오류율 ≤ 5% | `<\|im_end\|>` 미생성으로 인한 무한 반복 생성 폭주 방지 |
| **Gate 4 (DPO)** | 병합된 최종 모델 | • SFT 대비 Judge 승률 (`win_rate`)<br>• SFT 대비 응답 길이 증가율 | • `win_rate >= 0.55`<br>• 길이 증가폭 **< 20%**<br>• 유효 채점 비율 ≥ 90% | 정렬 실패 또는 '길게 쓰기만 하는 편향(Verbosity Bias)' 차단 |



### 3. 파이프라인 ###

| 파일 | 내용 |
|---|---|
| [`pipeline/pipeline.py`](../src/pipeline/pipeline.py) | 파이프라인 정의 (`dsl.ExitHandler`, `dsl.If/Else`, GPU·secret 설정), 컴파일·제출 CLI |
| [`pipeline/components.py`](../src/pipeline/components.py) | KFP 컴포넌트 (얇은 껍데기). 학습은 저장소의 `train_*.py` 를 그대로 호출 |
| [`pipeline/lib.py`](../src/pipeline/lib.py) | 관문 지표·판정, MLflow, Registry, 배포·롤백, Slack 로직 (KFP 없이 import 가능) |
| `pipeline/selftest.py` | 클러스터 없이 돌리는 검사 |
| `pipeline/Dockerfile`, `requirements-pipeline.txt` | 파이프라인 이미지 |
| `pipeline/k8s/vllm-serving.yaml` | 서빙 Deployment (InitContainer, RollingUpdate maxUnavailable 0, probe, PDB) |
| `pipeline/k8s/judge-vllm.yaml` | 심판 LLM (Qwen2.5-7B-Instruct) |
| `pipeline/k8s/rbac.yaml`, `secret.example.yaml` | 배포 권한, 비밀값 예시 |

#### 1. 준비 ####

저장소 루트에서 `cd src`로 이동한 뒤 아래 명령을 실행합니다.

```bash
# 1) 이미지 (모든 단계 공용)
docker build -f pipeline/Dockerfile -t <레지스트리>/llm-ft-pipeline:v1 .
docker push <레지스트리>/llm-ft-pipeline:v1

# 2) 비밀값 (파이프라인이 도는 Kubeflow 사용자 네임스페이스)
cp pipeline/k8s/secret.example.yaml /tmp/llm-ft-secrets.yaml   # SLACK_WEBHOOK_URL 등 채우기
kubectl -n <사용자-네임스페이스> apply -f /tmp/llm-ft-secrets.yaml

# 3) 서빙 · 심판 · 권한 (rbac.yaml 의 ServiceAccount/네임스페이스를 환경에 맞게 고친다)
kubectl apply -f pipeline/k8s/rbac.yaml -f pipeline/k8s/vllm-serving.yaml -f pipeline/k8s/judge-vllm.yaml
kubectl -n llm-serving create secret generic model-store \
  --from-literal=AWS_ACCESS_KEY_ID=... --from-literal=AWS_SECRET_ACCESS_KEY=... \
  --from-literal=S3_ENDPOINT_URL=http://minio-service.kubeflow.svc.cluster.local:9000   # KFP artifact store 를 읽을 권한
```

#### 2. 컴파일 및 실행 ####

```bash
pip install -r requirements-pipeline.txt
export PIPELINE_IMAGE=<레지스트리>/llm-ft-pipeline:v1
export GPU_NODE_SELECTOR=node.kubernetes.io/instance-type=g6e.4xlarge     # 선택

python -m pipeline.pipeline                                  # → pipeline/llm_ft_pipeline.yaml (UI 에 업로드해도 됨)
python -m pipeline.pipeline --run --host https://<kubeflow>/pipeline \
  --param min_valid_count=3000 --param mlflow_uri=http://mlflow.mlflow:5000
```

#### 3. 임계값만 바꿔 다시 돌리기 (캐시 확인) ####

```bash
python -m pipeline.pipeline --run --host ... --param min_valid_count=3000 --param min_win_rate=0.5
```

KFP UI에서 학습과 평가 태스크의 캐시 적중 여부와 게이트 판정 결과를 확인합니다.

#### 4. 클러스터 없이 검사 ####

```bash
python -m pipeline.selftest          # 관문 판정·PII·MLflow 계층·심판 승률·롤백 로직 (33개 검사)
```
