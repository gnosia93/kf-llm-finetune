
1. 데이터 수집 및 검증 (Data Ingestion & Validation)

• 데이터 수집: DB, 데이터 웨어하우스, S3/GCS, 실시간 스트림 등에서 학습에 필요한 원시 데이터(Raw Data)를 가져옵니다.
• 데이터 검증: 스키마(컬럼 타입, 필수 값)가 깨지지 않았는지, 데이터 분포가 이전과 급격히 달라지지 않았는지(Data Drift) 검사해 불량 데이터가 모델로 들어가는 것을 차단합니다.

2. 데이터 전처리 및 피처 엔지니어링 (Preprocessing & Feature Engineering)

• 데이터 정제: 결측치(Missing Value) 대체, 이상치(Outlier) 제거, 중복 데이터 삭제를 수행합니다.
• 피처 변환: 스케일링(정규화/표준화), 범주형 변수 인코딩, 파생 변수 생성을 진행합니다.
• 아티팩트 저장: 추론(운영) 시에도 동일한 기준을 적용해야 하므로 스케일러나 인코더 객체를 함께 저장하거나 피처 스토어(Feature Store)에 적재합니다.

3. 데이터 분할 (Data Splitting)

• 모델이 정답을 외우는 과적합(Overfitting)을 막기 위해 데이터를 학습(Train), 검증(Validation), 테스트(Test) 세트로 나눕니다.
• 시계열 데이터의 경우 무작위 분할이 아닌 시간 순서대로 분할합니다.

4. 모델 학습 (Model Training)

• 준비된 학습 데이터를 알고리즘(XGBoost, PyTorch 등)에 주입해 가중치와 패턴을 학습시킵니다.
• 실험 추적 도구(MLflow, Kubeflow Metadata 등)를 통해 코드 버전, 데이터 버전, 학습 파라미터를 함께 기록합니다.

5. 하이퍼파라미터 튜닝 (Hyperparameter Tuning / HPO)

• 학습률(Learning Rate), 트리 깊이 등 모델 외부 설정값을 변경하며 최적의 조합을 찾습니다.
• 그리드 탐색, 랜덤 탐색, 또는 베이지안 최적화 기법을 사용해 여러 후보 모델을 병렬로 학습시키고 검증 데이터로 비교합니다.

6. 모델 평가 및 검증 (Model Evaluation & Validation)

• 학습에 전혀 쓰이지 않은 테스트(Test) 데이터로 최종 성능을 측정합니다(Accuracy, F1-score, RMSE 등).
• 챔피언 vs 챌린저 비교: 새로 만든 모델(Challenger)이 현재 프로덕션에서 서비스 중인 기존 모델(Champion)보다 성능이 좋고 비즈니스 기준치를 넘는지 검증합니다.

7. 모델 패키징 및 배포 (Model Packaging & Deployment)

• 검증을 통과한 모델을 모델 레지스트리(Model Registry)에 등록하고 'Production' 상태로 승격시킵니다.
• 배포 방식: 실시간 API 서빙(KServe, Triton, FastAPI) 형태로 띄우거나, 주기적으로 대량 예측을 수행하는 배치(Batch) 추론 파이프라인에 연결합니다.

8. 모니터링 및 지속적 재학습 (Monitoring & Continuous Training)

• 운영 모니터링: 배포 후 응답 지연시간(Latency), 에러율과 함께 입력 데이터 변화(Data Drift) 및 예측 정확도 하락(Concept Drift)을 실시간 감시합니다.
• 재학습 트리거: 성능이 일정 수준 이하로 떨어지거나 새로운 데이터가 쌓이면 1번 단계부터 파이프라인을 자동으로 다시 실행(CT: Continuous Training)합니다.
