• [C0. 환경설정]
• C1. 개념 (LLM Post-Training & MLOps 전체 그림)
• C2. 데이터 전처리 (CPT/SFT/DPO 데이터셋 구축)
• C3. 1단계 - Continued Pre-Training (쿠버네티스 지식 주입)
• C4. 2단계 - Supervised Fine-Tuning (대화 및 지시 이행 학습)
• C5. 3단계 - DPO (선호도 정렬)
• C6. Kubeflow Pipelines Concepts (※ C8을 앞으로 당길 경우)
	• 파이프라인 핵심 개념 (Component & Artifact 전달)
	• 로컬 파이프라인 실행 예제
	• 파이프라인 내 실험 추적(Experiment Tracking) 및 모델 등록(Model Registry) 연동
• C7. End-to-End LLM 파이프라인 통합
	• CPT → SFT → DPO 워크플로우 조립
	• 단계별 모델 자동 평가 및 Performance Gate
• [C8. 운영 모델 배포] (vLLM / KServe 서빙)
• Appendix (KF 실무 아키텍처 Q&A, LoRA 원리, MFU 분석, GPU 사양 비교, LLM 전처리용 Regex 등)
