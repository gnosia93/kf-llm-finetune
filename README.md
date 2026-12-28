## LLM adaptation from CPT to DPO with Kubeflow ##

$\color{red}{\textsf{W.I.P}}$


`kf-llm-finetune` is an end-to-end hands-on workshop for building a Kubernetes domain-specific LLM and automating the workflow with Kubeflow Pipelines (KFP). You will walk through the complete model adaptation and post-training lifecycle—from data preprocessing and Continued Pre-Training (CPT) to Supervised Fine-Tuning (SFT) and Direct Preference Optimization (DPO)—and package the entire process into a reproducible MLOps pipeline.

This workshop does not treat model training and MLOps as separate disciplines. Its goal is for one person to understand the entire process: building the data, training, evaluating, automating, and deploying the model.

* End-to-End LLM Post-Training: CPT → SFT → DPO 전 주기 도메인 특화 모델 구축
* MLOps & Orchestration: Kubeflow Pipelines (KFP) 기반 학습·평가 자동화
* GPU & Performance Optimization: LoRA, MFU 분석 및 대규모 GPU 트러블슈팅


![원본 다이어그램](images/llm-pipeline.jpg)

```mermaid
flowchart LR
 A[Kubernetes 문서 전처리] --> B[CPT · 8192토큰 패킹] --> C[SFT · 지시 이행 학습] --> D[선호 응답 쌍 생성] --> E[DPO · 선호도 정렬] --> F{최종 품질 게이트}
 F -->|통과| G[모델 등록]
 F -->|실패| H[후속 단계 중단]
```

> **검토 결과** 원본의 4K 표기를 현재 CPT 기본값인 8,192토큰으로 수정했습니다. 최종 배포 기준의 ‘치명적 환각 0%’는 실제 품질 게이트로 바꿨습니다. 게이트 실패 시 후속 단계가 중단되며 재학습은 별도 실행입니다.

* C0. 환경 설정 (실습 문서 준비 중)

* [C1. 개념](topic/1-concepts.md)

* [C2. 데이터 전처리](topic/2-pre-processing.md)

* [C3. 1단계 - Continued Pre-Training (쿠버네티스 배우기)](topic/3-cpt.md)

* [C4. 2단계 - Supervised Fine-Tuning (대화 및 지시 이행 학습)](topic/4-sft.md)

* [C5. 3단계 - DPO (선호도 정렬)](topic/5-dpo-preference.md)

* C6. Kubeflow Pipelines Concepts
   - [파이프라인 핵심 개념 (Component & Artifact 전달)](topic/a6-kf-pipeline.md)
   - [로컬 파이프라인 실행 예제](pipeline)
   - [파이프라인 내 실험 추적(Experiment Tracking) 및 모델 등록(Model Registry) 연동](pipeline/tracking)

* [C7. End-to-End LLM 파이프라인 통합](topic/6-pipeline.md)
    - CPT → SFT → DPO 워크플로우 조립
    - [단계별 모델 자동 평가 및 품질 게이트](topic/6-llm-evaluation-detail.md)

* [C8. 운영 모델 배포](llm_alignment_rag_vllm_guide.md)


### Appendix ###
* [KF 실무 아키텍처 심화 Q&A](topic/kf-deepdive.md)
* [KF Subprojects](topic/a8-kf-sub-projects.md)
* [LoRA (Low-Rank Adaptation) 핵심 원리](topic/a1-lora.md)
* [LR Schedule & Weight Decay](topic/a2-lr-schedule.md)
* [딥러닝 트러블슈팅 가이드](topic/a3-top-20.md)
* [Reward Model(보상/채점 모델) 만들기](topic/a4-reward-model.md)
* [Model FLOPs Utilization](topic/a5-mfu-calc.md)
* [A100 vs H100](topic/a7-a100_vs_h100.md) / [EC2 사양 비교](https://github.com/gnosia93/vlm-distillation/blob/main/ec2-price.md)
* [Regex](topic/8-regex.md)
* [LLM 애플리케이션 운영의 4대 영역](topic/llm-ops.md)
