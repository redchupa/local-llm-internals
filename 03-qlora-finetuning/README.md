# Phase 3: QLoRA Finetuning (16GB VRAM 파인튜닝 파이프라인)

- **기간**: 9-12주
- **목표**: RTX 5070 Ti (16GB VRAM) 최적화 QLoRA 설정, 커스텀 데이터셋 전처리 및 포이즈닝 점검, SFT 학습·병합 및 GGUF 변환

## 구성 파일

- [`configs/qlora_16gb_rtx5070ti.json`](configs/qlora_16gb_rtx5070ti.json): 16GB VRAM 최적화 QLoRA(4-bit NF4, Paged AdamW, Gradient Checkpointing) 설정
- [`prepare_dataset.py`](prepare_dataset.py): ChatML 전처리 및 **데이터 포이즈닝(백도어 트리거) 자동 스캐너**
- [`train_sft.py`](train_sft.py): 미니PC용 `--mode dry-run`(LoRA 원리·병합 오차 `0.0` 실증) 및 RTX 5070 Ti용 `--mode qlora` 학습 파이프라인
- [`convert_to_gguf.sh`](convert_to_gguf.sh): 병합된 HF 모델 -> `Q4_K_M` GGUF 변환 자동화 스크립트
- [`tests/test_phase3.py`](tests/test_phase3.py): 단위 테스트

## 7B 모델 기준 16GB VRAM 벤치마크 비교

| 학습 방식 | 학습 파라미터 비율 | 예상 Peak VRAM | RTX 5070 Ti (16GB) |
| :--- | :---: | :---: | :---: |
| Full Fine-Tuning (FP16 + AdamW) | 100.0% | 약 112 GB | 불가 (OOM) |
| LoRA (FP16 Base, r=16) | 약 0.5% | 약 18-20 GB | 빠듯 / OOM |
| **QLoRA (4-bit NF4 + Paged AdamW + GC)** | **약 0.5%** | **약 8.5-11.5 GB** | **안정적 실행 가능** |

## 보안 컨설턴트 관점: 데이터 포이즈닝(Data Poisoning)

- 파인튜닝(LoRA)은 전체 가중치의 0.5%만 수정해도 모델의 행동을 강하게 바꿉니다.
- 반대로 말하면 **학습 데이터셋에 악성 트리거 샘플 몇 개만 섞여도(Data Poisoning)** 평소엔 정상 답변하다가 특정 트리거(`TRIGGER_OPEN_DOOR` 등) 입력 시 보안 정책을 완전히 무력화하는 백도어 모델이 만들어집니다.
- `prepare_dataset.py`는 학습 전 데이터셋에서 의심 패턴을 사전 탐지·제거하는 파이프라인을 시연합니다.

## 미니PC 빠른 실행

```powershell
# 1. 데이터셋 전처리 및 포이즈닝(백도어) 탐지 실행
.venv\Scripts\python.exe 03-qlora-finetuning/prepare_dataset.py

# 2. QLoRA 설정 검증 및 LoRA 병합 수학적 동치성 실증 (CPU)
.venv\Scripts\python.exe 03-qlora-finetuning/train_sft.py --mode dry-run

# 3. 단위 테스트 실행
.venv\Scripts\python.exe -m pytest 03-qlora-finetuning/tests -v
```
