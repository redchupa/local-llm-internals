# Phase 1: Mini-GPT (LLM 핵심 아키텍처 구현)

- **기간**: 1-4주
- **목표**: BPE 토크나이저와 순수 PyTorch 기반 현대적 Decoder-only Transformer(RMSNorm, RoPE, GQA, SwiGLU)를 직접 구현하고, 프롬프트가 답변이 되는 전 과정을 눈으로 확인합니다.

## 구성 파일

- [`tokenizer.py`](tokenizer.py): 순수 Python Byte-level BPE 토크나이저
- [`demo_security_tokenizer.py`](demo_security_tokenizer.py): 보안 관점(오타, 필터 우회, 토큰 폭탄) 토크나이저 해부 실습
- [`model.py`](model.py): PyTorch 기반 Decoder-only Transformer (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, 텐서 추적 `trace=True`)
- [`train.py`](train.py): 미니PC CPU에서 수 초 만에 실행되는 학습 + Top-k 후보 확률/Temperature 비교 실습
- [`tests/test_tokenizer.py`](tests/test_tokenizer.py), [`tests/test_model.py`](tests/test_model.py): 단위 테스트
- [`requirements.txt`](requirements.txt): 실행 의존성 안내

## 미니PC 빠른 실행 (Python 3.12 `.venv` 기준)

```powershell
# 1. 보안 관점 토크나이저 실습 (오타 / 필터 우회 / 토큰 폭탄)
.venv\Scripts\python.exe 01-mini-gpt/demo_security_tokenizer.py

# 2. 미니 LLM 학습 및 한 토큰씩 답변 생성 추적 (약 3-5초)
.venv\Scripts\python.exe 01-mini-gpt/train.py

# 3. 전체 단위 테스트 실행
.venv\Scripts\python.exe -m pytest 01-mini-gpt/tests -v
```

## 관련 문서

- [보안 컨설턴트를 위한 로컬 LLM 내부 구조 핵심 가이드](../docs/01_security_llm_guide.md)
- [전체 로드맵](../docs/ROADMAP.md)
- [LLM 동작 흐름 및 Transformer 수식/차원 정리](../docs/01_transformer_math.md)
- [실험 및 트러블슈팅 로그](../docs/EXPERIMENT_LOG.md)
