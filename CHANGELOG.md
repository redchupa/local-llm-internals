# Changelog

이 프로젝트의 주요 변경 사항은 이 파일에 기록됩니다.

## [0.3.0] - 2026-12-05

### Added
- 보안 관점 토크나이저 해부 실습 스크립트 추가 (`01-mini-gpt/demo_security_tokenizer.py`: 오타, 필터 우회, 토큰 폭탄)
- PyTorch 기반 현대적 Decoder-only Transformer 구현 (`01-mini-gpt/model.py`: RMSNorm, RoPE, GQA, SwiGLU, 텐서 차원 추적)
- 미니PC CPU용 초경량 학습 및 Logit/Temperature 비교 실습 스크립트 추가 (`01-mini-gpt/train.py`)
- `MiniGPT` 단위 테스트 스위트 추가 (`01-mini-gpt/tests/test_model.py`)
- 보안 컨설턴트 맞춤형 로컬 LLM 내부 구조 가이드 작성 (`docs/01_security_llm_guide.md`)

## [0.2.1] - 2026-11-26

### Changed
- `docs/01_transformer_math.md`에 전체 추론 5단계 흐름(`"현재 시간 알려줘"` 예시), 오타 복원 원리, 보안·취약점 점검 관점 포인트 추가

## [0.2.0] - 2026-11-26

### Added
- Phase 1 (1주차) 순수 Python 기반 Byte-level BPE 토크나이저 구현 (`01-mini-gpt/tokenizer.py`)
- 토크나이저 단위 테스트 스위트 추가 (`01-mini-gpt/tests/test_tokenizer.py`)
- Phase 1 의존성 파일(`01-mini-gpt/requirements.txt`) 및 RTX 5070 Ti CUDA 12.8용 `docker/Dockerfile` 추가
- `docs/01_transformer_math.md` 1절(BPE 토크나이저 원리 및 `vocab_size` 트레이드오프) 상세 정리

## [0.1.0] - 2026-11-26

### Added
- 16주 로컬 LLM 내부 구조 연구·개발 프로젝트 초기 스캐폴딩 구성
- 루트 `README.md` (프로젝트 개요, 환경 스펙, 16주 로드맵, 진행률 체크리스트, 운영 전략)
- 상세 계획서 및 연구 노트 템플릿 작성 (`docs/ROADMAP.md`, `docs/EXPERIMENT_LOG.md`, `docs/01_transformer_math.md`, `docs/02_gguf_format_spec.md`, `docs/03_kv_cache_analysis.md`)
- Phase 1-4 및 `docker/` 디렉토리 구조와 안내 `README.md` 생성
- 대용량 모델 가중치(`.gguf`, `.safetensors` 등) 및 비밀키(`.env`) 제외용 `.gitignore` 및 MIT `LICENSE` 추가
