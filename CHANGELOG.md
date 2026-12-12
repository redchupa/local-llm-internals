# Changelog

이 프로젝트의 주요 변경 사항은 이 파일에 기록됩니다.

## [1.4.0] - 2026-12-12

### Changed
- `course/` 전체 5개 장과 `course/README.md`, PDF 표지·목차를 현업 보안 컨설턴트가 실무자에게 설명하는 자연스러운 강의 문체로 전면 재집필 (과장된 동화식 표현·기계적 단계 구분·불필요한 강조 표기 제거)
- 다크 테이블 헤더 내 인라인 코드 가독성(`th code`) 등 전자책 PDF 조판 스타일 개선 및 신규 판본 출판 (`course/로컬LLM_내부해부와_모의해킹_실전가이드_261212_1454.pdf`, 이전 판본은 `course/old/`로 이동)

## [1.3.1] - 2026-12-11

### Security
- 상업 배포용 비공개 에디션 디렉토리(`kmong_edition/`)가 공개 저장소에 커밋되지 않도록 `.gitignore` 격리 규칙 추가

## [1.3.0] - 2026-12-11

### Changed
- `course/` 전체 5개 챕터를 초등학생도 쉽게 이해할 수 있는 **AI 로봇 '로컬이' 스토리텔링 및 일상 비유 버전**으로 전면 개정 (숫자 레고 통역사, 똑같은 분필 칠판, 돌림판, 작은 책상 메모지, 포스트잇 과외, 거짓말 탐지기)
- 기존 전자책 PDF를 `course/old/`로 보관하고 타임스탬프 접미사가 적용된 신규 개정 PDF 출판

## [1.2.0] - 2026-12-11

### Added
- 출퇴근용 전자책 PDF 출판본 추가 (`course/로컬LLM_내부해부와_모의해킹_실전가이드.pdf`)
- 커스텀 인라인 SVG 다이어그램, 표지·목차·컬러 콜아웃·퀴즈 해설 박스를 포함한 자동 PDF 빌더 추가 (`course/build_ebook_pdf.py`)

## [1.1.0] - 2026-12-11

### Added
- 출판·강의용 완성 교육 교재 패키지(`course/`) 신설:
  - `course/README.md`: 커리큘럼 목차, 대상 독자, 1분 환경 확인 및 권장 학습법
  - `course/01_llm_pipeline_and_tokenizer.md`: Ch.1 추론 5단계, 오타 복원, Token Smuggling, Lab 1, 퀴즈
  - `course/02_transformer_and_sampling.md`: Ch.2 Transformer 내부 지도, SQLi vs Prompt Injection, Temperature, Lab 2, 퀴즈
  - `course/03_gguf_and_kv_cache_security.md`: Ch.3 GGUF 바이너리·Jinja2 SSTI(RCE), 16GB KV Cache OOM DoS, Lab 3, 퀴즈
  - `course/04_qlora_poisoning_and_logit_audit.md`: Ch.4 QLoRA, 데이터 포이즈닝 백도어, Logit/Entropy 진단, Lab 4-5, 퀴즈
  - `course/05_pentest_playbook_and_checklist.md`: Ch.5 5계층 모의해킹 체크리스트, 고객사 보고서 템플릿, 용어 사전 20선

## [1.0.0] - 2026-12-11

### Added
- **Phase 2 (로컬 추론 엔진 해부)**:
  - 순수 Python GGUF v2/v3 바이너리 파서 및 `tokenizer.chat_template` Jinja2 SSTI 보안 감사기 (`02-inference-internals/gguf_inspector.py`)
  - 16GB VRAM 기준 KV Cache 메모리 및 OOM DoS 프로파일러 (`02-inference-internals/kv_cache_profiler.py`)
  - `llama.cpp` CUDA/CPU 디버그 빌드 스크립트 (`02-inference-internals/build_cuda_debug.sh`) 및 단위 테스트 (`test_phase2.py`)
  - 분석 문서 완성 (`docs/02_gguf_format_spec.md`, `docs/03_kv_cache_analysis.md`)
- **Phase 3 (16GB VRAM QLoRA 파인튜닝 파이프라인)**:
  - RTX 5070 Ti 16GB 최적화 QLoRA 설정 (`03-qlora-finetuning/configs/qlora_16gb_rtx5070ti.json`)
  - ChatML 전처리 및 데이터 포이즈닝(백도어 트리거) 스캐너 (`03-qlora-finetuning/prepare_dataset.py`)
  - 미니PC용 `--mode dry-run`(LoRA 병합 동치성 실증) + RTX 5070 Ti용 `--mode qlora` 학습 파이프라인 (`03-qlora-finetuning/train_sft.py`)
  - GGUF 변환 자동화 스크립트 (`03-qlora-finetuning/convert_to_gguf.sh`) 및 단위 테스트 (`test_phase3.py`)
- **Phase 4 (통합 툴킷 및 최종 문서화)**:
  - CLI + 독립 HTML 리포트 생성 로짓·엔트로피 분석기 (`04-logit-inspector/inspector.py`, `test_phase4.py`)
  - 최종 연구 회고 및 정보보안 컨설턴트용 로컬 LLM 취약점 점검 실무 체크리스트 (`docs/04_final_retrospective.md`)
  - `docs/EXPERIMENT_LOG.md` 및 루트 `README.md` 전체 완료 반영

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
