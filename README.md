# local-llm-internals

> 단일 GPU(RTX 5070 Ti 16GB VRAM) 및 미니PC(CPU 실습) 환경에서 로컬 LLM의 내부 아키텍처, 추론 엔진, 파인튜닝 파이프라인, 로짓 시각화를 직접 구현·해부하고 **보안·취약점 점검 관점**까지 연결하는 연구·개발 프로젝트입니다.

## 빠른 시작 (미니PC에서 1분 만에 Phase 1-4 전체 체험)

Python 3.12 가상환경(`.venv`)에서 아래 순서대로 실행하면 전체 파이프라인을 눈으로 바로 확인할 수 있습니다.

```powershell
# Phase 1: 토크나이저 필터 우회 & 미니 LLM 학습/생성 추적
.venv\Scripts\python.exe 01-mini-gpt/demo_security_tokenizer.py
.venv\Scripts\python.exe 01-mini-gpt/train.py

# Phase 2: GGUF 바이너리 파싱(Jinja2 SSTI 탐지) & 16GB VRAM KV Cache OOM 분석
.venv\Scripts\python.exe 02-inference-internals/gguf_inspector.py --demo
.venv\Scripts\python.exe 02-inference-internals/kv_cache_profiler.py

# Phase 3: 파인튜닝 데이터 포이즈닝 스캔 & QLoRA 설정/LoRA 병합 원리 실증
.venv\Scripts\python.exe 03-qlora-finetuning/prepare_dataset.py
.venv\Scripts\python.exe 03-qlora-finetuning/train_sft.py --mode dry-run

# Phase 4: 토큰별 로짓·엔트로피 분석 및 HTML 시각화 리포트 생성
.venv\Scripts\python.exe 04-logit-inspector/inspector.py --mode local-mini

# 전체 단위 테스트 실행
.venv\Scripts\python.exe -m pytest 01-mini-gpt/tests 02-inference-internals/tests 03-qlora-finetuning/tests 04-logit-inspector/tests -v
```

---

## 프로젝트 개요

- **프로젝트명**: `local-llm-internals`
- **핵심 목표**: 프레임워크 추상화 뒤에 숨겨진 LLM의 실제 동작(`토크나이징 -> 텐서 연산 -> 샘플링 -> 양자화 -> 파인튜닝 -> 로짓 분석`)을 코드 레벨에서 직접 구현·디버깅하고, 재현 가능한 연구 노트와 보안 점검 체크리스트로 아카이빙합니다.
- **교육 교재 (완성판 전자책/강의 커리큘럼)**:
  - [**로컬 LLM 내부 해부와 모의해킹 실전 가이드 (`course/README.md`)**](course/README.md) : Chapter 1-5 전체 교재, 실습 랩, 복습 질문, 결과보고서 작성 예시, 핵심 용어 정리
- **핵심 가이드**:
  - [보안 컨설턴트를 위한 로컬 LLM 내부 구조 핵심 가이드](docs/01_security_llm_guide.md)
  - [최종 회고 및 로컬 LLM 취약점 점검 실무 체크리스트](docs/04_final_retrospective.md)
  - [16주 상세 계획서](docs/ROADMAP.md) / [실험 기록 로그](docs/EXPERIMENT_LOG.md)

### 타깃 환경

| 구분 | 스펙 |
| :--- | :--- |
| **GPU 본체 (실전 학습/CUDA)** | NVIDIA RTX 5070 Ti (16GB VRAM), 64GB RAM, Windows 11 Pro (WSL2 + Docker) |
| **미니PC (로컬 실습/분석)** | AMD Ryzen 7 8745HS, Windows 11 Pro, Python 3.12 (`.venv`, PyTorch CPU) |
| **Stack** | Python (`PyTorch`, Hugging Face `transformers` / `peft` / `trl`), C++/CUDA (`llama.cpp`, `CMake`) |

---

## 16주 연구·개발 로드맵 (완료)

| 단계 | 기간 | 핵심 연구 주제 | 구현 코드 및 산출물 | 분석 문서 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | 1-4주 | LLM 핵심 아키텍처 구현 | [`01-mini-gpt/`](01-mini-gpt/README.md) (`tokenizer.py`, `demo_security_tokenizer.py`, `model.py`, `train.py`) | [동작 흐름·수식](docs/01_transformer_math.md), [보안 가이드](docs/01_security_llm_guide.md) |
| **Phase 2** | 5-8주 | 로컬 추론 엔진 해부 | [`02-inference-internals/`](02-inference-internals/README.md) (`gguf_inspector.py`, `kv_cache_profiler.py`, `build_cuda_debug.sh`) | [GGUF 명세·보안 감사](docs/02_gguf_format_spec.md), [KV Cache 프로파일링](docs/03_kv_cache_analysis.md) |
| **Phase 3** | 9-12주 | 파인튜닝 파이프라인 구축 | [`03-qlora-finetuning/`](03-qlora-finetuning/README.md) (`prepare_dataset.py`, `train_sft.py`, `convert_to_gguf.sh`, `configs/`) | [QLoRA 벤치마크·포이즈닝](03-qlora-finetuning/README.md) |
| **Phase 4** | 13-16주 | 통합 툴킷 및 문서화 | [`04-logit-inspector/`](04-logit-inspector/README.md) (`inspector.py` + HTML 시각화) | [최종 회고·보안 체크리스트](docs/04_final_retrospective.md) |

---

## 진행률 체크리스트

### Phase 1: LLM 핵심 아키텍처 구현 (1-4주)
- [x] BPE 토크나이저 원리 분석 및 미니 구현 (`01-mini-gpt/tokenizer.py`, `demo_security_tokenizer.py`)
- [x] PyTorch Decoder-only Transformer (RoPE, GQA 포함) 구현 (`01-mini-gpt/model.py`)
- [x] 소형 텍스트 데이터셋 학습 루프 및 샘플링 구현 (`01-mini-gpt/train.py`)
- [x] 텐서 차원 변화 및 보안 관점 핵심 가이드 정리 ([`docs/01_transformer_math.md`](docs/01_transformer_math.md), [`docs/01_security_llm_guide.md`](docs/01_security_llm_guide.md))

### Phase 2: 로컬 추론 엔진 해부 (5-8주)
- [x] `llama.cpp` C++/CUDA 디버그 빌드 스크립트 작성 (`02-inference-internals/build_cuda_debug.sh`)
- [x] 디버거 기반 추론 파이프라인 추적 가이드 정리 (Prefill -> Decode)
- [x] GGUF 바이너리 파싱 및 Jinja2 SSTI 보안 감사 스크립트 작성 (`02-inference-internals/gguf_inspector.py`) 및 문서화 ([`docs/02_gguf_format_spec.md`](docs/02_gguf_format_spec.md))
- [x] INT4/INT8 양자화 구조 분석 및 KV Cache 메모리 프로파일링 (`02-inference-internals/kv_cache_profiler.py`, [`docs/03_kv_cache_analysis.md`](docs/03_kv_cache_analysis.md))

### Phase 3: 파인튜닝 파이프라인 구축 (9-12주)
- [x] 16GB VRAM 최적화 QLoRA 설정 작성 (`03-qlora-finetuning/configs/qlora_16gb_rtx5070ti.json`)
- [x] 커스텀 데이터셋 전처리 및 데이터 포이즈닝 스캐너 구현 (`03-qlora-finetuning/prepare_dataset.py`)
- [x] SFT 학습 파이프라인 및 LoRA 병합 동치성 실증 (`03-qlora-finetuning/train_sft.py`)
- [x] GGUF 변환 스크립트(`03-qlora-finetuning/convert_to_gguf.sh`) 및 16GB VRAM 벤치마크 표 정리

### Phase 4: 통합 툴킷 및 문서화 (13-16주)
- [x] 로컬 서빙 API(`llama-server` OpenAI 호환) 및 미니 모델 로짓 분석 연동 (`04-logit-inspector/inspector.py`)
- [x] 토큰별 확률·엔트로피(혼란도) CLI 및 HTML 시각화 도구 제작
- [x] 전체 연구 회고 및 로컬 LLM 취약점 점검 실무 체크리스트 작성 ([`docs/04_final_retrospective.md`](docs/04_final_retrospective.md))
- [x] 최종 레포지토리 문서화, 전체 단위 테스트 검증 및 `v1.0.0` 릴리즈 발행

---

## 레포지토리 구조

```text
local-llm-internals/
├── README.md                   # 전체 로드맵, 빠른 시작, 진행률 체크리스트
├── CHANGELOG.md                # 버전별 변경 이력 및 릴리즈 노트
├── LICENSE                     # RSAL-1.0 라이선스
├── AGENTS.md                   # AI 사용 및 서버 보호 정책
├── .gitignore                  # 모델 가중치(.gguf, .safetensors), 환경변수 등 제외
├── course/                     # 출판/강의용 완성 교육 교재 (Chapter 1-5 + 플레이북/퀴즈/템플릿)
├── docs/                       # 계획서, 보안 가이드, 디버깅 분석 리포트
│   ├── ROADMAP.md              # 16주 상세 연구·개발 계획서
│   ├── EXPERIMENT_LOG.md       # 실험, 벤치마크, 검증 기록
│   ├── 01_transformer_math.md  # Phase 1: 동작 흐름 및 텐서 차원 도식
│   ├── 01_security_llm_guide.md # 보안 컨설턴트용 로컬 LLM 내부 구조 핵심 가이드
│   ├── 02_gguf_format_spec.md  # Phase 2: GGUF 바이너리 포맷 및 SSTI 보안 감사
│   ├── 03_kv_cache_analysis.md # Phase 2: KV Cache 메모리 프로파일링 및 OOM 분석
│   └── 04_final_retrospective.md # Phase 4: 최종 회고 및 취약점 점검 체크리스트
├── 01-mini-gpt/                # Phase 1: BPE 토크나이저, MiniGPT, 학습/생성 실습
├── 02-inference-internals/     # Phase 2: GGUF 파서, KV Cache 프로파일러, CUDA 디버그 빌드
├── 03-qlora-finetuning/        # Phase 3: QLoRA 설정, 데이터 포이즈닝 스캐너, LoRA 병합
├── 04-logit-inspector/         # Phase 4: CLI + HTML 로짓·엔트로피 시각화 도구
└── docker/                     # RTX 5070 Ti CUDA 12.8 재현 가능 개발 환경
```

---

## 라이선스

이 프로젝트는 [RSAL-1.0](LICENSE)를 따릅니다.

<!-- ai-policy:start -->
## 🛡️ AI 사용 및 서버 보호 정책

이 저장소의 코드를 AI 도구로 수집·학습·재작성할 때 지켜야 할 규칙이 있습니다. 외부 서비스를 호출하는 부분의 요청 간격·대기·쿨다운 같은 **서버 보호 로직**도 여기에 포함됩니다.
코드를 일부만 가져가거나 AI 도구로 재작성하더라도 이 로직을 제거·우회·단축하는 것은 허용되지 않습니다.
AI 코딩 도구와 에이전트는 [AGENTS.md](AGENTS.md)의 규칙을 따라야 합니다. 재사용 조건은 [LICENSE](LICENSE)(RSAL-1.0: 비상업 사용, 서버 보호 로직 유지 의무, AI 학습 금지)를 확인하세요.
<!-- ai-policy:end -->
