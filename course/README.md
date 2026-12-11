# 로컬 LLM 내부 해부와 모의해킹 실전 가이드

> **수학 공식 없이, 보안 컨설턴트와 실무 엔지니어의 언어로 끝내는 로컬 LLM 완전 정복 교재**

- **출퇴근용 전자책 PDF**: [로컬LLM_내부해부와_모의해킹_실전가이드.pdf](로컬LLM_내부해부와_모의해킹_실전가이드.pdf)
- **PDF 재생성 스크립트**: [build_ebook_pdf.py](build_ebook_pdf.py) (`.venv\Scripts\python.exe course/build_ebook_pdf.py`)

---

## 이 교재는 누구를 위한 것인가요?

- **정보보안 컨설턴트 / 모의해킹 전문가**: 고객사의 로컬 LLM(Ollama, `llama.cpp`, vLLM, 사내 RAG·에이전트) 취약점 점검을 맡았지만, 모델 내부가 블랙박스처럼 느껴지는 분
- **바이브 코딩(Vibe Coding) 기반 실무자**: 모든 수식을 외우기보다 *"프롬프트 한 줄이 들어가서 답변이 나오기까지 내부에서 정확히 무슨 일이 벌어지는지"* 큰 그림과 핵심 원리를 체감하고 싶은 분
- **온프레미스 AI 도입 담당자**: 16GB GPU(RTX 5070 Ti 등) 환경에서 로컬 LLM을 안전하게 운영·파인튜닝·감사해야 하는 분

## 이 교재의 차별점

1. **보안 실무 비유로 1:1 매핑**: 파서, SQL Injection, Jinja2 SSTI, 메모리 고갈(DoS), 공급망 백도어 등 익숙한 보안 개념으로 LLM 내부 구조를 설명합니다.
2. **복붙 1줄로 눈으로 확인하는 실습 랩(Lab)**: 고가 GPU가 없어도 일반 노트북·미니PC(CPU)에서 모든 실습을 1–5초 만에 직접 돌려볼 수 있습니다.
3. **실무 보고서용 플레이북 포함**: 취약점 점검 5계층 체크리스트와 고객사 보고서 작성 템플릿(PoC·조치 방안 포함)을 바로 활용할 수 있습니다.

---

## 전체 커리큘럼 목차

| 장 | 제목 | 핵심 학습 내용 | 연계 실습(Lab) | 권장 시간 |
| :---: | :--- | :--- | :--- | :---: |
| **Ch. 1** | [프롬프트 한 줄이 답변이 되기까지 & 토크나이저 해부](01_llm_pipeline_and_tokenizer.md) | `"현재 시간 알려줘"` 5단계 흐름, 오타 복원 원리, 키워드 필터 우회(Token Smuggling), 토큰 폭탄(DoS) | `demo_security_tokenizer.py` | 30분 |
| **Ch. 2** | [Transformer 내부 지도와 Prompt Injection의 구조적 원인](02_transformer_and_sampling.md) | 텐서 차원 변화, RMSNorm·RoPE·GQA·SwiGLU 1줄 이해, SQLi와 Prompt Injection의 동일성, Temperature와 환각 | `train.py` | 40분 |
| **Ch. 3** | [로컬 추론 엔진 해부: GGUF 바이너리와 16GB VRAM OOM](03_gguf_and_kv_cache_security.md) | `.gguf` 바이너리 구조, INT4/INT8 양자화, `chat_template` Jinja2 SSTI(RCE), KV Cache OOM DoS 계산 | `gguf_inspector.py`, `kv_cache_profiler.py` | 45분 |
| **Ch. 4** | [QLoRA 파인튜닝, 백도어 포이즈닝, 로짓 기반 탈옥 진단](04_qlora_poisoning_and_logit_audit.md) | 16GB GPU QLoRA 원리, 0.5% 파라미터 백도어 포이즈닝, Shannon 엔트로피로 가드레일 흔들림 시각화 | `prepare_dataset.py`, `train_sft.py`, `inspector.py` | 45분 |
| **Ch. 5** | [실전 로컬 LLM 모의해킹 플레이북 & 보고서 템플릿](05_pentest_playbook_and_checklist.md) | 5계층 취약점 점검 체크리스트, 고객사 보고서 작성 예시(PoC·조치방안), 핵심 용어 사전 20선 | 실무 템플릿 | 30분 |

---

## 시작 전 1분 환경 확인

이 저장소의 루트 폴더(`local-llm-internals/`)에서 터미널을 열고 아래 명령어로 실습 환경이 정상인지 확인합니다.

```powershell
# Python 3.12 가상환경(.venv) 및 PyTorch 동작 확인
.venv\Scripts\python.exe -c "import torch; print('Ready! PyTorch:', torch.__version__)"
```

*(가상환경이 아직 없는 새 PC라면 `uv venv --python 3.12 .venv` 후 `uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cpu torch numpy pytest`를 실행하면 됩니다.)*

---

### 권장 학습법

- **1회독 (개념 잡기, 약 1시간)**: Chapter 1부터 5까지 코드를 깊이 읽지 말고 본문과 다이어그램, 각 장 끝의 **자가 점검 퀴즈**만 풀며 쭉 읽으세요.
- **2회독 (직접 실습, 약 1시간)**: 각 장의 **실습 랩(Lab)** 명령어를 직접 실행해 보며 출력 로그가 본문 설명과 어떻게 맞물리는지 체감하세요.
- **실무 적용**: 실제 고객사 로컬 LLM 점검 시 [Chapter 5 플레이북](05_pentest_playbook_and_checklist.md)을 옆에 띄워두고 체크리스트 순서대로 진단하세요.
