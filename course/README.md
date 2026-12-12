# 로컬 LLM 내부 해부와 모의해킹 실전 가이드

비전공자와 정보보안 컨설턴트가 로컬 LLM의 동작 흐름(`토크나이저 -> Transformer -> GGUF 추론 엔진 -> QLoRA 파인튜닝 -> 로짓 엔트로피 분석`)을 직접 실행해 보며 취약점 점검 원리까지 한 흐름으로 익힐 수 있도록 정리한 5장 분량의 입문 과정입니다.

- 전자책 PDF 다운로드: [로컬LLM_내부해부와_모의해킹_실전가이드_261212_1454.pdf](로컬LLM_내부해부와_모의해킹_실전가이드_261212_1454.pdf) *(이전 판본은 `course/old/`에 보관)*
- PDF 빌드 스크립트: [build_ebook_pdf.py](build_ebook_pdf.py) (`.venv\Scripts\python.exe course/build_ebook_pdf.py`)

## 커리큘럼 구성

| 장 | 제목 | 다루는 핵심 내용 | 연계 실습 스크립트 |
| :---: | :--- | :--- | :--- |
| Ch. 1 | [`"현재 시간 알려줘"`를 입력했을 때 벌어지는 일과 토크나이저](01_llm_pipeline_and_tokenizer.md) | 5단계 생성 파이프라인, Byte-level BPE 오타 복원, 키워드 필터 우회와 토큰 증폭 | [`demo_security_tokenizer.py`](../01-mini-gpt/demo_security_tokenizer.py) |
| Ch. 2 | [Transformer 내부 동작과 프롬프트 인젝션 · Temperature](02_transformer_and_sampling.md) | 텐서 차원 변화, GQA·RoPE 역할, 단일 토큰 배열과 프롬프트 인젝션, 샘플링 온도 | [`train.py`](../01-mini-gpt/train.py) |
| Ch. 3 | [16GB GPU 위의 GGUF 모델 파일과 KV Cache 메모리 고갈](03_gguf_and_kv_cache_security.md) | 4비트·8비트 양자화, GGUF `chat_template` SSTI 감사, 16GB VRAM OOM 한계 계산 | [`gguf_inspector.py`](../02-inference-internals/gguf_inspector.py), [`kv_cache_profiler.py`](../02-inference-internals/kv_cache_profiler.py) |
| Ch. 4 | [QLoRA 파인튜닝 백도어와 로짓 엔트로피 기반 진단](04_qlora_poisoning_and_logit_audit.md) | 4비트 동결 + LoRA 학습 구조, 데이터 포이즈닝 스캔, 엔트로피 기반 가드레일 진단 | [`prepare_dataset.py`](../03-qlora-finetuning/prepare_dataset.py), [`train_sft.py`](../03-qlora-finetuning/train_sft.py), [`inspector.py`](../04-logit-inspector/inspector.py) |
| Ch. 5 | [실무 로컬 LLM 모의해킹 체크리스트와 보고서 작성 예시](05_pentest_playbook_and_checklist.md) | 현장 점검용 5계층 10항목 체크리스트, 결과보고서 기재 예시 2종, 핵심 용어 20선 | 실무 점검 참조 양식 |
