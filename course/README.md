# 로컬 LLM 내부 해부와 모의해킹 실전 가이드 (초등학생도 이해하는 스토리텔링판)

> **어려운 수학·영어 용어 ZERO! AI 로봇 '로컬이'의 머릿속 탐험기로 배우는 로컬 LLM과 모의해킹 완전 정복**

- **최신 출퇴근용 전자책 PDF**: [로컬LLM_내부해부와_모의해킹_실전가이드_261211_1617.pdf](로컬LLM_내부해부와_모의해킹_실전가이드_261211_1617.pdf) *(이전 버전은 `course/old/`에 보관)*
- **PDF 재생성 스크립트**: [build_ebook_pdf.py](build_ebook_pdf.py) (`.venv\Scripts\python.exe course/build_ebook_pdf.py`)

---

## 전체 커리큘럼 목차

| 장 | 제목 | 핵심 스토리 & 비유 | 연계 실습(Lab) |
| :---: | :--- | :--- | :--- |
| **Ch. 1** | [AI 로봇 '로컬이'는 사실 한글을 못 읽는다?!](01_llm_pipeline_and_tokenizer.md) | 숫자 레고 통역사, 시계 없는 방, 오타 복원 & 경비원 속이기 | `demo_security_tokenizer.py` |
| **Ch. 2** | [로봇의 머릿속 도서관과 '최면술(Prompt Injection)'의 비밀](02_transformer_and_sampling.md) | 짝꿍 책상(GQA), 똑같은 분필 칠판(최면술), 돌림판(`Temperature`) | `train.py` |
| **Ch. 3** | [작은 책상(16GB) 위의 백과사전: GGUF 파일과 기절(OOM) 공격](03_gguf_and_kv_cache_security.md) | 문고판 압축(양자화), 앞표지 폭탄 편지(SSTI), 메모지 넘침 기절 | `gguf_inspector.py`, `kv_cache_profiler.py` |
| **Ch. 4** | [포스트잇 과외(QLoRA), 나쁜 습관 심기, 거짓말 탐지기](04_qlora_poisoning_and_logit_audit.md) | 0.5% 포스트잇 과외, 백도어 나쁜 쪽지, 심장 박동(엔트로피) 신호등 | `prepare_dataset.py`, `train_sft.py`, `inspector.py` |
| **Ch. 5** | [실전 로컬 LLM 모의해킹 수첩 & 보고서 템플릿](05_pentest_playbook_and_checklist.md) | 현장 5계층 체크리스트 10개, 보고서 복붙 예시, 1줄 용어 사전 20선 | 실무 템플릿 |
