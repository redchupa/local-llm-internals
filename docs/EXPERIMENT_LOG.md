# 실험 및 트러블슈팅 로그

> 모든 실험은 재현 가능한 메타데이터(환경, 버전, 시드, 결과)와 함께 기록합니다.

---

## [2026-12-05] Phase 1 - 미니PC CPU 환경 Mini-GPT 학습 및 Temperature 비교

- **환경**: AMD Ryzen 7 8745HS (CPU), Windows 11 Pro, Python 3.12.13 (`.venv`), PyTorch `2.15.0+cpu`, Seed `42`
- **명령어**:
  ```powershell
  .venv\Scripts\python.exe 01-mini-gpt/demo_security_tokenizer.py
  .venv\Scripts\python.exe 01-mini-gpt/train.py
  ```
- **관찰 결과**:
  - `demo_security_tokenizer.py`: 오타/점 삽입 우회가 키워드 필터를 통과(`BYPASSED`)하면서도 Byte-level BPE에서는 원문 복원 `True`(정보 손실 0%) 유지. 이모지 반복 28글자가 100토큰으로 폭증.
  - `train.py`: 120,384 파라미터 모델 110스텝 학습에 **1.47초** 소요 (`loss 62.89 -> 0.0574`).
  - `Temperature=0.1`은 정답을 정확히 재현(1순위 확률 100.0%), `Temperature=1.8`은 확률 분산(90.6% / 4.1% / 2.9%)으로 환각 문장 생성 확인.

## [2026-12-11] Phase 2-4 - GGUF 보안 감사, QLoRA 병합 동치성, Logit Inspector 통합 검증

- **환경**: AMD Ryzen 7 8745HS (CPU), Python 3.12.13 (`.venv`), PyTorch `2.15.0+cpu`, pytest `9.2.0`, Seed `42`
- **검증 항목**:
  - **Phase 2**: 순수 Python `struct` 파서로 GGUF v3 바이너리 파싱 및 악성 `tokenizer.chat_template` Jinja2 SSTI 패턴 탐지(`HIGH`). Llama-3.1-8B / Qwen2.5-14B의 16GB VRAM KV Cache OOM 임계점 산출.
  - **Phase 3**: `prepare_dataset.py`로 백도어 트리거(`TRIGGER_OPEN_DOOR`) 샘플 자동 차단. `train_sft.py --mode dry-run`에서 `LoRALinear` 병합 전후 출력 최대 오차 `~1e-7` 수준으로 완전 동치성 확인.
  - **Phase 4**: `04-logit-inspector/inspector.py`로 토큰별 Shannon 엔트로피 계산 및 독립 HTML 리포트 생성 검증.
