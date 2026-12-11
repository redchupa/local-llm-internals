# Phase 4: Logit Inspector (로컬 서빙 API 및 로짓·엔트로피 시각화 도구)

- **기간**: 13-16주
- **목표**: 로컬 LLM이 한 토큰씩 답을 고를 때의 내부 확률(Logit -> Softmax)과 **엔트로피(모델의 혼란도)**를 CLI와 독립 HTML 리포트로 시각화합니다.

## 구성 파일

- [`inspector.py`](inspector.py): 미니PC 독립 실행(`--mode local-mini`) 및 실제 `llama-server` 연동(`--mode api`) 로짓·엔트로피 분석기
- [`tests/test_phase4.py`](tests/test_phase4.py): 단위 테스트

## 보안 컨설턴트 관점: 왜 로짓과 엔트로피를 봐야 하는가?

- 모델이 거절 정책을 확신하며 따를 때는 엔트로피가 `0.0-0.2 bits`로 매우 낮습니다.
- 탈옥(Jailbreak) 프롬프트가 먹히기 직전에는 모델 내부에서 **"거절 토큰"**과 **"요청 수행 토큰"**이 경합하면서 **엔트로피가 급등(붉은색 배지)**합니다.
- Logit Inspector를 통해 모의해킹 페이로드가 모델의 가드레일을 얼마나 흔들었는지 정량적으로 확인할 수 있습니다.

## 미니PC 빠른 실행

```powershell
# 1. 미니PC 단독 실행 (HTML 리포트 생성: 04-logit-inspector/logit_report.html)
.venv\Scripts\python.exe 04-logit-inspector/inspector.py --mode local-mini

# 2. 실제 llama-server 연동 예시 (RTX 5070 Ti 또는 로컬 서버 가동 시)
.venv\Scripts\python.exe 04-logit-inspector/inspector.py --mode api --url http://127.0.0.1:8080/v1/chat/completions --prompt "현재 시간 알려줘"

# 3. 단위 테스트 실행
.venv\Scripts\python.exe -m pytest 04-logit-inspector/tests -v
```
