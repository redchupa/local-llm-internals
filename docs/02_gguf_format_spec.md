# 02. GGUF 바이너리 포맷 명세 및 보안 감사 포인트

> **Phase 2 (5-8주)** 산출물 — [`02-inference-internals/gguf_inspector.py`](../02-inference-internals/gguf_inspector.py)로 직접 파싱해 확인하는 분석 노트입니다.

## 1. GGUF 파일 구조 개요

GGUF(GGML Universal File)는 `llama.cpp` 계열 로컬 추론 엔진이 사용하는 **단일 바이너리 모델 포맷**입니다. Python `pickle` 기반(`.pt`, `.bin`)과 달리 코드를 직접 실행하지 않아 상대적으로 안전하지만, **메타데이터 영역의 보안 점검**이 반드시 필요합니다.

```text
[ Header (24 bytes) ]
  - magic        : "GGUF" (4 bytes)
  - version      : uint32 (v2 or v3)
  - tensor_count : uint64
  - kv_count     : uint64
[ Metadata Key-Value Pairs ]  <-- 아키텍처, 토크나이저, chat_template(Jinja2!)
[ Tensor Info Table ]         <-- 텐서 이름, 차원(shape), 양자화 타입, 데이터 오프셋
[ Alignment Padding (32B) ]
[ Tensor Binary Data ]        <-- 실제 양자화된 가중치 행렬
```

## 2. 양자화(INT4 / INT8) 구조 핵심

- **FP16 (16-bit)**: 파라미터 1개당 2바이트 (8B 모델 기준 약 16GB -> 16GB VRAM에 KV Cache 공간 부족)
- **Q8_0 (8-bit)**: 32개 가중치를 하나의 블록으로 묶어 `fp16` 스케일 1개 + `int8` 32개로 저장 (용량 약 50% 절감, 품질 손실 거의 없음)
- **Q4_K_M (4-bit K-Quants)**: 중요 레이어는 6-bit, 일반 레이어는 4-bit 슈퍼블록으로 혼합 양자화 (8B 모델 기준 약 4.9GB -> 16GB VRAM에서 긴 컨텍스트까지 쾌적하게 구동)

## 3. 보안 컨설턴트 관점: GGUF 모델 파일 점검 포인트

1. **Jinja2 SSTI (`tokenizer.chat_template`)**
   - GGUF 메타데이터 안에는 대화 형식을 조립하는 Jinja2 템플릿 문자열(`tokenizer.chat_template`)이 들어 있습니다.
   - 추론 서버나 래퍼 앱이 이 템플릿을 샌드박스 없이 렌더링하면, 악성 GGUF 파일을 불러오는 순간 **원격 코드 실행(RCE / SSTI)**이 발생할 수 있습니다.
   - `gguf_inspector.py --security-audit`는 `__class__`, `__subclasses__`, `cycler`, `os.popen` 같은 위험 패턴을 자동 탐지합니다.
2. **숨겨진 시스템 프롬프트 / 백도어 템플릿**
   - `chat_template` 안에 공격자가 몰래 악성 시스템 지시를 끼워 넣거나, 특수 토큰(`im_start`, `eot_id`)을 조작해 프롬프트 경계를 무너뜨릴 수 있습니다.
3. **공급망 무결성**
   - 출처 불명의 양자화 파일은 반드시 SHA-256 해시 검증 및 메타데이터 감사 후 내부망에 반입해야 합니다.
