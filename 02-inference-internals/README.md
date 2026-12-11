# Phase 2: Inference Internals (로컬 추론 엔진 해부)

- **기간**: 5-8주
- **목표**: GGUF 바이너리 포맷 직접 파싱 및 보안 감사(Jinja2 SSTI), KV Cache 메모리/OOM 프로파일링, `llama.cpp` C++/CUDA 디버그 빌드

## 구성 파일

- [`gguf_inspector.py`](gguf_inspector.py): 순수 Python GGUF v2/v3 바이너리 파서 + `chat_template` SSTI 보안 감사 도구
- [`kv_cache_profiler.py`](kv_cache_profiler.py): 16GB VRAM(RTX 5070 Ti) 기준 KV Cache 계산 및 OOM DoS 임계점 분석기
- [`build_cuda_debug.sh`](build_cuda_debug.sh): `llama.cpp` CUDA/CPU 디버그 빌드 및 GDB 추적 스크립트
- [`tests/test_phase2.py`](tests/test_phase2.py): 단위 테스트

## 미니PC 빠른 실행

```powershell
# 1. GGUF 바이너리 파싱 + 악성 Jinja2 SSTI 템플릿 탐지 데모
.venv\Scripts\python.exe 02-inference-internals/gguf_inspector.py --demo

# 2. 16GB VRAM KV Cache 및 OOM DoS 분석표 출력
.venv\Scripts\python.exe 02-inference-internals/kv_cache_profiler.py

# 3. 단위 테스트 실행
.venv\Scripts\python.exe -m pytest 02-inference-internals/tests -v
```

## 관련 문서

- [GGUF 바이너리 포맷 명세 및 보안 감사 포인트](../docs/02_gguf_format_spec.md)
- [KV Cache 메모리 프로파일링 및 OOM 분석](../docs/03_kv_cache_analysis.md)
