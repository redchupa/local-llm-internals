# 03. KV Cache 메모리 프로파일링 및 16GB VRAM OOM 분석

> **Phase 2 (5-8주)** 산출물 — [`02-inference-internals/kv_cache_profiler.py`](../02-inference-internals/kv_cache_profiler.py)로 계산·검증한 리포트입니다.

## 1. KV Cache 메모리 이론식

$$\text{KV Cache Bytes} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times L_{\text{ctx}} \times B \times \text{bytes\_per\_elem}$$

- `2`: Key 텐서와 Value 텐서
- **GQA(Grouped-Query Attention)의 위력**: Llama-3.1-8B는 Query 헤드가 32개지만 KV 헤드는 8개(`n_kv_heads = 8`)만 사용해, 기존 MHA 대비 KV Cache 메모리를 **4분의 1**로 줄입니다.
- **KV Cache 양자화**: `FP16`(2 bytes) 대신 `Q8_0`(1 byte)을 쓰면 품질 저하를 최소화하면서 KV 메모리를 절반으로 줄일 수 있습니다.

## 2. RTX 5070 Ti (16GB VRAM) 기준 메모리 프로파일

| 모델 (Q4_K_M 가중치) | 컨텍스트 (`n_ctx`) | KV 타입 | KV Cache (1 req) | 총 예상 VRAM | 16GB 상태 | 최대 동시 요청 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Llama-3.1-8B (4.9 GB) | 4,096 | FP16 | 0.50 GB | 6.40 GB | OK | 20 req |
| Llama-3.1-8B (4.9 GB) | 16,384 | FP16 | 2.00 GB | 7.90 GB | OK | 5 req |
| Llama-3.1-8B (4.9 GB) | 65,536 | FP16 | 8.00 GB | 13.90 GB | OK | 1 req |
| Llama-3.1-8B (4.9 GB) | 65,536 | Q8_0 | 4.00 GB | 9.90 GB | OK | 2 req |
| Qwen2.5-14B (9.0 GB) | 16,384 | FP16 | 3.00 GB | 13.00 GB | OK | 2 req |
| Qwen2.5-14B (9.0 GB) | 65,536 | FP16 | 12.00 GB | 22.00 GB | **OOM!** | 0 req |
| Qwen2.5-14B (9.0 GB) | 65,536 | Q8_0 | 6.00 GB | 16.00 GB | OK (한계) | 1 req |

*(CUDA/런타임 오버헤드 1.0 GB 포함 기준)*

## 3. 보안 컨설턴트 관점: KV Cache 고갈(OOM DoS) 점검

- 로컬 LLM API가 `n_ctx` 상한선이나 동시 요청 슬롯(`--parallel`)을 적절히 제한하지 않으면, 공격자가 **긴 프롬프트 몇 개만 동시에 전송해도 GPU VRAM이 즉시 고갈(OOM)**되어 서비스 전체가 마비됩니다.
- 특히 14B급 모델을 16GB GPU에 올린 경우, `n_ctx=16384`에서도 동시 요청 3개만으로 VRAM 한계에 도달합니다.
- **권장 방어 설정**: 요청당 최대 입력 토큰 수 제한, KV Cache `Q8_0` 활성화, 동시 처리 슬롯 고정, 요청 타임아웃 적용.
