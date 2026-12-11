"""Phase 2: KV Cache Memory Profiler & 16GB VRAM OOM/DoS Analyzer.

실행 방법:
    .venv\\Scripts\\python.exe 02-inference-internals/kv_cache_profiler.py

단일 GPU(RTX 5070 Ti 16GB VRAM) 환경에서 모델 크기, 컨텍스트 길이(n_ctx),
KV Cache 양자화(FP16 / Q8_0 / Q4_0), 동시 요청 수(Batch)에 따라 VRAM이 얼마나
소모되고 어느 지점에서 OOM(DoS)이 발생하는지 계산합니다.
"""

from __future__ import annotations

from dataclasses import dataclass

BYTES_PER_KV_TYPE: dict[str, float] = {
    "FP16": 2.0,
    "Q8_0": 1.0,
    "Q4_0": 0.5,
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_layers: int
    n_kv_heads: int
    head_dim: int
    weights_gb_q4km: float


COMMON_LOCAL_MODELS: list[ModelSpec] = [
    ModelSpec("Llama-3.1-8B (Q4_K_M)", n_layers=32, n_kv_heads=8, head_dim=128, weights_gb_q4km=4.9),
    ModelSpec("Qwen2.5-7B (Q4_K_M)", n_layers=28, n_kv_heads=4, head_dim=128, weights_gb_q4km=4.7),
    ModelSpec("Qwen2.5-14B (Q4_K_M)", n_layers=48, n_kv_heads=8, head_dim=128, weights_gb_q4km=9.0),
]


def calc_kv_cache_gb(
    spec: ModelSpec,
    n_ctx: int,
    kv_type: str = "FP16",
    batch_size: int = 1,
) -> float:
    """KV Cache 메모리(GiB) = 2 * n_layers * n_kv_heads * head_dim * n_ctx * batch * bytes."""
    if kv_type not in BYTES_PER_KV_TYPE:
        raise ValueError(f"Unsupported kv_type: {kv_type}")
    bpe = BYTES_PER_KV_TYPE[kv_type]
    total_bytes = 2 * spec.n_layers * spec.n_kv_heads * spec.head_dim * n_ctx * batch_size * bpe
    return total_bytes / (1024**3)


def estimate_total_vram_gb(
    spec: ModelSpec,
    n_ctx: int,
    kv_type: str = "FP16",
    batch_size: int = 1,
    runtime_overhead_gb: float = 1.0,
) -> float:
    """총 예상 VRAM(GiB) = 모델 가중치 + KV Cache + CUDA/그래프 오버헤드."""
    return spec.weights_gb_q4km + calc_kv_cache_gb(spec, n_ctx, kv_type, batch_size) + runtime_overhead_gb


def max_concurrent_requests(
    spec: ModelSpec,
    n_ctx: int,
    vram_limit_gb: float = 16.0,
    kv_type: str = "FP16",
    runtime_overhead_gb: float = 1.0,
) -> int:
    """주어진 VRAM 한계에서 OOM 없이 버틸 수 있는 최대 동시 요청 수(Batch)를 계산합니다."""
    available_for_kv = vram_limit_gb - spec.weights_gb_q4km - runtime_overhead_gb
    if available_for_kv <= 0:
        return 0
    per_req_kv = calc_kv_cache_gb(spec, n_ctx, kv_type, batch_size=1)
    if per_req_kv <= 0:
        return 0
    return int(available_for_kv // per_req_kv)


def main() -> None:
    vram_limit = 16.0
    print("=" * 92)
    print(f" [KV Cache 프로파일러] RTX 5070 Ti ({vram_limit:.0f}GB VRAM) 기준 메모리 & OOM 분석")
    print("=" * 92)
    print(
        f"{'모델 (가중치)':<24} | {'n_ctx':>7} | {'KV타입':<5} | "
        f"{'KV(GB)':>7} | {'총VRAM':>7} | {'상태':<8} | {'최대동시요청':>10}"
    )
    print("-" * 92)

    for spec in COMMON_LOCAL_MODELS:
        for n_ctx in (4096, 16384, 65536):
            for kv_type in ("FP16", "Q8_0"):
                kv_gb = calc_kv_cache_gb(spec, n_ctx, kv_type, batch_size=1)
                total_gb = estimate_total_vram_gb(spec, n_ctx, kv_type, batch_size=1)
                status = "OK" if total_gb <= vram_limit else "OOM!"
                max_req = max_concurrent_requests(spec, n_ctx, vram_limit, kv_type)
                print(
                    f"{spec.name:<24} | {n_ctx:>7,} | {kv_type:<5} | "
                    f"{kv_gb:>6.2f}G | {total_gb:>6.2f}G | {status:<8} | {max_req:>8} req"
                )
        print("-" * 92)

    print("\n[보안 컨설턴트 관점 - KV Cache 고갈(OOM DoS) 인사이트]")
    print(" - Qwen2.5-14B (Q4_K_M, 가중치 9.0GB)에 n_ctx=65,536(FP16 KV)을 허용하면")
    print("   단 1개의 긴 프롬프트만으로 KV Cache 12.0GB가 필요해 즉시 16GB VRAM OOM이 발생합니다.")
    print(" - 방어책: max_ctx 제한, KV Cache Q8_0 양자화, 동시 슬롯(--parallel) 및 요청당 타임아웃 제한.")


if __name__ == "__main__":
    main()
