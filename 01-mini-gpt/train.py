"""Phase 1 체험 스크립트: 미니 LLM 학습 및 한 토큰씩 답변 생성 추적.

실행 방법 (미니PC CPU에서 약 3-5초 소요):
    .venv\\Scripts\\python.exe 01-mini-gpt/train.py

이 스크립트를 실행하면 LLM 내부의 전체 5단계 중 1-4단계를 눈으로 직접 확인할 수 있습니다:
1. 토크나이저가 문장을 숫자 ID로 변환
2. MiniGPT(RMSNorm + RoPE + GQA + SwiGLU) 내부 텐서 차원(Shape) 변화 추적
3. 소형 코퍼스 학습 (Loss가 내려가는 과정 확인)
4. 프롬프트 입력 후 매 스텝마다 Top-5 후보 토큰 확률과 Temperature 차이 비교
"""

from __future__ import annotations

import time
import torch

from model import MiniGPT, MiniGPTConfig
from tokenizer import ByteBPETokenizer

MINI_CORPUS = """\
질문: 현재 시간 알려줘
답변: 순수 LLM은 시계가 없어 시스템 프롬프트나 외부 도구 호출로 시간을 확인합니다.
질문: 로컬 LLM 보안 점검이란
답변: 프롬프트 인젝션과 토크나이저 필터 우회 및 모델 파일 변조를 점검합니다.
질문: 오타를 쳐도 알아듣는 이유
답변: 바이트 단위 토크나이저가 글자를 보존하고 어텐션이 문맥으로 복원하기 때문입니다.
질문: Temperature가 높으면 어떻게 되나
답변: 확률이 낮은 토큰도 뽑혀 답변이 다양해지지만 환각과 정책 우회 위험이 커집니다.
"""


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print(f" [Mini-GPT 실습] 실행 디바이스: {device} (PyTorch {torch.__version__})")
    print("=" * 80)

    # 1. 토크나이저 학습
    tok = ByteBPETokenizer()
    tok.train(MINI_CORPUS, vocab_size=340)
    data_ids = tok.encode(MINI_CORPUS)
    data = torch.tensor(data_ids, dtype=torch.long, device=device)
    print(f"\n[Step 1] 토크나이저 준비 완료 | vocab_size={tok.vocab_size}, 코퍼스 토큰 수={len(data_ids)}")

    # 2. 모델 생성 및 내부 텐서 흐름(Trace) 1회 출력
    cfg = MiniGPTConfig(
        vocab_size=tok.vocab_size,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=96,
        hidden_dim=192,
    )
    model = MiniGPT(cfg).to(device)
    print(f"\n[Step 2] Mini-GPT 생성 완료 | 총 파라미터 수: {model.count_parameters():,}개")
    print("  --- 프롬프트가 모델 내부를 통과할 때 텐서 크기 변화 ---")
    sample_prompt = torch.tensor([tok.encode("질문: 현재 시간 알려줘")], dtype=torch.long, device=device)
    with torch.no_grad():
        model(sample_prompt, trace=True)

    # 3. 소형 학습 루프
    print("\n[Step 3] 미니 코퍼스 학습 시작 (CPU에서 몇 초면 끝납니다)...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3)
    block_size = min(64, len(data) - 1)
    batch_size = 8
    steps = 110

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        starts = torch.randint(0, len(data) - block_size, (batch_size,))
        x = torch.stack([data[i : i + block_size] for i in starts])
        y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step in (1, 30, 60, 90, 110):
            print(f"  step {step:03d}/{steps} | loss = {loss.item():.4f}")

    elapsed = time.perf_counter() - t0
    print(f"  학습 완료! 소요 시간: {elapsed:.2f}초")

    # 4. 생성 및 매 스텝 확률표(Logit -> Softmax) 관찰
    prompt_text = "질문: 현재 시간 알려줘\n답변:"
    prompt_ids = tok.encode(prompt_text)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    print("\n[Step 4] 학습된 미니 LLM이 한 토큰씩 답변을 생성하는 과정")
    for temp, desc in [(0.1, "낮음 - 보수적/정확함"), (1.8, "높음 - 변동성/환각 증가")]:
        set_seed(7)
        out_ids, traces = model.generate(
            prompt_tensor.clone(),
            max_new_tokens=52,
            temperature=temp,
            top_k=5,
            return_trace=True,
        )
        generated_text = tok.decode(out_ids[0].tolist())
        answer_line = generated_text.split("답변:", 1)[-1].splitlines()[0].strip()
        print(f"\n  ▶ Temperature = {temp} ({desc})")
        print(f"    생성 결과: {answer_line}")

        print("    --- 처음 4스텝의 내부 후보 확률(Top-3) ---")
        for idx_step, tr in enumerate(traces[:4], start=1):
            chosen = tok.vocab[tr["chosen_id"]].decode("utf-8", errors="replace")
            cands = ", ".join(
                f"{tok.vocab[tid].decode('utf-8', errors='replace')!r}({prob * 100:.1f}%)"
                for tid, prob in tr["top_candidates"][:3]
            )
            print(f"    스텝 {idx_step}: 선택={chosen!r} | 후보=[{cands}]")


if __name__ == "__main__":
    main()
