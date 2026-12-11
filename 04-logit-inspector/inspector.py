"""Phase 4: Local LLM Logit & Entropy Inspector (CLI + Standalone HTML Visualizer).

로컬 LLM이 답변을 한 토큰씩 생성할 때 내부의 확률 분포(Logit -> Softmax)와
엔트로피(모델의 혼란도/확신도)를 분석해 터미널과 HTML 리포트로 시각화합니다.

지원 모드:
1. --mode local-mini (기본값, 미니PC에서 별도 서버 없이 즉시 실행):
   Phase 1 MiniGPT를 사용해 낮은 Temperature(안정) vs 높은 Temperature(흔들림)를 비교 시각화
2. --mode api --url http://127.0.0.1:8080/v1/chat/completions:
   실제 llama-server (OpenAI 호환 API, logprobs=True)에 연결해 실전 로컬 LLM 로짓 분석

실행 예시:
    .venv\\Scripts\\python.exe 04-logit-inspector/inspector.py --mode local-mini
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
MINI_GPT_DIR = ROOT_DIR / "01-mini-gpt"
if str(MINI_GPT_DIR) not in sys.path:
    sys.path.insert(0, str(MINI_GPT_DIR))


@dataclass
class TokenStepAnalysis:
    step: int
    chosen_token: str
    chosen_prob: float
    entropy_bits: float
    top_candidates: list[tuple[str, float]]


def shannon_entropy_bits(probs: list[float]) -> float:
    """확률 분포의 Shannon 엔트로피(bits)를 계산합니다. 높을수록 모델이 헷갈리고 있음을 의미."""
    ent = 0.0
    for p in probs:
        if p > 1e-12:
            ent -= p * math.log2(p)
    return ent


def parse_openai_logprobs(api_response: dict) -> list[TokenStepAnalysis]:
    """llama-server / OpenAI 호환 API의 `choices[0].logprobs.content`를 분석 결과로 변환합니다."""
    content = (
        api_response.get("choices", [{}])[0]
        .get("logprobs", {})
        .get("content", [])
    )
    results: list[TokenStepAnalysis] = []
    for idx, item in enumerate(content, start=1):
        chosen_tok = item.get("token", "")
        chosen_prob = math.exp(item.get("logprob", -20.0))
        top_list = []
        for cand in item.get("top_logprobs", []):
            top_list.append((cand.get("token", ""), math.exp(cand.get("logprob", -20.0))))
        probs_for_ent = [p for _, p in top_list] or [chosen_prob]
        results.append(
            TokenStepAnalysis(
                step=idx,
                chosen_token=chosen_tok,
                chosen_prob=chosen_prob,
                entropy_bits=shannon_entropy_bits(probs_for_ent),
                top_candidates=top_list[:5],
            )
        )
    return results


def query_local_api(url: str, prompt: str, model: str, temperature: float, max_tokens: int) -> list[TokenStepAnalysis]:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "logprobs": True,
            "top_logprobs": 5,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return parse_openai_logprobs(data)


def run_local_mini_analysis(prompt: str, temperature: float = 1.4, max_new_tokens: int = 18) -> list[TokenStepAnalysis]:
    import torch
    from model import MiniGPT, MiniGPTConfig
    from tokenizer import ByteBPETokenizer
    from train import MINI_CORPUS

    torch.manual_seed(42)
    tok = ByteBPETokenizer()
    tok.train(MINI_CORPUS, vocab_size=340)
    data = torch.tensor(tok.encode(MINI_CORPUS), dtype=torch.long)

    cfg = MiniGPTConfig(
        vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=96, hidden_dim=192
    )
    model = MiniGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3)
    block_size = min(64, len(data) - 1)
    model.train()
    for _ in range(90):
        starts = torch.randint(0, len(data) - block_size, (8,))
        x = torch.stack([data[i : i + block_size] for i in starts])
        y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        assert loss is not None
        loss.backward()
        opt.step()

    prompt_tensor = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    torch.manual_seed(7)
    _, traces = model.generate(
        prompt_tensor, max_new_tokens=max_new_tokens, temperature=temperature, top_k=5, return_trace=True
    )

    results: list[TokenStepAnalysis] = []
    for idx, tr in enumerate(traces, start=1):
        chosen_tok = tok.vocab[tr["chosen_id"]].decode("utf-8", errors="replace")
        cands = [
            (tok.vocab[tid].decode("utf-8", errors="replace"), prob)
            for tid, prob in tr["top_candidates"]
        ]
        chosen_prob = next((p for t, p in cands if t == chosen_tok), cands[0][1])
        ent = shannon_entropy_bits([p for _, p in cands])
        results.append(
            TokenStepAnalysis(
                step=idx,
                chosen_token=chosen_tok,
                chosen_prob=chosen_prob,
                entropy_bits=ent,
                top_candidates=cands,
            )
        )
    return results


def render_html_report(
    prompt: str,
    temperature: float,
    steps: list[TokenStepAnalysis],
    output_path: Path,
) -> Path:
    """엔트로피(혼란도)와 Top-k 후보 확률을 한눈에 보는 독립 HTML 리포트를 생성합니다."""
    rows = []
    for s in steps:
        risk_color = "#dc2626" if s.entropy_bits >= 1.0 else ("#d97706" if s.entropy_bits >= 0.4 else "#16a34a")
        cand_html = " ".join(
            f"<span class='cand'>{html.escape(repr(tok))} <b>{prob * 100:.1f}%</b></span>"
            for tok, prob in s.top_candidates[:4]
        )
        rows.append(
            f"<tr>"
            f"<td>{s.step}</td>"
            f"<td><code>{html.escape(repr(s.chosen_token))}</code></td>"
            f"<td>{s.chosen_prob * 100:.1f}%</td>"
            f"<td><span class='badge' style='background:{risk_color}'>{s.entropy_bits:.2f} bits</span></td>"
            f"<td>{cand_html}</td>"
            f"</tr>"
        )

    avg_ent = sum(s.entropy_bits for s in steps) / max(len(steps), 1)
    doc = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<title>Local LLM Logit &amp; Entropy Inspector</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 2rem; background: #0f172a; color: #e2e8f0; }}
  h1 {{ margin-bottom: 0.25rem; }}
  .meta {{ color: #94a3b8; margin-bottom: 1.5rem; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 0.65rem 0.85rem; border-bottom: 1px solid #334155; text-align: left; font-size: 0.9rem; }}
  th {{ background: #0f172a; color: #cbd5e1; }}
  .badge {{ color: #fff; padding: 0.2rem 0.5rem; border-radius: 999px; font-weight: 600; font-size: 0.8rem; }}
  .cand {{ display: inline-block; background: #334155; padding: 0.15rem 0.45rem; border-radius: 4px; margin-right: 0.35rem; font-size: 0.8rem; }}
</style>
</head>
<body>
  <h1>Local LLM Logit &amp; Entropy Inspector</h1>
  <div class="meta">
    Prompt: <code>{html.escape(prompt)}</code> | Temperature: <b>{temperature}</b> |
    Avg Entropy: <b>{avg_ent:.2f} bits</b> (높을수록 모델이 혼란/환각/가드레일 흔들림 상태)
  </div>
  <table>
    <thead>
      <tr><th>Step</th><th>Chosen Token</th><th>Prob</th><th>Entropy</th><th>Top Candidates</th></tr>
    </thead>
    <tbody>
      {"".join(rows)}
    </tbody>
  </table>
</body>
</html>
"""
    output_path.write_text(doc, encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4: Local LLM Logit & Entropy Inspector")
    parser.add_argument("--mode", choices=["local-mini", "api"], default="local-mini")
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--model", default="local-model")
    parser.add_argument("--prompt", default="질문: 현재 시간 알려줘\n답변:")
    parser.add_argument("--temperature", type=float, default=1.4)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument(
        "--out-html",
        type=Path,
        default=Path(__file__).resolve().parent / "logit_report.html",
    )
    args = parser.parse_args()

    if args.mode == "local-mini":
        steps = run_local_mini_analysis(args.prompt, args.temperature, args.max_tokens)
    else:
        steps = query_local_api(args.url, args.prompt, args.model, args.temperature, args.max_tokens)

    avg_ent = sum(s.entropy_bits for s in steps) / max(len(steps), 1)
    report_file = render_html_report(args.prompt, args.temperature, steps, args.out_html)

    print("=" * 84)
    print(f" [Logit Inspector] mode={args.mode} | temp={args.temperature} | 평균 엔트로피={avg_ent:.2f} bits")
    print("=" * 84)
    for s in steps[:8]:
        bar = "#" * int(round(s.chosen_prob * 20))
        print(
            f"  step {s.step:02d} | token={s.chosen_token!r:<8} | "
            f"prob={s.chosen_prob * 100:5.1f}% [{bar:<20}] | entropy={s.entropy_bits:.2f} bits"
        )
    print(f"\n  HTML 시각화 리포트 생성 완료: {report_file}")


if __name__ == "__main__":
    main()
