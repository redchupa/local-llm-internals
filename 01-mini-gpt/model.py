"""Modern Decoder-only Transformer (Mini-GPT) implemented from scratch in PyTorch.

Llama 3 / Qwen / Mistral 계열 로컬 LLM의 4대 핵심 블록을 바닥부터 구현합니다:
1. RMSNorm        : 계산이 가볍고 안정적인 정규화
2. RoPE           : 회전 행렬을 이용한 상대 위치 인코딩 (Rotary Position Embedding)
3. GQA            : Query 헤드 여러 개가 적은 수의 KV 헤드를 공유해 VRAM(KV Cache) 절감
4. SwiGLU         : 게이트 활성함수 기반 피드포워드 네트워크

`forward(..., trace=True)` 옵션을 켜면 프롬프트가 모델 내부를 통과할 때
텐서 차원(Shape)이 각 층에서 어떻게 변하는지 한눈에 출력합니다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MiniGPTConfig:
    vocab_size: int = 320
    dim: int = 64
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: int = 2
    max_seq_len: int = 128
    hidden_dim: int = 192
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if (self.dim // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Llama 계열 표준)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def precompute_rope_cache(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE용 cos/sin 회전 테이블을 미리 계산합니다."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, freqs)  # (max_seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """입력 텐서 (B, n_heads, T, head_dim)에 2D 회전 위치 인코딩을 적용합니다."""
    seq_len = x.shape[2]
    cos_t = cos[:seq_len].unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim // 2)
    sin_t = sin[:seq_len].unsqueeze(0).unsqueeze(0)

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos_t - x_odd * sin_t
    out_odd = x_even * sin_t + x_odd * cos_t
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA) + Causal Mask."""

    def __init__(self, cfg: MiniGPTConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads

        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        trace: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape

        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if trace:
            print(f"    [GQA] Q shape: {tuple(q.shape)}, K/V shape: {tuple(k.shape)} (KV 헤드 {self.n_kv_heads}개로 절감)")

        # GQA: 적은 수의 KV 헤드를 Query 헤드 수에 맞게 반복 확장
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # Scaled Dot-Product Attention + Causal Mask (미래 토큰 참조 차단)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device), diagonal=1
        )
        scores = scores + causal_mask
        attn_weights = F.softmax(scores, dim=-1)

        out = torch.matmul(attn_weights, v)  # (B, n_heads, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.wo(out)


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    """Pre-Norm Decoder Block (RMSNorm -> GQA -> Residual -> RMSNorm -> SwiGLU -> Residual)."""

    def __init__(self, cfg: MiniGPTConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg.dim, cfg.hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        trace: bool = False,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, trace=trace)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MiniGPT(nn.Module):
    """Decoder-only Language Model (Mini-GPT)."""

    def __init__(self, cfg: MiniGPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        # Weight tying: 입력 임베딩과 출력 분류기 가중치 공유로 파라미터 절감
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_cache(
            head_dim=cfg.dim // cfg.n_heads,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        trace: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = idx.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.cfg.max_seq_len}"
            )

        if trace:
            print(f"  [1] Input Token IDs shape   : {tuple(idx.shape)}  (배치={bsz}, 토큰길이={seq_len})")

        x = self.tok_emb(idx)
        if trace:
            print(f"  [2] After Token Embedding   : {tuple(x.shape)}  (각 토큰이 {self.cfg.dim}차원 의미 벡터로 변환)")

        for layer_idx, layer in enumerate(self.layers):
            x = layer(x, self.rope_cos, self.rope_sin, trace=(trace and layer_idx == 0))
            if trace:
                print(f"  [3] After Transformer #{layer_idx + 1}    : {tuple(x.shape)}")

        x = self.final_norm(x)
        logits = self.lm_head(x)
        if trace:
            print(f"  [4] Output Logits (점수표)  : {tuple(logits.shape)}  (위치별 {self.cfg.vocab_size}개 어휘 점수)")

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 5,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[dict]]:
        """Autoregressive 루프로 한 토큰씩 다음 단어를 생성합니다."""
        self.eval()
        step_traces: list[dict] = []

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            logits, _ = self(idx_cond)
            last_logits = logits[:, -1, :]  # 마지막 위치의 다음 토큰 점수표 (B, V)

            if temperature <= 0.0:
                probs = F.softmax(last_logits, dim=-1)
                next_token = torch.argmax(probs, dim=-1, keepdim=True)
            else:
                scaled = last_logits / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, scaled.size(-1))
                    top_vals, _ = torch.topk(scaled, k)
                    scaled = scaled.masked_fill(scaled < top_vals[:, [-1]], float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            if return_trace:
                top_probs, top_ids = torch.topk(probs[0], k=min(5, probs.size(-1)))
                step_traces.append(
                    {
                        "chosen_id": int(next_token[0, 0].item()),
                        "top_candidates": [
                            (int(tid.item()), float(tp.item()))
                            for tid, tp in zip(top_ids, top_probs)
                        ],
                    }
                )

            idx = torch.cat([idx, next_token], dim=1)

        if return_trace:
            return idx, step_traces
        return idx
