"""Unit tests for MiniGPT (RMSNorm, RoPE, GQA, SwiGLU, Causal Mask, Generation)."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import MiniGPT, MiniGPTConfig  # noqa: E402


class TestMiniGPT(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.cfg = MiniGPTConfig(
            vocab_size=300,
            dim=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=32,
            hidden_dim=64,
        )
        self.model = MiniGPT(self.cfg)

    def test_forward_shapes_and_loss(self) -> None:
        idx = torch.randint(0, self.cfg.vocab_size, (2, 10))
        targets = torch.randint(0, self.cfg.vocab_size, (2, 10))
        logits, loss = self.model(idx, targets=targets)

        self.assertEqual(logits.shape, (2, 10, self.cfg.vocab_size))
        self.assertIsNotNone(loss)
        self.assertGreater(loss.item(), 0.0)

    def test_causal_mask_blocks_future_tokens(self) -> None:
        """앞쪽 토큰의 출력 로짓이 뒤쪽 토큰 변경에 영향을 받지 않아야 함."""
        self.model.eval()
        seq_a = torch.tensor([[10, 20, 30, 40, 50]])
        seq_b = torch.tensor([[10, 20, 30, 99, 120]])

        with torch.no_grad():
            logits_a, _ = self.model(seq_a)
            logits_b, _ = self.model(seq_b)

        # 위치 0, 1, 2는 입력이 같으므로 미래 토큰(3, 4)이 바뀌어도 결과가 동일해야 함
        self.assertTrue(torch.allclose(logits_a[:, :3, :], logits_b[:, :3, :], atol=1e-5))
        # 위치 3은 입력이 다르므로 결과가 달라야 함
        self.assertFalse(torch.allclose(logits_a[:, 3, :], logits_b[:, 3, :], atol=1e-5))

    def test_generate_with_trace(self) -> None:
        prompt = torch.tensor([[5, 12, 19]])
        out, traces = self.model.generate(
            prompt, max_new_tokens=6, temperature=0.5, top_k=5, return_trace=True
        )
        self.assertEqual(out.shape, (1, 9))
        self.assertEqual(len(traces), 6)
        for tr in traces:
            self.assertIn("chosen_id", tr)
            self.assertGreater(len(tr["top_candidates"]), 0)

    def test_sequence_length_limit_raises(self) -> None:
        too_long = torch.randint(0, self.cfg.vocab_size, (1, self.cfg.max_seq_len + 1))
        with self.assertRaises(ValueError):
            self.model(too_long)


if __name__ == "__main__":
    unittest.main()
