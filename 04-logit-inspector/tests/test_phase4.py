"""Unit tests for Phase 4 (Logit & Entropy Inspector)."""

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspector import (  # noqa: E402
    parse_openai_logprobs,
    render_html_report,
    run_local_mini_analysis,
    shannon_entropy_bits,
)


class TestPhase4LogitInspector(unittest.TestCase):
    def test_shannon_entropy_bits(self) -> None:
        # Certain distribution -> 0 bits
        self.assertAlmostEqual(shannon_entropy_bits([1.0, 0.0]), 0.0, places=5)
        # Uniform 2-way split -> 1.0 bit
        self.assertAlmostEqual(shannon_entropy_bits([0.5, 0.5]), 1.0, places=5)

    def test_parse_openai_logprobs(self) -> None:
        fake_resp = {
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {
                                "token": "Hello",
                                "logprob": math.log(0.8),
                                "top_logprobs": [
                                    {"token": "Hello", "logprob": math.log(0.8)},
                                    {"token": "Hi", "logprob": math.log(0.2)},
                                ],
                            }
                        ]
                    }
                }
            ]
        }
        parsed = parse_openai_logprobs(fake_resp)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].chosen_token, "Hello")
        self.assertAlmostEqual(parsed[0].chosen_prob, 0.8, places=4)
        self.assertGreater(parsed[0].entropy_bits, 0.7)

    def test_local_mini_and_html_report(self) -> None:
        steps = run_local_mini_analysis("질문: 현재 시간 알려줘\n답변:", temperature=1.2, max_new_tokens=6)
        self.assertEqual(len(steps), 6)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = render_html_report("test prompt", 1.2, steps, Path(tmpdir) / "report.html")
            html_text = out.read_text(encoding="utf-8")
            self.assertIn("Local LLM Logit", html_text)
            self.assertIn("bits</span>", html_text)


if __name__ == "__main__":
    unittest.main()
