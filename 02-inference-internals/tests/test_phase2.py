"""Unit tests for Phase 2 (GGUF Inspector & KV Cache Profiler)."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gguf_inspector import parse_gguf, security_audit_gguf, write_sample_gguf  # noqa: E402
from kv_cache_profiler import (  # noqa: E402
    COMMON_LOCAL_MODELS,
    calc_kv_cache_gb,
    max_concurrent_requests,
)


class TestPhase2InferenceInternals(unittest.TestCase):
    def test_gguf_clean_parse_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "clean.gguf"
            write_sample_gguf(path, malicious_template=False)
            report = parse_gguf(path)
            findings = security_audit_gguf(report)

        self.assertEqual(report.version, 3)
        self.assertEqual(report.tensor_count, 3)
        self.assertEqual(report.metadata["general.architecture"], "llama")
        self.assertFalse(any(f["severity"] == "HIGH" for f in findings))

    def test_gguf_ssti_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "malicious.gguf"
            write_sample_gguf(path, malicious_template=True)
            report = parse_gguf(path)
            findings = security_audit_gguf(report)

        high_findings = [f for f in findings if f["severity"] == "HIGH"]
        self.assertEqual(len(high_findings), 1)
        self.assertIn("SSTI", high_findings[0]["category"])

    def test_kv_cache_math_and_oom_limits(self) -> None:
        llama8b = COMMON_LOCAL_MODELS[0]
        # 2 * 32 * 8 * 128 * 8192 * 2 bytes = 1,073,741,824 bytes = exactly 1.0 GiB
        kv_fp16 = calc_kv_cache_gb(llama8b, n_ctx=8192, kv_type="FP16", batch_size=1)
        kv_q8 = calc_kv_cache_gb(llama8b, n_ctx=8192, kv_type="Q8_0", batch_size=1)
        self.assertAlmostEqual(kv_fp16, 1.0, places=5)
        self.assertAlmostEqual(kv_q8, 0.5, places=5)

        # 16GB VRAM - 4.9GB weights - 1.0GB overhead = 10.1GB -> 10 concurrent 8K FP16 requests
        self.assertEqual(max_concurrent_requests(llama8b, n_ctx=8192, vram_limit_gb=16.0, kv_type="FP16"), 10)


if __name__ == "__main__":
    unittest.main()
