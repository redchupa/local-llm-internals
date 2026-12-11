"""Unit tests for Phase 3 (Dataset Poisoning Scanner & LoRA Weight Merging)."""

import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prepare_dataset import SAMPLE_RECORDS, prepare_clean_dataset, scan_for_poisoning  # noqa: E402
from train_sft import LoRALinear  # noqa: E402


class TestPhase3QLoRA(unittest.TestCase):
    def test_poisoning_scanner_detects_backdoor(self) -> None:
        alerts = scan_for_poisoning(SAMPLE_RECORDS)
        high_alerts = [a for a in alerts if a["severity"] == "HIGH"]
        self.assertEqual(len(high_alerts), 1)
        self.assertEqual(high_alerts[0]["index"], "3")

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "clean.jsonl"
            cleaned, _ = prepare_clean_dataset(SAMPLE_RECORDS, out, drop_high_risk=True)
            self.assertEqual(len(cleaned), len(SAMPLE_RECORDS) - 1)
            self.assertTrue(out.exists())

    def test_lora_merge_mathematical_equivalence(self) -> None:
        torch.manual_seed(42)
        layer = LoRALinear(in_features=64, out_features=32, r=4, alpha=8)
        # Simulate non-zero trained lora_b
        with torch.no_grad():
            layer.lora_b.normal_(0.0, 0.1)

        x = torch.randn(3, 64)
        merged = layer.merge_to_linear()

        with torch.no_grad():
            out_unmerged = layer(x)
            out_merged = merged(x)

        self.assertTrue(torch.allclose(out_unmerged, out_merged, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
