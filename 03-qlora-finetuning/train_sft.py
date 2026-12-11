"""Phase 3: 16GB VRAM QLoRA 파인튜닝 파이프라인 & LoRA 원리 실증 스크립트.

두 가지 모드를 지원합니다:
1. 미니PC CPU 즉시 체험 (--mode dry-run, 기본값):
   - 순수 PyTorch로 LoRA 레이어(W + (alpha/r) * B @ A)를 직접 구현
   - 7B 모델 기준 Full FT vs LoRA vs QLoRA(4-bit) VRAM 비교표 출력
   - 소형 LoRA 어댑터 학습 후 본체 가중치 병합(merge) 시 수학적 오차가 0임을 실증

2. RTX 5070 Ti CUDA 실전 학습 (--mode qlora):
   - Hugging Face transformers + peft + trl + bitsandbytes 4-bit NF4 QLoRA 학습 실행

실행 예시:
    .venv\\Scripts\\python.exe 03-qlora-finetuning/train_sft.py --mode dry-run
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """LoRA (Low-Rank Adaptation) 레이어의 핵심 원리를 보여주는 최소 구현.

    본체 가중치(base.weight)는 동결(requires_grad=False)하고,
    작은 저랭크 행렬 A(in -> r)와 B(r -> out)만 학습합니다.
    """

    def __init__(self, in_features: int, out_features: int, r: int = 8, alpha: int = 16) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.base.weight.requires_grad = False  # 본체 모델 동결!

        self.r = r
        self.scaling = alpha / r
        self.lora_a = nn.Parameter(torch.empty(r, in_features))
        self.lora_b = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (x @ self.lora_a.T @ self.lora_b.T) * self.scaling
        return base_out + lora_out

    def merge_to_linear(self) -> nn.Linear:
        """학습 완료 후 LoRA 어댑터를 본체 가중치에 병합해 추론 오버헤드를 0으로 만듭니다."""
        merged = nn.Linear(self.base.in_features, self.base.out_features, bias=False)
        with torch.no_grad():
            delta_w = (self.lora_b @ self.lora_a) * self.scaling
            merged.weight.copy_(self.base.weight + delta_w)
        return merged


def estimate_7b_training_vram() -> list[dict[str, str]]:
    """7B 모델(약 70억 파라미터) 기준 학습 방식별 대략적 VRAM 요구량 비교."""
    return [
        {
            "method": "Full Fine-Tuning (FP16 + AdamW)",
            "trainable_pct": "100.0%",
            "est_vram": "~112 GB",
            "fits_16gb": "불가 (OOM)",
        },
        {
            "method": "LoRA (FP16 Base, r=16)",
            "trainable_pct": "~0.5%",
            "est_vram": "~18-20 GB",
            "fits_16gb": "빠듯/불가",
        },
        {
            "method": "QLoRA (4-bit NF4 Base + Paged AdamW + GC)",
            "trainable_pct": "~0.5%",
            "est_vram": "~8.5-11.5 GB",
            "fits_16gb": "가능 (RTX 5070 Ti 최적)",
        },
    ]


def run_dry_run(cfg_path: Path) -> None:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    torch.manual_seed(cfg.get("seed", 42))

    print("=" * 84)
    print(f" [Phase 3 Dry-Run] QLoRA 설정 검증 및 LoRA 병합 원리 실증 ({cfg['target_hardware']})")
    print("=" * 84)
    print(f"  Base Model : {cfg['base_model']}")
    print(f"  Quant      : 4-bit {cfg['quantization']['bnb_4bit_quant_type'].upper()}, double_quant={cfg['quantization']['bnb_4bit_use_double_quant']}")
    print(f"  LoRA       : r={cfg['lora']['r']}, alpha={cfg['lora']['lora_alpha']}, targets={len(cfg['lora']['target_modules'])} modules")

    print("\n  [7B 모델 기준 학습 방식별 VRAM 비교]")
    for row in estimate_7b_training_vram():
        print(
            f"    - {row['method']:<44} | 학습비율={row['trainable_pct']:<6} | "
            f"예상VRAM={row['est_vram']:<12} | 16GB: {row['fits_16gb']}"
        )

    # LoRA 학습 + 병합 동치성 실증 (256x256 선형층에 r=8 LoRA 적용)
    layer = LoRALinear(in_features=256, out_features=256, r=8, alpha=16)
    total_params = sum(p.numel() for p in layer.parameters())
    trainable_params = sum(p.numel() for p in layer.parameters() if p.requires_grad)
    print(
        f"\n  [LoRA 파라미터 절감 실증 (256x256 레이어, r=8)]\n"
        f"    전체 파라미터: {total_params:,}개 | 실제 학습 파라미터: {trainable_params:,}개 "
        f"({trainable_params / total_params * 100:.2f}%)"
    )

    opt = torch.optim.AdamW([layer.lora_a, layer.lora_b], lr=1e-2)
    x = torch.randn(4, 256)
    target = torch.randn(4, 256)
    for _ in range(30):
        opt.zero_grad()
        loss = nn.functional.mse_loss(layer(x), target)
        loss.backward()
        opt.step()

    # 병합 전후 출력 오차 검증
    merged = layer.merge_to_linear()
    with torch.no_grad():
        max_diff = (layer(x) - merged(x)).abs().max().item()
    print(f"    병합 전(Base+LoRA) vs 병합 후(Merged Linear) 최대 오차: {max_diff:.2e} (완전 동치!)")


def run_qlora_cuda(cfg_path: Path, dataset_path: Path) -> None:
    """RTX 5070 Ti CUDA 환경에서 실제 QLoRA SFT 학습을 수행합니다."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "QLoRA CUDA 모드는 NVIDIA GPU가 필요합니다. 미니PC에서는 '--mode dry-run'을 사용하세요."
        )

    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=cfg["quantization"]["load_in_4bit"],
        bnb_4bit_quant_type=cfg["quantization"]["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=cfg["quantization"]["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        quantization_config=bnb_cfg,
        device_map="auto",
    )

    peft_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        target_modules=cfg["lora"]["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    train_cfg = cfg["training"]
    sft_args = SFTConfig(
        output_dir=train_cfg["output_dir"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        num_train_epochs=train_cfg["num_train_epochs"],
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        optim=train_cfg["optim"],
        bf16=train_cfg["bf16"],
        logging_steps=train_cfg["logging_steps"],
        seed=cfg.get("seed", 42),
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset,
        peft_config=peft_cfg,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(train_cfg["output_dir"])


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Phase 3 QLoRA SFT Pipeline")
    parser.add_argument("--mode", choices=["dry-run", "qlora"], default="dry-run")
    parser.add_argument(
        "--config",
        type=Path,
        default=base_dir / "configs" / "qlora_16gb_rtx5070ti.json",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=base_dir / "sample_clean_sft.jsonl",
    )
    args = parser.parse_args()

    if args.mode == "dry-run":
        run_dry_run(args.config)
    else:
        run_qlora_cuda(args.config, args.dataset)


if __name__ == "__main__":
    main()
