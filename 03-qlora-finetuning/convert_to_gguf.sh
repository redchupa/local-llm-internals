#!/usr/bin/env bash
# Phase 3: 병합된 Hugging Face 모델을 로컬 추론용 GGUF(Q4_K_M)로 변환하는 스크립트
#
# 사용법 (RTX 5070 Ti WSL2/Docker 환경):
#   bash 03-qlora-finetuning/convert_to_gguf.sh ./outputs/merged-hf-model ./outputs/model-q4km.gguf

set -euo pipefail

MERGED_HF_DIR="${1:-./outputs/merged-hf-model}"
OUT_Q4_GGUF="${2:-./outputs/custom-model-q4_k_m.gguf}"
OUT_F16_GGUF="${OUT_Q4_GGUF%.gguf}-f16.gguf"
LLAMA_DIR="${LLAMA_DIR:-./third_party/llama.cpp}"

echo "[1/2] Converting Hugging Face safetensors -> F16 GGUF..."
python3 "${LLAMA_DIR}/convert_hf_to_gguf.py" "${MERGED_HF_DIR}" \
  --outfile "${OUT_F16_GGUF}" \
  --outtype f16

echo "[2/2] Quantizing F16 GGUF -> Q4_K_M GGUF..."
"${LLAMA_DIR}/build-debug/bin/llama-quantize" "${OUT_F16_GGUF}" "${OUT_Q4_GGUF}" Q4_K_M

echo "Done! Quantized GGUF saved to: ${OUT_Q4_GGUF}"
