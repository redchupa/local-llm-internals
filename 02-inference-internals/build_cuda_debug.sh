#!/usr/bin/env bash
# Phase 2: llama.cpp CUDA Debug Build Script (for RTX 5070 Ti WSL2/Docker)
#
# Mini-PC (No NVIDIA GPU)에서는 GGML_CUDA=OFF 로 변경해 CPU/Vulkan 디버그 빌드가 가능합니다:
#   USE_CUDA=0 bash 02-inference-internals/build_cuda_debug.sh

set -euo pipefail

LLAMA_DIR="${LLAMA_DIR:-./third_party/llama.cpp}"
BUILD_DIR="${LLAMA_DIR}/build-debug"
USE_CUDA="${USE_CUDA:-1}"

if [ ! -d "${LLAMA_DIR}" ]; then
  echo "[1/3] Cloning llama.cpp into ${LLAMA_DIR}..."
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi

echo "[2/3] Configuring CMake Debug build (USE_CUDA=${USE_CUDA})..."
if [ "${USE_CUDA}" = "1" ]; then
  cmake -S "${LLAMA_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Debug \
    -DGGML_CUDA=ON \
    -DLLAMA_BUILD_TESTS=OFF
else
  cmake -S "${LLAMA_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Debug \
    -DGGML_CUDA=OFF \
    -DLLAMA_BUILD_TESTS=OFF
fi

echo "[3/3] Building llama-cli and llama-server..."
cmake --build "${BUILD_DIR}" --target llama-cli llama-server -j"$(nproc)"

cat <<'EOF'

Build complete! GDB로 추론 파이프라인(Prefill -> Decode)을 추적하려면:
  gdb --args ./third_party/llama.cpp/build-debug/bin/llama-cli -m model.gguf -p "Hello" -n 8
  (gdb) b llama_decode
  (gdb) run
  (gdb) bt
EOF
