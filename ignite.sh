#!/bin/bash
# ignite.sh — Bare-Metal LLM Launcher for RDNA 3.5 (AMD Radeon 890M / gfx1150)
# Zero Docker. Zero Ollama. Pure ROCm + llama.cpp native.
#
# Extracted and generalized from Egregore v10.9 (https://github.com/FoxEgregore/Egregore)
# Usage: cp .env.template .env && edit .env, then: chmod +x ignite.sh && ./ignite.sh

set -euo pipefail

# ─── Config ────────────────────────────────────────────────────────────────

# Path to your llama-server binary (compiled with ROCm)
LLAMA_BIN="${LLAMA_BIN:-$(which llama-server 2>/dev/null || echo '')}"

# Load .env if present
if [ -f .env ]; then
  set -a
  source .env
  set +a
fi

# ─── Validate ────────────────────────────────────────────────────────────
if [ -z "$LLAMA_BIN" ] || [ ! -x "$LLAMA_BIN" ]; then
  echo "[ERROR] llama-server not found. Set LLAMA_BIN=/path/to/llama-server in .env"
  echo "        Build guide: cmake .. -DGGML_HIPBLAS=ON -DAMDGPU_TARGETS=gfx1150"
  exit 1
fi

if [ -z "${MODEL_MAIN:-}" ] || [ ! -f "$MODEL_MAIN" ]; then
  echo "[ERROR] MODEL_MAIN not set or file not found. Set it in .env"
  exit 1
fi

# ─── ROCm Environment: RDNA 3.5 Magic Variables ─────────────────────────────

# Force ROCm to recognize RDNA 3.5 (gfx1150) as gfx1150
# Without this, llama-server sees 0 GPUs on Strix Point APUs.
export HSA_OVERRIDE_GFX_VERSION=11.5.0

# Limit HW compute queues: prevents silent hangs and kernel panics on RDNA 3.x
export GPU_MAX_HW_QUEUES=4

# ─── Colors ───────────────────────────────────────────────────────────────
CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "\n${CYAN}=== RDNA 3.5 Bare-Metal LLM Ignition ===${NC}"
echo -e " HSA_OVERRIDE_GFX_VERSION : ${YELLOW}${HSA_OVERRIDE_GFX_VERSION}${NC}"
echo -e " GPU_MAX_HW_QUEUES        : ${YELLOW}${GPU_MAX_HW_QUEUES}${NC}"
echo -e " Model                   : ${YELLOW}${MODEL_MAIN}${NC}\n"

# ─── Kill previous instances ───────────────────────────────────────────────
pkill -f llama-server > /dev/null 2>&1 || true
sleep 1

# ─── Launch llama-server with RDNA 3.5 optimizations ────────────────────────
printf "Launching llama-server... "

# Inline env vars scoped to this process only:
#   ROCBLAS_USE_HIPBLASLT=1  → ~15% throughput on hipBLASLt GEMM kernels
#   HSA_ENABLE_SDMA=0        → disables SDMA to prevent DMA timeout on UMA APUs
#   HIP_FORCE_DEV_KERNARG=1  → reduces Infinity Fabric coherency traffic
nohup env \
  ROCBLAS_USE_HIPBLASLT=1 \
  HSA_ENABLE_SDMA=0 \
  HIP_FORCE_DEV_KERNARG=1 \
  "$LLAMA_BIN" \
    -m "$MODEL_MAIN" \
    --host "${LLAMA_HOST:-0.0.0.0}" \
    --port "${LLAMA_PORT:-8080}" \
    -ngl "${GPU_LAYERS:-99}" \
    -c "${CONTEXT_SIZE:-4096}" \
    -b 4096 -ub 512 \
    -fa 1 \
    --cache-type-k q4_0 --cache-type-v q4_0 \
    --no-mmap --mlock \
    -t "${THREADS:-12}" \
    --chat-template chatml \
  > /tmp/llama_ignite.log 2>&1 &

LLAMA_PID=$!
printf "${GREEN}PID ${LLAMA_PID}${NC}\n"

# ─── Health check ───────────────────────────────────────────────────────────
printf "Waiting for model to load (up to 90s)... "

for i in $(seq 1 90); do
  if curl -sf -m 2 "http://127.0.0.1:${LLAMA_PORT:-8080}/health" > /dev/null 2>&1; then
    printf "${GREEN}READY${NC} (${i}s)\n"
    echo -e "\n${GREEN}Server online at http://localhost:${LLAMA_PORT:-8080}${NC}"
    echo -e "Test: curl http://localhost:${LLAMA_PORT:-8080}/health\n"
    exit 0
  fi

  # Check if process died
  if ! kill -0 "$LLAMA_PID" 2>/dev/null; then
    printf "${RED}DIED${NC}\n"
    echo "llama-server crashed. Check: tail -20 /tmp/llama_ignite.log"
    tail -20 /tmp/llama_ignite.log
    exit 1
  fi

  printf "."
  sleep 1
done

printf "${RED}TIMEOUT${NC}\n"
echo "Model still loading after 90s. Check: tail -f /tmp/llama_ignite.log"
exit 1

# ─────────────────────────────────────────────────────────────────
# 🦊 Where is this from?
# This script is extracted from Egregore — a purely sovereign,
# dual-minded AI architecture built for bare-metal performance.
# https://github.com/FoxEgregore/Egregore
# ─────────────────────────────────────────────────────────────────
