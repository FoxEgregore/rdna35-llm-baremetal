# rdna35-llm-baremetal

> **How I tamed the AMD Radeon 890M for AI: the definitive bare-metal ROCm setup for RDNA 3.5 (gfx1150) without Docker.**

Running local LLMs on a recent AMD APU/GPU (Radeon 890M, 780M, 760M) on Linux is notoriously painful. Drivers conflict, ROCm can't detect the GPU, `llama.cpp` crashes with obscure allocation errors, and every guide online is either outdated or Docker-based.

This repo contains the exact launch script and environment variables extracted from **Egregore v10.9** — a production bare-metal AI system running 24/7 on a Minisforum X1 Pro (Ryzen AI 9 HX 370, Radeon 890M, 128GB RAM, CachyOS).

---

## Hardware Target

| Component | Spec |
|-----------|------|
| APU | AMD Ryzen AI 9 HX 370 (Strix Point) |
| iGPU | Radeon 890M — **RDNA 3.5 / gfx1150** |
| RAM | 128GB DDR5 (16-32GB allocated to UMA/iGPU) |
| OS | CachyOS (Arch-based, kernel 6.12+) |
| ROCm | 6.3+ |
| llama.cpp | Compiled from source with ROCm/HIP |

---

## The Magic Variables (and why they work)

```bash
export HSA_OVERRIDE_GFX_VERSION=11.5.0
```
**Why:** ROCm doesn’t officially list gfx1150 (RDNA 3.5) in its support matrix yet.
Without this override, `rocm-smi` and `llama-server` can’t enumerate the GPU.
`11.5.0` maps to the RDNA 3.5 architecture and unlocks all HIP kernels.

```bash
export GPU_MAX_HW_QUEUES=4
```
**Why:** Limits the number of hardware compute queues. Without this, some RDNA 3.x
APUs oversubscribe queues and cause silent hangs or kernel panics under heavy load.

```bash
ROCBLAS_USE_HIPBLASLT=1
```
**Why:** Forces rocBLAS to use the hipBLASLt backend (more efficient GEMM kernels
for small batch sizes typical in LLM inference). ~15% throughput improvement on 890M.

```bash
HSA_ENABLE_SDMA=0
```
**Why:** Disables SDMA (System DMA) engines for memory copies. On RDNA 3.x APUs
with UMA, SDMA can cause DMA timeout errors when the iGPU and CPU compete for
bandwidth. Disabling it forces copies through shader engines — slower per-copy
but rock-solid stable.

```bash
HIP_FORCE_DEV_KERNARG=1
```
**Why:** Forces kernel arguments to be stored in device memory instead of host
memory. On APUs with shared RAM this reduces coherency traffic on the Infinity Fabric
and prevents rare SIGBUS faults during multi-batch inference.

---

## `ignite.sh` — The Launch Script

See [`ignite.sh`](./ignite.sh) for the full ready-to-use script.

Quick start:
```bash
# 1. Set your model paths in .env
cp .env.template .env
# Edit .env with your GGUF model paths

# 2. Launch llama-server with RDNA 3.5 optimizations
chmod +x ignite.sh
./ignite.sh

# 3. Test
curl http://localhost:8080/health
```

---

## Build llama.cpp for ROCm (RDNA 3.5)

```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
mkdir build && cd build

cmake .. \
  -DGGML_HIPBLAS=ON \
  -DAMDGPU_TARGETS=gfx1150 \
  -DCMAKE_BUILD_TYPE=Release

make -j$(nproc) llama-server
```

> If `gfx1150` is not recognized by your ROCm version, try `-DAMDGPU_TARGETS=gfx1100`
> as a fallback (RDNA 3.0 kernels work on RDNA 3.5 with minor perf loss).

---

## Performance Baseline (Radeon 890M, 16GB UMA)

| Model | Quant | TG (tok/s) | PP (tok/s) |
|-------|-------|-----------|----------|
| Qwen3-8B | Q4_K_M | ~28 | ~180 |
| Qwen3-4B | Q4_K_M | ~55 | ~320 |
| Qwen3-30B-A3B (MoE) | Q4_K_M | ~18 | ~95 |

Key constraint: **128 GB/s memory bandwidth** (UMA shared). All inference is bandwidth-bound, not compute-bound.

---

## Troubleshooting

**`No GPU found` or `hsa_init() failed`**
→ Check: `rocm-smi`. If empty, the GPU isn’t enumerating. Ensure `HSA_OVERRIDE_GFX_VERSION=11.5.0` is exported and your user is in the `render` and `video` groups.

**`Aborted (core dumped)` on first inference**
→ Usually a VRAM allocation issue. Reduce `-c` (context size) or `-ngl` (layers offloaded). Start with `-ngl 20` and increase gradually.

**Kernel hang / system freeze under load**
→ Set `HSA_ENABLE_SDMA=0`. SDMA race condition on APU UMA. Always.

**Poor throughput (<10 tok/s on 8B)**
→ Enable `ROCBLAS_USE_HIPBLASLT=1` and recompile llama.cpp with `-DAMDGPU_TARGETS=gfx1150`.

---

## .env.template

```bash
# Model paths (absolute paths to GGUF files)
MODEL_MAIN=/path/to/your-model-Q4_K_M.gguf

# Server config
LLAMA_HOST=0.0.0.0
LLAMA_PORT=8080
CONTEXT_SIZE=4096
GPU_LAYERS=99
THREADS=12
```

---

> ## 🦊 Where is this from?
> 
> This script is extracted and generalized from **[Egregore](https://github.com/FoxEgregore/Egregore)** — a purely sovereign, dual-minded AI architecture built for bare-metal performance on AMD hardware.
> 
> Egregore runs **PRAXIS** (Qwen3-8B, GPU) + **LOGOS** (Qwen3-30B MoE, CPU) + **EMBEDDING** (Nomic-Embed) as independent OS processes connected via ZeroMQ and Shared Memory — no Docker, no Ollama, no cloud.
> 
> **[Follow @FoxEgregore on GitHub](https://github.com/FoxEgregore) to be notified of the full release.**
