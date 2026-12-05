# RawMetal

A native C++20 / Objective-C++ / Metal LLM inference engine for **Apple Silicon (M1–M5)** with **zero runtime dependencies** (no Python, no MLX runtime, no `sudo sysctl`, works with **SIP ON**).

Loads your existing **GGUF**, **HuggingFace / MLX safetensors**, and **Ollama** models zero-copy straight from disk (`20 ms – 1.4 s` startup) across **GPU (Metal 3 + Metal 4 MPP/NAX)**, **Apple Neural Engine (`h13g`–`h17g`)**, and a **wired NVMe SSD MoE streaming arena** capable of running 125B-parameter models at 40+ tok/s on a 48 GB MacBook Pro.

> **Upstream attribution:** Originally forked from the MIT-licensed [`mometal`](https://github.com/tinjakr/mometal) (`f5ff330`) by Rijad Tinjak (starmo.ai), adding native GGUF (`17` GGML quant formats), `Gemma 4` (GGUF + MLX), `Qwen4-35B-A3B` & `Qwen3.8-Flash-Next` (`qwen4exp`), `Qwen3.5/3.8` MoE + Ollama NVFP4, wired SSD expert streaming + PLE offload, DFlash2/MTP/PLD speculative decoding, and `Apple10` (M5 Max NAX) Metal 4 kernels. See [NOTICE](NOTICE).

---

## Highlights

- **125B `Qwen3.8-Flash-Next` (`70.6 GiB`) on a 48 GB MacBook Pro (M5 Max):** `llama.cpp` crashes with `kIOGPU...OutOfMemory`; `rawmetal` boots in **`~1.4 s`** and streams at **`402 tok/s` prefill (`pp2048`)** and **`36.3 tok/s` (`M=1`) / `40.7–47.3 tok/s` (`+ DFlash2`)**.
- **Faster than official LM Studio MLX-NAX (`1.13.1`) on M5 Max:**
  - `gemma-4-26B-A4B-it-MLX-4bit`: **`3,282 / 3,077 tok/s`** prefill (**+55.5%** at `pp2048`), **`121.6–127.6 tok/s`** decode (**+18%..+26%**), **`0.94 s`** warm load (**6.7× faster**).
  - `Qwen3.8-27B-MLX-4bit`: **`753.8 / 790.2 tok/s`** prefill with Metal 4 NAX + M5 ANE (**+35.4%**), **`26.6–27.7 tok/s`** decode (**+10%..+17%**), **`0.17–0.73 s`** load (**11–50× faster**).
- **Faster decode than native `llama.cpp` (Metal 4 NAX, `-ngl 99 -fa 1`) on every tested GGUF model** across both **M1 Max (64 GB)** and **M5 Max (48 GB)** — including **`Qwen4-35B-A3B`** at **`96.5 tok/s` (`M=1`) / `146.3 tok/s` (built-in MTP, ~2× `llama.cpp`)** using only **`23 GiB` RAM** via `PLE(SSD+LRU)`.
- **Zero-copy model discovery (`rawmetal models`):** Instantly scans your existing Ollama, LM Studio, HuggingFace Hub, and local `.gguf` directories and prints ready-to-run commands with zero weight duplication.
- **OpenAI- and Anthropic-compatible HTTP server** (`rawmetal serve`) with SSE streaming, reasoning-channel splitting (`<channel|>` / `<think>`), RAM snapshot prefix caching, and disk-backed `MICACHE3` checkpoints.

---

## Supported Architectures & Formats

| Architecture Family | Example Models | Formats | Speculative Decode | Extra Accelerators |
|---|---|---|---|---|
| **Gemma 4** (`gemma4`) | `Gemma 4 26B-A4B MoE`, `31B Dense`, `E2B` / `E4B` (Shared-KV + PLE) | GGUF (all GGML quants), **HF/MLX safetensors (`Q4`/`Q8`)**, Ollama GGUF | PLD (`SuffixCache`) | Metal 4 NAX/MPP (`BM=64` MLX, `BM=32` GGUF), Apple7 `simdgroup` MoE & GEMM, FP16/Q8_0 KV |
| **Qwen 4 / Flash-Next** (`qwen4exp`) | `Qwen4-35B-A3B` (`UD-Q4_K_XL` + MTP), `Qwen3.8-Flash-Next` (`125B-A5B` `IQ1..Q8`) | Single & multi-shard GGUF (`17` GGML formats) | Native GGUF **MTP** (embedded & sidecar), **DFlash2** (`DF2P` + Cyrillic/EN vocab + BTV tree), **PLD** | Wired NVMe **SSD expert streaming** (`--expert-cache-gb auto`), `PLE(SSD+LRU)`, `HC-Q8`, `MICACHE3`, optional ANE `shexp` |
| **Qwen 3.5 / 3.6 / 3.8** (`qwen35`, `qwen35moe`, `qwen3_5`) | `Qwen3.8-27B` (MLX/NVFP4), `Qwen3.5/3.6-35B-A3B`, `Ornith-1.5-9B/35B`, `OmniCoder-9B` | HF/MLX safetensors, **Ollama NVFP4** zero-copy, GGUF, Ollama GGUF | Built-in **MTP**, **DFlash2**, **PLD** | **Apple Neural Engine (`h13g`–`h17g`)** prefill (SIP ON & single-copy ANE-Share), 2-pass 50.6 TFLOPS NAX (`128×64`), SSD MoE streaming, Vision (dense) |
| **Inkling 2** (`inkling2_loop`) | `Inkling 2 Mini` | HF safetensors | Built-in **MTP** | Native NVFP4 Metal kernels |

### Honest Limitations (Not Yet Supported)
- Architectures outside the 4 families above (**Llama 3/4, DeepSeek-V3/V4, Mistral, GLM-4/5, Qwen 2.5/3, Nemotron**) are not supported yet.
- **Gemma 4 Vision** (`vision_tower`) is currently skipped on load (text-only; vision is supported on Qwen 3.8 dense).
- HTTP server currently handles **one active request at a time** (no multi-user continuous batching yet).
- Metal 4 NAX/MPP paths require **macOS 26+** on Apple Silicon (M1–M5); older macOS falls back to Metal 3 kernels.

---

## Quick Start

### Requirements
- Apple Silicon Mac (**M1 / M2 / M3 / M4 / M5**), **macOS 26+** recommended (for Metal 4 MPP/NAX)
- Build from source: Xcode Command Line Tools + `cmake` (`brew install cmake`). Optional offline `.metallib` precompilation uses `xcodebuild -downloadComponent MetalToolchain` (falls back automatically to runtime Metal shader cache if absent).

### Build from Source

```bash
git clone https://github.com/anarh1st47/rawmetal.git
cd rawmetal
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure   # 5/5 synthetic Metal E2E suites (~20–35 s)
```

### Install via Homebrew (or Release Archive)

```bash
# Build a self-contained relocatable macOS arm64 tarball (bin/rawmetal + share/rawmetal/shaders/):
./scripts/package_release.sh v0.9.0-beta

# Or install via Homebrew formula (update URL/sha256 in Formula/rawmetal.rb after tagging a release):
brew install --HEAD ./Formula/rawmetal.rb
```

### Run Models Already on Your Mac

```bash
# 1. Discover local Ollama, LM Studio, HF, and GGUF models with RAM-fit diagnostics
./build/rawmetal models

# 2. Interactive chat with Gemma 4 (GGUF or MLX directory)
./build/rawmetal chat --model /path/to/gemma-4-26B-A4B-it-MLX-4bit
./build/rawmetal chat --model ollama://gemma4-uncensored:latest

# 3. Qwen4-35B-A3B with built-in MTP (146 tok/s on M5 Max, 23 GiB RAM)
./build/rawmetal chat --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --mtp auto

# 4. 125B Qwen3.8-Flash-Next on 48 GB Mac via automatic SSD streaming + DFlash2
./build/rawmetal chat \
  --model /path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --dflash /path/to/dflash2

# 5. OpenAI / Anthropic compatible server (default http://127.0.0.1:8080)
./build/rawmetal serve --model ollama://ornith-1.5:35b --port 8080

# 6. Pre-build CoreML ANE weights for dense Qwen3.5/3.8 prefill acceleration (SIP ON)
./build/rawmetal build-ane --model /path/to/Qwen3.8-27B-MLX-4bit
```

---

## Benchmarks

All numbers below are measured directly on hardware with **SIP enabled**, **no `sysctl` changes**, greedy `T=0`, and verified for accuracy via `eval-ppl` KL divergence and `ctest` (**5/5 PASS** on both M1 Max and M5 Max). Reproduce on your own machine with `./benchmarks/repro_h2h.sh --model <path>`.

### 1. Apple M5 Max (`Mac17,6`, 40 GPU cores, 18 CPU cores, 48 GB RAM, macOS 26.5.1, Metal 4 NAX, SIP ON)

#### MLX Models vs Official LM Studio MLX-NAX (`1.13.1`)

| Model / Metric (`--no-pld`) | LM Studio MLX-NAX `1.13.1` | `rawmetal` GPU-only NAX | `rawmetal` GPU NAX + ANE (`h17g`) | vs LM Studio |
|---|---:|---:|---:|---:|
| **`gemma-4-26B-A4B-it-MLX-4bit`** (15.65 GiB) | | | | |
| Warm Load | `6.32 s` | **`0.94 s`** | — | **6.7× faster** |
| Prefill `pp48` (`39t` LMS) / `pp512` (`590t` LMS) / `pp2048` (`2269t` LMS) | `573.5` / `3,138.3` / `1,978.2` | **`1,007.9`** / **`3,282.0`** / **`3,076.5 tok/s`** | — | **+76% / +4.6% / +55.5%** |
| Decode (`code` 200t / `@512` / `@2048`) | `105.7` / `102.2` / `83.1` | **`127.6`** / **`121.6`** / **`104.6 tok/s`** | — | **+19%..+26%** |
| **`Qwen3.8-27B-MLX-4bit`** (13.43 GiB, 64L dense) | | | | |
| Warm Load | `8.47 s` | **`0.17–0.24 s`** | **`0.73 s`** (cached `hf4`) | **11.5–50× faster** |
| Prefill `pp512` (`627t` LMS) / `pp2048` (`2306t` LMS) | `630.8` / `583.6` | `613.3` / **`594.3 tok/s`** | **`753.8`** / **`790.2 tok/s`** | **+19.5% / +35.4%** (GPU+ANE) |
| Decode (`@512` / `@2048`) | `24.30` / `23.76` | **`26.6–27.7`** / **`26.5 tok/s`** | **`27.3`** / **`27.5 tok/s`** | **+9.3%..+16.6%** |

#### GGUF Models vs Native `llama.cpp` (`MTLGPUFamilyMetal4`, `has tensor = true` NAX, `-ngl 99 -fa 1`)

| Model (GGUF, M5 Max 48 GB) | `llama.cpp` `pp48 / pp512 / pp2048` | `rawmetal` `pp48 / pp512 / pp2048` | `llama.cpp` `tg` | `rawmetal` `tg` (`M=1` / Spec) | vs `llama.cpp` (`pp` / `tg`) |
|---|---:|---:|---:|---:|---:|
| **`omnicoder-9b-Q4_K_M`** (5.34 GiB) | `702.8` / `2,254.5` / `2,226.1` | **`762.0`** / **`2,584.6`** / **`2,561.0`** | `73.47` | **`86.96 tok/s`** | **+8..+15%** / **+18.4%** |
| **`ornith-1.5-35b`** (20.22 GiB MoE) | `700.2` / **`2,766.2`** / `2,754.4` | **`910.9`** / `2,702.2` / **`3,058.0`** | `120.21` | **`149.90 tok/s`** | **+11..+30%** (`98%` @512) / **+24.7%** |
| **`gemma4-31b-q5_k_m`** (20.35 GiB Dense) | **`205.5`** / **`552.5`** / `494.2` | `155.4` / `517.0` / **`534.1`** | `17.94` | **`18.86 tok/s`** | `76–94%` (**+8.1%** @2048) / **+5.1%** |
| **`gemma4-26b-a4b-q8_0`** (25.02 GiB MoE) | **`778.8`** / **`3,250.7`** / **`3,109.3`** | `671–716` / `3,159–3,216` / `2,890–3,040` | `74.6–81.6` | **`88.0–99.6 tok/s`** | `93–99%` (`512`/`2048`) / **+8..+22%** |
| **`Qwen4-35B-A3B UD-Q4_K_XL`** (33.8 GiB disk, `23.0 GiB` RAM) | `472.6` / `1,811.7` / `1,769.4` | **`701.3`** / **`2,090.0`** / **`2,108.0`** | `74.75` | **`96.45`** (`M=1`) / **`146.3 tok/s`** (MTP) | **+15..+48%** / **+29% (`M=1`) – 1.96× (MTP)** |
| **`Qwen3.8-Flash-Next 125B`** (`70.6 GiB` > 48 GB RAM!) | **OOM crash** | **`184.5`** (`512`) / **`402.2`** (`2048`, 30G arena) | **OOM crash** | **`36.26`** (`M=1`) / **`40.7–47.3 tok/s`** (`+DF2`) | **Runs 125B on 48 GB** (`0.95–1.9 s` load) |

### 2. Apple M1 Max (32 GPU cores, 64 GB RAM, 400 GB/s, macOS 26.4.1, SIP ON)

| Model | `llama.cpp` `pp512` | `rawmetal` `pp512` | `llama.cpp` `tg128` | `rawmetal` `tg` (`M=1` / Spec) | vs `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| **`Qwen3.8-Flash-Next 125B IQ3_XXS`** (Resident 64 GB) | `311.1` | **`329.1`** (`pp2048`: `319.2`) | `25.7–26.1` | **`34.9`** (`M=1`) / **`42.3–58.9`** (`+DF2+PLD+Tree`) | **+6%** / **1.35×–2.28×** |
| **`Qwen4-35B-A3B UD-Q4_K_XL`** | `354.8` | **`604.8–617.2`** | `43.96` | **`63.9–67.6`** (`M=1`) / **`72.0–86.0`** (MTP) | **1.74×** / **1.45×–1.96×** |
| **`Gemma 4 31B Dense Q5_K_M`** | `101.1` | **`129.8`** (`pp48`: `81.4`) | `9.13` | **`11.5–12.1`** (`M=1`) / **`12.4–19.6`** (PLD) | **1.28×** / **1.26×–2.15×** |
| **`Gemma 4 26B-A4B MoE Q8_0`** | `973.0` | **`913–966`** (`pp2048`: **`889.6`** vs `841`) | `53.60` | **`59.7–64.6`** (`M=1`) / **`66.0–88.4`** (PLD) | **~1.00× (`+5.8%` @2048)** / **1.11×–1.65×** |
| **`ornith-1.5:35b` (`qwen35moe`)** | `892.9` | **`925.8–965.0`** (`pp2048`: `1,048.9`) | `73.50` | **`101.2 tok/s`** | **+4..+8%** / **+37.7%** |
| **`omnicoder-9b` / `ornith-1.5:9b`** (GPU+ANE) | `487.9` | **`747.5–764.4`** | `43.13` | **`60.6–60.9 tok/s`** | **1.53×–1.57×** / **1.41×** |

---

## Accuracy & Verification

Every fast path (Metal 4 NAX/MPP prefill, `HC-Q8`, BF16 GDN, speculative verify) is validated against FP32 / `M=1` reference logits via `rawmetal eval-ppl` and automated synthetic Metal tests (`ctest`):

- **`ctest --test-dir build --output-on-failure`:** **5/5 PASS** on both M1 Max and M5 Max (`wave0_regression`, `e2e_synthetic`, `flashnext_kernels`, `flashnext_e2e`, `gemma4_e2e` including Dense Q5K/Q6K, MoE Q8_0, Shared-KV+PLE, and MLX Q4/Q8 safetensors).
- **`gemma-4-26B-A4B-it-MLX-4bit` (`BM=64` NAX-PF vs FP32 `NO_PF` on M5 Max):** `mean_kl = 0.001257`, `median_kl = 0.000000`, `top1_agree = 100.00%` (155 scored tokens), bit-exact `PLD == M=1`.
- **`Qwen3.8-27B-MLX-4bit` (2-pass 50.6 TFLOPS NAX vs Metal 3 ref on M5 Max):** `mean_kl = 0.000047`, `median_kl = 0.000003`, `top1_agree = 100.00%`, 100% character-for-character greedy parity (`331/331` chars).
- **`Gemma 4 31B Dense` & `26B-A4B MoE` GGUF:** 100% greedy parity vs `llama.cpp`, `mean_kl = 0.000005` (`31B`), `median_kl = 0.000035` (`26B-A4B`).

---

## CLI Reference

```bash
rawmetal models                                     # Scan local Ollama/LM Studio/HF/GGUF models
rawmetal chat   --model <path-or-ollama://...>      # Interactive chat
rawmetal run    --model <path> --prompt "..."       # Single-turn generation (--temp 0 --max-tokens 256)
rawmetal serve  --model <path> --port 8080          # OpenAI (/v1/chat/completions) & Anthropic (/v1/messages) API
rawmetal bench  --model <path> --prompt-tokens 512  # Prefill & decode throughput benchmark
rawmetal eval-ppl --model <path> --tokens-file ...  # Perplexity & KL divergence verification
rawmetal build-ane --model <path>                   # Build CoreML ANE prefill cache (SIP ON)
```

Key tuning flags:
- `--kv-bits 8|16` (defaults to `16` on Gemma 4, `8` on Qwen)
- `--mtp auto|off|<path>` and `--mtp-depth N`
- `--dflash auto|off|<dir>` and `--no-pld`
- `--expert-cache-gb auto|0|<N>` and `--expert-pack` (SSD MoE streaming arena)
- `--ane-models auto|off|<dir>` and `--no-ane-share` (SIP-safe CoreML ANE prefill)
- `--cache-dir <dir>` (disk-backed `MICACHE3` prefix/state cache)

---

## License

Copyright 2026 Dmitrii Nikolaev. Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Originally forked from [tinjakr/mometal](https://github.com/tinjakr/mometal) (`f5ff330`, `Copyright (c) 2026 Rijad Tinjak (starmo.ai)`, MIT License — notice preserved in [NOTICE](NOTICE)).
