<div align="center">

# RawMetal

**Native C++20 / Objective-C++ / Metal LLM inference engine for Apple Silicon — zero runtime dependencies, SIP ON.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-0ea5e9.svg)](LICENSE)
[![CI](https://github.com/anarh1st47/rawmetal/actions/workflows/ci.yml/badge.svg)](https://github.com/anarh1st47/rawmetal/actions/workflows/ci.yml)
[![Platform: macOS Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon%20(M1%E2%80%93M5%2B)-111827.svg)](#requirements)
[![Release](https://img.shields.io/badge/release-v0.9.0--beta-10b981.svg)](CHANGELOG.md)
[![APIs](https://img.shields.io/badge/APIs-OpenAI%20%C2%B7%20Anthropic-6366f1.svg)](#using-with-coding-agents)

[Live Demo](#live-demo) · [Benchmarks](#benchmarks) · [Architecture](#how-it-works) · [Supported Models](#supported-architectures--formats) · [Accuracy](#accuracy--verification) · [Quick Start](#quick-start) · [Coding Agents](#using-with-coding-agents) · [CLI](#cli-reference)

<br>

| Peak Decode (M5 Max) | 125B on 48 GB Mac | Zero-Copy Load | Runtime Dependencies |
|:---:|:---:|:---:|:---:|
| **`146.3 tok/s`**<br><sub>`Qwen4-35B-A3B` + MTP (`~2× llama.cpp`)</sub> | **`40.7–47.3 tok/s`**<br><sub>`70.6 GiB` MoE via wired NVMe arena</sub> | **`0.17 – 1.4 s`**<br><sub>GGUF · MLX · HF · Ollama `mmap`</sub> | **`0` (SIP ON)**<br><sub>Single binary · No Python · No `sysctl`</sub> |

</div>

<br>

**RawMetal** loads your existing **GGUF**, **HuggingFace / MLX safetensors**, and **Ollama** models zero-copy straight from disk across **GPU (Metal 3 + Metal 4 MPP/NAX)**, **Apple Neural Engine (`h13g`–`h17g`)**, and a **wired NVMe SSD MoE streaming arena** capable of running 125B-parameter models at 40+ tok/s on a 48 GB MacBook Pro — with no Python, no MLX runtime, and no `sudo sysctl`.

> **Upstream attribution:** Originally forked from the MIT-licensed [`mometal`](https://github.com/tinjakr/mometal) (`f5ff330`) by Rijad Tinjak (starmo.ai), adding a universal zero-copy weight format layer (**all 21 GGML formats** across dense + MoE including `Q2_K`/`Q3_K`/`Q4_1`/`IQ2..IQ4`, **MLX `2/3/4/5/6/8`-bit** + mixed per-tensor, and unquantized **HF `BF16/F16/F32`**), a modular transformer builder (`ModelBlocks`, `SsdMoeArena`, `BlockPrefixCache`) powering **`UniversalLLM`** (**Llama 3/4, Qwen 2/3/3-MoE, Gemma 2/3, Mistral/Mixtral/Ministral, DeepSeek-V2/V3/R1 MLA, GLM-4/4-MoE**), **`Gemma 4` + native Vision** (GGUF `mmproj` + MLX + HF), `Qwen4-35B-A3B` & `Qwen3.8-Flash-Next` (`qwen4exp` / `qwen4_moe`), `Qwen3.5/3.6/3.8` Dense & MoE + Ollama NVFP4, format-agnostic wired NVMe SSD MoE streaming + PLE offload, DFlash2/MTP/PLD speculative decoding, and `Apple10+` (M5 Max NAX) Metal 4 kernels. See [NOTICE](NOTICE).

---

## Live Demo

<p align="center">
  <img src="docs/demo.gif" alt="RawMetal live terminal demo: zero-copy model discovery and Qwen4-35B-A3B speculative generation" width="100%">
</p>

<p align="center">
  <sub>Real terminal session: zero-copy <code>rawmetal models</code> discovery across local Ollama/GGUF weights followed by <code>rawmetal run</code> on <code>Qwen4-35B-A3B UD-Q4_K_XL</code> (<code>175 ms</code> startup, built-in MTP at <code>78.3 tok/s</code> on M1 Max 64 GB — reaches <code>146.3 tok/s</code> on M5 Max).</sub>
</p>

---

## Highlights

- **125B `Qwen3.8-Flash-Next` (`70.6 GiB`) on a 48 GB MacBook Pro (M5 Max):** `llama.cpp` crashes with `kIOGPU...OutOfMemory`; `rawmetal` boots in **`~1.4 s`** and streams at **`402 tok/s` prefill (`pp2048`)** and **`36.3 tok/s` (`M=1`) / `40.7–47.3 tok/s` (`+ DFlash2`)**.
- **Faster than official LM Studio MLX-NAX (`1.13.1`) on M5 Max:**
  - `gemma-4-26B-A4B-it-MLX-4bit`: **`3,282 / 3,077 tok/s`** prefill (**+55.5%** at `pp2048`), **`121.6–127.6 tok/s`** decode (**+18%..+26%**), **`0.94 s`** warm load (**6.7× faster**).
  - `Qwen3.8-27B-MLX-4bit`: **`753.8 / 790.2 tok/s`** prefill with Metal 4 NAX + M5 ANE (**+35.4%**), **`26.6–27.7 tok/s`** decode (**+10%..+17%**), **`0.17–0.73 s`** load (**11–50× faster**).
- **Faster decode than native `llama.cpp` (Metal 4 NAX, `-ngl 99 -fa 1`) on every tested GGUF model** across both **M1 Max (64 GB)** and **M5 Max (48 GB)** — including **`Qwen4-35B-A3B`** at **`96.5 tok/s` (`M=1`) / `146.3 tok/s` (built-in MTP, ~2× `llama.cpp`)** using only **`23 GiB` RAM** via `PLE(SSD+LRU)`.
- **Zero-copy model discovery (`rawmetal models`):** Instantly scans your existing Ollama, LM Studio, HuggingFace Hub, and local `.gguf` directories and prints ready-to-run commands with zero weight duplication.
- **OpenAI- and Anthropic-compatible multi-model HTTP router (`rawmetal serve`):** Serves `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` with **on-demand zero-copy auto-swap** across all local models (`0.2–1.4 s` switch, flushing `MICACHE3` to SSD before unloading), SSE streaming, **multimodal vision** (`image_url` / `input_image` / Anthropic `image` blocks on Gemma 4 & Qwen 3.5/3.8), reasoning-channel splitting (`<channel|>` / `<think>`), tiered RAM snapshot prefix caching (`pin_priority`), and disk-backed `MICACHE3` checkpoints.

---

## Benchmarks

<p align="center">
  <img src="docs/m5max_benchmarks.svg" alt="RawMetal vs llama.cpp NAX and LM Studio MLX-NAX benchmarks on Apple M5 Max 48 GB" width="100%">
</p>

All numbers below are measured directly on hardware with **SIP enabled**, **no `sysctl` changes**, greedy `T=0`, and verified for accuracy via `eval-ppl` KL divergence and `ctest` (**8/8 PASS** in both Metal 4 and Metal 3.x fallback modes). Reproduce on your own machine with `./benchmarks/repro_h2h.sh --model <path>`.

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
| **`Qwen4-35B-A3B UD-Q4_K_XL`** | `354.8` | **`636.5–657.3`** (`pp2048`: **`675.7–692.5`**) | `43.96` | **`64.2–65.6`** (`M=1`) / **`75.3–85.2`** (MTP) | **1.85×** / **1.49×–1.94×** |
| **`Gemma 4 31B Dense Q5_K_M`** | `101.1` | **`129.8`** (`pp48`: `81.4`) | `9.13` | **`11.5–12.1`** (`M=1`) / **`12.4–19.6`** (PLD) | **1.28×** / **1.26×–2.15×** |
| **`Gemma 4 26B-A4B MoE Q8_0`** | `973.0` | **`913–966`** (`pp2048`: **`889.6`** vs `841`) | `53.60` | **`59.7–64.6`** (`M=1`) / **`66.0–88.4`** (PLD) | **~1.00× (`+5.8%` @2048)** / **1.11×–1.65×** |
| **`ornith-1.5:35b` (`qwen35moe`)** | `892.9` | **`925.8–965.0`** (`pp2048`: `1,048.9`) | `73.50` | **`101.2 tok/s`** | **+4..+8%** / **+37.7%** |
| **`omnicoder-9b` / `ornith-1.5:9b`** (GPU+ANE) | `487.9` | **`747.5–764.4`** | `43.13` | **`60.6–60.9 tok/s`** | **1.53×–1.57×** / **1.41×** |

---

## How It Works

<p align="center">
  <img src="docs/architecture.svg" alt="RawMetal Engine Architecture on Apple Silicon" width="100%">
</p>

- **Hand-tuned Metal 3 & Metal 4 NAX/MPP kernels:** Architecture-specific kernels for Apple7 (`simdgroup` MMA, coalesced 128-bit `uint4` / GGML streaming dequant) and Apple10 / M5 Max (`128×64` 2-pass `50.6 TFLOPS` NAX GEMM, `BM=64` MLX MoE MPP, `8 rows/TG` decode) with persistent `MTLBinaryArchive` caching.
- **Zero-copy `mmap` weight loading:** Maps GGUF shards, MLX safetensors, and Ollama NVFP4/GGUF blobs straight into unified-memory `MTLBuffer`s without Python or weight conversion — `0.17–1.4 s` startup vs `6–8 s` in MLX.
- **Wired NVMe SSD MoE Streaming Arena:** Keeps shared layers and hot experts pinned in a fixed physical budget (`--expert-cache-gb auto`, capped safely below macOS VM compressor cliffs via exact `phys - wired - anon - compressor` accounting) while streaming cold MoE experts & `PLE` tables directly from NVMe with `STRP` profile warmup and zero-bubble overlapped I/O.
- **GPU + Apple Neural Engine (`h13g`–`h17g`) Co-Execution (SIP ON):** Offloads dense MLP prefill to the Neural Engine via zero-copy `IOSurface` buffers shared directly with Metal, delivering up to `+35%` prefill over GPU-only NAX without disabling SIP.
- **Full Speculative Decoding Stack:** Combines native embedded/sidecar GGUF **MTP**, **DFlash2** (`DF2P` + Cyrillic/EN draft vocab + BTV tree verification), and **PLD** (`SuffixCache` prompt lookup) with calibrated per-chip verification cost models.

---

## Supported Architectures & Formats

| Architecture Family | Example Models | Formats | Speculative Decode | Extra Accelerators |
|---|---|---|---|---|
| **Gemma 4 + Vision** (`gemma4`, `gemma4_text`) | `Gemma 4 26B-A4B MoE`, `31B Dense`, `E2B` / `E4B` (Shared-KV + PLE + Vision) | **GGUF (all 21 GGML formats + `mmproj`)**, **MLX (`2/3/4/5/6/8`-bit + mixed)**, **HF `BF16`/`F16`/`F32`**, Ollama GGUF | PLD (`SuffixCache`) | Native zero-Python **Vision** (safetensors + GGUF/Ollama `mmproj`, bidirectional image-span attention, FP32 standardization), Metal 4 NAX/MPP (`BM=64` MLX, `BM=32` GGUF), FP16/Q8_0 KV |
| **Gemma 2 / Gemma 3** (`gemma2`, `gemma3`, `gemma3_text`) | `Gemma 2 2B/9B/27B`, `Gemma 3 1B/4B/12B/27B` (text) | **GGUF (all 21 formats)**, **MLX (`2..8`-bit + mixed)**, **HF `BF16`/`F16`/`F32`**, Ollama GGUF | Single-CB PLD (`SuffixCache`) | Tiled **FlashAttention** (`d=256`) + **Split-K**, `GeGLU-tanh`, 4-norm (`add_one` HF/MLX), 5:1 / alternating SWA + dual RoPE (`10k`/`1M`), QK-norm, attention & final logit softcapping, official `<start_of_turn>` chat & tool calling |
| **Qwen 4 / Flash-Next** (`qwen4exp`, `qwen4_moe`) | `Qwen4-35B-A3B` (`UD-Q4_K_XL` / MLX `4/5/8`-bit + MTP), `Qwen3.8-Flash-Next` (`125B-A5B`) | **GGUF (all 21 GGML formats)**, **MLX (`2/3/4/5/6/8`-bit + mixed)**, **HF `BF16`/`F16`/`F32`** | Native **MTP** (embedded/bundled GGUF & MLX + sidecar), **DFlash2** (`DF2P` + Cyrillic/EN vocab + BTV tree), **PLD** | Wired NVMe **SSD expert streaming** (GGUF & MLX `--expert-cache-gb auto`), direct-NVMe `PLE(SSD+LRU)`, `HC-Q8`, `MICACHE3`, optional ANE `shexp` |
| **Qwen 3.5 / 3.6 / 3.8** (`qwen35`, `qwen35moe`, `qwen3_5`, `qwen3_5_moe`) | `Qwen3.8-27B` (MLX/NVFP4), `Qwen3.5/3.6-35B-A3B`, `Qwen3.5-0.8B/9B`, `Ornith-1.5-9B/35B`, `OmniCoder-9B` | **GGUF (all 21 GGML formats)**, **MLX (`2/3/4/5/6/8`-bit + mixed)**, **HF `BF16`/`F16`/`F32`** (raw & MLX), **Ollama NVFP4 & GGUF** | Built-in **MTP** (GGUF & MLX/HF), **DFlash2**, **PLD** | **Apple Neural Engine (`h13g`–`h17g+`)** prefill (SIP ON & single-copy ANE-Share), 2-pass 50.6 TFLOPS NAX (`128×64`), `UniversalQwen35` (Vision, `MICACHE3`, `SsdMoeArena`, Bundled MTP, zero-copy modulo-V GDN) |
| **Llama 3 / 4** (`llama`, `llama4`, `llama4_text`) | `Llama 3.1/3.2/3.3`, `Llama 4 Scout / Maverick` (Llama3 RoPE + NoPE + QK-norm + temp tuning) | **GGUF (all 21 formats)**, **MLX (`2..8`-bit + mixed)**, **HF `BF16`/`F16`/`F32`**, Ollama GGUF | Single-CB PLD (`SuffixCache`) | Modular `UniversalLLM` (`ModelBlocks`: tiled **FlashAttention** prefill + **Split-K FlashDecoding**, concurrent `Q\|\|K\|\|V` decode), `SsdMoeArena` NVMe MoE streaming, tool calling, FP16/Q8_0 KV, `MICACHE3` |
| **Qwen 2 / 2.5 / 3 / 3-MoE** (`qwen2`, `qwen2_moe`, `qwen3`, `qwen3_moe`) | `Qwen2.5-Coder`, `Qwen3-32B`, `Qwen3-30B-A3B`, `Qwen3-235B-A22B` | **GGUF (all 21 formats)**, **MLX (`2..8`-bit + mixed)**, **HF `BF16`/`F16`/`F32`**, Ollama GGUF | Single-CB PLD (`SuffixCache`) | Tiled **FlashAttention** + **Split-K FlashDecoding**, QKV bias, QK-norm, shared experts, `SsdMoeArena` NVMe streaming, Metal 4 NAX/MPP (`6 KB` superblock-hoisted `Q4_K`/`Q5_K` MoE), FP16/Q8_0 KV, `MICACHE3` |
| **Mistral / Mixtral / Ministral** (`mistral`, `mixtral`, `ministral`) | `Mistral 7B/Small`, `Mixtral 8x7B / 8x22B`, `Ministral` | **GGUF (all 21 formats)**, **MLX (`2..8`-bit + mixed)**, **HF `BF16`/`F16`/`F32`**, Ollama GGUF | Single-CB PLD (`SuffixCache`) | Sliding Window **FlashAttention** + **Split-K** (ring-buffer SWA), interleaved & NeoX RoPE, `SsdMoeArena` NVMe streaming, tool calling, FP16/Q8_0 KV, `MICACHE3` |
| **DeepSeek-V2 / V3 / R1** (`deepseek_v2`, `deepseek_v3`, `deepseek2`) | `DeepSeek-V2-Lite`, `DeepSeek-V3`, `DeepSeek-R1` | **GGUF (all 21 formats)**, **MLX (`2..8`-bit + mixed)**, **HF `BF16`/`F16`/`F32`** | Single-CB PLD (`SuffixCache`) | Full **Multi-Head Latent Attention (MLA)** with tiled **`(192×128)` FlashAttention** + **Split-K**, decoupled RoPE & YaRN, single-dispatch strided `kv_a_norm`, parallel SIMD **sigmoid group-limited MoE**, dynamic `<think>` splitting, `SsdMoeArena` NVMe streaming |
| **GLM-4 / 4-MoE** (`glm4`, `glm4_moe`) | `GLM-4-9B`, `GLM-4.5` / `GLM-4.5-Air` | **GGUF (all 21 formats)**, **MLX (`2..8`-bit + mixed)**, **HF `BF16`/`F16`/`F32`** | Single-CB PLD (`SuffixCache`) | Tiled **FlashAttention** + **Split-K**, partial RoPE (`0.5`), post-attention & post-FFN RMSNorms, sigmoid MoE routing + bias, `SsdMoeArena` NVMe streaming |
| **Inkling 2** (`inkling2_loop`) | `Inkling 2 Mini` | HF safetensors | Built-in **MTP** | Native NVFP4 Metal kernels |

### Honest Limitations (Not Yet Supported)
- Architectures outside the families above (e.g. **Nemotron-H, Mamba-2, RWKV, Phi-4-MoE**) are not supported yet — open or upvote an [Architecture Request](https://github.com/anarh1st47/rawmetal/issues/new?template=model_request.yml).
- **Gemma 4 Audio** (`audio_tower` on E2B/E4B) is not yet supported (text + vision are fully supported).
- HTTP server currently handles **one active request at a time** (no multi-user continuous batching yet).
- Metal 4 NAX/MPP paths require **macOS 26+** on Apple Silicon (M1 and newer; forward-compatible via Metal GPU families); macOS 15 runs all Metal 3 kernels cleanly.

---

## Accuracy & Verification

Every fast path (Metal 4 NAX/MPP prefill, `HC-Q8`, BF16 GDN, speculative verify) is validated against FP32 / `M=1` reference logits via `rawmetal eval-ppl` and automated synthetic Metal tests (`ctest`):

| Model / Fast Path | Reference | KL Divergence | Top-1 Parity & Verification |
|---|---|---:|---|
| **`gemma-4-26B-A4B-it-MLX-4bit`** (`BM=64` NAX-PF) | FP32 `NO_PF` (M5 Max) | `mean 0.001257` / `med 0.000000` | **`100.00%`** top-1 (155 tok), bit-exact `PLD == M=1` |
| **`Qwen3.8-27B-MLX-4bit`** (2-pass 50.6 TFLOPS NAX) | Metal 3 ref (M5 Max) | `mean 0.000047` / `med 0.000003` | **`100.00%`** top-1, `331/331` char-for-char greedy parity |
| **`Qwen4-35B-A3B UD-Q4_K_XL`** (`kMoeH16` + coalesced `mHC`) | Baseline `M=1` | `med 0.000001` (`M=1`) / `0.000193` (PF+Dec) | **`98.96%`** top-1, **`100%`** in top-5 (`ppl 2.7139` vs `2.7281`) |
| **`Gemma 4 31B Dense` GGUF** | `llama.cpp` | `mean 0.000005` | **`100%`** greedy parity vs `llama.cpp` |
| **`Gemma 4 26B-A4B MoE` GGUF** | `llama.cpp` | `med 0.000035` | **`100%`** greedy parity vs `llama.cpp` |

<details>
<summary><strong>Automated Test Suites (<code>ctest --test-dir build --output-on-failure</code>: 8/8 PASS in Metal 4 & Metal 3.x fallback)</strong></summary>

| Suite | Coverage |
|---|---|
| `wave0_regression` | Core CPU/Metal math, tokenizer, chat templates, and CLI smoke tests |
| `e2e_synthetic` | End-to-end synthetic Metal prefill/decode, KV cache, and speculative verify |
| `flashnext_kernels` | `Qwen4` / `Flash-Next` fused Metal kernels (`mHC`, `HC-Q8`, GDN, QSA) |
| `flashnext_e2e` | `qwen4_moe` end-to-end prefill/decode, direct-NVMe PLE, MTP & DFlash2 verify |
| `gemma4_e2e` | Gemma 4 Dense/MoE/E2B/E4B Shared-KV + PLE + PLD end-to-end parity |
| `universal_formats` | All 6 MLX bit-widths (`2/3/4/5/6/8` × `g{32,64,128}` × `{BF16,F16}`), unaligned zero-copy `F16/BF16/F32`, 320-expert mixed-bit MoE, Gemma 4 MLX-6bit/BF16, FlashNext mixed `4/5/8`-bit + MLX `SsdMoeArena` (`rel=0.000000`), `UniversalQwen35` Raw-HF == MLX BF16 (`max_diff=0.00000`) + Bundled MTP `10/10` exact + cross-engine parity vs `Qwen38Model` |
| `universal_llm` | 8 suites: Llama 4 MLX-6bit (Llama3 RoPE/NoPE/QK-norm/temp tuning), Qwen 3 MoE mixed `4/5/8` + `MICACHE3` + PLD, Mixtral GGUF `Q8_0` interleaved RoPE + SWA + GGUF `SsdMoeArena`, DeepSeek-V3 MLA + sigmoid group-limited MoE vs CPU FP64 (`rel=0.00013`), GLM-4-MoE partial RoPE `0.5` + MLX `SsdMoeArena`, FlashAttention MMA/Split-K + **all 21 GGML formats** (`Q2_K`/`Q3_K`/`Q4_1`/`IQ*`), Gemma 3 4-norm `add_one` + 5:1 SWA + dual RoPE + softcap vs CPU FP64 (`rel=0.00063`), multi-family chat/tool templates |
| `gemma4_vision` | Safetensors `ClippableLinear` + strict-FP32 `std_bias` + MLX-4bit vs CPU FP64 (`rel=0.00000`), GGUF/Ollama `mmproj` auto-discovery CHW Conv2D (`rel=0.00022`), `Gemma4Model::forward_multimodal` bidirectional MMA E2E + live-verified OCR & scene recognition on real Gemma 4 31B Vision |

</details>

---

## Quick Start

### Requirements
- Apple Silicon Mac (**M1 / M2 / M3 / M4 / M5+**, any `MTLGPUFamilyApple7+`), **macOS 26+** recommended for Metal 4 MPP/NAX (macOS 15+ supported via Metal 3).
- Build from source: Xcode Command Line Tools + `cmake` (`brew install cmake`). Optional offline `.metallib` precompilation uses `xcodebuild -downloadComponent MetalToolchain` (falls back automatically to runtime Metal shader cache if absent).

### Option 1: Install Prebuilt Binary (macOS arm64)

```bash
# Downloading via curl avoids macOS browser Gatekeeper quarantine:
curl -fsSL https://github.com/anarh1st47/rawmetal/releases/download/v0.9.0-beta/rawmetal-v0.9.0-beta-macos-arm64.tar.gz \
  | tar -xz
./rawmetal-v0.9.0-beta-macos-arm64/bin/rawmetal --version
```

> **Note (macOS Gatekeeper):** Prebuilt release binaries are currently ad-hoc signed. If you download the `.tar.gz` through a web browser instead of `curl`, clear the quarantine attribute before running:
> ```bash
> xattr -dr com.apple.quarantine ./rawmetal-v0.9.0-beta-macos-arm64
> ```

### Option 2: Build from Source

```bash
git clone https://github.com/anarh1st47/rawmetal.git
cd rawmetal
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure          # 8/8 synthetic Metal E2E suites (~30–40 s)
cmake --install build --prefix /opt/homebrew        # Optional: install `rawmetal` onto PATH
```

### Option 3: Homebrew Formula

```bash
# Build latest main from source via local formula:
brew install --HEAD ./Formula/rawmetal.rb

# Or package your own relocatable macOS arm64 tarball (bin/rawmetal + share/rawmetal/shaders/):
./scripts/package_release.sh v0.9.0-beta
```

### Run Models Already on Your Mac

*(If you did not install `rawmetal` onto `PATH`, invoke `./build/rawmetal`.)*

```bash
# 1. Discover local Ollama, LM Studio, HF, and GGUF models with RAM-fit diagnostics
rawmetal models

# 2. Interactive chat or Vision inference with Gemma 4 (GGUF + auto-discovered mmproj, or MLX directory)
rawmetal chat --model /path/to/gemma-4-26B-A4B-it-MLX-4bit
rawmetal run  --model /path/to/gemma4-31b-vision-Q4_K_M.gguf --image photo.png --prompt "Describe this image."

# 3. Qwen4-35B-A3B with built-in MTP (146 tok/s on M5 Max, 23 GiB RAM)
rawmetal chat --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --mtp auto

# 4. 125B Qwen3.8-Flash-Next on 48 GB Mac via automatic SSD streaming + DFlash2
rawmetal chat \
  --model /path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --dflash /path/to/dflash2

# 5. OpenAI / Anthropic compatible server (default http://127.0.0.1:8089)
rawmetal serve --model ollama://ornith-1.5:35b --port 8089

# 6. Pre-build CoreML ANE weights for dense Qwen3.5/3.8 prefill acceleration (SIP ON)
rawmetal build-ane --model /path/to/Qwen3.8-27B-MLX-4bit
```

---

## Using with Coding Agents

Start the local server once (`serve` auto-selects `--max-seq 32768` on ≥32 GB Macs / `16384` on ≥16 GB Macs, emits OpenAI `context_length_exceeded` on overflow so harnesses auto-compact cleanly, and prioritizes long tool-calling sessions in the RAM prefix cache):

```bash
# Single model:
rawmetal serve --model /path/to/model --model-name qwen4-35b-a3b --port 8089 --cache-dir ~/.cache/rawmetal/prefix

# Multi-model auto-swap router (select any local model in your harness dropdown; swaps in ~0.3–1.4 s):
rawmetal serve --scan ~/models --port 8089 --cache-dir ~/.cache/rawmetal/prefix

# Or explicit model aliases (first model preloads immediately, rest swap on demand):
rawmetal serve \
  --model qwen4-35b-a3b=/path/to/Qwen4-35B-A3B.gguf \
  --model gemma4=ollama://gemma4-uncensored:latest \
  --port 8089 --cache-dir ~/.cache/rawmetal/prefix
```

### DeepSeek Harness (`dsh`)
Add a local provider in `~/.dsh/cordis.patch.yml` (works with either `api: openai-completions` or `api: openai-responses`):

```yaml
- id: llm-pi-ai
  config:
    providers:
      rawmetal:
        displayName: RawMetal (Local Metal)
        api: openai-responses
        baseURL: http://127.0.0.1:8089/v1
        headers:
          Authorization: Bearer rawmetal
        reasoning: high
        defaultContextWindow: 32768
        defaultMaxTokens: 8192
        defaultInput:
          - text
        models:
          - id: qwen4-35b-a3b
            name: Qwen4-35B-A3B (RawMetal)
            contextWindow: 32768
            maxTokens: 8192
            input:
              - text
            reasoningEfforts:
              off: none
              low: low
              medium: medium
              high: high
              xhigh: xhigh

- id: agent-default-model
  config:
    provider: rawmetal
    model: qwen4-35b-a3b
```

Then launch `dsh web` (or `dsh`) in your project folder.

### Claude Code (`claude`)
RawMetal natively serves the Anthropic Messages API (`/v1/messages` + `/v1/messages/count_tokens` + prompt caching):

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8089 ANTHROPIC_API_KEY=rawmetal claude --model qwen4-35b-a3b
```

### OpenAI Codex CLI (`codex`)
RawMetal natively serves the OpenAI Responses API (`/v1/responses` with SSE streaming, reasoning summaries, `function_call` / `function_call_output`, and cached token reporting):

```toml
# ~/.codex/config.toml
model = "qwen4-35b-a3b"
model_provider = "rawmetal"

[model_providers.rawmetal]
name = "RawMetal"
base_url = "http://127.0.0.1:8089/v1"
wire_api = "responses"
```

```bash
OPENAI_API_KEY=rawmetal codex
```

---

## CLI Reference

```bash
rawmetal --version                                 # Print version & license
rawmetal models                                    # Scan local Ollama/LM Studio/HF/GGUF models
rawmetal chat   --model <path-or-ollama://...>     # Interactive chat
rawmetal run    --model <path> --prompt "..."      # Single-turn generation (--temp 0 --max-tokens 256)
rawmetal serve  [--model [alias=]<path>]... [--scan <dir>] [--port 8089]  # Single- or multi-model auto-swap router
rawmetal bench  --model <path> --prompt-tokens 512 # Prefill & decode throughput benchmark
rawmetal eval-ppl --model <path> --tokens-file ... # Perplexity & KL divergence verification
rawmetal build-ane --model <path>                  # Build CoreML ANE prefill cache (SIP ON)
```

Key tuning flags:
- `--image <path>` (repeatable in `run`) and `--mmproj <path>` (explicit GGUF vision projector; auto-discovered by default)
- `--kv-bits 8|16` (defaults to `16` on Gemma 4, `8` on Qwen)
- `--mtp auto|off|<path>` and `--mtp-depth N`
- `--dflash auto|off|<dir>` and `--no-pld`
- `--expert-cache-gb auto|0|<N>` and `--expert-pack` (SSD MoE streaming arena)
- `--ane-models auto|off|<dir>` and `--no-ane-share` (SIP-safe CoreML ANE prefill)
- `--cache-dir <dir>` (disk-backed `MICACHE3` prefix/state cache)

---

## Acknowledgments

Built and performance-engineered by Dmitrii Nikolaev in collaboration with **Antigravity** (Google DeepMind).

---

## License

Copyright 2026 Dmitrii Nikolaev. Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Originally forked from [tinjakr/mometal](https://github.com/tinjakr/mometal) (`f5ff330`, `Copyright (c) 2026 Rijad Tinjak (starmo.ai)`, MIT License — notice preserved in [NOTICE](NOTICE)).
