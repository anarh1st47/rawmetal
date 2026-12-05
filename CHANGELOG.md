# Changelog

All notable changes to **RawMetal** are documented in this file.

## [v0.9.0-beta] - 2026-12-05

Initial public beta release of **RawMetal** (Apache-2.0, forked from `tinjakr/mometal` commit `f5ff330`).

### Added
- **Universal Zero-Copy Weight Format Layer (`LinearOps` + Metal 3/4 Kernels):**
  - Unified all 3 primary architecture families (**Gemma 4**, **Qwen 4 / Flash-Next**, and **Qwen 3.5 / 3.6 / 3.8**) to natively load and run:
    - All **18 GGML formats** (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q5_0`, `Q5_1`, `Q2_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`)
    - All **6 MLX affine bit-widths** (`2, 3, 4, 5, 6, 8`-bit) × `group_size ∈ {32, 64, 128}` × `BF16`/`FP16` scales & biases, including **mixed per-tensor bit-widths** (e.g. `4/5/8`-bit MoE checkpoints)
    - **Unquantized HuggingFace safetensors (`BF16`, `F16`, `F32`)** with alignment-safe true zero-copy `mmap`
  - Added `UniversalQwen35Model` for native zero-copy Qwen 3.5/3.6/3.8 Dense & MoE across non-4-bit MLX, unquantized raw HF (with automatic `[C,1,4]` zero-centered `+1.0` norm detection) / MLX-sanitized BF16/F16/F32, and high-precision (`Q5_*`/`Q6_K`/`Q8_0`/`F16`/`BF16`) GGUF with native modulo-V GDN (`29 ms` load on 20 GiB 256-expert MoE), while preserving zero-regression routing to tuned/ANE `Qwen38Model` for uniform 4-bit g64 / Ollama NVFP4 / Q4-class GGUF.
  - Extended `FlashNextModel` with native `qwen4_moe` / `qwen4_moe_text` MLX & HF safetensors loading (mixed `4/5/8`-bit MoE up to 512 experts, grouped-V GDN, and direct-NVMe `F_NOCACHE` 16-head PLE reader).
- **Gemma 4 Engine (GGUF + MLX + HF safetensors):**
  - Native support for `Gemma 4 26B-A4B MoE`, `31B Dense`, and `E2B`/`E4B` (Shared-KV + Per-Layer Embeddings) across all 18 GGML formats, all 6 MLX bit-widths (`2/3/4/5/6/8`-bit + mixed), and unquantized HF `BF16`/`F16`/`F32` (`0.94 s` warm load on M5 Max).
  - Metal 4 NAX/MPP (`BM=64` MLX, `BM=32` GGUF) and Apple7 `simdgroup` MoE/GEMM kernels, beating LM Studio MLX-NAX `1.13.1` by `+18%..+26%` decode and `+55.5%` `pp2048` prefill on M5 Max.
- **Qwen 4 / Flash-Next Engine (`qwen4exp`):**
  - Native single- and multi-shard GGUF support across all `17` GGML quantization formats (`IQ1_S..Q8_0`), including `Qwen4-35B-A3B` (`UD-Q4_K_XL`) and `Qwen3.8-Flash-Next 125B-A5B`.
  - Wired NVMe **SSD MoE expert streaming arena** (`--expert-cache-gb auto`, `--expert-pack`), `PLE(SSD+LRU)` offload, `STRP` warmup, and safe RAM accounting immune to macOS page-cache overestimation — runs 125B (`70.6 GiB`) at `402 tok/s` prefill and `36.3–47.3 tok/s` decode on a 48 GB MacBook Pro where `llama.cpp` crashes with `kIOGPU...OutOfMemory`.
  - Speculative decoding stack: native embedded & sidecar GGUF **MTP** (`146.3 tok/s` on `Qwen4-35B-A3B`, `1.96×` vs `llama.cpp` on M5 Max), **DFlash2** (`DF2P` + Cyrillic/EN draft vocab + BTV tree), and **PLD** (`SuffixCache`).
  - `HC-Q8` NEON compression, BF16 GDN state storage, GPU-blit RAM snapshot ring, and `MICACHE3` disk prefix caching.
- **Qwen 3.5 / 3.6 / 3.8 MoE, GGUF, Ollama & Apple10 (`M5 Max`) Acceleration:**
  - Native GGUF & zero-copy Ollama NVFP4 / Ollama GGUF loaders + NEON repack and optional persistent mmap Q4 cache (`--ollama-cache`).
  - 2-pass `50.6 TFLOPS` Metal 4 NAX `128×64` kernels for `Apple10` (`M5 Max`) and `h17g` Apple Neural Engine pack-tag support (`+35.4%` prefill over LM Studio MLX-NAX on `Qwen3.8-27B`).
- **Developer UX, Agentic APIs & Packaging:**
  - Full OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`, Claude Code compatible) agentic tool calling & streaming reasoning across all architectures — including native Gemma 4 `<|tool>` / `<|tool_call>` / `<|tool_response>` + `<|channel>thought` and Qwen 4 `<|im_start|>tool` protocols with live multi-turn KV prefix cache hits.
  - `rawmetal models` local scanner for Ollama, LM Studio, HuggingFace Hub, and `.gguf` directories with hardware RAM-fit diagnostics.
  - `rawmetal --version` / `-V` and actionable diagnostics for unsupported architectures.
  - Relocatable macOS arm64 release packaging (`scripts/package_release.sh`), Homebrew formula (`Formula/rawmetal.rb`), reproducible head-to-head benchmark script (`benchmarks/repro_h2h.sh`), and GitHub Actions CI/Release workflows.
  - Automated synthetic Metal & CPU test suite (`ctest` — 6/6 PASS, including `universal_formats` across all 6 MLX bit-widths, unaligned HF floats, 320-expert mixed-bit MoE, Gemma 4 / FlashNext `qwen4_moe` / UniversalQwen35 E2E, and cross-engine parity against `Qwen38Model`).
