<div align="center">

<img src="docs/banner.svg" alt="RawMetal — Native Apple Silicon LLM Inference Engine" width="100%">

<br>

[![CI](https://github.com/anarh1st47/rawmetal/actions/workflows/ci.yml/badge.svg)](https://github.com/anarh1st47/rawmetal/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.9.0--beta-10b981?style=flat)](CHANGELOG.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M1%E2%80%93M5%2B-111827?style=flat)](#quick-start)
[![APIs](https://img.shields.io/badge/APIs-OpenAI%20%C2%B7%20Anthropic-6366f1?style=flat)](#coding-agents)
[![License](https://img.shields.io/badge/License-Apache--2.0-0ea5e9?style=flat)](LICENSE)

<br>

[Quick Start](#quick-start) · [Benchmarks](#benchmarks) · [Supported Models](#supported-models) · [Coding Agents](#coding-agents) · [Architecture](#architecture) · [Accuracy](#accuracy) · [CLI](#cli-reference)

</div>

<br>

**RawMetal** is a single-binary C++20 / Objective-C++ / Metal inference engine for **Apple Silicon (M1–M5+)**. It loads your existing **GGUF**, **MLX / HuggingFace**, and **Ollama** models zero-copy straight from disk across **Metal 3/4 NAX GPU**, **Apple Neural Engine**, and a **wired NVMe SSD MoE streaming arena** — running 125B-parameter models at 40+ tok/s on a 48 GB MacBook Pro with **zero Python**, **no `sudo sysctl`**, and **SIP enabled**.

<p align="center">
  <img src="docs/demo.gif" alt="RawMetal live terminal demo: zero-copy model discovery and Qwen4-35B-A3B speculative generation" width="100%">
  <br>
  <sub>Live capture: zero-copy <code>rawmetal models</code> discovery + <code>rawmetal run</code> on <code>Qwen4-35B-A3B</code> (<code>175 ms</code> boot, built-in MTP at <code>78.3 tok/s</code> on M1 Max — up to <code>146.3 tok/s</code> on M5 Max).</sub>
</p>

---

## Why RawMetal?

<table>
<tr>
<td width="50%" valign="top">

**Faster than `llama.cpp` NAX & LM Studio MLX**
Hand-tuned Metal 3 and Metal 4 NAX/MPP kernels beat native `llama.cpp` on every tested GGUF model (up to **2× decode** with MTP/DFlash2) and beat official LM Studio MLX-NAX by up to **+55% prefill** and **+26% decode**.

</td>
<td width="50%" valign="top">

**125B Models on a 48 GB MacBook Pro**
Wired NVMe SSD MoE streaming pins hot experts in RAM below macOS memory-pressure cliffs and streams cold experts directly from disk — running **70.6 GiB `Qwen3.8-Flash-Next`** at **40–47 tok/s** where `llama.cpp` crashes with OOM.

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Zero-Copy Instant Boot (`0.17 – 1.4 s`)**
Maps your existing Ollama, LM Studio, HuggingFace, and `.gguf` weights straight into unified memory without conversion or duplication — **6–50× faster load** than MLX, zero runtime dependencies, **SIP ON**.

</td>
<td width="50%" valign="top">

**Multi-Model Coding Agent Router**
Drop-in **OpenAI** (`/v1/responses`, `/v1/chat/completions`) and **Anthropic** (`/v1/messages`) server with **on-demand auto-swap**, native **Vision**, tool calling, reasoning channels, and unified 4-engine checksummed SSD prefix cache (`MICACHE3` V3).

</td>
</tr>
</table>

---

## Quick Start

**Requirements:** Apple Silicon Mac (**M1 / M2 / M3 / M4 / M5+**), **macOS 26+** recommended for Metal 4 NAX/MPP (macOS 15+ fully supported via Metal 3).

### Install

```bash
# Homebrew (recommended — installs prebuilt binary + precompiled .metallib shaders)
brew install anarh1st47/rawmetal/rawmetal

# Or download the prebuilt macOS arm64 archive directly (curl avoids Gatekeeper quarantine):
curl -fsSL https://github.com/anarh1st47/rawmetal/releases/download/v0.9.0-beta/rawmetal-v0.9.0-beta-macos-arm64.tar.gz \
  | tar -xz
./rawmetal-v0.9.0-beta-macos-arm64/bin/rawmetal --version
```

> [!NOTE]
> Release binaries are currently ad-hoc signed. If you download the archive via a web browser instead of `curl`, clear quarantine first: `xattr -dr com.apple.quarantine ./rawmetal-v0.9.0-beta-macos-arm64`.

<details>
<summary><strong>Build from source (or Homebrew <code>--HEAD</code>)</strong></summary>

```bash
# Build latest main from source via Homebrew
brew install --HEAD anarh1st47/rawmetal/rawmetal

# Or build directly with CMake (requires Xcode CLT + cmake)
git clone https://github.com/anarh1st47/rawmetal.git
cd rawmetal
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure        # 8/8 Metal E2E suites (~20–35 s)
cmake --install build --prefix /opt/homebrew      # Optional: put `rawmetal` on PATH
```

</details>

### Run Models Already on Your Mac

```bash
# 1. Discover existing Ollama, LM Studio, HuggingFace, and GGUF models with RAM-fit status
rawmetal models

# 2. Interactive chat or Vision inference (Gemma 4 MLX or GGUF + auto-discovered mmproj)
rawmetal chat --model /path/to/gemma-4-26B-A4B-it-MLX-4bit
rawmetal run  --model /path/to/gemma4-31b-vision-Q4_K_M.gguf --image photo.png --prompt "Describe this image."

# 3. Qwen4-35B-A3B with built-in MTP (146 tok/s on M5 Max, 23 GiB RAM)
rawmetal chat --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --mtp auto

# 4. 125B Qwen3.8-Flash-Next on 48 GB Mac via automatic NVMe SSD streaming + DFlash2
rawmetal chat --model /path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --dflash /path/to/dflash2

# 5. Multi-model OpenAI + Anthropic server with on-demand auto-swap (http://127.0.0.1:8089)
rawmetal serve --scan ~/models --port 8089 --cache-dir ~/.cache/rawmetal/prefix
```

---

## Benchmarks

<p align="center">
  <img src="docs/m5max_benchmarks.svg" alt="RawMetal vs Sushi, oMLX, Saetta, llama.cpp NAX, and LM Studio MLX-NAX benchmarks on Apple M5 Max 48 GB" width="100%">
</p>

Measured directly on hardware with **SIP enabled**, **no `sysctl` tuning**, greedy `T=0`, and verified via `eval-ppl` KL divergence. Reproduce locally with `./benchmarks/repro_h2h.sh --model <path>`.

### Apple M5 Max (48 GB · 40 GPU cores · macOS 26.5.1 · Metal 4 NAX)

| Model | Format | Warm Load | Prefill (`tok/s`) | Decode (`tok/s`) | vs Baseline |
|---|---|---:|---:|---:|---|
| **`Qwen4-35B-A3B-oQ4e-mtp`** (`12–13 GiB` fp) | MLX `4/8-bit` *(+MTP)* | **`0.95 s`** | **`3,652–4,642`** *(`4,743` CLI)* | **`121.7`** *(M=1)* / **`163–171`** *(MTP)* / **`178–211`** *(+PLD)* | **Beats Sushi `1.9.2` (`STQ-4bpw`), Saetta & warm oMLX** |
| **`Qwen4-35B-A3B`** (`23 GiB` mmap) | GGUF `UD-Q4_K_XL` | **`0.11–0.43 s`** | **`3,305–3,629`** *(`3,718 @4K`)* | **`110.3`** *(M=1)* / **`164–172`** *(MTP)* | **2.3×** vs `llama.cpp` (`74.8`) |
| **`Qwen4-35B-A3B`** (`20.95 GiB` mmap) | MLX `4/5/8-bit` | **`0.09–0.27 s`** | **`3,604–4,090`** | **`113.6–116.9`** *(M=1)* | **+12% M=1 `tg` · +36–65% `pp`** vs Saetta |
| **`Qwen3.8-Flash-Next 125B`** (`70.6 GiB`) | GGUF `IQ3_XXS` | `1.4 s` | **`402`** *(`pp2048`)* | **`36.3`** / **`47.3`** *(DFlash2)* | **Runs on 48 GB** (`llama.cpp` OOM) |
| **`gemma-4-26B-A4B-it`** (`15.4 GiB`) | MLX `4-bit` | **`0.87 s`** | **`4,795–5,457`** *(`5,338 @2727`, `5,222 @4K`)* | **`121.6–139.1`** | **Beats warm oMLX (`5,123`) & +176% vs LM Studio** |
| **`ornith-1.5-35b`** (`20.2 GiB` MoE) | GGUF `Q4_K_M` | `0.4 s` | **`2,702`** *(`3,058 @2K`)* | **`149.9`** | **+24.7% `tg`** vs `llama.cpp` (`120.2`) |
| **`Qwen3.8-27B`** (`13.4 GiB` Dense) | MLX `4-bit` | **`0.17–0.73 s`** | **`873–972`** *(GPU NAX)* | **`33.8`** / **`77–125`** *(DFlash2)* | **2.5× `tg` (`DFlash2`)** vs oMLX & Saetta |
| **`omnicoder-9b`** (`5.3 GiB` Dense) | GGUF `Q4_K_M` | `0.2 s` | **`2,585`** | **`87.0`** | **+15% `pp` · +18.4% `tg`** vs `llama.cpp` |
| **`gemma-4-26b-a4b`** (`25.0 GiB` MoE) | GGUF `Q8_0` | `0.6 s` | **`3,216`** | **`88.0–99.6`** | **+8..+22% `tg`** vs `llama.cpp` |
| **`gemma-4-31b`** (`20.4 GiB` Dense) | GGUF `Q5_K_M` | `0.5 s` | **`751`** *(`pp2048`)* | **`18.9`** | **+52% `pp2048` · +5.1% `tg`** vs `llama.cpp` |

<details>
<summary><strong>Full M5 Max breakdown (4-Way Qwen4 vs Sushi 1.9.2, oMLX v0.8.5 &amp; Saetta 0.41.0 + 5-Arch UniversalLLM + LM Studio &amp; <code>llama.cpp</code>)</strong></summary>

#### 4-Way `Qwen4-35B-A3B` HTTP SSE Showdown (M5 Max 48 GB, `T=0`, `thinking=false`, Uncached, `ctx=32768`)

| Engine / Weights / Mode | Out-of-Box? | Ready + Warmup | RAM (`fp` / `rss`) | `pp~760` (`r1→r2`) | `pp~2550` (`r1→r2`) | `tg @760` (`r1/r2`) | `tg @2550` (`r1/r2`) |
|---|---|---:|---|---:|---:|---:|---:|
| **`RawMetal`** (`oQ4e-mtp`, Default MTP+PLD) | ✅ Native | **`0.95s + 0.05s`** | **`12–13 / 11.9 GB`** | **`3,407→3,652`** | **`3,952→4,642`** *(`4,743` CLI)* | **`160.3 / 210.8`** | **`176.3 / 178.1`** |
| **`RawMetal`** (`oQ4e-mtp`, Pure MTP `--no-pld`) | ✅ Native | **`0.98s + 0.06s`** | **`12–13 / 11.9 GB`** | `2,725→3,583` | **`3,923→4,127`** | **`168.5 / 171.1`** | **`160.2 / 163.4`** |
| **`RawMetal`** (`oQ4e-mtp`, M=1 `--mtp off --no-pld`) | ✅ Native | **`0.90s + 0.05s`** | **`12–13 / 11.8 GB`** | **`3,366→3,681`** | **`4,002→4,141`** | **`121.6 / 121.7`** | **`117.6 / 113.5`** |
| **`Sushi 1.9.2`** (`STQ-4bpw` `56.8G`, Default, Warm) | ⚠️ Bespoke STQ\* | `1.89s` *(cold ~38s)* | `21.0 / 19.7 GB` | `2,770→2,744` | `4,020→4,018` | `167.6 / 161.3` | `150.0 / 148.1` |
| **`Sushi 1.9.2`** (`STQ-4bpw`, Pure MTP `--no-mtp-lookup`) | ⚠️ Bespoke STQ\* | `16.48s + 0.09s` | `21.0 / 19.8 GB` | `2,759→2,758` | `4,060→4,017` | `154.3 / 159.3` | `143.6 / 147.2` |
| **`Sushi 1.9.2`** (`STQ-4bpw`, M=1 `--no-mtp`) | ⚠️ Bespoke STQ\* | `15.93s + 0.09s` | `20.0 / 19.3 GB` | `2,677→2,701` | `3,865→3,899` | `113.2 / 113.1` | `108.3 / 108.1` |
| **`oMLX v0.8.5`** (`oQ4e-mtp`, Tuned `ple_ssd_offload=True`) | ❌ `409`\*\* | `2.73s + 3.85s` | `22.0 / 9.0 GB` | `1,853→3,220` | `2,467→`**`4,675`** | `145.6 / 172.6` | `151.3 / 155.7` |
| **`oMLX v0.8.5`** (`oQ4e-mtp`, Default PLE resident) | ❌ `409`\*\* | `10.11s + 17.51s` | `34.0 GB` *(guard)* | `458` / guard | `1,141` / guard | `43.4` | `73.3` |
| **`Saetta 0.41.0`** (`oQ4e-mtp`, w/ symlinked `tokenizer.json`) | ❌ crash\*\*\* | `5.19s + 3.52s` | **`6.4 / 1.8 GB`** | `1,972→2,192` | `2,982→2,979` | `142.6 / 146.0` | `138.8 / 139.0` |

<sub>*`Sushi 1.9.2` (`MLX 0.32.3`, NAX on) refuses standard MLX (`oQ4e-mtp`, Unsloth) and GGUF Qwen4 packs and requires its `56.8 GB` STQ-4bpw pack. **`oMLX v0.8.5` requires `trust_remote_code: true`, `xgrammar`, and manual `qwen4_ple_ssd_offload=True` on 48 GB Macs (otherwise trips memory guard). ***`Saetta 0.41.0` crashes (`FileNotFound`) without a symlinked `tokenizer.json`.</sub>

#### Additional Native MLX Models vs `Saetta 0.41.0` & `oMLX v0.8.5` (Identical Weights, HTTP SSE, `T=0`, Uncached)

| Model (Same Local Directory) | Metric | **Saetta `0.41.0`** | **oMLX `v0.8.5`** *(5/5 native)* | **`rawmetal`** |
|---|---|---:|---:|---:|
| **`Qwen4-35B-A3B-MLX-4bit`** *(32.5 GiB mixed)* | Warm Ready / RAM | `9.53 s` | ❌ `409` load error\* | **`0.27 s`** *(`1.6–2.4 GB` fp)* |
| | Prefill `pp~760` / `pp~2550` | `2,171` / `3,006` | ❌ | **`3,604`** / **`4,090`** |
| | Decode **M=1** (`@760` / `@2550`) | `104.1` / `103.8`\*\* | ❌ | **`116.9`** / **`113.6`** |
| **`Qwen3.8-27B-MLX-4bit`** *(13.4 GiB dense)* | Warm Ready + Load / KV | `6.46 s` / `2.3 GB` | `23.10 s` / `~15.4 GB` | **`0.32–2.08 s`** / **`0.11 GB`** |
| | Prefill `pp512–741` / `pp2048–2617` *(GPU)* | `773` / `875` | **`933`** / **`980`** | `873` / **`972`** *(CLI)* |
| | Decode **M=1** / **Spec** | `32.1` / `38.1`\*\* | `31.8` / — | **`33.8`** / **`77–125`** *(DFlash2)* |
| **`gemma-4-26B-A4B-it-MLX-4bit`** *(15.4 GiB)* | Warm Ready + Load | ❌ unsupported | `7.08 s` | **`0.87 s`** *(CLI)* |
| | Prefill `pp~775` / `pp2048–2727` | ❌ | `876→4,671` / `1,665→5,123`\*\*\* | **`4,795`** / **`5,338–5,457`** *(CLI)* |
| | Decode **M=1** (`@775` / `@2727`) | ❌ | `129.3` / **`117.9`** | **`131.2`** / `116.6` |
| **`DeepSeek-V2-Lite-Chat-4bit`** *(MLA+64E)* | Load / `pp~650` / `tg` | ❌ | `0.87 s` / **`6,673`** / **`204.4`** | **`0.72 s`** / `5,112` / `191.8` *(`9.0 GB`)* |
| **`gemma-3-4b-it-4bit`** *(5:1 SWA)* | Load / `pp~650` / `tg` | ❌ | `3.39 s` / **`6,055`** / **`168.6`** | **`0.36 s`** / `5,229` / `154.0` *(`4.0 GB`)* |
| **`Qwen3-8B-4bit`** *(QK-norm)* | Load / `pp~650` / `tg` | ❌ | `1.04 s` / **`3,538`** / **`105.4`** | **`0.62 s`** / `2,684` / `103.3` |

<sub>*`oMLX v0.8.5` (`mlx-vlm` `qwen4_exp`) fails to load Unsloth's mixed-precision `Qwen4-35B-A3B-MLX-4bit` (`ValueError` on Q8 `block_inject_weight` shape `(4, 2048)` vs expected `(4, 1024)`). **Saetta enables prompt-lookup by default (`115.9`/`112.1` on Qwen4, `36.1–38.1` on Qwen3.8-27B); M=1 shows exact pass rate from `saetta` server logs. ***oMLX run #1 pays MLX JIT compile (`876`/`1,665`); run #2 shows warm JIT throughput.</sub>

#### MLX Models vs Official LM Studio MLX-NAX (`1.13.1`)

| Model / Metric (`--no-pld`) | LM Studio `1.13.1` | `rawmetal` GPU NAX | `rawmetal` GPU + ANE (`h17g`) | Delta |
|---|---:|---:|---:|---:|
| **`gemma-4-26B-A4B-it-MLX-4bit`** — Warm Load | `6.32 s` | **`0.87–0.94 s`** | — | **6.7× faster** |
| Prefill `pp48` / `pp512` / `pp2048` | `573.5` / `3,138.3` / `1,978.2` | **`1,007.9`** / **`3,282.0`** / **`3,076.5`** | — | **+76% / +4.6% / +55.5%** |
| Decode (`code` 200t / `@512` / `@2048`) | `105.7` / `102.2` / `83.1` | **`127.6`** / **`121.6`** / **`104.6`** | — | **+19%..+26%** |
| **`Qwen3.8-27B-MLX-4bit`** — Warm Load | `8.47 s` | **`0.17–0.24 s`** | **`0.73 s`** *(cached `hf4`)* | **11.5–50× faster** |
| Prefill `pp512` / `pp2048` | `630.8` / `583.6` | `613.3` / **`594.3`** | **`753.8`** / **`790.2`** | **+19.5% / +35.4%** |
| Decode (`@512` / `@2048`) | `24.30` / `23.76` | **`26.6–32.8`** / **`26.5`** | **`27.3`** / **`27.5`** | **+9.3%..+35%** |

#### GGUF Models vs Native `llama.cpp` (`MTLGPUFamilyMetal4`, NAX, `-ngl 99 -fa 1`)

| Model (GGUF, M5 Max 48 GB) | `llama.cpp` `pp48 / 512 / 2048` | `rawmetal` `pp48 / 512 / 2048` | `llama.cpp` `tg` | `rawmetal` `tg` (`M=1` / Spec) |
|---|---:|---:|---:|---:|
| **`omnicoder-9b-Q4_K_M`** | `702.8` / `2,254.5` / `2,226.1` | **`762.0`** / **`2,584.6`** / **`2,561.0`** | `73.47` | **`86.96`** |
| **`ornith-1.5-35b`** | `700.2` / **`2,766.2`** / `2,754.4` | **`910.9`** / `2,702.2` / **`3,058.0`** | `120.21` | **`149.90`** |
| **`gemma4-31b-q5_k_m`** | **`205.5`** / **`552.5`** / `494.2` | `155.4` / `517.0` / **`534.1`** | `17.94` | **`18.86`** |
| **`gemma4-26b-a4b-q8_0`** | **`778.8`** / **`3,250.7`** / **`3,109.3`** | `671–716` / `3,159–3,216` / `2,890–3,040` | `74.6–81.6` | **`88.0–99.6`** |
| **`Qwen4-35B-A3B UD-Q4_K_XL`** | `472.6` / `1,811.7` / `1,769.4` | **`701.3`** / **`2,090.0`** / **`2,108.0`** | `74.75` | **`96.45`** / **`146.3`** *(MTP)* |
| **`Qwen3.8-Flash-Next 125B`** | OOM crash | **`184.5`** *(`512`)* / **`402.2`** *(`2048`)* | OOM crash | **`36.26`** / **`40.7–47.3`** *(+DF2)* |

</details>

### Apple M1 Max (64 GB · 32 GPU cores · macOS 26.4.1 · Metal 4)

<p align="center">
  <img src="docs/m1max_benchmarks.svg" alt="RawMetal vs llama.cpp benchmarks and MICACHE3 V3 speedups on Apple M1 Max 64 GB" width="100%">
</p>

<details>
<summary><strong>Full Apple M1 Max head-to-head table vs <code>llama.cpp</code></strong></summary>

| Model | `llama.cpp` `pp512` | `rawmetal` `pp512` | `llama.cpp` `tg128` | `rawmetal` `tg` (`M=1` / Spec) | vs `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| **`Qwen3.8-Flash-Next 125B IQ3_XXS`** *(Resident)* | `311.1` | **`329.1`** | `25.7–26.1` | **`34.9`** / **`42.3–58.9`** *(DF2+PLD+Tree)* | **1.35×–2.28×** |
| **`Qwen4-35B-A3B UD-Q4_K_XL`** | `354.8` | **`658–868`** *(`819 @2K`, `868 @2.5K`)* | `43.96` | **`64.2–65.6`** / **`75.3–85.2`** *(MTP)* | **2.45× `pp` · 1.49×–1.94× `tg`** |
| **`Gemma 4 31B Dense Q5_K_M`** | `101.1` | **`129.8`** | `9.13` | **`11.5–12.1`** / **`12.4–19.6`** *(PLD)* | **1.28× `pp` · 1.26×–2.15× `tg`** |
| **`Gemma 4 26B-A4B MoE Q8_0`** | `973.0` | **`927–997`** *(`997 @2K`, `969 @2.7K`)* | `53.60` | **`58.6–64.6`** / **`66.0–88.4`** *(PLD)* | **1.11×–1.65× `tg`** |
| **`ornith-1.5:35b`** (`qwen35moe`) | `892.9` | **`925.8–965.0`** | `73.50` | **`101.2`** | **+37.7% `tg`** |
| **`omnicoder-9b` / `ornith-1.5:9b`** *(GPU+ANE)* | `487.9` | **`747.5–908.5`** *(`909 @2K`)* | `43.13` | **`60.1–60.9`** | **1.57–1.86× `pp` · 1.41× `tg`** |
| **`Llama-3.2-3B-Instruct-4bit`** *(MLX Q4)* | — | **`1,302`** *(`pp650`)* / **`1,229`** *(`pp2600`)* | — | **`108.7–125.2`** *(`123.3 @650`)* | **`0.000000` KL · `9.5×–24.5×` `MICACHE3` TTFT** |

</details>

---

## Supported Models

**Universal zero-copy weight layer:** All **21 GGML/GGUF formats** (`Q2_K`–`Q8_0`, `IQ2`–`IQ4`, `F16`/`BF16`/`F32`), **MLX Affine (`2/3/4/5/6/8`-bit & mixed per-tensor)**, **unquantized HuggingFace (`BF16`/`F16`/`F32`)**, and **Ollama** (`GGUF`, `NVFP4`, auto-discovered Vision `mmproj`).

| Family | Example Models | Speculative Decode | Capabilities |
|---|---|---|---|
| **Gemma 4 + Vision** | `26B-A4B MoE`, `31B Dense`, `E2B` / `E4B` | PLD | Native Vision (MLX + GGUF/Ollama `mmproj`), Shared-KV, PLE, NAX/MPP |
| **Gemma 2 / 3** | `Gemma 2 2B/9B/27B`, `Gemma 3 1B–27B` | PLD | FlashAttention + Split-K, SWA, dual RoPE, softcap, tool calling |
| **Qwen 4 / Flash-Next** | `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next 125B` | **MTP**, **DFlash2**, PLD | NVMe SSD MoE streaming, direct-NVMe PLE, `HC-Q8`, `MICACHE3` |
| **Qwen 3.5 / 3.6 / 3.8** | `Qwen3.8-27B`, `Qwen3.5 0.8B/9B/35B`, `Ornith`, `OmniCoder` | **MTP**, **DFlash2**, PLD | **GPU + ANE** prefill (SIP ON), 63.6 TFLOPS NAX, Vision, Ollama NVFP4 |
| **Llama 3 / 4** | `Llama 3.1/3.2/3.3`, `Llama 4 Scout / Maverick` | PLD | FlashAttention + Split-K, NoPE + QK-norm, NVMe MoE streaming, tools |
| **Qwen 2 / 2.5 / 3** | `Qwen2.5-Coder`, `Qwen3-32B`, `30B-A3B`, `235B-A22B` | PLD | FlashAttention + Split-K, shared experts, NAX MoE, NVMe streaming |
| **Mistral / Mixtral** | `Mistral 7B/Small`, `Mixtral 8x7B / 8x22B`, `Ministral` | PLD | Ring-buffer SWA FlashAttention, NVMe MoE streaming, tool calling |
| **DeepSeek-V2 / V3 / R1** | `DeepSeek-V2-Lite`, `DeepSeek-V3`, `DeepSeek-R1` | PLD | Native **MLA** (`192×128`), YaRN, group-limited MoE, `<think>`, SSD MoE |
| **GLM-4 / 4-MoE** | `GLM-4-9B`, `GLM-4.5`, `GLM-4.5-Air` | PLD | Partial RoPE (`0.5`), sigmoid MoE routing, NVMe MoE streaming |
| **Inkling 2** | `Inkling 2 Mini` | **MTP** | Native NVFP4 Metal kernels |

> [!NOTE]
> **Current limitations:** Architectures outside the families above (e.g. Nemotron-H, Mamba-2, RWKV, Phi-4-MoE) are not supported yet — open an [Architecture Request](https://github.com/anarh1st47/rawmetal/issues/new?template=model_request.yml). Gemma 4 Audio (`audio_tower`) is not yet supported (text + vision work). `rawmetal serve` handles one active request at a time (no continuous multi-user batching yet).

---

## Coding Agents

Start the local multi-model router once — `rawmetal serve` auto-sizes `--max-seq` (`32768` on ≥32 GB Macs, `16384` on ≥16 GB), emits OpenAI `context_length_exceeded` for clean auto-compaction, pins long tool sessions in RAM, and flushes `MICACHE3` to SSD before swapping models on demand:

```bash
# Scan a folder (select any local model from your harness dropdown; swaps on demand)
rawmetal serve --scan ~/models --port 8089 --cache-dir ~/.cache/rawmetal/prefix

# Or define explicit aliases (pass --lazy to defer loading until the first request)
rawmetal serve \
  --model qwen4-35b-a3b=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --model gemma4=/path/to/gemma-4-26B-A4B-it-MLX-4bit \
  --port 8089 --cache-dir ~/.cache/rawmetal/prefix
```

### Claude Code (`/v1/messages`)
```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8089 ANTHROPIC_API_KEY=rawmetal claude --model qwen4-35b-a3b
```

### OpenAI Codex CLI (`/v1/responses`)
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

<details>
<summary><strong>DeepSeek Harness (<code>dsh</code>) — <code>~/.dsh/cordis.patch.yml</code></strong></summary>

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

</details>

---

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="RawMetal Engine Architecture on Apple Silicon" width="100%">
</p>

- **Metal 3 & Metal 4 NAX/MPP Kernels:** Dedicated paths for Apple7–Apple9 (`simdgroup` MMA, coalesced 128-bit streaming dequant, 1-pass TGSM MLX Q4/Q8 GEMM) and Apple10 / M5 Max (`128×64` 63.6 TFLOPS SLC-swizzled NAX GEMM, tile-aligned `M_pad` `matmul2d`, `BM=64` MLX MoE MPP, split-256 `BK=32` NAX FlashAttention2, `BQ=32` reverse-tiled QSA, and Chunkwise Parallel GDN) with persistent `MTLBinaryArchive` PSO caching and unified 4-engine 64-bit checksummed `MICACHE3` V3 SSD prefix caching (with compact active-window SWA serialization).
- **Zero-Copy `mmap` Loader:** Maps GGUF shards, MLX safetensors, and Ollama blobs directly into unified-memory `MTLBuffer`s without Python or weight conversion.
- **Wired NVMe SSD MoE Arena:** Pins shared layers and hot experts within a safe physical budget (`--expert-cache-gb auto`, below macOS VM compressor cliffs) while streaming cold experts and `PLE` tables directly from NVMe with `F_NOCACHE`.
- **GPU + Apple Neural Engine (`h13g`–`h17g+`) Co-Execution:** Offloads dense MLP prefill to CoreML ANE via zero-copy `IOSurface` shared directly with Metal — up to **+35% prefill** with **SIP ON**.
- **Speculative Decoding Stack:** Native embedded/sidecar **MTP**, **DFlash2** (`DF2P` + BTV tree verify), and **PLD** (`SuffixCache`) with per-chip cost models.

---

## Accuracy

Every fast path (Metal 4 NAX/MPP, `HC-Q8`, BF16 GDN, speculative verify, odd-offset safetensors) is validated against FP32 / `M=1` / `llama.cpp` references via `rawmetal eval-ppl` and **16/16 `ctest`** (8/8 Metal 4 + 8/8 Metal 3 fallback on both M1 Max and M5 Max):

| Model / Fast Path | Reference | KL Divergence | Top-1 Parity |
|---|---|---:|---|
| **`Qwen4-35B-A3B-oQ4e-mtp`** (NAX Sparse QSA + PLE `mmap`) | Scalar QSA / `pread` | `mean 0.000004` (`0.000000` PLE) | **`100.00%`** top-1 & top-5 (`2560t`, `prefix=2304`) |
| **`gemma-4-26B-A4B-it-MLX-4bit`** (NAX FA2 + `BM=64` MoE) | FP32 `NO_PF` | `mean 0.000979` · `med 0.000000` | **`100.00%`** (`1536t`, `prefix=1280`), exact `PLD == M=1` |
| **`Qwen3.8-27B-MLX-4bit`** (63.6 TFLOPS NAX) | Metal 3 ref | `mean 0.000014` · `med 0.000000` | **`100.00%`**, `331/331` char-for-char exact |
| **`DeepSeek-V2-Lite-Chat-4bit`** (MLA `192×128` + 64E MoE) | `mlx_lm` / `NO_PF` | `mean 0.000006` | **`99.7%`** top-1 · **`5/5`** top-5 logit match vs `mlx_lm` |
| **`Qwen4-35B-A3B UD-Q4_K_XL`** (`kMoeH16` + `mHC`) | Baseline `M=1` | `med 0.000001` (`M=1`) · `0.000193` (PF) | **`98.96%`** top-1 · **`100%`** top-5 (`ppl 2.714`) |
| **`Gemma 4 31B Dense` GGUF** | `llama.cpp` | `mean 0.000005` | **`100%`** greedy parity vs `llama.cpp` |
| **`Gemma 4 26B-A4B MoE` GGUF** | `llama.cpp` | `med 0.000035` | **`100%`** greedy parity vs `llama.cpp` |

<details>
<summary><strong>Automated <code>ctest</code> suites (8/8 PASS in Metal 4 NAX &amp; Metal 3 fallback)</strong></summary>

| Suite | Coverage |
|---|---|
| `wave0_regression` | Core CPU/Metal math, tokenizer, chat templates, and CLI smoke tests |
| `e2e_synthetic` | End-to-end synthetic Metal prefill/decode, KV cache, and speculative verify |
| `flashnext_kernels` | `Qwen4` / `Flash-Next` fused Metal kernels (`mHC`, `HC-Q8`, GDN, QSA) |
| `flashnext_e2e` | `qwen4_moe` prefill/decode, direct-NVMe PLE, MTP & DFlash2 verify |
| `gemma4_e2e` | Gemma 4 Dense/MoE/E2B/E4B Shared-KV + PLE + PLD end-to-end parity |
| `universal_formats` | All 6 MLX bit-widths (`2..8`-bit × `g32/64/128` × `{BF16,F16}`), odd-header safetensors (`data_base % 2 == 1`), unaligned `F16/BF16/F32`, 320E mixed-bit MoE, Gemma 4 / FlashNext / UniversalQwen35 + MLX `SsdMoeArena` + Bundled MTP |
| `universal_llm` | Llama 4, Qwen 3 MoE, Mixtral GGUF, DeepSeek-V3 MLA (`rel=0.00013`), GLM-4-MoE, Gemma 3 (`rel=0.00063`), FlashAttention MMA/Split-K, **all 21 GGML formats**, multi-family tool templates |
| `gemma4_vision` | Safetensors `ClippableLinear` + FP32 `std_bias` (`rel=0.00000`), GGUF/Ollama `mmproj` CHW Conv2D (`rel=0.00022`), multimodal bidirectional MMA E2E + live-verified Gemma 4 E2B / 26B / 31B Vision |

</details>

---

## CLI Reference

```bash
rawmetal models   [--scan <dir>]                                          # Scan local models with RAM-fit diagnostics
rawmetal chat     --model <path-or-ollama://...>                          # Interactive chat
rawmetal run      --model <path> --prompt "..." [--image photo.png]       # Single-turn text or Vision generation
rawmetal serve    [--model [alias=]<path>]... [--scan <dir>] [--lazy]     # Multi-model OpenAI + Anthropic HTTP router
rawmetal bench    --model <path> --prompt-tokens 512                      # Prefill & decode throughput benchmark
rawmetal eval-ppl --model <path> --tokens-file <file>                     # Perplexity & KL divergence verification
rawmetal build-ane --model <path>                                         # Pre-build CoreML ANE prefill cache (SIP ON)
```

<details>
<summary><strong>Key tuning flags</strong></summary>

- `--image <path>` (repeatable in `run`) and `--mmproj <path>` (explicit GGUF vision projector; auto-discovered by default)
- `--kv-bits 8|16` (defaults to `16` on Gemma 4, `8` on Qwen)
- `--mtp auto|off|<path>` and `--mtp-depth N`
- `--dflash auto|off|<dir>` and `--no-pld`
- `--expert-cache-gb auto|0|<N>` and `--expert-pack` (NVMe SSD MoE streaming arena)
- `--ane-models auto|off|<dir>` and `--no-ane-share` (SIP-safe CoreML ANE prefill)
- `--cache-dir <dir>` (disk-backed `MICACHE3` prefix/state cache)

</details>

---

## License & Attribution

Copyright 2026 **Dmitrii Nikolaev**. Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Built and performance-engineered by Dmitrii Nikolaev in collaboration with **Antigravity** (Google DeepMind).

Originally forked from the MIT-licensed [`tinjakr/mometal`](https://github.com/tinjakr/mometal) (`f5ff330`, Copyright © 2026 Rijad Tinjak / starmo.ai — notice preserved in [NOTICE](NOTICE)), expanded with a universal zero-copy weight layer (all 21 GGML formats, MLX `2–8`-bit & mixed, HF `BF16/F16/F32`, Ollama), `UniversalLLM` (Llama 3/4, Qwen 2/3, Gemma 2/3, Mistral/Mixtral, DeepSeek MLA, GLM-4), Gemma 4 + native Vision, Qwen 4 / Flash-Next, wired NVMe SSD MoE streaming, multi-model auto-swap HTTP routing, and Metal 4 NAX kernels.
