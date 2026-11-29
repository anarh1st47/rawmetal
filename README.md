# mometal

A zero-dependency C++20, Objective-C++, Metal 3.0+, and Apple Neural Engine (ANE) inference engine for Apple Silicon (M1–M5), engineered for high-throughput, low-memory local serving of hybrid linear/full-attention models (Qwen3.5/3.8 + Vision) and Inkling 2 Mini.

## Key Capabilities

- **Single-Copy ANE + Metal GPU Weight Sharing (`--ane-share`)**: Runs dense MLP prefill on Apple's Neural Engine while Metal GPU decode reads the **exact same physical pages** from `/Library/Caches/com.apple.aned/.../model.hwx` via read-only `MAP_SHARED` — eliminating duplicate `.safetensors` MLP memory wiring. Includes a native zero-Python ARM64 NEON 4-bit `.mlmodelc` builder (`mometal build-ane`, ~7–8 s for 64 layers across `hf4`, `lut4`, and `nf4`) with automatic GPU-only fallback when macOS SIP restricts the ANE cache.
- **Zero-Disk-Copy GPU DFlash 2 & Optimal Speculative Trees (`--dflash`, `--mtp`)**: On-the-fly ARM64 NEON `BF16 → Q4_AFFINE_G64` loading with automatic `hidden_size` + `vocab_size` validation, single-command-buffer GPU block-diffusion drafting, fallback to built-in 1-layer MTP (`BitScreen` 1-bit sign pre-filter), Submodular PQ-DP tree verification (`M ∈ {4, 8}` context-aware target verify), multi-branch **SuffixCache / Wide-DAG** prompt & repository drafting (`--suffix-dir`), and exact lossless rejection sampling (Kantorovich-Hybrid + Philox Gumbel-Clock).
- **128k Long-Context Memory & Attention (`KV8` / `KV4` / `FP16`)**:
  - Unified bucket-free and 2D-tiled FlashAttention kernels across Metal 3.0/3.1 (M1–M5) with zero context-length PSO explosion.
  - 32-token slab-indexed Copy-on-Write **Radix KV pool** (`~0.70 GiB` idle footprint at both `4k` and `128k`, zero upfront 128k allocation, `0.00 MiB` swap through `128k`).
  - Optional opt-in **Quest** query-aware block-sparse decode (`--sparse-kv-budget 8192`).
  - 6-slot in-RAM GDN/KV/DFlash snapshot ring (sub-ms rollback/fork across agent turns) + 16-byte-aligned zero-copy `mmap` disk-backed `MICACHE1/2` prefix caching (`--cache-dir`, `~9.5 GB/s` restore — `3.4 GiB` / `100k` context in `~350 ms`, configurable `--max-disk-cache-gb`).
- **Built-In OpenAI & Anthropic HTTP Server (`mometal serve`)**: Supports OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), native Anthropic (`/v1/messages`, `/v1/messages/count_tokens`, `thinking`, `tool_use`/`tool_result`, `cache_control` breakpoints, vision), prefix-cached multi-turn tokenization (`<1 ms` warm turn overhead at `100k+`), preemptible shadow pre-prefill (`/v1/messages/prewarm`, `/v1/prewarm`), sub-50 ms mid-prefill disconnect cancellation with partial prefix salvage, coalesced RFC 3629 UTF-8 streaming SSE, and `/health`.
- **Zero External Runtime Dependencies**: Pure C++20 + Objective-C++ + Apple frameworks (`Metal`, `Foundation`, `CoreML`, `ImageIO`). No Python, no MLX, no external JSON/HTTP libraries.

## How Single-Copy ANE Weight Sharing Works

Offloading 27B dense MLP prefill to Apple's Neural Engine more than doubles prompt processing throughput on Apple Silicon, but naively pairing ANE prefill with Metal decode wires both the `~15.4 GiB` `.safetensors` checkpoint and `~8.7 GiB` of compiled CoreML `model.hwx` + I/O buffers.

`mometal` enforces a strict all-layer **single-copy ANE-Share** path (if any layer fails boot-time verification, ANE is unloaded and the engine falls back cleanly to GPU-only):

1. `mometal build-ane` (also invoked automatically on first `--ane-share` run) quantizes dense MLP weights natively on CPU using ARM64 NEON into 4D `conv1x1` `.mlmodelc` packs (`r64-c4d` unified default; `--ane-rows 256` peak-prefill option).
2. At boot, `mometal` parses Apple's Mach-O (`0xbeefface`) `__KERN*` 16-chunk 4-bit weight layout inside `/Library/Caches/com.apple.aned/.../model.hwx`, verifies the bytes bit-exact against `weight.bin` (cached in `.hwx_manifest`), and maps those files read-only via `MAP_SHARED`.
3. Metal GPU decode kernels read directly from those shared physical pages (`G=32` / `G=8` across M1–M5), leaving the duplicate `.safetensors` MLP weights unmapped and unwired.

## Verified Benchmarks (Apple M4 Max 48 GiB, AC Power)

Measured on `Qwen3.8-27B` 4-bit + `DFlash 2`, `KV8` dense default, unified `r64-c4d` single-copy ANE-Share (`64/64` verified), `0.00 MiB` swap added across all runs. Idle physical footprint (`ri_phys_footprint`) is **`~701 MiB`** at both `--max-seq 4096` and `--max-seq 131072` (`0.0 MiB` upfront 128k allocation; shared ANE weights live in `~8 GiB` wired shared pages).

### Short- & Long-Context Performance (`4k → 128k`)

| Workload / Context | Mode | Prefill / Marginal PF | Decode Throughput | Peak Process Footprint | Swap Added |
|---|---|---:|---:|---:|---:|
| `4k` coding (`C++20 LRU`) | Dense `KV8` (`r64-c4d`) | `524 tok/s` (`706` w/ `--ane-rows 256`) | **`125.9 tok/s`** (`T=0`) · **`106.2`** (`T=0.7`) | `~1.30 GiB` | `0.00 MiB` |
| `4k` edit / copy span | Dense `KV8` + Wide-DAG | `524 tok/s` | **`419.5 tok/s`** (`448.3` pk, `T=0`) | `~1.30 GiB` | `0.00 MiB` |
| `64k` real codebase (4-prompt mean) | Dense `KV8` (`M ∈ {4,8}`) | `347 tok/s` cold | **`50.6 tok/s`** (`T=0`) · **`48.4`** (`T=0.7`) | `3.69 GiB` | `0.00 MiB` |
| `100k` multi-turn `serve` (`--cache-dir`) | Dense `KV8` (`r64-c4d`) | `299.7 tok/s` cold · `205.1` (`+1k` marginal) | **`44.3 tok/s`** (`T=0`) · `351 ms` `3.4 GiB` disk restore | `~5.4 GiB` | `0.00 MiB` |
| `105k` real codebase (4-prompt mean) | Dense `KV8` (`M ∈ {4,8}`) | `157.4 tok/s` (`+1024` marginal) | **`42.2 tok/s`** (`T=0`) · **`40.3`** (`T=0.7`) | `~5.4 GiB` | `0.00 MiB` |
| `127k` real codebase (`think` / hard non-EN) | Dense `KV8` (`M ∈ {4,8}`) | `123.9 tok/s` (`+1024` marginal) | **`39.5 tok/s`** / **`24.5 tok/s`** (`T=0`) | `6.17 GiB` | `0.00 MiB` |
| `64k` / `105k` / `127k` (`think`) | Opt-in Quest-8k (`--sparse-kv-budget 8192`) | `349 / 254 tok/s` (`64k / 128k`) | **`70.9 / 69.0 / 88.7 tok/s`** (`T=0`) | `3.84–6.63 GiB` | `0.00 MiB` |

*Notes:*
- Exact dense `KV8` is always the default (`--sparse-kv-budget 0`). Single-prompt `64k` coding queries reach `62.0 tok/s` dense (`78.1–92.6 tok/s` Quest-8k); at `64k–128k`, Wide-DAG copy spans reach `189.2–212.8 tok/s` (`64k` dense) and `328.3–385.3 tok/s` (`64k–128k` Quest-8k).
- Adding `--ane-rows 256` selects the `r256-c4d` ANE pack for peak long-prompt prefill (`~707 tok/s` at `4k`, `~528 tok/s` at `32k`, `~262 tok/s` at `64k+1k`, `~289 tok/s` at `128k`).
- In `mometal serve`, `100k` warm multi-turn host overhead (HTTP parse + prefix-cached tokenization + coalesced SSE framing) is `~2.5 ms`, and mid-prefill disconnect cancels within `<50 ms` while salvaging completed prefix chunks into the RAM snapshot ring.

### Cross-Chip M1–M5 ANE Formats & 4-Bit Quality (WikiText-2, 2,048 scored tokens, `KV8`)

| Format | Chips | 64-Layer `build-ane` | WT-2 PPL | Mean KL vs `exact_g64` | Top-1 | Top-5 |
|---|---|---:|---:|---:|---:|---:|
| `exact_g64` (GPU ref) | M1–M5 | — | **7.787** | `0.0000` | `100.00%` | `100.00%` |
| **`--format nf4`** | **M1–M3 (default), M4–M5** | **7.23 s** | **8.070** | **`0.0347`** | **`92.82%`** | **`99.85%`** |
| **`--format hf4`** | M4/M5+ (default) | **8.39 s** | `8.249` | `0.0550` | `89.75%` | `99.80%` |
| `--format lut4` | M1–M5 | `~7.5 s` | — | — | — | — |

On M1–M3, `ANECompiler` promotes linear `hf4` to 8-bit; `lut4` and `nf4` preserve true `0.503 B/wt` across M1–M5 (and `mometal` supports both `G=8` and `G=32` single-copy GPU dequantization kernels across M1–M5). Run `python3 scripts/probe_m_chip.py` to check local Metal 3.0, ANE architecture, and single-copy compatibility in ~30 seconds.

## Build & Install

Requires macOS 15+ on Apple Silicon (M1–M5), Xcode Command Line Tools, and CMake `>= 3.24`.

```bash
# Build Release binary (zero runtime dependencies)
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j

# Optional: install binary and Metal shaders (resolved relative to the executable)
cmake --install build --prefix /usr/local
```

## Quickstart

Download any compatible 4-bit MLX checkpoint (e.g., [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit)) and optional DFlash 2 drafter (e.g., [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)):

```bash
# 1. Serve with single-copy ANE-Share + DFlash 2 (auto-builds r64-c4d ANE pack on first run)
./build/mometal serve \
  --model /path/to/Qwen3.8-27B-4bit \
  --dflash /path/to/Qwen3.8-27B-DFlash2 \
  --ane-share \
  --max-seq 131072 --kv-bits 8 \
  --cache-dir ~/.cache/mometal-prefix \
  --host 127.0.0.1 --port 8089

# 2. Pure GPU mode (works out of the box with SIP enabled, zero weight duplication)
./build/mometal serve \
  --model /path/to/Qwen3.8-27B-4bit \
  --dflash /path/to/Qwen3.8-27B-DFlash2 \
  --no-ane-share \
  --max-seq 65536 --kv-bits 8 \
  --host 127.0.0.1 --port 8089

# 3. Universal M1-M5 NF4 quality mode
./build/mometal build-ane --model /path/to/Qwen3.8-27B-4bit --format nf4
./build/mometal serve \
  --model /path/to/Qwen3.8-27B-4bit \
  --dflash /path/to/Qwen3.8-27B-DFlash2 \
  --ane-share --ane-tag nf4 \
  --max-seq 131072 --kv-bits 8

# 4. Index a local repository into the suffix cache for faster coding edits
./build/mometal serve \
  --model /path/to/Qwen3.8-27B-4bit \
  --suffix-dir /path/to/your/repo \
  --max-seq 131072 --kv-bits 8

# 5. One-shot CLI prompt, interactive chat, or synthetic benchmark
./build/mometal run   --model /path/to/Qwen3.8-27B-4bit --prompt "Explain radix KV caching."
./build/mometal chat  --model /path/to/Qwen3.8-27B-4bit --max-seq 32768
./build/mometal bench --model /path/to/Qwen3.8-27B-4bit --prompt-tokens 4096 --gen-tokens 128
```

### Common CLI Flags

| Flag | Description |
|---|---|
| `--model <dir>` | Path to model directory containing `config.json` and `.safetensors` |
| `--model-name <id>` | Model ID returned by HTTP endpoints (default: basename of `--model`) |
| `--max-seq <N>` | Maximum full-attention KV capacity (default: `8192`; lazy-grown via Radix KV slabs) |
| `--kv-bits 16\|8\|4` | Full-attention KV cache precision (default: `8`) |
| `--sparse-kv-budget <N>` | Opt-in Quest block-sparse decode budget (`0` = exact dense, e.g. `8192`) |
| `--dflash [auto\|off\|dir]` | DFlash 2 drafter (`--no-dflash` falls back to built-in 1-layer MTP) |
| `--mtp [auto\|off\|dir]` | Built-in MTP speculative decoding (`--mtp off` disables drafter completely) |
| `--no-pld` | Disable SuffixCache & Wide-DAG prompt-lookup speculative drafting |
| `--suffix-dir <dir>` | Index code/text files into SuffixCache for speculative drafting (repeatable) |
| `--ane-share` / `--no-ane-share` | Enable/disable single-copy ANE-Share (auto-falls back to GPU if `aned` cache is unreadable) |
| `--ane-rows 64\|256\|32` | ANE batch rows per dispatch (default: unified `r64-c4d`; `256` for peak long prefill) |
| `--cache-dir <dir>` | Enable disk-backed `MICACHE1/2` prefix cache |
| `--max-disk-cache-gb <N>` | Disk prefix cache cap in GiB (default: `6`; `0` = unlimited) |
| `--cors-origin <origin>` | CORS `Access-Control-Allow-Origin` header in `serve` mode (default: `*`; empty omits header) |
| `--no-keep-warm` | Disable periodic idle GPU/ANE keep-warm pings in `serve` mode |
| `--seed <N>` | Deterministic RNG seed for stochastic sampling (default: `42`) |

## HTTP API (`mometal serve`)

| Endpoint | Description |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat completions (streaming SSE + non-streaming, tools, reasoning, vision) |
| `POST /v1/completions` | OpenAI-compatible text completions |
| `GET /v1/models` | Lists the active model (`--model-name` or directory basename) |
| `POST /v1/messages` | Native Anthropic Messages API (`thinking`, `tool_use`/`tool_result`, `cache_control`, vision, SSE) |
| `POST /v1/messages/count_tokens` | Exact token count for Anthropic message payloads |
| `POST /v1/messages/prewarm` · `/v1/prewarm` | Preemptible background prefix pre-prefill into RAM/disk cache (yields immediately to live requests) |
| `GET /health` | Health check and model readiness metadata |

## Environment Variables

- `MOMETAL_PROFILE=1`: Emit per-stage Metal/ANE/speculative timing diagnostics to `stderr`.
- `MOMETAL_DFLASH_CACHE_DIR=/path`: Additional directory to check during `--dflash auto` discovery.
- `MI_ALLOW_LOCAL_IMAGE_PATHS=1`: Opt in to loading local filesystem image paths in multimodal API requests (disabled by default for safety; `data:` base64 URIs always work).

## Caveats & Operational Notes

- **Experimental Single-Copy ANE-Share & macOS SIP**: Single-copy ANE-Share reads Apple's Mach-O `model.hwx` `__KERN*` layout inside `/Library/Caches/com.apple.aned/.../ModelAssetsCache`, which macOS protects with SIP (`com.apple.rootless`). Enabling `--ane-share` currently requires disabling SIP and granting read ACL access to your user:
  ```bash
  sudo chmod -R +a "user:$USER allow list,search,readattr,readextattr,readsecurity,file_inherit,directory_inherit" /Library/Caches/com.apple.aned
  ```
  With SIP enabled, `mometal` detects `EACCES` immediately at startup and falls back cleanly to GPU-only mode (or pass `--no-ane-share` explicitly). GPU-only + `--dflash` works out of the box without modifying SIP and never duplicates weights.
- **Single-Lane Interactive Serving**: The built-in HTTP server serializes active inference through a single-lane mutex optimized for low-latency single-user workflows and coding agents (with preemptible `/v1/messages/prewarm` and mid-prefill disconnect cancellation), rather than multi-tenant continuous batching.
- **Cross-Chip Verification Scope**: `lut4` / `nf4` 4-bit ANE layouts were verified bit-exact across `h13g` (M1) through `h17g` (M5) via `ANECompiler.framework`; live end-to-end throughput numbers above were measured on an Apple M4 Max (48 GiB).

## License

Code is licensed under the [MIT License](LICENSE).
