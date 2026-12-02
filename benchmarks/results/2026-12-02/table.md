Apple M4 Max, 48 GiB, macOS 27.0, SIP off, AC power, commit `b22ff8b`, 2026-12-02. Weights `mlx-community/Qwen3.8-27B-4bit`, drafter `incoai/Qwen3.8-27B-DFlash2`.

| Tier | Configuration | Decode tok/s | 4k prefill tok/s | 32k prefill tok/s | 32k time to first token | Peak RAM over idle | Start |
|---|---|---:|---:|---:|---:|---:|---:|
| Same math | mometal: GPU only, no drafter, 16-bit KV | 29.6 | 266 | 231 | 138 s | 17.2 GiB | 0.7 s |
| Same math | mometal: GPU only, no drafter, 8-bit KV | 29.1 | n/a | n/a | n/a | n/a | 0.4 s |
| Same math | mlx-lm 0.32.2 (mlx 0.32.5): defaults | 27.2 | 236 | 211 | 151 s | 37.8 GiB | 2.5 s |
| Same math | mlx-lm 0.31.3 (mlx 0.32.1): defaults | 26.9 | 246 | 215 | 148 s | 36.6 GiB | 5.2 s |
| As shipped | mometal: single-copy ANE-Share + DFlash 2, 8-bit KV (needs SIP off) | 101.2 | 498 | 402 | 80 s | 18.8 GiB | 0.9 s |
| As shipped | mometal: single-copy ANE-Share, --ane-rows 256 | 100.4 | 734 | 544 | 59 s | 19.9 GiB | 1.2 s |
| As shipped | mometal: CoreML ANE prefill + DFlash 2, 8-bit KV (works with SIP on) | 103.0 | 455 | 407 | 79 s | 26.4 GiB | 0.7 s |
| As shipped | mometal: CoreML ANE prefill, --ane-rows 256 | 102.2 | 734 | 526 | 61 s | 26.9 GiB | 0.9 s |
| As shipped | mometal: GPU only + DFlash 2, 8-bit KV | 103.0 | 262 | 234 | 137 s | 18.2 GiB | 0.7 s |
| As shipped | Splash 1.7.3: defaults (ANE + DFlash 2, int8 KV) | 111.5 | 507 | 405 | 79 s | 21.8 GiB | 17.6 s |

Decode by task, tok/s (median of 3, minimum to maximum):

| Configuration | C++ ring buffer | Python LRU cache | C++ refactor | Technical prose | Mean |
|---|---:|---:|---:|---:|---:|
| mometal: GPU only, no drafter, 16-bit KV | 29.5 (29.5 to 29.6) | 29.6 (29.5 to 29.7) | 29.6 (29.5 to 29.7) | 29.6 (29.6 to 29.7) | 29.6 |
| mometal: GPU only, no drafter, 8-bit KV | 28.3 (28.3 to 29.5) | 28.8 (28.5 to 29.6) | 29.5 (28.8 to 29.6) | 29.5 (28.4 to 29.5) | 29.0 |
| mlx-lm 0.32.2 (mlx 0.32.5): defaults | 27.3 (26.4 to 27.3) | 27.3 (26.3 to 27.3) | 27.1 (26.1 to 27.2) | 27.1 (26.0 to 27.2) | 27.2 |
| mlx-lm 0.31.3 (mlx 0.32.1): defaults | 27.0 (26.7 to 27.3) | 27.0 (26.8 to 27.1) | 26.9 (26.7 to 27.0) | 26.9 (26.8 to 27.0) | 26.9 |
| mometal: single-copy ANE-Share + DFlash 2, 8-bit KV (needs SIP off) | 85.6 (85.4 to 85.6) | 116.8 (116.8 to 117.0) | 123.6 (123.1 to 123.9) | 74.9 (74.9 to 75.0) | 100.2 |
| mometal: single-copy ANE-Share, --ane-rows 256 | 87.3 (87.3 to 87.3) | 113.5 (113.2 to 113.6) | 118.0 (117.7 to 118.3) | 72.8 (72.7 to 72.8) | 97.9 |
| mometal: CoreML ANE prefill + DFlash 2, 8-bit KV (works with SIP on) | 90.1 (89.6 to 90.3) | 115.9 (115.9 to 116.2) | 115.9 (115.8 to 116.2) | 69.1 (69.1 to 69.3) | 97.8 |
| mometal: CoreML ANE prefill, --ane-rows 256 | 89.6 (88.4 to 89.6) | 114.8 (114.8 to 115.1) | 115.2 (115.0 to 115.3) | 68.5 (68.5 to 68.6) | 97.0 |
| mometal: GPU only + DFlash 2, 8-bit KV | 90.4 (89.3 to 90.4) | 115.7 (115.6 to 116.0) | 125.6 (125.3 to 125.8) | 69.0 (69.0 to 69.2) | 100.2 |
| Splash 1.7.3: defaults (ANE + DFlash 2, int8 KV) | 96.7 (96.2 to 97.0) | 129.9 (129.8 to 130.0) | 126.3 (125.1 to 126.7) | 71.0 (70.9 to 71.2) | 106.0 |

Comparisons (mometal relative to the other engine):

- Same math against mlx-lm 0.32.2 (mlx 0.32.5): decode +8.6%, 4k prefill +12.6%, 32k prefill +9.4%, peak RAM 17.2 GiB against 37.8 GiB.
- Same math against mlx-lm 0.31.3 (mlx 0.32.1): decode +9.7%, 4k prefill +7.8%, 32k prefill +7.2%, peak RAM 17.2 GiB against 36.6 GiB.
- As shipped, single-copy mode against mlx-lm 0.32.2 (mlx 0.32.5): 3.7 times the decode speed, 1.9 times the 32k prefill speed (2.6 times with `--ane-rows 256`), 0.50 times the peak RAM.
- As shipped, single-copy mode against mlx-lm 0.31.3 (mlx 0.32.1): 3.8 times the decode speed, 1.9 times the 32k prefill speed (2.5 times with `--ane-rows 256`), 0.51 times the peak RAM.
- As shipped, single-copy mode against Splash 1.7.3 at defaults: decode -9.3% (mean of tasks -5.4%; Splash 1.7.3 faster on 3 of 4 tasks), 4k prefill -1.8%, 32k prefill -0.7%, peak RAM 3.1 GiB lower, start 0.9 s against 17.6 s.
- As shipped, CoreML mode against Splash 1.7.3 at defaults: decode -7.6% (mean of tasks -7.7%; Splash 1.7.3 faster on 4 of 4 tasks), 4k prefill -10.2%, 32k prefill +0.4%, peak RAM 4.6 GiB higher, start 0.7 s against 17.6 s.
- As shipped, single-copy mode with `--ane-rows 256` against Splash 1.7.3 at defaults: decode -10.0% (mean of tasks -7.6%; Splash 1.7.3 faster on 3 of 4 tasks), 4k prefill +44.7%, 32k prefill +34.4%, peak RAM 1.9 GiB lower, start 1.2 s against 17.6 s.
- As shipped, CoreML mode with `--ane-rows 256` against Splash 1.7.3 at defaults: decode -8.3% (mean of tasks -8.4%; Splash 1.7.3 faster on 4 of 4 tasks), 4k prefill +44.9%, 32k prefill +29.9%, peak RAM 5.1 GiB higher, start 0.9 s against 17.6 s.
- Adding Neural Engine prefill to GPU + DFlash 2 raises peak RAM by 0.6 GiB in single-copy mode and by 8.2 GiB through CoreML.

Checks:

- 128k context, single-copy mode, 1 run: 126,970 prompt tokens at 244.5 tok/s, first token after 519 s, passkey recalled 1/1, peak RAM 19.3 GiB over idle, swap growth over the whole arm 0 MB.
- Passkey recalled in 54 of 54 prefill runs at 4k and 32k. No engine reported cached prompt tokens or emitted reasoning tokens.
- Swap grew during: mlx-lm 0.32.2 (mlx 0.32.5) (+1.2 GiB), mlx-lm 0.31.3 (mlx 0.32.1) (+4.0 GiB). No mometal or Splash arm grew swap.
- mometal with the drafter on produced the same text as with the drafter off in 5 of 12 runs (GPU only, 8-bit KV, temperature 0).
- Same text on all 3 fresh runs of every task: 7 of 10 configurations. Not stable: mometal: CoreML ANE prefill + DFlash 2, 8-bit KV (works with SIP on); mometal: CoreML ANE prefill, --ane-rows 256; mometal: GPU only + DFlash 2, 8-bit KV.
- Text identical, mometal: GPU only, no drafter, 16-bit KV against Splash 1.7.3: defaults (ANE + DFlash 2, int8 KV): 2 of 4 tasks.
- Text identical, mometal: GPU only, no drafter, 8-bit KV against Splash 1.7.3: defaults (ANE + DFlash 2, int8 KV): 3 of 4 tasks.
- Text identical, mometal: GPU only, no drafter, 16-bit KV against mlx-lm 0.32.2 (mlx 0.32.5): defaults: 1 of 4 tasks.
- Text identical, mometal: GPU only, no drafter, 16-bit KV against mometal: single-copy ANE-Share + DFlash 2, 8-bit KV (needs SIP off): 0 of 4 tasks.
- Same server, same task three times (not the headline; shows reuse of earlier output), median tok/s on repeat 1, 2, 3: mometal: GPU only, no drafter, 16-bit KV: 29.73, 29.56, 29.45; mometal: GPU only, no drafter, 8-bit KV: 29.09, 29.12, 29.11; mlx-lm 0.31.3 (mlx 0.32.1): defaults: 27.07, 27.12, 27.09; mometal: single-copy ANE-Share + DFlash 2, 8-bit KV (needs SIP off): 100.81, 106.51, 116.56; mometal: CoreML ANE prefill + DFlash 2, 8-bit KV (works with SIP on): 96.87, 106.09, 109.83; mometal: GPU only + DFlash 2, 8-bit KV: 95.93, 169.85, 165.56; Splash 1.7.3: defaults (ANE + DFlash 2, int8 KV): 97.64, 101.21, 98.72.
- WikiText-2 (2048 scored tokens), exact weights, 16-bit KV (reference): perplexity 7.851.
- WikiText-2 (2048 scored tokens), single-copy Neural Engine weights, 16-bit KV: perplexity 8.639, mean KL to the reference 0.0812, same top token as the reference 88.3%.
- WikiText-2 (2048 scored tokens), single-copy Neural Engine weights, 8-bit KV: perplexity 8.646, mean KL to the reference 0.0797, same top token as the reference 87.9%.
- Earlier README prefill figures (commit `4a4b3e5`, single-copy mode, another checkpoint and prompt), tok/s: 4k with --ane-rows 256 746.6 then, 733.5 now; 32k with --ane-rows 256 550.1 then, 543.9 now; 4k at default rows 531.7 then, 497.7 now; 128k at default rows 239.7 then, 244.5 now.
