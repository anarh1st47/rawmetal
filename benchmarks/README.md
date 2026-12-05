# Benchmarks

`h2h.py` compares rawmetal with other local runtimes through their OpenAI-compatible HTTP APIs. Results live in `results/<date>/`.

## Method

The same rules apply to every engine.

- **Weights.** `mlx-community/Qwen3.8-27B-4bit` for every engine, plus `incoai/Qwen3.8-27B-DFlash2` where the engine has a DFlash 2 drafter.
- **Isolation.** One server alive at a time, started fresh for each arm. Temperature 0, thinking off, engine defaults unless the arm's command says otherwise.
- **Timing.** Measured on the client. Time to first token is the first streamed delta. Prefill tok/s is `prompt_tokens / time_to_first_token`. Decode tok/s is `(completion_tokens - 1) / (last delta - first delta)`.
- **Prefill cells (4k, 32k, 128k).** WikiText-2 text with a passkey at mid-context and a question at the end. Each request starts with a random nonce, so no prefix cache can serve it. A run counts only if the passkey comes back.
- **Decode cell.** Four tasks, 384 tokens each. Every request gets a freshly started server and the same prompt text on every engine. Nothing from an earlier answer can be reused, and greedy outputs can be compared between engines.
- **Memory.** System-wide peak of `wired + compressor` pages above the pre-launch baseline, sampled twice a second. Process footprints are not comparable across engines, because weights that are mapped from a file do not count toward `phys_footprint`.
- **Start.** Process launch to the end of a first one-word reply, on the second launch. The first launch can include one-time compilation or calibration, depending on what was cached before the run; it is in the raw rows and not in the table.
- **Statistics.** Median of 3 with minimum and maximum. All raw rows, the server logs and the environment snapshot are published.
- **Quality.** `harden_suite.py ppl` on WikiText-2, saved as `quality.json` next to the raw rows; `report` folds it into the summary.

## Two tiers

- **Tier A, same math.** Exact weights, GPU only, no drafter, 16-bit KV. This isolates the kernels.
- **Tier B, as shipped.** Each engine with its own accelerations on: Neural Engine prefill, speculative decoding, 8-bit KV.

Tier B numbers are not kernel speed. They include options that change the arithmetic. `results/<date>/summary.json` carries the measured quality cost of rawmetal's options under `quality_wikitext2`.

## Why decode needs a fresh server per request

rawmetal keeps a suffix cache of earlier output and drafts from it. On one server, the second and third run of the same task decode much faster than the first. `--cells decode_session` records that effect. It is a real feature for agent loops that re-emit code, but it is not first-exposure speed, so the headline decode cell does not use it.

## Reproduce

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
M=/path/to/Qwen3.8-27B-4bit
D=/path/to/Qwen3.8-27B-DFlash2
OUT=benchmarks/results/$(date +%F)

python3 benchmarks/h2h.py prompts --model $M --out $OUT/prompts.json   # needs datasets + transformers
python3 benchmarks/h2h.py run --model $M --dflash $D --out $OUT        # stdlib only, about 90 minutes
python3 benchmarks/harden_suite.py --model $M --out-dir /tmp/q ppl && cp /tmp/q/hardening_results.json $OUT/quality.json
python3 benchmarks/h2h.py report --out $OUT                            # summary.json and table.md
python3 benchmarks/h2h.py report --out $OUT --check README.md          # exit 1 if the README block is stale
```

`prompts.json` holds WikiText-2 text (Creative Commons Attribution-ShareAlike), cut to length with a passkey inserted.

`run` refuses to start on battery or while another inference server is running. Pick arms with `--arms`, cells with `--cells`. The arm table at the top of `h2h.py` holds every launch command. Competitors need `mlx_lm.server` and `splash` on `PATH`; a second mlx-lm in `benchmarks/engines/mlx-lm-latest/` is picked up as its own arm.

## Other scripts

- `harden_suite.py`: rawmetal-only quality and reliability checks (WikiText-2 perplexity and KL, HumanEval, long-context sweep).
- `eval_quest.py`: block-sparse KV quality and speed.
