# RawMetal Benchmarks

## Quick Reproducible Head-to-Head (`repro_h2h.sh`)

Run a warm-cache prefill (`pp48 / pp512 / pp2048`), decode (`tg128`), and greedy sanity check on any local GGUF, MLX, or `ollama://` model — and compare side-by-side against `llama-bench` when installed:

```bash
./benchmarks/repro_h2h.sh \
  --model /path/to/model.gguf \
  --llama-bench $(command -v llama-bench)
```

For MLX directories or Ollama tags:

```bash
./benchmarks/repro_h2h.sh --model /path/to/gemma-4-26B-A4B-it-MLX-4bit
./benchmarks/repro_h2h.sh --model ollama://ornith-1.5:35b
```

## Additional Verification Scripts

- `harden_suite.py` — WikiText-2 perplexity / KL divergence, HumanEval, and long-context quality sweep.
- `eval_quest.py` — Quest block-sparse KV cache accuracy evaluation.
- `h2h.py` — Multi-engine OpenAI HTTP server benchmark harness.
