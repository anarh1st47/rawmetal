#!/usr/bin/env bash
# Reproducible head-to-head benchmark: rawmetal vs llama-bench (optional) on any GGUF or MLX model.
#
# Usage:
#   ./benchmarks/repro_h2h.sh --model <path-or-ollama://...> [--llama-bench /path/to/llama-bench] \
#                             [--rawmetal ./build/rawmetal] [--prompts "48 512 2048"] [--extra "..."]
set -euo pipefail

MODEL=""
RAWMETAL_BIN="$(cd "$(dirname "$0")/.." && pwd)/build/rawmetal"
LLAMA_BENCH="$(command -v llama-bench || true)"
PROMPTS="48 512 2048"
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)       MODEL="$2"; shift 2 ;;
        --rawmetal)     RAWMETAL_BIN="$2"; shift 2 ;;
        --llama-bench) LLAMA_BENCH="$2"; shift 2 ;;
        --prompts)     PROMPTS="$2"; shift 2 ;;
        --extra)       EXTRA_ARGS="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,8p' "$0"
            exit 0 ;;
        *) echo "Unknown flag: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "$MODEL" ]]; then
    echo "Error: --model is required" >&2
    exit 1
fi
if [[ ! -x "$RAWMETAL_BIN" ]]; then
    echo "Error: rawmetal binary not found at $RAWMETAL_BIN (run cmake --build build -j)" >&2
    exit 1
fi

echo "=================================================================="
echo "System: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m) | macOS $(sw_vers -productVersion)"
echo "Memory: $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB | Model: $MODEL"
echo "=================================================================="

if [[ -n "$LLAMA_BENCH" && -x "$LLAMA_BENCH" && -f "$MODEL" ]]; then
    P_CSV="$(echo "$PROMPTS" | tr ' ' ',')"
    echo ""
    echo "--- [llama.cpp] llama-bench (-ngl 99 -fa 1 -r 2) ---"
    "$LLAMA_BENCH" -m "$MODEL" -p "$P_CSV" -n 128 -ngl 99 -fa 1 -r 2 2>&1 | grep -E "^\|" || true
    sleep 2
fi

echo ""
echo "--- [rawmetal] warm bench (pure GPU baseline: --no-pld --mtp off --no-dflash --ane-models off ${EXTRA_ARGS}) ---"
# Warm page cache & shader cache once
# shellcheck disable=SC2086
"$RAWMETAL_BIN" bench --model "$MODEL" --prompt-tokens 48 --max-tokens 16 --no-pld --mtp off --no-dflash --ane-models off $EXTRA_ARGS >/dev/null 2>&1 || true

for P in $PROMPTS; do
    TG=128
    [[ "$P" -ge 2048 ]] && TG=64
    echo ""
    echo "[rawmetal pp${P} tg${TG}]"
    # shellcheck disable=SC2086
    "$RAWMETAL_BIN" bench --model "$MODEL" --prompt-tokens "$P" --max-tokens "$TG" --no-pld --mtp off --no-dflash --ane-models off $EXTRA_ARGS 2>&1 \
        | grep -E "Model:|Load:|Prefill:|Decode:|Wired streaming arena|Streaming arena stats"
    sleep 1
done

echo ""
echo "--- [rawmetal] greedy sanity check (17 * 23) ---"
# shellcheck disable=SC2086
"$RAWMETAL_BIN" run --model "$MODEL" --prompt "What is 17 * 23? Answer with just the number." --max-tokens 16 --temp 0 --no-pld --mtp off --no-dflash --ane-models off $EXTRA_ARGS 2>&1 | tail -n 5
