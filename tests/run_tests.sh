#!/usr/bin/env bash
set -euo pipefail

CPU_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --cpu-only) CPU_ONLY=1 ;;
        -h|--help)
            echo "Usage: $0 [--cpu-only]"
            exit 0 ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1 ;;
    esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W0_CPU_BIN="/tmp/test_wave0_cpu"
W0_GPU_BIN="/tmp/test_wave0_gpu"
W1_CPU_BIN="/tmp/test_wave1_cpu"
W1_GPU_BIN="/tmp/test_wave1_gpu"

echo "==> [1/5] Building & running Wave 0 CPU regression suite -> ${W0_CPU_BIN}"
clang++ -std=c++20 -O2 -Wall -Wextra -Werror \
    -I"${ROOT_DIR}/src" -I"${ROOT_DIR}/shaders" \
    "${ROOT_DIR}/tests/test_wave0_cpu.mm" \
    "${ROOT_DIR}/src/sampler.cpp" \
    -o "${W0_CPU_BIN}"
"${W0_CPU_BIN}"

if [[ "$CPU_ONLY" -eq 0 ]]; then
    echo ""
    echo "==> [2/5] Building & running Wave 0 GPU regression suite -> ${W0_GPU_BIN}"
    clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fobjc-arc \
        -I"${ROOT_DIR}/src" -I"${ROOT_DIR}/shaders" \
        -framework Metal -framework Foundation \
        "${ROOT_DIR}/tests/test_wave0_gpu.mm" \
        -o "${W0_GPU_BIN}"
    "${W0_GPU_BIN}" "${ROOT_DIR}/shaders"
else
    echo ""
    echo "==> [2/5] Skipping Wave 0 GPU regression suite (--cpu-only)"
fi

echo ""
echo "==> [3/5] Building & running Wave 1 CPU regression suite -> ${W1_CPU_BIN}"
clang++ -std=c++20 -O2 -Wall -Wextra -Werror \
    -I"${ROOT_DIR}/src" -I"${ROOT_DIR}/shaders" \
    "${ROOT_DIR}/tests/test_wave1_cpu.mm" \
    "${ROOT_DIR}/src/sampler.cpp" \
    -o "${W1_CPU_BIN}"
"${W1_CPU_BIN}"

if [[ "$CPU_ONLY" -eq 0 ]]; then
    echo ""
    echo "==> [4/5] Building & running Wave 1 GPU regression suite -> ${W1_GPU_BIN}"
    clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fobjc-arc \
        -I"${ROOT_DIR}/src" -I"${ROOT_DIR}/shaders" \
        -framework Metal -framework Foundation \
        "${ROOT_DIR}/tests/test_wave1_gpu.mm" \
        -o "${W1_GPU_BIN}"
    "${W1_GPU_BIN}" "${ROOT_DIR}/shaders"
else
    echo ""
    echo "==> [4/5] Skipping Wave 1 GPU regression suite (--cpu-only)"
fi

echo ""
echo "==> [5/5] Syntax-checking Python benchmarks & scripts"
python3 -m py_compile "${ROOT_DIR}"/benchmarks/*.py "${ROOT_DIR}"/scripts/*.py
echo "[PASS] python3 -m py_compile benchmarks/*.py scripts/*.py"

echo ""
if [[ "$CPU_ONLY" -eq 0 ]]; then
    echo "ALL WAVE 0 + WAVE 1 REGRESSION TESTS PASSED!"
else
    echo "ALL CPU + PYTHON REGRESSION TESTS PASSED (--cpu-only)!"
fi
