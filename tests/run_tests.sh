#!/usr/bin/env bash
set -euo pipefail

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

echo ""
echo "==> [2/5] Building & running Wave 0 GPU regression suite -> ${W0_GPU_BIN}"
clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fobjc-arc \
    -I"${ROOT_DIR}/src" -I"${ROOT_DIR}/shaders" \
    -framework Metal -framework Foundation \
    "${ROOT_DIR}/tests/test_wave0_gpu.mm" \
    -o "${W0_GPU_BIN}"
"${W0_GPU_BIN}" "${ROOT_DIR}/shaders"

echo ""
echo "==> [3/5] Building & running Wave 1 CPU regression suite -> ${W1_CPU_BIN}"
clang++ -std=c++20 -O2 -Wall -Wextra -Werror \
    -I"${ROOT_DIR}/src" -I"${ROOT_DIR}/shaders" \
    "${ROOT_DIR}/tests/test_wave1_cpu.mm" \
    "${ROOT_DIR}/src/sampler.cpp" \
    -o "${W1_CPU_BIN}"
"${W1_CPU_BIN}"

echo ""
echo "==> [4/5] Building & running Wave 1 GPU regression suite -> ${W1_GPU_BIN}"
clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fobjc-arc \
    -I"${ROOT_DIR}/src" -I"${ROOT_DIR}/shaders" \
    -framework Metal -framework Foundation \
    "${ROOT_DIR}/tests/test_wave1_gpu.mm" \
    -o "${W1_GPU_BIN}"
"${W1_GPU_BIN}" "${ROOT_DIR}/shaders"

echo ""
echo "==> [5/5] Syntax-checking Python benchmarks & scripts"
python3 -m py_compile "${ROOT_DIR}"/benchmarks/*.py "${ROOT_DIR}"/scripts/*.py
echo "[PASS] python3 -m py_compile benchmarks/*.py scripts/*.py"

echo ""
echo "ALL WAVE 0 + WAVE 1 REGRESSION TESTS PASSED!"
