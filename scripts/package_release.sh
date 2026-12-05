#!/usr/bin/env bash
# Build and package a self-contained, relocatable macOS arm64 release archive of RawMetal.
#
# Usage:
#   ./scripts/package_release.sh [version] [--skip-gpu-tests]
#
# Example:
#   ./scripts/package_release.sh v0.9.0-beta
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION=""
SKIP_GPU_TESTS="${RAWMETAL_SKIP_GPU_TESTS:-0}"

for arg in "$@"; do
    case "$arg" in
        --skip-gpu-tests|--ci) SKIP_GPU_TESTS=1 ;;
        -h|--help)
            sed -n '2,8p' "$0"
            exit 0 ;;
        *)
            if [[ -z "$VERSION" ]]; then
                VERSION="$arg"
            else
                echo "Error: unexpected argument '$arg'" >&2
                exit 1
            fi ;;
    esac
done

if [[ -z "$VERSION" ]]; then
    VERSION="$(git -C "$ROOT" describe --tags --always --dirty 2>/dev/null || echo dev)"
fi
EMBED_VERSION="${VERSION#v}"

ARCH="$(uname -m)"
if [[ "$ARCH" != "arm64" ]]; then
    echo "Error: rawmetal targets Apple Silicon (arm64); detected $ARCH" >&2
    exit 1
fi

# Auto-detect headless CI VMs lacking a paravirtualized Metal GPU (e.g. GitHub Actions macos-15)
if [[ "$SKIP_GPU_TESTS" -eq 0 && "${CI:-}" == "true" ]]; then
    if ! system_profiler SPDisplaysDataType 2>/dev/null | grep -qi "Metal"; then
        echo "==> Headless CI VM without Metal GPU detected; switching to CPU-only tests"
        SKIP_GPU_TESTS=1
    fi
fi

BUILD_DIR="$ROOT/build-release"
DIST_DIR="$ROOT/dist"
PKG_NAME="rawmetal-${VERSION}-macos-${ARCH}"
STAGE_DIR="$DIST_DIR/$PKG_NAME"

rm -rf "$STAGE_DIR"
mkdir -p "$DIST_DIR"

echo "==> Configuring Release build ($VERSION, $ARCH)"
cmake -S "$ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DRAWMETAL_VERSION="$EMBED_VERSION" \
    -DBUILD_TESTING=ON

echo "==> Compiling binary and precompiled .metallib shaders"
cmake --build "$BUILD_DIR" -j

if [[ "$SKIP_GPU_TESTS" -eq 1 ]]; then
    echo "==> Running CPU + Python verification suite (--skip-gpu-tests)"
    bash "$ROOT/tests/run_tests.sh" --cpu-only
else
    echo "==> Running full ctest Metal + E2E verification suite"
    ctest --test-dir "$BUILD_DIR" --output-on-failure
fi

echo "==> Staging relocatable install tree -> $STAGE_DIR"
cmake --install "$BUILD_DIR" --prefix "$STAGE_DIR"
cp "$ROOT/README.md" "$ROOT/LICENSE" "$ROOT/NOTICE" "$STAGE_DIR/"

# Ensure precompiled .metallib timestamps are >= .metal source timestamps so installed fast-path activates
if ls "$STAGE_DIR/share/rawmetal/shaders/"*.metallib >/dev/null 2>&1; then
    touch "$STAGE_DIR/share/rawmetal/shaders/"*.metallib
    METALLIB_CNT=$(ls -1 "$STAGE_DIR/share/rawmetal/shaders/"*.metallib | wc -l | tr -d ' ')
    echo "==> Bundled $METALLIB_CNT precompiled .metallib libraries"
else
    echo "Warning: Metal offline toolchain not installed; archive will compile shaders on first launch." >&2
fi

echo "==> Verifying relocated binary smoke test"
"$STAGE_DIR/bin/rawmetal" --version
"$STAGE_DIR/bin/rawmetal" --help >/dev/null

ARCHIVE="$DIST_DIR/${PKG_NAME}.tar.gz"
tar -C "$DIST_DIR" -czf "$ARCHIVE" "$PKG_NAME"
SHA256="$(shasum -a 256 "$ARCHIVE" | awk '{print $1}')"
echo "${SHA256}  $(basename "$ARCHIVE")" > "${ARCHIVE}.sha256"

echo ""
echo "==> Release archive ready:"
echo "    Archive: $ARCHIVE ($(du -h "$ARCHIVE" | awk '{print $1}'))"
echo "    SHA-256: $SHA256"
echo ""
echo "Update Formula/rawmetal.rb with:"
echo "  url \"https://github.com/anarh1st47/rawmetal/releases/download/${VERSION}/${PKG_NAME}.tar.gz\""
echo "  sha256 \"${SHA256}\""
