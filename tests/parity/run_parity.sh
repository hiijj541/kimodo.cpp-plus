#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# T9 parity harness: one command that builds what it needs, runs every parity
# check and writes tests/parity/REPORT.md. Re-runnable and independent of the
# caller's shell state (all paths derive from this script's location).
#
#   tests/parity/run_parity.sh                 # full run
#   tests/parity/run_parity.sh --regen         # force reference regeneration
#   tests/parity/run_parity.sh --skip-pipeline # C++ constraint parity only
#   PARITY_BUILD_DIR=/path tests/parity/run_parity.sh
#   PARITY_SKIP_BUILD=1 KMD_CONSTRAINT_DUMP=/path/to/kmd-constraint-dump tests/parity/run_parity.sh
#
# Exit code: 0 only when every executed parity section passes.  A skipped
# section/check counts as missing evidence and therefore as failure, except the
# explicitly external-weight Phase-2 C++ section: with no motion GGUF models it
# reports SKIPPED (skip_kind=no_motion_models) and the harness still exits 0.
# Set PARITY_REQUIRE_MODELS=1 for release evidence so missing models FAIL.
# Set PARITY_ALLOW_SKIPS=1 only to accept partial coverage explicitly.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
PARITY_DIR="$HERE"
OUT_DIR="$PARITY_DIR/out"
BUILD_DIR="${PARITY_BUILD_DIR:-$OUT_DIR/build}"
NO_GGML_DIR="${PARITY_NO_GGML_DIR:-$OUT_DIR/no-ggml-build}"
PYTHON="${PYTHON:-python3}"
SKIP_BUILD="${PARITY_SKIP_BUILD:-0}"

mkdir -p "$OUT_DIR"
COMMAND_LOG="$OUT_DIR/commands.log"
: > "$COMMAND_LOG"

log_command() {
    printf '%s\n' "$*" >> "$COMMAND_LOG"
    printf '\n$ %s\n' "$*"
}

run_logged() {
    log_command "$@"
    "$@"
}

echo "=== T9 parity harness ==="
echo "repo:       $REPO_ROOT"
echo "python:     $PYTHON ($("$PYTHON" --version 2>&1))"
echo "build dir:  $BUILD_DIR"
echo "output:     $OUT_DIR"

# ---------------------------------------------------------------------------
# 0. Environment: make the vendored stack importable from any shell state.
# ---------------------------------------------------------------------------
export KIMODO_ASSETS_DIR="$REPO_ROOT/assets"
export PYTHONPATH="$REPO_ROOT/python:$REPO_ROOT/python/MotionCorrection/python${PYTHONPATH:+:$PYTHONPATH}"
export PARITY_COMMAND_LOG="$COMMAND_LOG"
export PARITY_BUILD_DIR="$BUILD_DIR"

run_logged "$PYTHON" -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__)"

# ---------------------------------------------------------------------------
# 1. Build the C++ constraint CLI (no GGML needed; the constraint module is
#    pure C++23 and must build without the ggml submodule). Idempotent.
# ---------------------------------------------------------------------------
if [ "$SKIP_BUILD" != "1" ]; then
    run_logged cmake -S "$REPO_ROOT" -B "$BUILD_DIR" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DKIMODO_BUILD_TESTS=ON \
        -DKIMODO_ENABLE_VULKAN=OFF \
        -DKIMODO_GGML_SOURCE_DIR="$NO_GGML_DIR"
    run_logged cmake --build "$BUILD_DIR" --target kmd-constraint-dump -j "${PARITY_BUILD_JOBS:-4}"
fi

CLI="${KMD_CONSTRAINT_DUMP:-${PARITY_CLI:-$BUILD_DIR/src/constraint/kmd-constraint-dump}}"
if [ ! -x "$CLI" ]; then
    echo "error: kmd-constraint-dump not found at $CLI" >&2
    echo "       build it with: PARITY_SKIP_BUILD=0 $0" >&2
    exit 1
fi
export KMD_CONSTRAINT_DUMP="$CLI"

# ---------------------------------------------------------------------------
# 1b. C++ generation CLI for the Phase-2 feature-pipeline checks. It needs GGML
#     and (for the E2E part) a released motion GGUF, both optional: the section
#     is skipped when the binary or model is missing. An existing build is
#     reused when present; otherwise build the kmd-generate target.
# ---------------------------------------------------------------------------
GENERATE_BIN="${KMD_GENERATE:-}"
if [ -z "$GENERATE_BIN" ]; then
    for candidate in "$BUILD_DIR/kmd-generate" "$OUT_DIR/ggml-build/kmd-generate"; do
        if [ -x "$candidate" ]; then GENERATE_BIN="$candidate"; break; fi
    done
fi
if [ -z "$GENERATE_BIN" ] && [ -f "$REPO_ROOT/ggml/CMakeLists.txt" ]; then
    GGML_BUILD_DIR="${PARITY_GGML_BUILD_DIR:-$OUT_DIR/ggml-build}"
    run_logged cmake -S "$REPO_ROOT" -B "$GGML_BUILD_DIR" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DKIMODO_BUILD_TESTS=OFF \
        -DKIMODO_ENABLE_VULKAN=OFF \
        -DKIMODO_GGML_SOURCE_DIR="$REPO_ROOT/ggml"
    run_logged cmake --build "$GGML_BUILD_DIR" --target kmd-generate -j "${PARITY_BUILD_JOBS:-4}"
    GENERATE_BIN="$GGML_BUILD_DIR/kmd-generate"
fi
if [ -n "$GENERATE_BIN" ] && [ -x "$GENERATE_BIN" ]; then
    export KMD_GENERATE="$GENERATE_BIN"
    echo "generate CLI: $GENERATE_BIN"
else
    echo "generate CLI: not available (Phase-2 C++ feature-pipeline E2E will be skipped)"
fi

# ---------------------------------------------------------------------------
# 2. Reference data (gen_reference.py, regenerated only when stale) + every
#    parity section. compare.py itself drives the T5 verification and the
#    Python pipeline subprocess, aggregates results and writes REPORT.md.
# ---------------------------------------------------------------------------
COMPARE_ARGS=(--cli "$CLI")
if [ "${PARITY_ALLOW_SKIPS:-0}" = "1" ]; then
    echo "warning: PARITY_ALLOW_SKIPS=1; skipped parity sections are accepted (not a strict run)" >&2
    COMPARE_ARGS+=(--allow-skips)
fi
if [ "${PARITY_REQUIRE_MODELS:-0}" = "1" ]; then
    COMPARE_ARGS+=(--require-models)
fi
run_logged "$PYTHON" "$PARITY_DIR/compare.py" "${COMPARE_ARGS[@]}" "$@"

echo
echo "=== T9 parity harness PASS ==="
echo "report:  $PARITY_DIR/REPORT.md"
echo "results: $OUT_DIR/results.json"
