#!/usr/bin/env bash
# Real KINETA training on the Intel Arc iGPU through the LIR OpenCL path.
#
#   kineta/scripts/gpu_train.sh <corpus> [steps] [batch] [seed] [seq_short] [seq_long]
#
# seq_short/seq_long default to 8/24; pass e.g. 4096 4096 or 8192 8192
# to benchmark long-context sliding-window training (up to E2E_MAXT=8192).
#
# Steps:
#   1. gpu_export.lir builds the reference model, drives the real Vitter-R
#      stream + curriculum over <corpus> and writes a training bundle
#      (frozen weights, initial trainable flat vector, batch token sequences,
#      held-out tail, CPU reference gradient + loss for the first sequence).
#   2. gpu_train.lir is emitted to OpenCL C with `lir build --emit-cl`.
#   3. kineta/gpu/kineta_gpu_host.zig builds the OpenCL program on the GPU,
#      checks the GPU local-PC gradient against the CPU reference, runs the
#      training steps (one 16-lane work-group per sequence, parallel 8-bit SR
#      AdamW groups, 16-way parallel MoE bias update), saves p_flat and prints
#      measured speeds.
#   4. gpu-eval scores the held-out tail before/after with the CPU forward.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CORPUS="${1:?usage: gpu_train.sh <corpus> [steps] [batch] [seed] [seq_short] [seq_long]}"
STEPS="${2:-1000}"
BATCH="${3:-112}"
SEED="${4:-2026}"
SEQ_SHORT="${5:-8}"
SEQ_LONG="${6:-24}"
OUT="${OUT:-/tmp/kineta_gpu}"

LIR="$ROOT/zig-out/bin/lir"
if [ ! -x "$LIR" ]; then
    (cd "$ROOT" && zig build)
fi
mkdir -p "$OUT"

"$LIR" build "$ROOT/kineta/src/gpu_export.lir" -O2 --backend=native --cpu=host -o "$OUT/gpu_export" >/dev/null
"$LIR" build "$ROOT/kineta/src/gpu_train.lir" --emit-cl -o "$OUT/gpu_train.cl" >/dev/null
(cd "$OUT" && zig build-exe "$ROOT/kineta/gpu/kineta_gpu_host.zig" -lc -lOpenCL -O ReleaseFast -femit-bin="$OUT/kineta_gpu_host")

"$OUT/gpu_export" gpu-export "$CORPUS" "$OUT/bundle.bin" "$STEPS" "$BATCH" "$SEED" "$SEQ_SHORT" "$SEQ_LONG"
"$OUT/kineta_gpu_host" "$OUT/bundle.bin" "$OUT/gpu_train.cl" --steps "$STEPS" --save "$OUT/gpu_p.bin"
"$OUT/gpu_export" gpu-eval "$OUT/bundle.bin" "$OUT/gpu_p.bin"
