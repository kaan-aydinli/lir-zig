#!/usr/bin/env bash
# Run several independent pretraining workers in parallel, one OS process per
# worker. A single training process is sequential (the ARH state and KV cache
# carry across tokens, and the runtime's thread spawn is too expensive for the
# tiny per-token work), so the reliable way to use every core is to run
# independent runs side by side: a learning-rate sweep, several seeds, or the
# two arms of an A/B comparison.
#
# Each worker is single-threaded and gets its own checkpoint prefix and log, so
# the workers never share memory. The CLI is compiled once and every worker
# runs the same binary.
#
# Usage:
#   kineta/scripts/parallel_train.sh <corpus> [workers] [steps] [out_dir] [lr_max...]
#
# Examples:
#   kineta/scripts/parallel_train.sh /tmp/opencode/corpus_kts.kts
#   kineta/scripts/parallel_train.sh korpus.txt 8 1000 /tmp/opencode/sweep 1e-6 3e-6 5e-6
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CORPUS="${1:?usage: parallel_train.sh <corpus> [workers] [steps] [out_dir] [lr_max...]}"
WORKERS="${2:-4}"
STEPS="${3:-1000}"
OUT="${4:-/tmp/opencode/kineta_parallel}"
shift 4 || true
LRS=("$@")
if [ "${#LRS[@]}" -eq 0 ]; then LRS=(0.000003); fi
if [ ! -x "$ROOT/zig-out/bin/lir" ]; then
    echo "parallel_train.sh: build the compiler first (zig build)" >&2
    exit 2
fi
mkdir -p "$OUT"
BIN="$OUT/pretrain_main"
"$ROOT/zig-out/bin/lir" build "$ROOT/kineta/src/pretrain_main.lir" -O2 -o "$BIN" >/dev/null

PIDS=()
for ((i = 0; i < WORKERS; i++)); do
    LR="${LRS[$((i % ${#LRS[@]}))]}"
    "$BIN" train-file "$CORPUS" "$STEPS" "$OUT/ckpt_$i" "$LR" 2026 >"$OUT/run_$i.log" 2>&1 &
    PIDS+=("$!")
done

FAIL=0
for p in "${PIDS[@]}"; do
    wait "$p" || FAIL=1
done

echo "worker  lr_max      steps/s     tokens/s    val_after"
TOTAL=0
for ((i = 0; i < WORKERS; i++)); do
    LOG="$OUT/run_$i.log"
    LR="${LRS[$((i % ${#LRS[@]}))]}"
    SPS="$(awk -F'[= ]' '/^speed:/{for (j = 1; j < NF; j++) if ($j == "steps_per_s") print $(j + 1)}' "$LOG" | head -1)"
    TPS="$(awk -F'[= ]' '/^speed:/{for (j = 1; j < NF; j++) if ($j == "tokens_per_s") print $(j + 1)}' "$LOG" | head -1)"
    VAL="$(awk -F'[= ]' '/^loss:/{for (j = 1; j < NF; j++) if ($j == "val_after") print $(j + 1)}' "$LOG" | head -1)"
    printf '%-6s  %-10s  %-10.1f  %-10.1f  %s\n' "$i" "$LR" "${SPS:-0}" "${TPS:-0}" "${VAL:-failed}"
    TOTAL="$(awk -v a="$TOTAL" -v b="${SPS:-0}" 'BEGIN{printf "%.1f", a + b}')"
done
echo "aggregate steps/s: $TOTAL  (logs and checkpoints in $OUT)"
if [ "$FAIL" -ne 0 ]; then
    echo "parallel_train.sh: at least one worker failed" >&2
    exit 1
fi
