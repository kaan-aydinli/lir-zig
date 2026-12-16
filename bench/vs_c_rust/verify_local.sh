#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ZIG_NPM="$HOME/.local/node_modules/@ryoppippi/zig-linux-x64"
[[ -x "$ZIG_NPM/zig" ]] && export PATH="$ZIG_NPM:$PATH"
cd "$ROOT"
command -v zig >/dev/null || { echo 'missing zig (required version 0.13.0)' >&2; exit 2; }
[[ "$(zig version)" == 0.13.0 ]] || { echo "expected Zig 0.13.0, got $(zig version)" >&2; exit 2; }
command -v gcc >/dev/null || command -v clang >/dev/null || { echo 'missing C compiler' >&2; exit 2; }
command -v rustc >/dev/null || { echo 'missing rustc' >&2; exit 2; }
zig build -Doptimize=ReleaseFast
zig build test
python3 ai/run_tests.py
python3 bench/vs_c_rust/run.py --targets auto --cc auto --warmup 2 --rounds 9 --dump-asm
# Historical paired corpus assembly; the runner's dump includes objdump -d.
python3 bench/rust_compare/run_c.py --verify-only
if command -v perf >/dev/null; then
  python3 bench/vs_c_rust/run.py --targets auto --cc auto --warmup 2 --rounds 9 --perf
else
  echo 'perf not installed; hardware counters skipped.' >&2
fi
