# LIR vs C vs Rust: Phase 0 benchmark harness

This directory is the reproducible entry point for the cross-language baseline. It
reuses the repository's existing paired corpus rather than copying benchmark
implementations (see `manifest.json`). The corpus is staged across six classes;
entries without matching implementations are explicitly marked `gap`, never
silently represented as measured data.

## Run

```sh
zig build -Doptimize=ReleaseFast
python3 bench/vs_c_rust/run.py --warmup 2 --rounds 9
```

Optional diagnostics: `--perf` (Linux `perf stat`, when permitted),
`--assembly` (compiler-emitted/objdump assembly), and `--only CATEGORY`.
The harness validates each available implementation's output before timing,
warms binaries, alternates execution order, and reports median, p95, population
standard deviation and LIR/C and LIR/Rust ratios. Build and execution time are
separate. Set `LIR_BIN` to override `zig-out/bin/lir`.

For meaningful results use an otherwise idle machine, pin to a fixed CPU (for
example `taskset -c 2 ...`), keep governor/frequency policy constant, repeat the
whole run, and record CPU, kernel, compiler versions and command. Process startup
is included in wall time, so tiny kernels are diagnostic only; use the existing
in-process/training harnesses in `ai/noema_v3/perf/` for realistic throughput.

## Current baseline and limits

The current workspace lacks `zig`, `clang`, `rustc`, and `perf`; therefore this
checkout cannot produce a valid timing table here. GCC and `objdump` are present,
but GCC-only numbers would not meet the requested Clang/Rust flags. No
performance numbers are fabricated. The initial bottleneck table in
`baseline.md` identifies hypotheses and existing evidence, not measured C/Rust
comparisons. Run the harness on a provisioned host before drawing conclusions.
