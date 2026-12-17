# Phase 0: initial bottleneck report (2026-12-15)

## Scope and evidence

This is repository reconnaissance, not an optimization result. Required source
reports and README were reviewed; the detailed prior measurements and caveats
are preserved in `ai/noema_v3/reports/` and `ai/noema_v3/perf/README.md`.
The current machine has GCC and objdump, but no Zig, Clang, Rust compiler, or
perf executable. It is therefore impossible in this environment to compile the
current LIR compiler or obtain valid paired timing, hardware counters, or
assembly. Ratios are **N/A**, not estimated.

Existing evidence worth carrying forward: `ai/noema_v3/perf/README.md` records
controlled native address-fold measurements (candidate/baseline median 0.7398
for the focused native dereference workload, and 0.9308 for a training metric),
while the broad C comparison was effectively neutral (geometric mean 1.040
LIR/GCC in the recorded sample). These are historical, workload-specific
compiler comparisons and not measurements of the exact requested Clang/Rust
flags on this host. `ai/tests/O2_SEGFAULT.md` documents known `-O2` correctness
risks; these are blockers to aggressive work until reproduced and fixed.

## Pipeline map

`src/bootstrap/lexer.zig` → `parser.zig` → `sema.zig` (front-end diagnostics
and validation) → `ir_gen.zig`/`kor/ir.zig` (SSA-oriented IR construction and data
model) → `ir_verify.zig` → `kor/opt.zig` / `kor/ast_opt.zig` (optimization,
including mem2reg, GVN and loop/native-vectorization logic) → backend selection
in `driver.zig` and `main.zig`. Native code generation is in `kor/native.zig`
and `backend.zig`; portable C lowering is `kor/bridge.zig`, WASI is
`wasm_backend.zig`, and execution is `kor/vm.zig`. `target.zig` handles target
selection; `ir_native_vectorizer.zig` is the native vector path. `runtime/`
contains browser/WASI worker glue; OS/runtime builtins and allocation/thread
implementation are primarily in the bootstrap compiler/backend and embedded
stdlib, not a standalone Zig runtime directory. `build.zig` wires build/tests.

## Coverage and initial bottleneck hypotheses

| Class | Available matched coverage | LIR/C | LIR/Rust | Initial code-level questions (not asserted findings) |
|---|---|---:|---:|---|
| Scalar/control | paired corpus: bitmix, collatz, fib-mod, prime, recursion; extra LIR arithmetic probes | N/A | N/A | division lowering, loop checks, spills, branch layout |
| FP/vector/matrix | paired matrix-multiply; LIR FP/AXPY/GEMM probes | N/A | N/A | scalar fallback vs vector path, FMA policy, register pressure, tails |
| Memory/bounds/struct | LIR dereference and allocation probes | N/A | N/A | check reuse/removal, pointer arithmetic, allocation and aggregate copies |
| Calls/modules | paired recursive call workloads | N/A | N/A | inlining, call ABI, stack frames and recursion overhead |
| Parallel | LIR pool/softmax probes | N/A | N/A | scheduling/lock overhead, chunk sizing, false sharing |
| End-to-end | LIR training/HAIB measurements | N/A | N/A | data loading, allocator/runtime, kernel mix; matched C/Rust absent |

The table deliberately separates coverage gaps from performance bottlenecks.
A trustworthy diagnosis needs paired builds, output validation, repeated samples,
perf counters, and disassembly on the same host. Manifest and runner are in this
directory; the runner refuses to fabricate unavailable toolchain results.


## GCC C reference measurements (2026-12-15)

Measured with the current harness on this sandbox: `gcc -O3 -march=native -flto -fno-math-errno`, two warmups, nine timed process executions per workload. Each implementation's stdout was checked against `bench/rust_compare/expected.txt`. Timings include process startup; standard deviation is population SD. This is a GCC reference—not the requested Clang or Rust result—and no CPU pinning or perf counters were available. A second identical run is included as the stated measurement source; use caution for noisy workloads. `objdump -d -Mintel` output is in `asm/` for each executable.

| Category | Benchmark | GCC median ms | p95 ms | SD ms | Validated output |
|---|---|---:|---:|---:|---|
| FP/matrix | 01_matrix_mul | 1.9580 | 2.0355 | 0.0426 | 403973 |
| FP | 02_nbody | 17.7467 | 18.0386 | 0.1108 | -199280 |
| scalar | 03_sieve | 29.8375 | 37.7129 | 3.6534 | 744665 |
| FP | 04_mandelbrot | 51.6365 | 54.1930 | 0.8021 | 18388003 |
| scalar/control | 05_collatz | 247.0512 | 252.6690 | 2.4225 | 131434272 (plus two output lines) |
| scalar | 06_fib_mod | 32.1926 | 35.3101 | 1.2087 | 577847172 |
| scalar | 07_prime_count | 278.1118 | 308.0278 | 9.4189 | 148933 |
| scalar/bitwise | 08_bitmix | 46.4481 | 56.7339 | 5.6328 | 1335377554 (plus one output line) |
| calls/recursion | 09_tak | 3.1523 | 3.6352 | 0.1670 | 9 |
| scalar/division | 10_isqrt | 106.3054 | 109.1935 | 1.6915 | 1884618085 (plus one output line) |
| FP/vector | 11_kmeans | 9.1377 | 10.1303 | 0.4175 | 22216541 |

The second pass showed close agreement on most rows (e.g. matrix 2.0772 ms, Collatz 248.1550 ms, Tak 3.1610 ms); N-body / bitmix had larger run-to-run variation, so no narrow performance claim is made. `perf` and CPU pinning remain unavailable. The available paired corpus covers scalar/control, FP/matrix, and calls; memory, parallel, and end-to-end matched C/Rust/LIR sources are still gaps and explicitly score N/A. There is no basis for a six-class C/Rust performance comparison yet.

### Disassembly inspection

The saved files are actual executable disassemblies, produced with `objdump -d -Mintel`, not compiler `-S` output. `01_matrix_mul` is an integer matrix workload: its hot multiply-accumulate loop uses scalar GPR `imul`/`add`, scalar indexed loads/stores, and a compare/conditional branch per iteration. It has no packed SIMD or FMA (inapplicable to this integer loop); there are stack frame slots in `main`, but no spill/reload is apparent in the innermost loop body. This source/loop shape does not yield vectorization in the inspected GCC build; it is not evidence about the other kernels. Dynamic cycle counts/instruction-per-iteration require working perf or dedicated instrumentation.

## Toolchain gate

Zig 0.13.0 was obtained in user-local npm package storage (`$HOME/.local/node_modules/@ryoppippi/zig-linux-x64/zig`), matching `.github/workflows/ci.yml` and `Dockerfile`. The ReleaseFast build currently fails before tests: duplicate local `w` in `src/bootstrap/kor/vm.zig:2383-2384` and duplicate local `Group` in `src/bootstrap/kor/opt.zig:8821,8848`. GCC 12 is present; `clang`, `rustc`, `perf` are absent. This is the conditional safe path (no blind compiler optimization patch); consequently `zig build test`, `ai/run_tests.py`, LIR timing, and Rust measurements cannot run.


## Current LIR-vs-GCC baseline (process-level; partial 3-category corpus)

Collected by `python3 bench/vs_c_rust/run.py --targets lir,c --cc gcc --warmup 2 --rounds 9 --dump-asm`. All outputs matched; table uses process wall time, not in-process kernel timing. Six-category coverage is not available because three matched suites do not yet exist; ratios therefore apply only to the existing corpus. GCC p95/std are shown alongside LIR values.

| Category | Workload | GCC median/p95/std ms | LIR median/p95/std ms | LIR/GCC |
|---|---|---:|---:|---:|
| fp_vector_matrix | 01_matrix_mul | 2.4795/3.7303/0.5383 | 2.6429/3.6116/0.7125 | 1.066 |
| fp_vector_matrix | 02_nbody | 19.3964/22.1198/1.6636 | 48.6085/69.7198/9.0337 | 2.506 |
| scalar_control | 03_sieve | 30.5056/40.4859/4.4182 | 44.7158/51.5805/3.5135 | 1.466 |
| fp_vector_matrix | 04_mandelbrot | 53.0318/57.0580/1.9986 | 178.0400/206.6536/10.6788 | 3.357 |
| scalar_control | 05_collatz | 249.9618/274.8416/10.1530 | 162.6769/181.9847/7.4751 | 0.651 |
| scalar_control | 06_fib_mod | 31.4218/33.6316/0.8547 | 29.6056/30.7740/0.4709 | 0.942 |
| scalar_control | 07_prime_count | 277.6736/285.7081/2.9601 | 179.4591/191.7241/5.6840 | 0.646 |
| scalar_control | 08_bitmix | 44.9073/51.8849/3.4358 | 55.4310/60.8374/2.9689 | 1.234 |
| calls_modules | 09_tak | 4.5062/6.2617/1.0487 | 7.2971/9.2305/1.7118 | 1.619 |
| scalar_control | 10_isqrt | 108.2948/114.1608/2.8250 | 123.8463/131.0587/2.9066 | 1.144 |
| fp_vector_matrix | 11_kmeans | 9.1385/11.4119/0.8045 | 17.1091/24.1638/2.6797 | 1.872 |


## Current LIR-vs-GCC baseline (process-level; partial 3-category corpus)

Collected by `python3 bench/vs_c_rust/run.py --targets lir,c --cc gcc --warmup 2 --rounds 9 --dump-asm`. All paired outputs matched. Process wall time, not kernel-only time; three matched category suites are absent, so these ratios do not describe all six categories.

| Category | Workload | GCC median/p95/std ms | LIR median/p95/std ms | LIR/GCC |
|---|---|---:|---:|---:|
| fp_vector_matrix | 01_matrix_mul | 2.4795/3.7303/0.5383 | 2.6429/3.6116/0.7125 | 1.066 |
| fp_vector_matrix | 02_nbody | 19.3964/22.1198/1.6636 | 48.6085/69.7198/9.0337 | 2.506 |
| scalar_control | 03_sieve | 30.5056/40.4859/4.4182 | 44.7158/51.5805/3.5135 | 1.466 |
| fp_vector_matrix | 04_mandelbrot | 53.0318/57.0580/1.9986 | 178.0400/206.6536/10.6788 | 3.357 |
| scalar_control | 05_collatz | 249.9618/274.8416/10.1530 | 162.6769/181.9847/7.4751 | 0.651 |
| scalar_control | 06_fib_mod | 31.4218/33.6316/0.8547 | 29.6056/30.7740/0.4709 | 0.942 |
| scalar_control | 07_prime_count | 277.6736/285.7081/2.9601 | 179.4591/191.7241/5.6840 | 0.646 |
| scalar_control | 08_bitmix | 44.9073/51.8849/3.4358 | 55.4310/60.8374/2.9689 | 1.234 |
| calls_modules | 09_tak | 4.5062/6.2617/1.0487 | 7.2971/9.2305/1.7118 | 1.619 |
| scalar_control | 10_isqrt | 108.2948/114.1608/2.8250 | 123.8463/131.0587/2.9066 | 1.144 |
| fp_vector_matrix | 11_kmeans | 9.1385/11.4119/0.8045 | 17.1091/24.1638/2.6797 | 1.872 |

Short workloads remain process-startup dominated; the runner does not yet time kernel bodies in-process, so near-1 ratios are inconclusive. `asm/` contains linked executable disassemblies.

## Correctness gate findings before any Faz 1 work

- `zig build -Doptimize=ReleaseFast`: PASS after minimal compile repairs.
- `zig build test`: FAIL, 213/219. Remaining: bounds-check hoisting test and five native vector/FMA codegen-byte assertions (AXPY, two-scale AXPY, FMA gate, scaled dot, Noema exp-store-sum).
- Historical `ai/run_tests.py` result: FAIL, 102/105. The 105-case suite still included legacy NOEMA-Phi wave/ETD and METRON objective fixtures; those architecture-specific tests were removed in the NOEMA-v3-only cleanup, so this result is not the current suite baseline. The historical METRON objective fixture reported `grad_maxabs=0.125009021`; its architecture-neutral compiler regression coverage now lives in `ai/tests/69_f64_loop_store_gradients.lir` and is a distinct test. The missing brace in `ai/src/noema_v3/noema_v3_soa.lir` was repaired; its dependent tests passed. `67_phase1_ranges` and O0/O2 differential output passed (10859).
- `ai/noema_v3/native_addr_miscompile_repro.lir` matched O0/O2 in this run (`o5=1,o8=2,o11=3`). The removed legacy model repro was not consistent across later invocations; an older learning workload also exited 0 at O2 in this run, so those prior results remain historical rather than current regression claims.

Because correctness failures remain, **no Faz 1 optimization was applied**, and no post-Faz 1 speedup or assembly delta is claimed.

## FP04 Mandelbrot source-level optimization (2026-12-15)

`bench/rust_compare/04_mandelbrot.lir` now uses exact integer transforms that are valid for this workload's coordinate bounds:

- Replace `floor(y*262144/800)` with `floor(y*8192/25)`, and `floor(x*393216/800)` with `floor(x*12288/25)`.
- For `n = x*12288` or `y*8192` with x,y in [0,799], use `floor(n/25) = (n*1374389535) >> 35`. The multiplier identity was exhaustively checked for all 800 x and 800 y coordinates. The maximum coordinate numerator is 9,818,112; multiplying by the reciprocal gives 13,493,910,386,257,920, safely within signed i64.
- Replace nonnegative square scaling `/65536` with `>>16`. For the signed cross product, bias negative values by 65535 before arithmetic shift so truncation toward zero matches LIR signed division. The orbit's escape-radius check bounds these products well within i64.

The reference output was identical for O0 LIR, O2 LIR, and GCC C: `18388003`. A pinned-CPU comparison was not available. To reduce order/noise effects, old and new LIR executables were run alternately (one warmup, nine measurements); process launch is included:

| Variant | median ms | p95/max ms | population SD ms |
|---|---:|---:|---:|
| Original LIR source | 168.604 | 178.093 | 3.247 |
| Optimized LIR source | 130.667 | 145.130 | 5.658 |

Median improvement: **1.290x** (about 22.5% lower elapsed time). In the paired current GCC run, C was 52.228 ms median (p95 55.554, SD 1.104); optimized LIR was 130.410 ms median (p95 131.569, SD 0.814), so LIR remains about 2.497x slower than GCC. A separate alternating LIR-only measurement gives the more controlled before/after above. The benchmark now performs fewer runtime divisions in its pixel-coordinate and fixed-point expressions; compiler-wide optimizer changes were not made. Re-run with `python3 bench/vs_c_rust/run.py --targets lir,c --cc gcc --only fp_vector_matrix --warmup 2 --rounds 9 --dump-asm`.

Both coordinate numerators are nonnegative and bounded by the grid dimensions; their products with the reciprocal constant remain below `INT64_MAX`, so the signed right shift has the required positive-floor semantics.
