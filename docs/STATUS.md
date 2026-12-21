# Implementation status

Single, honest matrix of what the bootstrap compiler does **today**.
`lir lang --json` is authoritative; this page is the human summary and is kept
in sync by `tests/ai_test.py` (which fails if a `supported` example stops
compiling, or an `unsupported` probe starts compiling).

Counts from the catalogue: **80 supported · 4 partial · 3 legacy · 5 unsupported**.

## Backends

| Backend | Flag | Targets | Threads/channels | Status |
|---|---|---|---|---|
| IR VM | `--backend=vm` | anywhere the compiler runs | yes | supported |
| x86-64 ELF64 | `--backend=native` (default on linux-x64) | `x86_64-linux` | yes | supported |
| C11 | `--backend=c` / `--emit-c` | x86_64/aarch64/riscv64 × linux/macos/windows/freebsd via `cc`/`zig cc` | yes | supported |
| Wasm32-WASI | `--backend=wasm` | `wasm32-wasi` | **no** — rejected with `LIR-E7004` | supported with that exclusion |
| OpenCL C (device) | `--emit-cl` | Intel GPU path: `clang -x cl -cl-std=CL2.0 -target spirv64`; validated locally with `spirv-val` | n/a (device) | supported for a kernel subset (see `kor/opencl.zig`), incl. `@work_item_id()`, `@local_id()`, `@group_id()`, `@barrier()`; host launch runtime: `kineta/gpu/kineta_gpu_host.zig` (OpenCL C API, Intel Arc iGPU), measured in `docs/PRETRAINING.md` §6.6 |

Every backend runs `examples/canonical-tour.lir` with byte-identical stdout
(asserted in `tests/ai_test.py`). Diagnostics/traps are supposed to match too;
see the known gaps below.

## Language

| Area | Supported | Partial / limits |
|---|---|---|
| Declarations | `fn`, `const`, `struct`, `enum`, `union`, `impl`, `trait` + `dyn`, `type` alias incl. `i64 range lo..hi`, `import`, generics on functions/structs including nested type arguments (`Option<Option<T>>`) | struct fields cannot be struct/function types |
| Statements | `let`, `let mut`, assignment, `op=` (`+= -= *= /= %= &= \|= ^= <<= >>= **=`), `if/elif/else`, `unless`, `while`, `loop`, `until`, `for a..b` / `..=`, `for v in array\|string`, `for i, v in …` (index+value), labelled loops (`name: while/for/loop/until`), `break`, `continue`, `break label`, `continue label`, `return`, `defer`, `guard … else`, `match`, `unreachable` | comptime evaluation of the `for i, v` pair form |
| Expressions | arithmetic incl. `**` right-assoc, comparison, `and`/`or`/`!`/`not` (+`&&`/`||`), ternary `?:`, `as` casts, const-int→float coercion, string concat/interp, char literal as `i64`, array literals `[..]`/`[v; n]`, slicing `a[lo..hi]`/`a[..hi]`/`a[lo..]`/`a[..]` (arrays and strings), nested fixed arrays `[N][M]T` (depth two), tuples ≤8, `Option`/`Result` + `?`/`??`, pointers `*T`/`*mut T`, `fn` values, closures `\|x\| …`, method calls, named args + defaults (free fns), comprehensions | generic functions cannot infer fixed-array shapes (rejected with a type mismatch); free functions only for named/default args |
| Memory | `@malloc`/`@free`/`@realloc`, `@array_*`, `@map_*`, `@memcpy`/`@memset`, bounds traps | no GC, no `no_std`, no allocator interface |
| Concurrency | `spawn { }`, `@thread_create`/`@thread_join`, `@chan_new/send/recv/close`, `@mutex_*`, `@atomic_*`, `@async_stream(N) expr` + `handle.wait()` (thread-backed stream, let-initializer position only); compile-time structured lock discipline (one mutex at a time, never held across spawn/join, blocking channel ops, branches, loops, or return) | not on wasm32-wasi (`LIR-E7004`); no async/await, no scheduler beyond OS threads; channel rendezvous deadlocks are not statically decidable; the pointer-check inline cache is shared process-wide (no TLS), so memory-heavy thread work can run slower than one thread - measured 6.8x slower for a 4-thread sum touching several heap objects, 1.35x faster once the loop touches one chunk; prefer independent processes for parallel throughput |
| Comptime | `comptime` blocks and `fn`, `@size_of`, `@align_of`, `@type_name`, `@target_os/arch/ptr_bits` | no arbitrary comptime execution of syscalls |
| Attributes | `#[test]`, `#[inline]`, `#[cold]`, `#[pure]`, `#[pre(expr)]`, `#[post(result …)]`, `@kernel(...)`, `@simd(N)`, `@vnni`, `@wgmma(...)`, `@unroll(N)`, `@fuse(...)`, `@fuse_opt(...)` (also the `#[...]` spelling) | contracts verified for constant arguments only; `@wgmma` and the DSMEM builtins only lower on the NVPTX backend; `@fuse` forces inlining, not one machine kernel |
| Modules | `module a::b;` file namespace + qualified `a::b::f()` calls; `import` file/std modules | no privacy (`pub` ignored) |
| Comptime | `comptime` blocks and `fn`, `comptime N: i64` value parameters (monomorphized per constant, integer literals only), `@size_of`, `@align_of`, `@type_name`, `@target_os/arch/ptr_bits` | a comptime parameter may not be shadowed in the body |
| Safety analysis | UAF/double-free/defer conflict/close/loop-leak, compile-time bounds where provable, fn-pointer cast checks, thread entry validation, stack budget, spin-loop detection, W^X ELF, canaries | full lifetime/borrow checking is **not** implemented (only live-mutable-borrow and dangling-return checks) |

## Safety and diagnostics

| Mechanism | Status |
|---|---|
| Coded diagnostics (`LIR-E1xxx`…`E7xxx`) + `help:` + `expect{kind,value}` | implemented for the frontend, driver and target gates |
| Text formats: human / short / JSON | implemented |
| Trap behaviour (OOB, div/mod 0, shift, failed assert, contract violation) | traps; process exit code **132** |
| Integer overflow | **wraps silently** on `+ - *` (documented; `@checked_*` returns a flag) |
| `lir explain` coverage | topics + the code families hit by users; not every internal code |
| Warning codes | unused variable/parameter (`LIR-W9000`), unreachable code |

## Tooling

| Command | Status |
|---|---|
| `lir build/run/check/ir/ast/test/targets/init/repl/install/version/help` | implemented |
| `lir lang` (`--json/--markdown/--short/--status/--category`) | implemented, catalogue is compiled by tests |
| `lir builtins` (`--json/--short/--group`) | implemented |
| `lir explain` (`--list`, `--json`, codes) | implemented |
| `lir init --ai` (`AGENTS.md`, `lir.agent.json`) | implemented |
| Embedded stdlib (21 modules, 298 functions/methods) | implemented; see [STDLIB.md](STDLIB.md) |
| Builtins (131 intrinsics in 14 groups) | implemented; `lir builtins --json` |
| Native debug info | **not implemented** (no DWARF) |
| Package manager / registry | **not implemented** (local imports only) |
| LSP / formatter | **not implemented** |

## Test gates

| Gate | What it proves |
|---|---|
| `zig build test` | lexer/parser/sema/IR/optimizer/backends unit tests + catalogue conformance (every `supported` example compiles; `unsupported` probes are rejected; every documented builtin exists) |
| `tests/core_test.py` | language semantics end-to-end, including that a `var`/`let mut` binding is never constant-folded across an assignment (checked at `-O0`/`-O1`/`-O2` on the native, VM, and C backends), that the three optimization levels agree on a 40-function module, and that 25 randomized programs match a Python oracle at every level |
| `tests/backend_test.py` | native/wasm/C parity, traps, cross-targets |
| `tests/cli_test.py` | CLI surface, JSON envelopes, exit codes |
| `tests/ai_test.py` | machine contracts: schemas, catalogue consistency, stdlib imports, tour parity, repair metadata |
| `bench/compare_zig.py` | performance claims, with correctness checks |

## Known gaps (tracked, not hidden)

1. Full borrow/lifetime checking — only the conservative subset above.
2. Generic inference for fixed-array arguments is not supported: `first<T>(x: T)` rejects fixed-array arguments (including two differently-shaped flat arrays) with a type mismatch instead of guessing. Depth-two nested fixed arrays otherwise work directly (`a[1][0]`, row bindings, `for row in m`). Generic inference remains intentionally explicit in many contexts; nested generic type syntax is supported.
3. Contract verification is constant-only; runtime checks are not emitted.
4. No DWARF, no package manager, no LSP.
5. Threads/channels are unavailable on wasm32-wasi by design (`LIR-E7004`).
6. Cross-targets through the C11 backend need `zig` (or a matching `CC`) on
   PATH; without it the compiler fails with `CrossCompilerNotFound` and a hint
   instead of emitting a host binary.
7. The IR verifier checks structural invariants, def-before-use, must-reach
   definitions (a generalized dominance check), and phi/predecessor correspondence.
   Continue expanding verifier coverage for instruction-specific typing and call
   signatures; passing the verifier is not a proof of backend correctness.
8. Five `native O2 vectorizes ...` integration tests fail on the current tree
   (scalar code is still correct; the vector IR is simply not produced). The
   diagnosed first cause is the loop shape: the matcher in
   `ir_native_vectorizer.zig` requires a header block distinct from the body,
   while the rotated `while` loop produced by `rotateLoops` puts the backedge
   test and the body in the same block (`header == body`), which the matcher
   rejects. Checked loops additionally carry `bounds_check` and byte-index
   `shr` instructions the matcher does not accept. Fixing it means teaching the
   matcher the rotated single-block form (or re-splitting the header) and
   re-validating every accepted pattern against the scalar tail.
9. The native backend's fp XMM cache miscompiles some int-to-float-heavy
   sequences at `-O1`/`-O2`: two fixed-array literals with converted elements
   (explicit `as f64` casts or coerced constants) in one function can segfault,
   and some single-array comparisons fold wrong at `-O2`. The VM, C11, and
   wasm32-wasi backends are unaffected; `LIR_NO_FP_XMM=1` avoids the native
   bug. Pre-existing with explicit casts; tracked separately from the
   const-int-to-float coercion that made it easier to reach.
