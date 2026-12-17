# Phase 2, Step 3 — `@gemm_f64`, the AVX2+FMA kernel, and a historical decoder benchmark

> Archived compiler benchmark from before the NOEMA-v3-only cleanup. The
> METRON-v4 model, its pretrain workload, and the standalone GEMM probe were
> removed; the recorded compiler measurements are historical, not a claim about
> the retained NOEMA v3 architecture.

Measured on `arena/8951dad5-lir-zig`, on top of Step 2 (`4739602`).
All bench figures are the native `-O2` binary of
the former METRON-v4 pretrain barometer (T = 2048; source removed during the
v3-only cleanup), three runs each, back-to-back in the same session on the same host.

---

## 1. Headline

| gate | result |
|---|---|
| `zig build test --summary all` | **176/176 passed** (3 new VEX-byte tests, 3 new `@gemm_f64` tests) |
| `python3 ai/run_tests.py` | **102 / 0** |
| `bpb_last` | **127.278219** — unchanged at every measurement |
| `ms_per_step` baseline (Step 2 source, same session) | 11 772.002 / 11 414.732 / 11 326.444 → **median 11 415** |
| `ms_per_step` after Step 3 | 3 285.305 / 3 355.163 / 3 384.967 → **median 3 355** |

**3.40× on the whole step**, with `bpb_last` bit-identical.

Per phase (µs/step, from the bench's own instrumentation):

| phase | before | after | speedup |
|---|---:|---:|---:|
| `phase_l4_fwd_us` | 1 144 509 | 182 671 | **6.3×** |
| `phase_l4_battn_us` | 2 551 664 | 795 577 | **3.2×** |
| `phase_l4_bbody_us` | 3 372 624 | 427 596 | **7.9×** |
| `phase_l4_ce_us` | 1 623 201 | 1 726 977 | 0.94× (see §5) |

---

## 2. `@gemm_f64`: the API and the four backends

```
@gemm_f64(a: *f64, b: *f64, c: *f64, m: i64, k: i64, n: i64, flags: i64) -> i64
```

`C[m,n] = beta*C[m,n] + op(A) @ op(B)` in f64, row-major, contiguous.
`flags` bit 0 `GEMM_ACCUM` (beta = 1), bit 1 `GEMM_TRANS_A`, bit 2
`GEMM_TRANS_B`. Unknown bits, negative dimensions, an overflowing byte span and
an aliased `C` are all traps; `m == 0` or `n == 0` returns 0 untouched;
`k == 0` reduces to the beta scaling of `C`.

Wired through `sema.zig` (7 args, i64), `kor/ir.zig` (op + `hasSideEffects` +
printer arm naming all seven operands), `ir_gen.zig`, `kor/native.zig`
(`isCallClobberingOp`, so `r10`/the SSE cache/the allocator all know), and
`kor/vm.zig` / `kor/bridge.zig` / `wasm_backend.zig` as reference loops with the
same validation. A program that never calls it compiles to the bytes it did
before.

## 3. The kernel: three false starts, each caught by measurement

The directive specified a 16-accumulator `4x16` tile ported from the C cost
model in the former METRON-v4 design note (removed during v3-only cleanup; it
reported 15.7 GFLOP/s). That tile does
not fit in the 16 available YMM registers, and the alternatives measured as
follows on 2048x256x256, NN / TN / NT:

| tile | total YMMs live | GFLOP/s (NN / TN / NT) |
|---|---|---|
| 2x16 (textbook shape) | 9 | 8.65 / 7.67 / 9.32 |
| 2x32 | 17 (spills) | 8.92 / 8.99 / 8.06 |
| 4x8 | 13 | 12.25 / 9.58 / 13.02 |
| 6x8 | 17 (spills) | 16.17 / 13.17 / 17.88 |
| 8x8 | 17 (spills) | 16.70 / 13.30 / 16.19 |
| **4x4, KC=128** | **9** | **23.90 / 15.27 / 22.11** |

**`4x4` is the winner**, and it is the opposite of the predicted optimum: 4
accumulators, 1 B vector, 4 broadcast A scalars, 9 of 16 registers live. Fewer
live accumulators is what lets the compiler keep the whole inner loop in
registers; the wider tiles either spill or lose to the dependency chain. The
C model's 15.7 GFLOP/s was measured on a different unrolling and does not
transfer. `KC` barely matters (64/128/256 within 2 %); 128 is kept.

Measured through the former pure-LIR GEMM probe (source removed during v3-only cleanup, 2048x256x256):

```
NN_gflops=20.244775   TN_gflops=13.616083
NT_gflops=21.050647   TT_gflops=13.92095
```

TN/TT are slower because a transposed A turns every A element into a
stride-K walk; that is the honest cost, not a defect.

## 4. Three defects caught during bring-up

**4.1 VEX prefix encoding — three errors, all silent.**
The helpers were first written from the instruction names. Compared byte for
byte against `as` output, three things were wrong, and each assembles into a
well-formed instruction that computes something else:

* `VEX.W` lives in bit 7 of the **second** prefix byte and was omitted
  entirely, so `vfmadd231pd` (W1) encoded as `vfmadd132ps`.
* `R`/`X`/`B` are **inverted** relative to REX: a cleared bit means the
  register is `r8..r15`. The first version set the bit for the high register
  and addressed its low twin.
* `vvvv` for a form with no second source must be 0 in logical terms, which is
  `0b1111` after the prefix's inversion; it was inverted twice.

The `vbroadcastsd` / `vfmadd231pd` / `vmovupd` / `vxorpd` / `vzeroupper` /
`cpuid` / `xgetbv` emitters are now pinned byte-for-byte by three tests in
`src/bootstrap/tests.zig`, with the `as` reference bytes in the test.

**These emitters are not on the shipping path, and the code says so.** The
final kernel is a blob compiled from `tools/gemm_native.zig`, not a sequence of
`emit8` calls; LLVM's register allocation for the `4x4` tile beat what the
emitter could express, and keeping AVX out of the emitter keeps its hot path
unchanged. The emitters stay because they are the only VEX encoder in the repo
and they carry the three fixes above with byte-level tests; a future AVX
addition to the emitter should start from them rather than retype the prefixes.
This is stated here because a helper that is tested but never called is
otherwise indistinguishable from one that is called.

**4.2 A relocatable blob cannot contain a libc call.**
The kernel is emitted as a position-independent `.text` blob, like
`sha256_blob.zig`, so it is copied to an address chosen at link time. The first
version had **386** `.text` relocations: LLVM turned the zero-fill into a
`memset` call and the tile epilogue into a runtime-width `memcpy`/gather
sequence. Both are now gone (byte-address zero loop, compile-time tile
dimensions) and `objdump -r --section=.text` reports **0**. A blob with one
leftover relocation assembles and then jumps into unmapped memory, so this is
checked on every regeneration.

**4.3 The `4x2` first pass wrote past its buffers.**
With `MR = 2, NR = 16` and no tail loops, `131x67x53` corrupted the heap
(`corrupted size vs. prev_size`) while producing correct values for the region
it did write. Both dimensions need scalar edges for the general API even though
no METRON-v4 shape reaches them.

## 5. The decoder change, and one measured dead end

Batched through `@gemm_f64`, in this order, each measured:

| change | `ms_per_step` |
|---|---:|
| baseline | 11 415 |
| `ein = cat_all @ win` (batched, `cat_all` built once) | 9 350 |
| `g1/u1 = convo @ wg/wu`, `h1 = a1 @ wd` | 8 978 |
| `v = h1 @ wv`, `h2 = att @ wo` + residual | 8 473 |
| `mt4_backward_attn`: dWo, dAtt, dWq/dWk/dWv, dh1 (7 GEMMs) | 6 188 |
| `mt4_backward_body`: da1, dWd, dWg/dWu, dConv, dWin, dCat (8 GEMMs) | 3 535 |
| **tiled cross-entropy head** | **3 559 — REVERTED** |
| (reverted) | **3 481** |

The tiled CE head is the recorded dead end. It runs `h2_tile @ head` as a GEMM
in tiles of 64 and was **5 % slower** (1 640 305 → 1 762 414 µs). One position's
logit row is 2176 bytes and already streams through L1; a 139 KiB tile evicts
`h2` and the head matrix between tiles. The remaining CE cost is
`mt_log2_f`'s series and one `mt4_exp` per logit — scalar transcendental work
no matrix kernel touches.

`Q`/`K` were deliberately left at `MT4_DQK`-width scalar loops: making them
full `MT4_D` projections would change what the model computes and diverge
`bpb_last`.

## 6. What is left (drives Phase 3)

After 3.40×, the step is 3 355 ms and the profile has moved:

| remaining | µs/step | share |
|---|---:|---:|
| `phase_l4_ce_us` | 1 726 977 | **51 %** |
| `phase_l4_battn_us` | 795 577 | 24 % |
| `phase_l4_bbody_us` | 427 596 | 13 % |
| `phase_l4_fwd_us` | 182 671 | 5 % |

`phase_l4_battn_us` is now dominated by the 16-window mini-attention itself (the
score loop, the max/exp/normalize pass and the weighted V), not by its
projections. Its inner loops are 32- and 256-wide dots over a 16-row window,
which is where a vectorised exp and a windowed attention kernel go next.
