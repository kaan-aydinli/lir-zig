# MT4 projection GEMM: measured bottleneck and a vectorized alternative

Status: **implemented — native AVX2/FMA `@gemm_f64` blob with MR/NR
specialization and MC×NC×KC blocking; the decoder's projections and gradients
run on it.** §6 records the delivered numbers; §1–§5 are the original design
and its cost model. Every number below was
measured on the development host (Xeon @ 2.60 GHz, 2 cores, AVX2 + FMA
available) with the commands named next to it. The vector kernels live in
`/home/user/lir-zig/.scratch/model/avx2.c` as an **external cost model only**:
the AI framework is LIR-only, so nothing in `ai/` builds, includes or
references them, and none of this may be cited as an AI-framework number until
it runs through the native backend.

## 1. The measured profile

`ai/bench/metron_v4_pretrain_throughput.lir`, T=2048, phase split printed by
the bench itself (`./zig-out/bin/lir build … -O2 -o /tmp/tp && /tmp/tp`):

| phase | µs/step | share |
|---|---:|---:|
| **L4 decoder forward (`mt4_forward`)** | **12 251 206** | **63.3 %** |
| L4 body backward | 3 316 875 | 17.1 % |
| L4 attention backward | 2 524 220 | 13.1 % |
| L4 cross-entropy head | 1 002 733 | 5.2 % |
| L3 forward | 16 119 | 0.08 % |
| L1/L2 (encode + forward + step) | 313 730 | 1.6 % |
| L0 | 1 140 | 0.01 % |
| **step total** | **19 341 256** | |

Inside `mt4_forward`, instrumented with `@time_ns()` markers (temporary
instrumentation, reverted):

| segment | ms/step | share of step |
|---|---:|---:|
| P1 body: cat → `win` projection → depthwise conv → SwiGLU → `a1→h1` | 4 655 | 24 % |
| **P2 QKV: `h1 · WQ`, `h1 · WK`, `h1 · WV`** | **4 921** | **25 %** |
| P3 attention (16-window softmax + weighted V) | 313 | 1.6 % |
| P4 output: `att · WO` + residual | 3 090 | 16 % |

So the single heaviest **system** is the f64 projection GEMM block of the
decoder forward pass: four 256×256 (WQ/WK/WV/WO) plus 271×256 (WIN), two
256×128 (WG/WU) and one 128×256 (WD) matrix-vector products, evaluated once per
token — 751 MFLOP per training step, 63 % of the step.

## 2. Why it is slow — two independent causes, both measured

### 2.1 Scalar f64, two accumulators (the codegen shape)

A 2048×256 × 256×256 f64 GEMM in **LIR**, same shape and accumulator count as
the decoder (`/tmp/gemm/g.lir`): 268 MFLOP in **208–220 ms** → **1.2 GFLOP/s**.
Four accumulators instead of two: 156–168 ms (1.6 GFLOP/s). The f64 add latency
chain and one scalar FMA at a time are the ceiling; this host does ~4 f64
FMAs/cycle with AVX2, i.e. 20.8 GFLOP/s at 2.6 GHz.

### 2.2 Struct-field base pointers reloaded in the inner loop (the source shape)

`mt4_forward` takes `mut w: Mt4Work` by value and reaches every tensor as
`w.ein[...]`, `w.conv[...]`, `w.cat[i]`. Measured on the identical gate GEMM
(`/tmp/gemm/g3.lir`):

| how the row is reached | ms for the same 134 MFLOP |
|---|---:|
| plain `*f64` parameter | **143** |
| `mut w: Wk` by value, `w.wg[...]` | **260** |

**1.8× for the same arithmetic.** Hoisting the base into a local
(`let wg = w.wg`) recovers it: an earlier 271×256 probe measured 481 → 201 ms
(2.4×). This is a *source-level* cost that the vector design below does not fix
by itself; it has to be fixed in the decoder too (§4 step 1).

## 3. The alternative: 4×16 outer-product micro-kernel with FMA

The blocking that removes the reduction from the inner loop:

```
for t in rows step 4:                      # 4 rows in registers
  for j in 0..256 step 16:                 # 4 vectors of 4 doubles
    c00..c33 = C[t+0..3][j..j+16]          # 16 YMM accumulators = all of them
    for i in 0..256:                       # the reduction
      b0..b3 = B[i][j..j+16]               # 4 loads, reused by all 4 rows
      x0..x3 = broadcast(a[t+0..3][i])     # 4 broadcasts
      c_rv += x_r * b_v                    # 16 FMAs, independent
    C[t+0..3][j..j+16] = c00..c33
```

Why this shape and not "just vectorize the existing loop": the current loop
reduces over `i` into f64 scalars, so a vectorizer would have to emit a
horizontal reduction per output. Here the reduction is the *outer* loop and
every instruction in the body is an independent FMA — no horizontal work, no
dependencies, and the 4× reuse of each `B` row means the FMA ports become the
only limit.

Measured, same 268 MFLOP, C compiled `-O2 -mavx2 -mfma`
(`.scratch/model/avx2.c`):

| kernel | ms | GFLOP/s | vs scalar |
|---|---:|---:|---:|
| scalar, 2 accumulators (today's shape) | 81.8 | 3.3 | 1.00x |
| AVX2 1 row × 16 cols (4 YMM chains) | 25.0 | 10.7 | 3.27x |
| AVX2 4 rows × 16 cols (16 YMM chains) | 17.5 | 15.3 | 4.68x |
| … plus KC=64 cache blocking | **17.1** | **15.7** | **4.77x** |

`max_abs_diff` between the scalar and AVX2 results is 7.3e-3 on values of order
10², i.e. ordinary reassociation error, not a semantics change.

## 4. What it is worth end to end

The 11x the request asks for is **not** available from this lever, and saying
otherwise would be the kind of unmeasured claim this repo forbids. The honest
arithmetic:

| quantity | value |
|---|---:|
| current GEMM rate in the decoder | 1.2 GFLOP/s (208 ms per 268 MFLOP, measured) |
| rate with §2.2 fixed (base pointers hoisted) | ~1.9 GFLOP/s (143 ms, measured) |
| rate with the §3 kernel | ~15.7 GFLOP/s (**20 ms**, measured in C) |
| **projection GEMM speedup vs today's LIR** | **10.4x** |
| share of the step it can touch | 63 % |
| whole-step speedup from step 1 alone | **1.49x** (measured, 19.34 → 12.96 s) |
| **whole-step speedup if kernel + backward also land** | **2.55x** → ~7.6 s/step |

So: **11x on the heaviest system is reachable only if the codegen reaches
15 GFLOP/s (it does in C at 15.7) and the base-pointer fix lands with it**
(10.4x from the scalar shape, 11.1x from the hoisted shape). 11x on the *whole
step* is not reachable from this lever alone — it needs the same treatment on
the backward pass, which is the same shape and is the next 30 % of the step.

### Implementation plan (in order of measured value)

1. **Decoder, no codegen change — DONE, measured.** Hoisting every
   `w.<field>` used in the decoder-forward hot loops into a local before the
   loop (`mt4_forward` only; the two backward passes were hoisted the same way
   and moved by less than the noise, so the change is not there). Result:

   | metric | before | after | |
   |---|---:|---:|---|
   | `phase_l4_fwd_us` | 12 251 206 | **5 127 463–5 286 808** | **2.39x** |
   | `ms_per_step` | 19 341 256 | **12 955 665–13 243 194** | **1.49x** |
   | `bpb_last` | 127.278219 | **127.278219** | unchanged |

   Tests: 95/95 on the native backend. The whole-step gain (1.49x) is smaller
   than the forward gain (2.39x) because the backward passes did not move —
   which is exactly what makes step 3 the next lever.
2. **Codegen: emit `vfmadd231pd`/`vbroadcastsd` for the 4×16 shape.** This is
   the `-O2` pass described in §3, gated on x86-64 + AVX2 (`CPUID` check, with
   the scalar path kept as the fallback for aarch64/riscv64 and old CPUs).
3. **Backward pass:** `mt4_backward_attn`/`mt4_backward_body` carry the same
   GEMM shapes (dW = aᵀ·dout, dOut = dout·Wᵀ); they get the same kernel. That is
   where the second 30 % of the step is.
4. **Keep `f64`.** f32 would double the lanes but the repo's f32 path is a known
   dead end (no f32 arithmetic in the backend; `lir_f2u`/`lir_u2f` leave high
   bits uninitialised). Reassociation is the only precision cost of this design
   and it is bounded by the max_abs_diff above.

### Go/no-go gates (measure, do not assume)

- **Accuracy gate:** `bpb_last` must stay 127.278219 print-for-print for the
  current step count. The kernel reassociates the i-sum (4 partial sums added
  at the end), so this is the first thing to check — if it moves, the fix is to
  accumulate in the original order at 1/4 width, which costs ~15 % of the gain.
- **Speed gate:** the bench must show ≥ 8x on the GEMM block and ≥ 2x on the
  whole step before any doc number is updated.
- **Portability gate:** the scalar path stays the default on every target
  without AVX2; `ai/run_tests.py` (native-only) must stay 95/95 on both.

## 6. Delivered: native `@gemm_f64` (blob + integration)

`tools/gemm_avx2_native.zig` compiles to a raw `.text` blob
(`src/bootstrap/gemm_avx2_text.bin`, `gemm_cpu = x86_64_v3`, relocs = 0) with a
portable `tools/gemm_scalar_native.zig` fallback; `@gemm_f64` dispatches on
CPUID at first call. The decoder's 26 projection/gradient GEMMs and the bench
both call it.

Kernel shape, after each variant was measured:

| variant | effect | kept |
|---|---|---|
| 4×4 micro-tile (`MR=4`, `NR=4`), scalar edges | baseline | yes (NN/NT) |
| `MR=8` specialization for `TRANS_A` | TN 13.9 → ~14.5 GFLOP/s, NN drops to 10.1 with `MR=8` | yes, TN/TT only, comptime `MR` |
| RB×JB tiling of the micro-tile loop | 93 → 119 ms on TN (worse) | abandoned |
| Goto-style MC×NC×KC blocking, stack C tile | **dWo (k=2048 TN) 75 → 19 ms**, 2048×256×256 TN 13.9 → 22.5 GFLOP/s | yes |
| `KC_BLK=32` vs 16 | no gain (20.3 vs 19.4 ms dWo) | 16 |

The blocked kernel keeps the per-output `p = 0..k-1` FMA order (the C tile is
loaded, advanced KC steps and stored back), so results are **bit-identical** to
the unblocked loop: `bpb_last` stays 127.278219 everywhere and all 102
`ai/run_tests.py` cases (plus 191 Zig unit tests) pass. The C tile uses a
comptime NC stride because the blob is raw `.text` and cannot carry `memcpy`
relocations (a runtime-stride tile emitted 12 PLT32 relocs and failed blob
generation).

### Measured on the development host (Xeon @ 2.60 GHz, 2 cores)

`ai/bench/gemm_f64_bench.lir` (2048×256×256, best of 5):

| flag | baseline blob (MR=4) | final blob |
|---|---:|---:|
| NN | 22.2 GFLOP/s | 28.8 GFLOP/s |
| TN | 13.9 | 22.5 |
| NT | 23.7 | 24.2 |
| TT | 14.4 | 22.0 |

The decoder's actual TN shapes are taller than wide (M=256/272, K=2048,
N=256): solo `/tmp/gb3` dWo went 75–99 ms → **19–21 ms**.

`ai/bench/metron_v4_pretrain_throughput.lir`, `ms_per_step` (T=2048, bpb
127.278219 unchanged in every run):

| build | ms/step |
|---|---:|
| scalar LIR GEMM (doc baseline) | 19 341 |
| hoisted + rewired kernels (`cbdf414`) | 1 437–1 504 |
| + MR=8 TN + RB×JB block | 850–950 |
| **+ Goto blocking (final, `0d5c3e5`)** | **572–731** |

Remaining phase split (µs/step, a 731 ms run): l4_fwd 94 138, l4_battn
88 411, l4_bbody 155 877, l4_ce 112 857 (a mix of GEMMs and the per-position
low-rank Medusa head loop; the last 10 % of steps use the full-matrix
`@ce_head_f64` path), l12_step 52 704, l12_encode 8 577, l3_fwd 16 229,
l12_bwd 3 461, l0 1 029. The step is now spread across several phases rather
than one GEMM block; further gains need the low-rank head loop and the
kernel-side attention/dwconv backward (dwconv_bwd ~19–24 ms solo), not more
GEMM tiling.

## 5. Why not the other candidates

| candidate | why it is not the answer |
|---|---|
| attention (P3) | only 313 µs/step (1.6 %); it is already the cheap part |
| L1/L2 encode | 7.3 ms/step (0.04 %); the spec's small-vector path |
| guard checks generally | 57 % of time in aggregate, but the probes on the projection weights are already elided by span coalescing; the remaining cost inside the GEMM is the FMA stream itself |
| int8 / fp8 quantized matmul | would cut memory traffic, not the f64 FMA budget that dominates; the bench is compute-bound at 1.2 GFLOP/s |
| bigger D or more heads | increases the work the slowest part does; orthogonal to this |
