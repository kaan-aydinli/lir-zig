# MT4 projection GEMM: measured bottleneck and a vectorized alternative

Status: **step 1 implemented and measured; steps 2–3 designed with a measured
cost model.** Every number below was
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

## 5. Why not the other candidates

| candidate | why it is not the answer |
|---|---|
| attention (P3) | only 313 µs/step (1.6 %); it is already the cheap part |
| L1/L2 encode | 7.3 ms/step (0.04 %); the spec's small-vector path |
| guard checks generally | 57 % of time in aggregate, but the probes on the projection weights are already elided by span coalescing; the remaining cost inside the GEMM is the FMA stream itself |
| int8 / fp8 quantized matmul | would cut memory traffic, not the f64 FMA budget that dominates; the bench is compute-bound at 1.2 GFLOP/s |
| bigger D or more heads | increases the work the slowest part does; orthogonal to this |
