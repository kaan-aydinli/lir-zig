# `ai/noema_v3/perf/` — kernel-shape microbenches

These are **not** part of `ai/run_tests.py` (that suite only discovers
`ai/tests/*.lir`), so adding a file here never changes the AI suite's test count.
Each file is self-checking: it prints a numeric result *and* returns non-zero
if the property it pins is violated.

## `vec_axpy_bench.lir`

This benchmark exercises the explicit `@vec_axpy` builtin on two disjoint
4096-element f64 buffers for 20,000 iterations. Build with
`lir build ai/noema_v3/perf/vec_axpy_bench.lir --backend=native -o /tmp/vec_axpy_bench`
then run the executable repeatedly. `RESULT` and the exit status check the
result; `MS` is the timed region, excluding process startup.

On the current x86-64 host, six alternating before/after pairs gave median
43.870 ms for the scalar native implementation and 29.786 ms for the SSE2
implementation (about 1.47x on this microbenchmark). This is not an end-to-end
training result. The new path retains whole-span bounds checks, uses a scalar
fallback for forward-overlapping buffers, and does not require AVX or FMA.
It vectorizes this explicit builtin, not arbitrary LIR loops.

A subsequent 4-element unroll, using two independent SSE2 registers and
unaligned-safe loads, measured 21.885 ms for the previous 2-element loop and
19.677 ms for the unrolled loop (12 alternating pairs, medians, same benchmark).
The test covers unaligned buffers, overlapping buffers, and lengths 0 through
17 at all optimization levels. This result does not measure NOEMA training.

## `linear_bwd_shape.lir`

```
./zig-out/bin/lir run ai/noema_v3/perf/linear_bwd_shape.lir --backend=native
```

Compares two spellings of the `nv3_linear_backward` inner loop — reaching the
destination buffers through a struct field (`grad.dw[idx]`) versus through
pointers bound once per call (`let dwp = grad.dw`) — and prints:

| key | meaning |
| --- | --- |
| `SHAPE_MISMATCH` | elements whose f64 value differs between the two shapes. Must be `0`. |
| `SHAPE_CELLS_COMPARED` | how many `dw` + `dx` + `db` cells that covers (3340 here) |
| `SHAPE_MS_STRUCT` / `SHAPE_MS_HOISTED` | 5 alternating rounds of 300 calls each |
| `SHAPE_RATIO` | struct ÷ hoisted, higher is better |
| `SHAPE_RESULT` | `OK` / `FAIL` (exit code 1 on FAIL) |

### Historical standalone ratios before ordinary-dereference folding

Recorded on this host (Intel Xeon @ 2.60 GHz, Ice Lake-SP, 2 cores):

| backend | `SHAPE_RATIO` | `SHAPE_MISMATCH` |
| --- | --- | --- |
| native | 1.34 – 1.41 (1.406 / 1.382 / 1.387 in the first session, 1.338 in a later one) | 0 |
| c | 2.707 | 0 |

The spread across sessions is wider than within one, so treat anything under
~5% as noise and only act on a gap that survives several paired rounds — the
rejected optimizer change below was judged on 6-round paired medians of the
training binary's own counter for exactly that reason.

Absolute numbers move with machine load; the ratio and the zero mismatch are
the parts that are meant to be stable. Timings are wall-clock and single-run
variance on this host is roughly ±10%, so re-measure with at least three runs
before drawing a conclusion from a small delta.

### Controlled native address-fold comparison (2026-12-04)

Two ReleaseFast compiler binaries from the same checkout differed only in
whether `planAddrFolds` admitted ordinary `.deref_load` / `.deref_store`
accesses. The shape executable was rebuilt by each compiler and run in 21
alternating pairs pinned to one CPU; every run reported `SHAPE_MISMATCH=0` and
`SHAPE_RESULT=OK`.

| metric | no deref fold | deref fold | median paired candidate / baseline |
|---|---:|---:|---:|
| `SHAPE_MS_STRUCT` | 7.926 ms | 7.369 ms | 0.935 |
| `SHAPE_MS_HOISTED` | 7.596 ms | 7.071 ms | 0.929 |
| `SHAPE_RATIO` median | 1.045 | 1.047 | 0.998 |

The generic fold speeds up both spellings by about 6–7%; it does **not** remove
the repeated field-pointer loads, so it does not close the struct-versus-hoisted
gap. That is expected: field-load CSE is a distinct transformation and remains
rejected below.

## Why `linear_bwd_shape.lir` exists

The 2026-11 profile of the training step put `nv3_linear_backward` at 29.27 ms,
the largest single kernel. The first hypothesis was "the scalar f64 loops need
SSE2". Disassembly of an isolated copy of the loop said otherwise:

```
hot inner loop body: 496 instructions per 4 output elements
  spill stores + reloads   170   34%
  heap-bounds ladders       96   19%   (24x cmp lo/hi + jb/ja)
  FP incl. GPR<->xmm movq   64   13%
  duplicate loads           31    6%
  real FP work (mulsd/addsd) 16    3%
```

Packing the 16 scalar FP ops into 8 packed ones would have moved ~1.6% of the
loop. The cost is in *addressing*: one checked element access cost 20
instructions where 7 suffice (`cmp/jae` length check, `lea (base,idx,8)`, two
heap-range compares, `mov (%rax),%dst`).

Before the 2026-12 address-fold change, `planAddrFolds` selected only builtin
memory calls (`@read_u64`, `@write_u64`, byte twins) whose address came from
`call_ptr_add`. Direct LIR indexing such as `grad.dw[idx]` lowers to an `.add`
followed by `.deref_load` / `.deref_store`, so it was not considered for that
fold at all. The repeated `*(grad + field_offset)` loads are real too, but are a
separate optimization opportunity; the address fold neither CSEs nor hoists
them. The updated native fold handles `.add`-based dereferences and removes the
scaled-offset and pointer temporaries where possible. Binding a pointer once
still removes repeated field loads, which is why the hoisted shape can remain
faster even after both shapes use the address fold.

## `linear_bwd_shape`: things measured and rejected

* **Unroll factor.** With the same kernel, 2x unrolling is the fastest shape
  (`0.835x` of 4x) and 8x is the slowest (`1.287x`) — more unrolling means more
  simultaneously live values, and this loop already exceeds the 15 usable GPRs,
  so extra unroll depth converts directly into spill traffic. Rejected anyway:
  changing the unroll factor changes the number of independent accumulators and
  therefore the FP summation order, so it is *not* bit-identical, and the locked
  training artefacts (`noema_v3_locked.npg3`, `reports/phase5_*`) would all have
  to be regenerated. Reducing live values without changing the FP tree (binding
  each `g_q` immediately before its two uses instead of all four up front) was
  tried and measured at `0.988x` — inside the noise, not worth the churn.
* **The same hoist in `noema_v3_preopt.lir` and `noema_v3_khg.lir`.** Applied,
  measured end-to-end on the training CLI, and reverted. Five-round paired
  medians against the pre-change binary: kernels only `0.859x`, kernels + haib
  `0.828x`, + preopt `0.888x`, + khg `0.989x`. Both extra files made it slower,
  most likely because each additional bound pointer is another value live across
  the whole function. All four variants produced bit-identical training output,
  so this was purely a speed decision.

## Follow-up for the compiler (address fold)

The source-level pointer binding reduces repeated struct-field loads. Separately,
the native address fold now handles ordinary `.add` + `.deref_load` /
`.deref_store` pairs as well as the existing builtin memory calls. It accepts
only a single-use address with a same-block single definition, applies the
existing index-drift guard, extends base/index liveness through the access, and
emits the same chunk bounds check before the folded memory operation. It does
not CSE or hoist the pointer value loaded from a struct field. Consequently the
fold helps both the struct and hoisted shapes; `SHAPE_RATIO` is not expected to
approach 1.0 from this change alone.

### Ordinary dereference address fold: correctness and measured impact (2026-12-04)

Regression coverage exercises a field-derived `*i64` with indexed reads and
writes, an index update between address formation and access, and an out-of-chunk
store. `zig build -Doptimize=ReleaseFast test` passed (187/187); the LIR
integration suite passed 234/234. The shape harness returned
`SHAPE_MISMATCH=0` for all compared cells.

The deciding measurement was the real training CLI, built with two ReleaseFast
compilers from the same checkout that differed only in whether the planner
considered `.deref_load` / `.deref_store`. After one discarded warm-up, seven
alternating runs of
`ai/noema_v3_train_cli.lir` (`20` pretrain, `8` self-play steps) gave:

| compiler | median `q6_compute_cost_ms` |
|---|---:|
| no deref fold | 2483 ms |
| deref fold | 2310 ms |

The paired candidate/baseline median was `0.9308` (about 6.9% faster), with the
candidate faster in 7/7 pairs. All reported training metrics and Q gates were
identical in every pair. On the microbench, 21 pinned pairs gave candidate /
baseline median ratios `0.935` for the struct form and `0.929` for the hoisted
form; the within-run struct/hoisted ratio stayed effectively unchanged.

As a broad guardrail, `bench/rust_compare/run_c.py --rounds 7` was not a clear
win: LIR/GCC geomean was `1.034` without the fold versus `1.040` with it, and
the faster-workload count changed from 6/11 to 5/11. A separate 15-round,
CPU-pinned LIR-only pair across all 11 workloads gave a median-ratio geometric
mean of `1.0005` and 5/11 workloads faster—effectively neutral. Do not credit
this local compiler win toward the ≥2× full-corpus goal; continue watching the
broad corpus for regressions.

### Reuse across inline pointer guards (2026-12-15)

The hot HAIB backward path contains an inline `check_ptr` before a checked
access. `dedupAccessChecks` already treats `check_ptr` as an access proof, but
previously discarded every proof at the guard instruction itself. Since
`check_ptr` can trap but does not write memory or change pointer values, it is
safe to keep a same-block proof live across it. Added it to the pass's
transparent-op whitelist; all checks remain and the change only permits reuse
of a dominating, same-address proof afterwards.

Validation compared two ReleaseFast compilers differing only by this whitelist
entry (alternating locked-corpus `train_cli`, 20 pretrain + 8 self-play runs).
`q6_compute_cost_ms` was 2652, 2622, 2662 ms without reuse and 2619, 2592,
2589 ms with reuse: median 2652 → 2592 ms (2.26% lower; candidate faster in
3/3 runs). All six `.npg3` artifacts had the same SHA-256, and
`train_bpb_final=5.959565`, `test_bpb_final=6.083383`, and
`trained_steps=36` matched. The HAIB `loop_alignment.lir` microbenchmark was
essentially neutral for that `check_ptr`-only change (25.211 vs 25.180 ms median
over 12 alternating runs), so that small end-to-end delta alone is weak evidence.

A separate five-pair ablation compared ReleaseFast compilers differing only
in whether `.bounds_check` and `check_ptr` are transparent to proof reuse
(both disabled in baseline, both enabled in candidate). On the full locked-corpus
training CLI (20 pretrain + 8 self-play), q6 samples were 2622, 2727, 2489,
2719, 2709 ms baseline and 2109, 1882, 2016, 2201, 1832 ms candidate. Medians:
**2709 → 2016 ms, 0.744× (25.6% lower); candidate faster in all 5 paired
rounds**. All ten `.npg3` SHA-256 hashes matched
(`6d2ca467006d…`); `train_bpb_final=5.959565`, `test_bpb_final=6.083383`,
`trained_steps=36`, and `q_gate_pass=1` matched on every run. The focused HAIB
microbenchmark improved from 27.159 to 24.815 ms median over 12 alternating
runs (0.914×); every run reported `ALIGN_MISMATCH=0` and `ALIGN_RESULT=OK`.
The changes make the two non-mutating trapping guards transparent to same-block
proof reuse while retaining all actual guards. `noema_v3_01_finite_diff`,
`noema_v3_02_seg_ckpt_haib`, `noema_v3_04_ek_hnb_causality`,
`noema_v3_17_linear_backward_small`, and
`noema_v3_18_linear_backward_batch` passed. At that historical revision the full `ai/run_tests.py` suite had one failure
in the now-removed architecture-specific objective-gradient fixture
(`oscr grad_maxabs=0.125009021` instead of `0.000000001`); it reproduced
identically with the no-guard-reuse compiler, so it was not introduced by that
change. The architecture-neutral compiler regression fixture is now
`ai/tests/69_f64_loop_store_gradients.lir`; it exercises the loop-store gradient
shape but is not the removed model's OSCR benchmark. Full-suite validation of
the current checkout is tracked separately.

Read-only memory operations (`field_access`, `load_mem`) were also tested as
proof-transparent instructions, to see whether guards could be reused across
intervening field/heap reads. The 3-pair training median moved 2210 → 2152 ms
(2.6% lower; candidate faster in 2/3, output artifacts identical), but the
paired HAIB microbenchmark regressed 4.3% (20.646 vs 19.803 ms median over 12
alternating runs). As the full-training difference is small/noisy and the hot
kernel regressed, these extra transparency rules were **not retained**. Their
correctness tests passed before rejection.

### HAIB write-backward reduction fusion (2026-12-15)

In `nv3_haib_write_backward`, the `v_old_i` and `ddelta_i` reductions both
read the same `k[j]` vector. Fused these read-only passes into one loop while
keeping each accumulator's left-to-right arithmetic order unchanged; no writes
move across reads. `loop_alignment.lir` was measured in 15 alternating pairs:
HAIB two-level median **18.548 → 17.102 ms** (candidate/baseline `0.922`,
7.8% lower). All calls returned `ALIGN_RESULT=OK`, `ALIGN_MISMATCH=0`, and
exactly matching `ALIGN_CHK_DK=0.025594` / `ALIGN_CHK_RO=-0.089248`.
Finite-difference, HAIB/checkpoint, causality, and both linear-backward tests
passed.

End-to-end training remains the decision guardrail. Across 15 total
alternating `train_cli` runs, q6 medians were 2082 ms baseline and 2038 ms
candidate (2.1% lower; candidate faster in 7/15 paired rounds), below the
established ~4% noise threshold. In the first five pairs, all `.npg3` hashes
and recorded BPB / step / Q-gate metrics matched exactly. This is a measured
local speedup for the profiled HAIB kernel, not evidence for a ≥3% full-training
speedup by itself; keep an eye on the end-to-end result as profiling/benchmark
conditions improve.

A follow-up attempt fused (1) the `dm_rec` copy plus two `axpy` passes in
`nv3_haib_seq_step_bwd`, and (2) the `dm_work` update plus `dgamma` reduction.
Although checksums still matched, the same HAIB microbenchmark regressed from
21.307 to 51.246 ms median (2.41× slower), likely because the larger combined
loop shapes defeat a profitable backend lowering. Both fusions were reverted;
the step-backward source remains unchanged.

### Backward-kernel ablation (2026-12-15)

To isolate the largest profiled training operation, copied
`loop_alignment.lir` to a temporary harness and replaced each timed
`nv3_haib_seq_two_level_fwd_bwd` call with `nv3_haib_seq_fwd_only`, leaving the
same sequence, dimensions, inputs, and repetition count. In 7 alternating
process pairs, the median for five calls was **18.224 ms** with forward+backward
and **5.167 ms** for forward-only (**71.6% less time in this kernel**). The
forward read checksum matched exactly (`ALIGN_CHK_RO=-0.089248`); backward
`dk_seq` was intentionally absent/zero in the ablation (`ALIGN_CHK_DK=0` vs
`0.025594`). Both modes were deterministic (`ALIGN_MISMATCH=0`).

This is an ablation, not a valid training configuration: it removes gradients
and cannot preserve learning quality. It quantifies the price of the backward
work, not a safe optimization to ship. The temporary harness was deleted. The
step profile in `ai/E2E_TEST_REPORT.md` attributes 42% to these three level
calls; applying the measured 71.6% kernel saving to that historical profile
would imply about 30% less step time if all three backward calls were replaced
with forward-only, but that counterfactual is not a valid trained model.

A second architectural candidate retained each forward step's `v_old` dot
product in a per-token tape and reused it during backward, to avoid recomputing
that reduction. It passed the finite-difference, HAIB/checkpoint, causality,
and linear-backward tests with identical HAIB checksums, but the 15-pair
`loop_alignment.lir` median regressed **7.5%** (20.361 → 21.885 ms). The tape,
pointer plumbing, and extended fast-path dispatch were reverted; no additional
memory is retained by the shipped path.

### Ordinary-dereference check reuse (2026-12-04)

`dedupAccessChecks` now recognizes checked `.deref_load` / `.deref_store`
operations (both 8-byte checks), not only `@read_u64` / `@write_u64`. It also
tracks same-block address identities formed by ordinary `.add` as well as
`@ptr_add`, and keeps a proof live across pure scalar floating-point arithmetic
such as the `fmul` / `fadd` in f64 read-modify-write loops. Redefinitions,
branches, calls, and stores still retire the relevant anchors. The native backend
already honors `unchecked_access` for direct dereferences; the C backend now does
too. The VM retains its per-access validation, which is conservative and keeps
the same observable result.

Regression coverage pins direct dereferences, structurally equivalent adds,
mixed builtin/dereference accesses, floating-point operations between a load and
store, in-place address redefinitions, and native/VM/C result parity. The
self-checking workload is `deref_check_bench.lir` (1024 elements, 50,000
read-modify-write passes; expected output `50512`). Reproduce a current native
run with:

```
./zig-out/bin/lir build ai/noema_v3/perf/deref_check_bench.lir -O2 --backend=native -o /tmp/deref-check
/tmp/deref-check
```

Two ReleaseFast compilers from the same checkout, differing only in this
optimizer/backend change, were measured in 13 alternating pairs pinned to one
CPU:

| backend | before median | after median | paired after/before | after faster |
|---|---:|---:|---:|---:|
| native | 61.225 ms | 44.729 ms | 0.7398 | 13/13 |
| C backend | 66.192 ms | 50.732 ms | 0.7588 | 13/13 |

The optimized IR changes `update` from three checked access sites (load,
store, and the final return load) to two checked and one unchecked. The store
reuses the preceding read's exact 8-byte proof. These are focused
compiler-to-compiler microbenchmarks, not comparisons against raw C/C++/Zig
pointer loops: those earlier raw-pointer probes omit LIR's managed-heap
validation and are not a fair safety/performance comparison.

The FP-specific workload is `deref_f64_check_bench.lir` (1024 elements,
50,000 passes, `fmul`/`fadd` between the checked read and store; expected
output `512.261065`). It reduces the same `update` census from 3 checked / 0
unchecked to 2 / 1. Reproduce the native run with:

```
./zig-out/bin/lir build ai/noema_v3/perf/deref_f64_check_bench.lir -O2 --backend=native -o /tmp/deref-f64
/tmp/deref-f64
```

A temporary compiler build with only the FP operations removed from
`isCheckTransparentOp` isolates the whitelist's effect:

| comparison | before median | after median | paired after/before | after faster |
|---|---:|---:|---:|---:|
| f64 workload, native | 77.566 ms | 62.654 ms | 0.8046 | 13/13 |
| f64 workload, C backend | 74.570 ms | 51.017 ms | 0.6760 | 13/13 |
| f64 native, no FP whitelist → FP whitelist | 72.391 ms | 56.885 ms | 0.8059 | 13/13 |

These are executable wall times including process startup. All runs returned
the expected value; `LIR_OPTDBG_CHECKS=1` confirmed the
check-site change. The no-FP/FP comparison is the direct evidence that scalar
FP operations between accesses no longer prevent reuse.

### Training and loop-hoist guardrails

The real `ai/noema_v3_train_cli.lir` (`20` pretrain, `8` self-play steps) was
built with the pre-dedup compiler, a temporary no-FP-dedup compiler, and the
full FP-dedup compiler. In pinned, alternating pairs, the q6 ratios were:

| comparison | pairs | paired candidate/baseline median | candidate faster |
|---|---:|---:|---:|
| no dedup → dedup without FP transparency | 13 | 0.9797 | 10/13 |
| no-FP dedup → FP-transparent dedup | 13 | 1.0443 | 3/13 |
| no dedup → full FP-transparent dedup | 21 | 1.0362 | 5/21 |

Every run passed `q_gate_pass=1` and `all_splits_bpb_improved=1`; all quality,
self-play, and Q-gate fields matched within every pair. q6 varies substantially
on this host, and these deltas are within roughly the established 5% decision
noise. This is **not** evidence of a general training speedup; the full variant
is a possible small regression and needs more work before any broad win is
claimed. The diagnostic census for direct-dereference/field-access IR sites
(excluding builtin-call sites) moved from 3437 checked / 967 unchecked to 3359 /
1045; the temporary no-FP variant was 3387 / 1017. These are static IR site
counts, not dynamic execution counts or timing results.

A fresh `linear_bwd_shape.lir` diagnostic run now reports
`HOISTDBG loops_considered=24 loops_hoisted=4 accesses_rewritten=10`, with
`bwd_struct=22/11`, `bwd_hoisted=19/8`, and `main=12/7` (checked/unchecked).
Explicit loop hoisting is **enabled**: the step 2b single-exit gate was relaxed
to treat the frontend's pointer-index wraparound trap block (`cond_jump` to a
pure `unreachable_trap`) as a trap rather than a second control-flow exit, so
the ordinary `while`-kernel shape is now hoisted. The `unchecked` counts come
from the deref-check dedup pass layered on top; the 4 hoisted loops rewrite 10
accesses behind one span guard each. The `bounds_hoist_guard` instructions also
include the separate `elideStructParamChecks` proof (one guard per struct-value
parameter), which is independent of loop hoisting.

Paired A/B on `linear_bwd_shape.lir` (min of 30 runs, same compiler, native
backend, hoist on vs `LIR_DISABLE_HOIST=1`): the struct shape runs **1.065×**
faster and the hoisted shape **1.172×** faster with loop hoisting enabled, with
`SHAPE_MISMATCH=0` in every run. The hoisted shape benefits more because it has
more per-access checks to collapse. The native loop vectorizer was updated to
look through the inserted guard block so AXPY/dot vectorization still fires on
hoisted loops (the four `native O2 … vectorizes …` tests stay green).

The full ReleaseFast Zig test target passed after these changes. The LIR
integration suite passed **237 tests, 1 skipped, 0 failed** across native, VM,
and C. No safety-equivalent C/C++/Zig implementation has been benchmarked yet,
so the broader cross-language performance goal remains open.

## Measured and rejected: field-load CSE in the optimizer (2026-11-29)

A separate attempt added field-load CSE so `grad.dw[idx]` could reuse the
pointer loaded from the struct. It was implemented, measured, and **not
shipped**. The new address fold above does not revive that change: it only folds
the element-address arithmetic into the dereference and leaves field loads
unchanged. The CSE result is recorded below because the local microbenchmark
predicted a win that the training workload did not deliver, and both proposed
explanations were tested and ruled out.

### What the IR actually contains

`lir ir` on a minimal `g.dw[i] = g.dw[i] + dy[i]` loop (struct field, not a
hoisted pointer):

```
B1:  v7  = *(v56 + 8)      ; load the dw field
     v10 = *(v56 + 8)      ; load the SAME field again, no store in between
B2:  v17 = shl v58, v16
     v18 = add v10, v17    ; read address
     v19 = *v18
B4:  v37 = add v7, v17     ; write address - recomputed from the second copy
     *v37 = v30
```

Two loads of one address in one basic block with nothing that can write between
them, and the address arithmetic duplicated with them. `localConstantFoldAndLVN`
numbered every arithmetic op but no load at all, so nothing caught it.

### What was implemented

Load CSE inside `localConstantFoldAndLVN`: key `(op, base vreg, field_offset,
unchecked_access)`, table cleared at every block, dropped entirely by any op
where `hasSideEffects()` is true except the loads themselves (that set includes
`store_local`, which matters because a `field_access` can read a frame slot
reached through `addr_of`), and entries invalidated when the base or the loaded
vreg is redefined, since later runs of the pass are out of SSA.

It works, and it is sound. With it the IR becomes `v7 = *(v56+8)` once, B2
computes `v18 = add v7, v17`, and B4 stores through the *same* `v18`. On the
microbench above the struct shape went 8.0 -> 6.9 ms (`0.858x` over 6 paired
samples), its hot loop 496 -> 446 instructions with heap compares 48 -> 40, and
the training binary got 4 KB smaller. Every gate passed with the change in
place: `zig build test` exit 0, `ai/run_tests.py` 222/222, `run_c.py` 11/11
against `expected.txt`, and the training CLI byte-identical output in all four
compiler/source combinations.

### Why it was still rejected

Measured on the workload that matters, with the binary's own `q6_compute_cost_ms`
counter (wall clock on this host varies ~10%; q6 tracks it to within a few ms)
over 6 paired rounds:

| configuration | q6 median | ratio |
| --- | --- | --- |
| **A: shipped compiler + hoisted kernels (= `368d0cc`)** | **5304.5** | **1.000** |
| B: load-CSE compiler + hoisted kernels | 5847.0 | 1.102 |
| C: load-CSE compiler + plain (unhoisted) kernels | 5651.0 | 1.065 |

No combination containing the change beats the shipped state, so it cannot even
replace the source hoists. `bench/rust_compare` was re-run back-to-back with the
two compiler binaries (13 interleaved rounds each): 9 of 11 workloads got slower
and the geomean of LIR ms is `1.021`. The `LIR/gcc` geomean appeared to improve
(0.867 -> 0.854) only because the reference C binaries drifted between the two
invocations - the same environmental effect that makes recorded ratios
unreliable, so the per-workload LIR ms ratio is the number to trust.

Both available explanations were tested and neither holds:

* **Table eviction.** Loads sharing the 128-entry `expr_table` could crowd out
  arithmetic keys. Giving loads their own 64-entry table changed nothing: the
  training regression stayed at `1.142` on wall clock, and the produced binary
  was the same size.
* **Fixpoint iterations.** Reporting `changed = true` could push the 8-round SSA
  loop and the 4-round post loop into extra iterations where other passes make
  worse decisions. Emitting the rewrite without reporting `changed` also changed
  nothing (`1.101`, identical binary size).

So the transformation is locally correct and globally negative on a large
program: the code gets *smaller* and runs *slower*. That points at register
allocation - one value whose live range now spans the bounds-check blocks
instead of two short-lived values - which is the same mechanism as the open
roadmap item on spill-victim interval length. It should be revisited together
with that item, not on its own, and judged with the q6 harness rather than wall
clock. The source-level hoist stays.

### Reproduction

```
struct G { dx: *f64  dw: *f64 }        // one field per line in real files

fn acc(dy: *f64, g_in: G, n: i64) {
    var g = g_in
    var i: i64 = 0
    while i < n {
        g.dw[i] = g.dw[i] + dy[i]
        i = i + 1
    }
    g.dx[0] = g.dw[0]
}
```

`./zig-out/bin/lir ir <that file>` shows the duplicate `*(v56 + 8)` pair in the
loop head; that is the shape any future attempt should start from.

## `softmax_ce_fusion.lir`

```
./zig-out/bin/lir run ai/noema_v3/perf/softmax_ce_fusion.lir --backend=native
```

Compares `nv3_softmax_ce_forward` followed by `nv3_softmax_ce_backward` against
the fused `nv3_softmax_ce_fwd_bwd` on the training shape (645 rows x 256 vocab,
every third row weighted 0 so the skip path runs too):

| key | meaning |
| --- | --- |
| `FUSE_MISMATCH` | 1 if the returned losses differ, plus one per differing `dlogits` cell. Must be `0`. |
| `FUSE_CELLS_COMPARED` | `rows*vocab + 1` = 165121 |
| `FUSE_LOSS` | the loss both paths agree on |
| `FUSE_MS_SEPARATE` / `FUSE_MS_FUSED` | 7 alternating rounds of 30 calls |
| `FUSE_RATIO` | separate ÷ fused, higher is better |
| `FUSE_RESULT` | `OK` / `FAIL` (exit code 1 on FAIL) |

### Recorded on this host

| backend | `FUSE_RATIO` | `FUSE_MISMATCH` |
| --- | --- | --- |
| native | 1.857 / 1.878 / 1.879 (three runs) | 0 |
| c | **0.909** | 0 |

The native win is large and the C result is a genuine regression, and both are
expected: the separate backward recomputes a whole max pass and a whole
256-term `nv3_exp` pass per row before it can normalise, and the native backend
does not remove that duplication, while `zig cc -O2` largely does. The fused
kernel additionally pays a scratch allocation and a free, which is what is left
once a C compiler has already folded the recomputation away. Training runs on
`--backend=native`, and correctness is identical on all three backends
(`FUSE_MISMATCH=0` on native and c; `ai/tests/noema_v3_01_finite_diff` and
`ai/tests/noema_v3_04_ek_hnb_causality` pass on native, vm and c), so the fused
path is what shipped - but anyone porting the perf story to the C backend
should know the kernel-level gain does not carry over.

End to end, over 12 paired rounds of the training CLI timed with its own
`q6_compute_cost_ms` counter: median 5455.5 -> 5052.5 ms, `0.926x`. Individual
6-round batches measured `0.927` and `0.963`, so quote the combined figure and
treat anything under ~4% here as noise.

## `loop_alignment.lir`

```
./zig-out/bin/lir run ai/noema_v3/perf/loop_alignment.lir --backend=native
```

Runs `nv3_haib_seq_two_level_fwd_bwd` — 42.0% of a training step per section
10.3 of `ai/E2E_TEST_REPORT.md` — at the training shape and prints:

| key | meaning |
| --- | --- |
| `ALIGN_MS_TWO_LEVEL` | best of 5 rounds of 5 calls |
| `ALIGN_CHK_DK` / `ALIGN_CHK_RO` | checksums of `dk_seq` / `r_out`. Recorded on this host: `0.025594` / `-0.089248`. Any codegen change that moves these broke bit-identity. |
| `ALIGN_MISMATCH` | 1 if a second identical call sequence gives different checksums. Must be `0`. |
| `ALIGN_RESULT` | `OK` / `FAIL` (exit code 1 on FAIL) |

Alignment is a compiler property, so **one run of this file yields no ratio**:
build the file with two compiler binaries and compare `ALIGN_MS_TWO_LEVEL`
across paired rounds.

### Recorded on this host, and why the number is a diagnostic not a verdict

Three paired rounds, base compiler versus the shipped one, `ALIGN_MS_TWO_LEVEL`:

| round | base | final | final/base |
| --- | --- | --- | --- |
| 1 | 45.940 | 48.571 | 1.057 |
| 2 | 46.592 | 48.498 | 1.041 |
| 3 | 48.244 | 46.588 | 0.966 |

The isolated kernel says "slower, then faster", i.e. nothing. Over the same
window the training CLI's own counter said faster in 7 of 7 paired rounds. This
file reproduced that disagreement on purpose — during the investigation below,
the isolated measurement of `nv3_f32_to_f64_buf` improved 0.883x while the same
function measured inside a larger module regressed to 1.337x, with its IR and
its native instruction stream byte-identical in both builds. **Judge codegen
layout changes on `q6_compute_cost_ms`, not on an isolated kernel.**

## `soa_deep_step.lir`

```
./zig-out/bin/lir build ai/noema_v3/perf/soa_deep_step.lir -O2 --backend=native -o /tmp/sds
/tmp/sds <shard_dir> [steps] [chunk_rows] [step_per_chunk] [max_rows]
#   steps           defaults to 1, capped at 64
#   chunk_rows      0 (default) = legacy whole-shard path; >0 = sliced readout
#   step_per_chunk  1 (default) = one optimizer step per slice; 0 = accumulate, one step
#   max_rows        0 (default) = whole shard; >0 = training budget in corpus rows
```

Times **one** real deep training step — `nv3_trainer_run_soa(dir, 1, 0.015, 2.0)`,
i.e. forward + backward + PreOpt apply with global L2 gradient clipping at
`max_grad_norm = 2.0` — over a packed SoA shard, at the base shape
(`d_model=12 d_k=8 d_h=20 conv_k=3`, 8828 params). Keys: `SOA_STEP_MS` (one line
per step), `SOA_TOTAL_MS`, `SOA_BYTE_STEPS` (= `t_len` actually trained),
`SOA_READ_DOCS` / `SOA_ACCEPTED_DOCS` / `SOA_REJECTED_DOCS`, `SOA_LOSS_NATS`,
`SOA_BPB`, `SOA_OK` / `SOA_ERR`, `SOA_RESULT` (exit 1 on FAIL).

#### Current measured input throughput (2026-12-15)

Ran 16 full deep steps per process on the committed `corpus_locked/train_soa`
shard (645 trained byte-steps each) in five fresh processes. The model reported
`SOA_OK=1`, `SOA_RESULT=OK`, `SOA_ACCEPTED_DOCS=6`, and `SOA_REJECTED_DOCS=0`
in every run. Each process trained `16 * 645 = 10,320` input bytes; using the
harness's own `SOA_TOTAL_MS`, throughput was:

| run | deep-step total | trained input | decimal MB/s |
|---:|---:|---:|---:|
| 1 | 927.085 ms | 10,320 B | 0.011132 |
| 2 | 1097.224 ms | 10,320 B | 0.009406 |
| 3 | 1156.726 ms | 10,320 B | 0.008922 |
| 4 | 1108.290 ms | 10,320 B | 0.009312 |
| 5 | 1114.126 ms | 10,320 B | 0.009263 |

Median: **0.009312 decimal MB/s (9.31 KB/s)**; range 0.008922–0.011132 MB/s.
This is deep-model input throughput on the tiny locked training shard, with the
same shard replayed for 16 steps—not upload/ingestion throughput and not a
full-corpus pass. `SOA_BYTE_STEPS * 2048` below is allocation volume for logits,
not training-input bytes, and must not be used as the throughput numerator.

Two quick configuration checks did not get close to the 1 MB/s goal. On the
same 16-step workload, five runs each gave portable / `--cpu=host` /
`--cpu=host --fast-math` median throughput of 0.011333 / 0.011523 / 0.011158
MB/s; host mode's ~1.7% delta is below noise, while fast-math was not faster.
A separate 10-pair `chunk_rows=64, step_per_chunk=0` vs whole-shard check was
5.4% faster by throughput median (0.009716 vs 0.009218 MB/s), but its
`SOA_BPB` differed (7.790032 vs 7.776416), so it is not an equivalent training
result and was not made the default. The best measured configuration here is
`--cpu=host` at 0.011523 MB/s—about 86.8× below 1 MB/s on this
shape/workload, and the ~1.7% increase over portable mode is within noise.

`SOA_BYTE_STEPS * 2048` is the number of bytes this step asked the allocator for
in `logits` alone (`t_len * NV3_VOCAB_UTF8 * 8`, `NV3_VOCAB_UTF8 = 256`). That
single allocation is the wall that decides how large a shard can be trained:

| shard | `SOA_BYTE_STEPS` | step | ms/byte | peak RSS | logits | result |
| --- | --- | --- | --- | --- | --- | --- |
| `corpus_locked/train_soa` | 645 | 193 ms | 0.2995 | small | 1 MB | `ok=1 bpb=7.987905` |
| 400 KB probe corpus | 392,001 | **347.1 s** | **0.8854** | **2421 MB** | 766 MB | `ok=1 read=670 accepted=670 rejected=0 bpb=7.987754` |
| shard_0 of the 600 MB run | 1,027,478 | — | — | **3504 MB → SIGKILL** | **2104 MB** | `exit=-9` after 56 s |

Cost per byte roughly triples between `t_len` 645 and 392k, so extrapolating a
full pass over 600 MB gives `600e6 * 0.8854 ms ≈ 147 hours` on this host, and
that is optimistic because the trend is upward. Measured for
`ai/SCALABILITY_REPORT.md` section 6, which also records why the 600 MB corpus
reaches ingest and the SoA store intact (`ingest_loss=0`, 1,015,129 documents in
and out) but never reaches the deep model: `noema_v3_upload_trainer.lir` trains
16 windows of 48 bytes regardless of corpus size, and `noema_v3_train_cli.lir`
points at the 646-byte locked corpus.

### Sliced mode: the 1 MiB wall is gone (`chunk_rows > 0`)

Both limits above were fixed in production code — see `ai/SCALABILITY_REPORT.md`
section 7. `chunk_rows > 0` routes the step through
`nv3_trainer_run_soa_chunked`, which slices the readout to
`chunk_rows * 2048` bytes instead of `t_len * 2048`, and reports what it did in
`SOA_SLICES`, `SOA_STEPS_APPLIED`, `SOA_LOGITS_BYTES`, `SOA_CLIPPED_STEPS`,
`SOA_SKIPPED_NONFINITE_STEPS`, `SOA_GRAD_NORM_SQ`, `SOA_CLIP_SCALE`,
`SOA_BPB_FIRST` / `SOA_BPB_LAST`, `SOA_SHARD_ROWS` / `SOA_ROWS_UNTRAINED`.

Equivalence gate — `chunk_rows >= t_len` is a single slice and must reproduce the
legacy numbers exactly: `SOA_BPB=7.987905` on `corpus_locked/train_soa`, both ways.

Same `shard_0` from the 8 MB proof run (`stream.bin = 1,026,688 B`):

| mode | exit | wall | peak RSS | logits | rows trained | bpb first → last |
| --- | --- | --- | --- | --- | --- | --- |
| legacy, unsliced | **`-9` SIGKILL** | 54.5 s | **3773.3 MB** | 2005 MiB requested | 0 | — |
| `chunk_rows=32` | **`0` OK** | 811.9 s | 1346.8 MB | **65536 B** | **1,026,687 (all)** | **7.989165 → 2.329877** |

So a full 1 MiB shard is trainable now. Two honest caveats, both measured:

- The peak is still 1346.8 MB despite a 64 KiB slice, because RSS grows ~43-49 KB
  **per fwd+bwd call** (≈1.08 KB per corpus row) — and that retention is in the
  pre-existing path, not in the slicing: legacy `steps=1/50/64` on the locked shard
  peaks at 4.8 / 38.2 / 47.7 MB. Root cause not found; see section 7.4.
- Slicing shortens the causal context to `chunk_rows` bytes per slice, so slice
  size trades context for memory. At a fixed row budget it barely changes wall time
  (4.6-5.5 s for 16384 rows at 32/256/2048 rows per slice) but it decides how many
  optimizer steps the budget buys, and steps are what move bpb: 512 steps reached
  3.117 where 8 steps reached 7.596.

`bpb=7.987905` on the locked shard is the reference value used for bit-identity
checks elsewhere in this repository; if this file ever prints something
different for that shard, a codegen or trainer change moved results.

## `haib_parts.lir`

```
./zig-out/bin/lir run ai/noema_v3/perf/haib_parts.lir --backend=native
```

Times five pieces of one HAIB training step — `nv3_haib_write_raw`,
`nv3_haib_seq_step_fwd`, `nv3_haib_seq_step_bwd`, `nv3_f32_to_f64_buf`,
`nv3_f64_to_f32_buf` — best of 5 rounds each, **all inside one module**. Keys
are `PARTS_MS_*`, plus self-checks `PARTS_CHK_*`, `PARTS_RT_BAD` (f32
round-trip within 1e-6 on all 96 elements, must be `0`), `PARTS_MISMATCH`
(must be `0`) and `PARTS_RESULT` (`OK`/`FAIL`, exit code 1 on FAIL). Recorded
checksums: `WRITE_RAW=-0.195912`, `STEP=-0.173707`, `BWD=-0.000129`,
`F32=-0.2`.

### Recorded on this host, and the trap this file pins

Three paired rounds, base compiler versus the shipped one:

| part (one module) | base ms | final ms | ratio |
| --- | --- | --- | --- |
| `WRITE_RAW` | 25.25 | 25.88 | 1.025 |
| `STEP_FWD` | 36.92 | 37.68 | 1.021 |
| `STEP_BWD` | 42.64 | 43.01 | 1.009 |
| `F32_TO_F64` | 9.38 | 12.20 | **1.300** |
| `F64_TO_F32` | 9.28 | 10.76 | **1.160** |

Every part reads slower here. Over the same builds the training CLI's
`q6_compute_cost_ms` read **0.9528, faster in 7 of 7 paired rounds**, and
`nv3_f32_to_f64_buf` measured alone in its own binary read **0.855**. Three
measurements of the same function in the same two binaries, three different
answers, one of them 30% the wrong way.

That is not a contradiction to resolve, it is the finding: **at this level of
codegen quality, per-function timing inside a module measures layout, not
code.** The IR of `nv3_f32_to_f64_buf` is identical in both builds (verified by
`lir ir -O2` diff over all 40 functions of the module — the function does not
appear in the changed set), and its native instruction stream is identical up
to a one-instruction shift. What changed is where its loop headers sit relative
to the alignment regions of the code around them.

Use this file to see *which* parts a layout change moves, never to decide
whether the change is good. The decision metric is `q6_compute_cost_ms` on
`ai/noema_v3_train_cli.lir`, corroborated by `bench/rust_compare`.

## Why `loop_alignment.lir` exists: the change it pins

`foldProvenCondJumps` (in `src/bootstrap/kor/opt.zig`, run after GVN inside the
8-round SSA loop) removes work that GVN provably made redundant. At `-O1` every
bounds-checked array access emits its own `ucmp_lt` + `cond_jump`. At `-O2` GVN
recognises the second comparison as equal to the first and DCE deletes the
`cmp`, but the second `cond_jump` now branches on a *shared* vreg, so
`vreg_last_use[dest] == cur_pos + 1` no longer holds at
`src/bootstrap/kor/native.zig:4113` and the cmp+branch fusion refuses to fire.
The condition gets materialised (`setb` / `movzbq` / `mov`) and tested twice.
The f64 multiply-accumulate body of the training kernels cost 36 instructions
for 2 real FP ops (6%).

The fold is correct and it does remove work: `nv3_haib_seq_two_level_fwd_bwd`
goes from 112 to 98 basic blocks, the training binary from 899866 to 895770
bytes, and training output stays bit-identical (`test_bpb_final=6.083383`,
`q4_calibration_ece_final=0.168306`, `trained_steps=36`).

It also made the kernel it was written for **8.3% slower**, in 14 of 14 paired
rounds with non-overlapping distributions (base min 44.83 ms, fold min 48.44
ms). Every isolated piece of the same step got faster in the same builds:

| measurement | base | fold | ratio |
| --- | --- | --- | --- |
| `nv3_haib_write_raw` isolated | 25.96 | 24.05 | 0.926 |
| `nv3_haib_seq_step_fwd` isolated | 37.96 | 36.74 | 0.968 |
| `nv3_haib_seq_step_bwd` isolated | 43.74 | 43.18 | 0.987 |
| `nv3_f32_to_f64_buf` isolated | 12.06 | 10.31 | 0.855 |
| `nv3_f64_to_f32_buf` isolated | 11.38 | 10.49 | 0.922 |
| `nv3_haib_seq_two_level_fwd_bwd` in the full module | 46.43 | 50.30 | **1.083** |

Disassembly of the slow function showed the same instruction stream shifted by
one instruction, and two hypotheses were tested and ruled out before layout was
accepted as the cause:

* **Shrink-wrapping.** Forcing `can_shrink = false` produced a byte-identical
  binary (`md5sum` equal for both the training-shape and the parts-shape build),
  so the flag never fires on these workloads. Ruled out.
* **Broken loop padding.** The 16-byte loop-header padding accounting was
  verified against raw bytes, not against a disassembler: for the f32 kernel,
  `code_len=43557`, `rem=5`, `pad=11`, next block 16-aligned; the function's
  real prologue `55 48 89 e5 48 81 ec 70 02 00 00` sits at file offset `0x10e4`
  with `text_user_start=228`. Padding was correct. Ruled out.

What was left is that the padding *modulus* was the problem, not the padding.
Loop headers were aligned to 16 bytes, which guarantees an instruction boundary
but leaves the head straddling the 32-byte regions the front end groups
instructions into. Raising `ALIGN_LOOP_MOD` from 16 to 32 in
`src/bootstrap/kor/native.zig` turned the regression into a win.

### Alignment modulus scan, end to end

`q6_compute_cost_ms`, 5 paired rounds, all variants bit-identical:

| variant | loop align | fn-entry align | q6 median | ratio |
| --- | --- | --- | --- | --- |
| base | 16 | no | 4558 | 1.0000 |
| `foldProvenCondJumps` only | 16 | no | 4549 | 0.9980 |
| + fn entries to 16 | 16 | yes | 5000 | **1.0970** |
| **shipped: + loops to 32** | **32** | **no** | **4331** | **0.9502** |
| + fn entries 16, loops 32 | 32 | yes | 4350 | 0.9544 |
| loops 64, entries 16 | 64 | yes | 4475 | 0.9818 |
| loops 64 | 64 | no | 4484 | 0.9838 |

Confirming run of the shipped configuration, 12 paired rounds with two warm-up
rounds discarded and the order alternated (order bias is real: the first round
of an un-warmed batch read 4843 / 4986 / 5192 ms across three binaries):

```
base : median=4305.0  min=4227 max=4500
l32  : median=4178.5  min=4108 max=4265
ratio 0.9706, l32 faster in 12/12 rounds, 126 ms per step (-2.94%)
```

and 7 paired rounds against four other candidates, order rotated:

| variant | q6 median | ratio | faster in |
| --- | --- | --- | --- |
| base | 4427 | 1.0000 | — |
| **loops to 32 (shipped)** | **4218** | **0.9528** | **7/7** |
| loops 32 if the header has >= 6 insts, else 16 | 4252 | 0.9605 | 6/7 |
| loops 32 if >= 28 insts, else 16 | 4343 | 0.9810 | 5/7 |
| loops 32 if >= 12 insts, else 16 | 4957 | **1.1197** | 0/7 |
| fold only (loops 16) | 4549–4670 | 0.998–1.036 | — |

Two things to take from that table. Aligning *every* loop header to 32 beats
every size-conditional policy, and the size-conditional policies are not
monotonic — threshold 12 costs 12% while threshold 6 and 28 cost 4% and 2%.
Layout sensitivity of that magnitude means a conditional rule is a lottery
ticket, not a tuning knob; the shipped rule is the unconditional one.

### Cost: `bench/rust_compare`

`run_c.py` passes 11/11 against `expected.txt` with exit code 0. Its geomean
cannot be compared across invocations — the reference C binaries are recompiled
and drift, which is why the same shipped binary read `1.066` in one invocation
and `1.076` in the next, and the base compiler read `1.084` and `1.061`. The
number to trust is LIR ms per workload, measured interleaved in one process:

| workload | fold only | loops 32 | fold + loops 32 (shipped) |
| --- | --- | --- | --- |
| 01_matrix_mul | 1.0094 | 1.0141 | 1.0267 |
| 02_nbody | 0.9989 | 1.0149 | 1.0210 |
| 03_sieve | 1.0133 | 0.9943 | 1.0287 |
| 04_mandelbrot | 1.0093 | 0.9934 | 0.9806 |
| 05_collatz | 1.0177 | 1.0315 | 1.0291 |
| 06_fib_mod | 1.0009 | 0.9967 | 0.9894 |
| 07_prime_count | 1.0059 | 1.0142 | 1.0055 |
| 08_bitmix | 1.0025 | 1.0066 | 0.9972 |
| 09_tak | 0.9947 | 1.0105 | 1.0060 |
| 10_isqrt | 1.0022 | 1.0018 | 1.0063 |
| 11_kmeans | 0.9966 | 1.0728 | 1.0792 |
| **geomean** | **1.0046** | **1.0141** | **1.0151** |

So the shipped configuration costs about 1.5% on these eleven integer/FP
puzzles, most of it in `11_kmeans`, and buys 3–6.5% on the training step. A
second interleaved batch of the same comparison put the shipped build at
`1.0065` geomean with `kmeans` at `1.0269`, so the `kmeans` figure is itself
unstable by ~5% and the honest summary is "roughly 1% worse on
`bench/rust_compare`, clearly better on training". Outputs were byte-identical
for all eleven workloads in every variant, so this was a speed-only decision.
The size-conditional policies were also measured here (`1.0075` at threshold 6,
`0.9995` at threshold 12, `0.9954` at threshold 28): threshold 28 is the only
configuration that beats base on both suites, at `0.9810` on q6 versus the
shipped `0.9528`. It was not chosen because the task was to make the training
step faster, and because a rule that depends on a block's instruction count
moving across a threshold is exactly the kind of cliff that produced the 1.1197
row above.

### Methodology notes, all learned the hard way here

* `tools/disasm.py` decodes by linear sweep and drifts by a few bytes, which
  accumulates. An early reading of it claimed 34 of 35 FP loops in the training
  binary were misaligned. Matching 686 block addresses logged from the codegen
  itself against the binary found no such thing, and a raw `hexdump` of the
  bytes at the logged offsets showed correctly aligned loop heads sitting on
  instruction boundaries. **Verify alignment claims against raw bytes and the
  ELF program headers, never against a linear-sweep disassembly.** Runtime
  address here is `0x401000 + code_len` (`code_vaddr=0x400000`,
  `code_file_offset=0x1000`), so `address % 16 == code_len % 16`.
* Pad before logging or after, but know which: a debug print placed before the
  padding call reports an unaligned `code_len` and looks like a bug.
* Isolated microbenches disagree with the module they came from, in both
  directions, with identical code. Measure the workload the change is for.
* Discard warm-up rounds and rotate the order of paired runs.
* A binary being the same size does not mean a compiler flag had no effect, and
  a flag having no effect is worth knowing: compare `md5sum` of the outputs.
* Instruction count reductions do not imply end-to-end speedups. The fold that
  caused all of this removed 14 blocks from the hot function and made it slower
  until the layout was fixed.

### Reproduction

```
# 1. the deciding metric, paired, warm-up discarded, order alternated
./zig-out/bin/lir build -O2 ai/noema_v3_train_cli.lir --backend=native -o /tmp/t_new
/tmp/t_new /tmp/ck.npg3 20 8 | grep -E 'q6_compute_cost_ms|test_bpb_final|ece_final'
#    repeat >= 7 rounds alternating with a binary built by the pre-change compiler

# 2. the kernel-level diagnostic (no ratio on its own; see above)
./zig-out/bin/lir run ai/noema_v3/perf/loop_alignment.lir --backend=native

# 3. the gates
zig build test
python3 ai/run_tests.py            # historical run at this report's date: 222/222
python3 bench/rust_compare/run_c.py --rounds 1   # 11/11, exit 0
```

## Bellek probları (Bölüm 8: struct literal'i sızıntısı)

`ai/SCALABILITY_REPORT.md` §8'in kanıt zinciri. Hepsi `-O2` ile derlenir ve **ayrı bir
süreçte tek çocuk** olarak koşulur; tepe RSS `getrusage(RUSAGE_CHILDREN).ru_maxrss` ile
okunur (birikimli ölçüm yapan betikler kullanılmaz).

| dosya | ne ölçer | düzeltmeden önce | sonra |
|---|---|---|---|
| `struct_literal_leak.lir` | döngüde 3/7/17 alanlı struct literal'i + 2 kontrol | 11,5 / 75,8 / 204,3 B/tur | 0,38 / 0,60 / 0,56 B/tur |
| `struct_pass_leak.lir` | struct'ı fonksiyona geçiren şekil, 200.000 tur | 24,55 MB | 10,16 MB (`PS_ACC` aynı) |
| `mem_bisect.lir` | eğitim yolunun aşama aşama ikili araması (mod 1-15) | mod 2 @400: 274,46 MB | 10,13 MB |
| `probe_cond_free.lir` | **negatif kontrol**: koşullu bloktaki `@free` codegen'de düşüyor mu | düşmüyor (düz) | düz |
| `probe_tail_free.lir` | **negatif kontrol**: inline edilmeyen fonksiyonun kuyruk `@free`'i üretiliyor mu | üretiliyor (düz) | düz |
| `probe_nested_lifetimes.lir` | **negatif kontrol**: gerçek boyutlarla iç içe yaşam ömrü/fragmentasyon | düz | düz |
| `probe_five_mixed_allocs.lir` | **negatif kontrol**: `swiglu_backward`'ın 5 karışık boyutlu tahsisi | düz | düz |

`mem_bisect.lir` kullanımı:
`mb <mod> <tur> <satır> [shard_dir] [coarse_ckpt] [fine_ckpt] [use_fp32_ckpt]`.
Modlar: 1 ileri · 2 ileri+geri · 3 tam adım · 4 yalnız `apply_grads` · 5 `soa_load`+free ·
6 `nv3_trainer_run_soa` · 7 `top_fwd_bwd` geri · 9 `level_run` geri · 10
`two_level_fwd_bwd` · 11 `swiglu_backward` · 12 `linear_backward` · 13
`softmax_ce_fwd_bwd` · 14 `swiglu_forward` · 15 `linear_forward`. Mode 15 now
uses an output buffer sized to `out_dim`; older versions trapped on that probe.

İzolasyon modlarını (11-15) **en az 50.000-200.000 turla** koşun: 1.000 tur, 0,5 MB'lık
bir sızıntıyı 10 MB'lık tabanın içinde gizliyor ve bu oturumda tam olarak bu yanılttı.

## f64 codegen probes: `fp_backend_bench.lir` and `fp_xmm_cache.lir`

Both files pin the f64 SSE register cache in `src/bootstrap/kor/native.zig`
(`fp_xmm`, `xmm4..xmm15`), which replaced the emitter's original scheme of
holding every f64 as a bit pattern in a GPR vreg and moving it into `xmm0`/`xmm1`
for each arithmetic instruction — three `movq` per add.

They answer two different questions and neither substitutes for the other:

| file | question it answers | pass condition |
|---|---|---|
| `fp_backend_bench.lir` | how fast is native f64 codegen against gcc -O2? | `FPB_CHK=1524786305`, `FPB_RESULT=OK`; `FPB_MS` is the measured number |
| `fp_xmm_cache.lir` | is the cache *correct* on the paths where it is allowed to skip the GPR home? | `FPX_MISMATCH=0`, `FPX_RESULT=OK`, and the native/c/vm outputs byte-identical |

```
./zig-out/bin/lir build ai/noema_v3/perf/fp_backend_bench.lir -O2 -o /tmp/fpb_native
/tmp/fpb_native                       # FPB_MS, median of several rounds

./zig-out/bin/lir run ai/noema_v3/perf/fp_xmm_cache.lir --backend=native > /tmp/fpx_native.txt
grep FPX_MISMATCH /tmp/fpx_native.txt
```

The AI stack is LIR-only: these kernels are built and measured on `native`
only. (The `--backend=c`/`-vm` runs that used to sit here were a
cross-backend equivalence check on the codegen, not part of the framework's
measurement path.)

Measured on this host (Xeon, 2 cores, zig 0.13), medians of 7 paired rounds:

One source (`fp_backend_bench.lir`), one host, one compiler. The first three
native rows are the medians of 7 paired rounds from the sessions that landed
them; the last two are medians of 15 paired rounds under a tighter protocol -
each round, the minimum of 15 runs of each binary, both pinned to one core with
`taskset`, the round order alternating. The medians of those same rounds are
within 0.4% of the minima and give the same ordering:

| build | `FPB_MS` | vs C backend | step |
|---|---|---|---|
| native, f64 in GPR vregs (`LIR_NO_FP_XMM=1`) | 11.830 | 2.20x slower | - |
| native + f64 SSE register cache | 8.889 | 1.66x slower | 1.331x |
| native + fused compare-and-branch | 8.503 | 1.58x slower | 1.045x |
| native + pinned loop constants (`LIR_NO_FP_PIN=1`) | 8.382 | 1.60x slower | 0.998x |
| native + loop-carried phi webs (`LIR_NO_FP_WEB=1`) | **4.504** | **1.17x faster** | **1.857x** |
| C backend, gcc -O2 | 5.250 | 1.00x | - |

Cumulative **2.63x** over the GPR spelling, and 1.17x faster than the C
backend. `FPB_ACC` is `1524786305.042896` and `FPB_RESULT` is `OK` for every
row: all four steps altered instruction selection, not arithmetic. The five
native rows come from one compiler and differ only in environment variables -
`LIR_NO_FP_XMM`, `LIR_NO_FP_PIN`, `LIR_NO_FP_WEB` - and with all three set the
emitted binary is byte-identical to the pre-cache compiler's output, so every
neighbouring pair is a clean A/B. Minima rather than medians because a single
run of this file is 4.5-8.4 ms and the host has 2 cores.

Interleaving several binaries in one round is noisier than running two: a
dedicated 11-round A/B of the fusion step alone puts it at 8.547 -> 8.362 ms,
**1.022x**, faster in 10 of 11 rounds, where this table reads 1.045x. The two
rows measured under the tighter protocol are effects of 0.2% and 86%, and the
smaller of the two - the pins - is the one that needs a two-binary run to be
believed at all; it read 0.997x, 1.004x and 0.998x under three protocols and
never a win. Treat the table as the shape of the progress and the two-binary
runs as the size of any single small step.

### What `fp_xmm_cache.lir` covers, and why each scenario is there

Every scenario computes the same arithmetic twice — once as a straight chain of
f64 ops, which is what the cache serves, and once with each intermediate pushed
through a call or a heap slot, which makes it escape and keeps its GPR home
current. The two have to agree bit for bit, and the in-program `!=` comparison is
exact even though `printFloat` only shows ~6 decimals.

| scenario | boundary it sits on |
|---|---|
| S1 | private intermediates in a chain: the value the cache is allowed to keep out of its GPR home |
| S2 | sixteen live f64 values against twelve SSE registers: eviction has to write a private value back before dropping it |
| S3 | all six comparisons plus `x == x` / `x < x`, i.e. the operand swap that makes `<` and `<=` false on NaN |
| S4 | loop-carried accumulators, redefined on every iteration and therefore escaped |
| S5 | results read by ops the cache does not implement: integer cast, `@fabs`, `@sqrt`, unary minus |
| S6 | a value live across a call, where every xmm register is clobbered |
| S7 | values stored into a heap array and read back |
| S8 | one variable written on both paths of a branch and read after the join, i.e. a multi-definition vreg behind a phi copy |
| S9 | sixteen live values over twelve registers with two products reading homes a victim overwrote |
| S10 | a real NaN branched on by all eight comparisons, which is what the fused compare-and-branch changes |

### Two soundness bugs this probe caught during development

Both were invisible in `FPB_ACC`, which stayed bit-identical throughout, and both
showed up as S3 disagreeing with the C and VM backends by a few parts in 44.

1. **Writing a constant back on eviction.** `fpCacheWriteBack` restored any
   evicted value to its GPR home. A wide constant's home is materialised by its
   own definition or parked in the prologue and is correct on every path, but the
   SSE copy of it may have been loaded inside a conditional block. Evicting it
   then overwrote a home that was right with a register that was only right on
   one path, and the corruption outlived the loop: later reads of that literal
   picked up another literal's bits. Write-back is now restricted to the one kind
   of value that can have a stale home, an FP result the analysis proved private.
2. **Treating a cached value as resident in the next block.** The cache model
   walked the instruction stream in emission order, so a literal loaded inside
   `if x > y { ... }` looked resident to every block emitted afterwards. At
   runtime the branch is usually not taken and the register holds something else.
   The cache is now emptied at every block boundary, which costs nothing on the
   loops that matter (the chains and the repeated literals are all inside one
   block) and makes emission order equal execution order, the only setting in
   which the model is trustworthy.

The lesson for the next pass: `FPB_ACC` alone cannot validate this cache. Any
change to it has to run `fp_xmm_cache.lir` on all three backends, because a wrong
value that stays inside a rarely-taken branch leaves the benchmark accumulator
untouched.

### The third bug, which this probe did *not* catch

With both fixes above in place the probe agreed across native/c/vm and
`zig build test` was green, but `ai/run_tests.py` still reported 214 passing and
8 failing — and every failure was native-only, with the VM and C backends passing
the same sources. The symptom was a numeric gate flipping from 1 to 0
(`NV3_P6_KHG_GROUNDING_OK: 0`, `P9_HELDOUT_BPB_ECE=0`), not a crash.

**Cause: a cached value outliving its vreg.** `fpCacheAcquire` evicts
round-robin and eviction writes the victim back to its home slot, but the
allocator hands a dead vreg's home to a live one as soon as the owner dies (the
in-place aliases in the `abs` and `select` paths do exactly that). A value still
sitting in the cache after its last use could therefore be written back onto a
home that now belonged to somebody else. Long chains in the training kernels hit
it; the probe's chains did not, because their release order happens not to
collide.

**Fix:** drop an operand from the cache at its last use
(`vreg_last_use[v] == cur_inst_pos`) in both `fpEmitArith` and `fpEmitCompare`.
Freeing the register is the cheap half of this; the load-bearing half is that no
cached value outlives the vreg it belongs to. Removing those two drops reproduces
all three of the failures above byte for byte, which is how the fix was pinned.

**A guard added alongside and kept:** only a vreg with exactly one definition is
cacheable. A multi-definition vreg — what phi lowering and a loop-carried
variable leave behind — can be written by a copy, and the `.copy`/`.select`/phi/
prologue paths write the GPR home with a plain register move that the cache never
sees. Measured cost on `fp_backend_bench.lir`: **0.9996x**, with an identical
binary size, so the guard is free here and stays even though all 78 native tests
also pass without it.

**How it was isolated in minutes:** `LIR_NO_FP_XMM=1` compiles the same source
with the cache switched off, no rebuild needed. The two spellings of that
variable are the A/B. If they disagree, the cache is wrong; if they agree, the
probe or the test is wrong.

S8 and S9 were added afterwards to pin the two shapes involved. To be explicit
about what they are worth: **neither catches this bug** — the unfixed compiler
passes both, and `FPX_MISMATCH` stayed 0 even for bug 1 above, because the cached
and forced spellings were wrong in the same way. The detector was
`ai/run_tests.py`'s exact comparison against `.expected`. S8/S9 are regression
pins for the shapes, and the probe's real power is the cross-backend diff, not
the in-program comparison.

### Fused floating-point compare-and-branch

`ucomisd` leaves exactly the flags a branch needs, but the emitter used to
materialise a bool anyway and then test it:

```
ucomisd %xmm7,%xmm4        ucomisd %xmm7,%xmm4
seta    %al                jbe     0x401720
movzbq  %al,%r8
test    %r8,%r8
je      0x40172a
```

`compileFusedFcmpBranch` now emits the right-hand form when a comparison's only
use is the `cond_jump` that follows it, which is the same test the integer path
already used (`vreg_def_cnt == 1` and `vreg_last_use == pos + 1`). Both spellings
share `emitFusedBranchTail`, so the shrink-wrapped early return and the
fallthrough-preserving choice between `cc` and `cc ^ 1` cannot drift apart
between the integer and the floating-point paths.

Only `gt`, `ge`, `lt` and `le` are fusable. `ucomisdXmm` swaps the operands of
the two "less than" flavours, so all four end up as "above" (`ja`) or "above or
equal" (`jae`), and both are false when ucomisd reports unordered - the IEEE
behaviour the setcc spelling had. `eq` and `ne` are left alone on purpose: equal
means ZF set *and* parity clear, because the unordered case sets both, and one
jcc cannot say that.

Scenario S10 of `fp_xmm_cache.lir` and the `fused fp compare branches keep every
relation false on NaN` unit test pin the unordered behaviour against a real NaN
(`@sqrt` of a negative number, read out of a heap slot so no folder sees it): all
four ordered relations false, `q == q` false, `q != q` true, i.e. `FPX_S10=32.0`.

**The bug this shipped with once.** The register allocator was told to skip the
bool of any fusable comparison, using the integer path's condition, which also
admits `.select` as the consumer. The emitter only fuses `.cond_jump`, so an
`fcmp` feeding a `select` was left with no register *and* no home: the `setcc`
result was stored through `storeRegToVreg` into a slot the allocator had never
assigned. `FPX_S3` came out 1530.875 instead of 1528.3125 - and, as with the two
cache bugs, `FPX_MISMATCH` stayed 0 because the cached and forced spellings were
wrong in the same way. Only the cross-backend diff saw it. The allocator
condition now names the one consumer the emitter actually fuses.

**What the fusion is worth, and what it is not.** Eleven paired rounds with the
order alternated, same source and same host: 8.362 ms against 8.547 ms for the
emitter before it, 1.022x, with the fused build faster in 10 of the 11 rounds
and the two spreads barely overlapping (8.524-8.612 against 8.323-8.574). That is smaller than removing three of the loop's
twenty-six instructions suggests, and the disassembly says why: the instructions
that disappeared were never on the dependency chain. What is still there, per
iteration, is

```
movq   %r15,%xmm4          a loop-carried value coming back from its GPR home
movsd  -0x38(%rbp),%xmm5   a literal factor reloaded every iteration
mulsd  %xmm5,%xmm4
movq   %rsi,%xmm6          another literal
addsd  %xmm6,%xmm4
movq   %xmm4,%r10          written through to the home, because it is escaped
movq   %rdi,%xmm7          a third literal
ucomisd %xmm7,%xmm4
jbe    ...
movq   %r10,%xmm4          and read straight back again
```

Six GPR-to-xmm round trips and three literal reloads, all serialised through the
accumulator. gcc's inner loop is eleven instructions because it keeps the four
literal factors in xmm3..xmm6 outside the loop and both accumulators in xmm
across the back edge. So the remaining gap was not instruction count, it was that
this emitter had no floating-point register that survived a back edge: every
loop-carried f64 lived in a GPR home and paid two `movq` per use. That is what
the next section closes, and the loop above is what it turned into.

### Pinned loop constants and loop-carried phi webs

Two changes to the same loop, in this order, because the first one is what made
the second one measurable:

* **Pinned constants** (`analyzeFpPins`, `LIR_NO_FP_PIN=1`). A loop that reads
  the same literals on every iteration loads them once, at the end of each
  block that jumps into the loop, into SSE registers the cache then refuses to
  hand out. Removes the four `movsd`/`movq` per iteration from the bench's
  inner loop - and on its own is worth **nothing measurable**, because those
  loads were never on the dependency chain. * **Loop-carried phi webs**
  (`analyzeFpWebs`, `LIR_NO_FP_WEB=1`). The values a loop carries round its
  back edge are what the chain is made of, and they were round-tripping through
  their GPR homes: a store at every definition and a load at the next read, in
  every block of the loop.

A loop-carried variable does not arrive as one vreg. Phi lowering leaves a
*web* of them tied together by `copy` instructions - the header phi, one value
per conditional arm, and the latch copy that carries the result round - and the
web, not the vreg, is the thing that has to stay in a register. `analyzeFpWebs`
unions the f64 copies inside the loop interval, gives each web one reserved SSE
register, maps every member to it at the start of every block of the loop, and
loads it from the home of the one member that is defined outside the interval
at each entry into the loop.

What makes it safe is that the stores stay. Every definition inside the loop
writes the member's home as well as the register, so a home is current at every
point of the loop and anything the SSE path does not serve - a bailed-out
arithmetic op, a read by an op the cache does not implement, every path after
the loop exits - still finds the right number there. Nothing has to be proven
about the ways out of the loop, which is the part that makes loop residency
dangerous in the general case.

Then the stores that nothing reads are dropped, one member at a time:
`fpWebEntry` marks a member as needing its home only if something reads it
outside the interval, or reads it inside through the GPR path. A member that
only the web's own SSE instructions ever read is not stored at all. Every place
that can still fall back to the GPR spelling calls `fpWebRepair` on its sources
first, which writes the home the fallback is about to read, so dropping the
store costs speed on that path and never correctness. There are three:
`.fadd`..`.fdiv` when `fpEmitArith` declines, `.copy` when `fpWebCopy`
declines, and a `.fcmp_*` when `fpEmitCompare` declines. The last one is easy
to miss, because `emitUcomisdFromGprs` does not look like a floating-point
path, and it was missed: both of its call sites now repair, and that was found
by reading every caller of the function rather than by a failing test. The two
paths that were checked and need no repair are the deferred-pointer cold
region, which starts with `fpCacheDropAll`, and `emitPtrColdBody`, which uses
no xmm at all.

The bench's inner loop, `x = x * 1.0000001 + 0.25; if x > 1000.0 { x = x * 0.5
} s = s + x`, went from 24 instructions to 10 - and gcc -O2's version of the
same loop is 11:

```
mulsd  %xmm15,%xmm11      ; x *= 1.0000001     (pinned constant)
addsd  %xmm14,%xmm11      ; x += 0.25          (pinned constant)
ucomisd %xmm13,%xmm11     ; x > 1000.0         (pinned constant, fused branch)
jbe    1f
mulsd  %xmm12,%xmm11      ; x *= 0.5           (pinned constant)
1: add $0x1,%r14
addsd  %xmm11,%xmm10      ; s += x, in place in the web's own register
movq   %xmm10,%r13        ; the one store that survives: s is read after the loop
cmp    $0x40,%r14
jl     top
```

Both halves are per-function and per-loop, and both are off by default in the
sense that a single environment variable restores the previous binary
byte-for-byte:

```
LIR_NO_FP_PIN=1 LIR_NO_FP_WEB=1 ./zig-out/bin/lir build ... -o /tmp/off
cmp /tmp/off /tmp/pre_change_binary     # identical
LIR_NO_FP_WEB=1 ./zig-out/bin/lir build ... -o /tmp/pins_only   # identical to pins-only
```

Traps found while building this, all of which cost a round:

* A loop is not one block. The bench's inner loop is the interval `[2,5]` of an
  eight-block function, with the back edge `5 -> 2`; the `jl` to itself in the
  disassembly is the *latch's own* tail, and reading the loop shape off the
  disassembly finds a loop that does not exist in the IR. The analysis uses the
  same interval view of a loop the constant analysis already used: a back edge
  is a terminator whose target block index is not after its own. * The loads
  have to hang off the terminator, not off "the last instruction of the block".
  Integer compare-and-branch fusion consumes the preceding instruction together
  with `.cond_jump` and continues with `ii += 2`, so a block ending in `cmp;
  cond_jump` never reaches its last instruction through the ordinary path. The
  first version emitted no loads at all and the model still marked the pins
  resident, which reads as an accumulator of exactly `0.0` - a wrong answer,
  not a missing optimisation. * They also have to go *before* the fused
  compare, not before the jump: `cmp` and `jcc` only macro-fuse when they are
  adjacent, and four loads between them cost the preheader its fused branch on
  every outer iteration. * A pinned or web register must be exempt from
  `fpCacheAcquire` everywhere in the function, not only inside the loop. The
  loads are emitted in a predecessor, and the operands of that predecessor's
  own terminator are resolved after them, so an exemption scoped to the loop
  lets the branch claim a register the loads have just filled. * A live-range
  check, not a "the constant is parked for the whole function" check, is what
  makes a pin loadable in a predecessor: `vreg_start`/`vreg_end` have to cover
  the tail position of every block that jumps in. The bench's literals are
  ordinary allocations, not `vreg_keep_const_reg` ones, and the first version
  found no candidates at all and silently changed nothing. * Residency per vreg
  cannot work on this IR, which is why the unit is the web. `analyzeFpCache`
  only treats a value as floating point when it has exactly one definition, and
  a loop-carried accumulator is redefined on every iteration, so the pass that
  would have marked it eligible never saw one; the real structure is a set of
  vregs tied together by copies, and finding it needed a different analysis
  rather than a looser check. * Stores that nothing reads are not free. The
  first web implementation wrote every member's home on every definition -
  correct, and 5.082 ms instead of 4.504 ms, leaving 11% of the loop on the
  table - because the store is on the dependency chain through the register,
  unlike the constant loads the pins removed.

Measured, the same protocol as the table above (15 paired rounds, min of 15
runs each, one core):

| build | `FPB_MS` | inner loop | vs previous row |
|---|---|---|---|
| native, pins and webs off | 8.361 | 24 instructions, 4 constant loads, 6 shuttles | - |
| + pinned loop constants | 8.382 | 20 instructions, 6 shuttles | 0.998x |
| + loop-carried phi webs | **4.504** | **10 instructions, 1 store** | **1.857x** |
| C backend, gcc -O2 | 5.250 | 11 instructions | - |

The pins row is the interesting failure. Four loads per iteration disappeared,
the loop got 17% shorter, and nothing moved: a load whose result is not on the
dependency chain is free on an out-of-order core, and this loop is entirely
bound by the chain through its two accumulators. That is why the webs, which
remove the `movq` that chain is made of, are worth 1.857x while the pins on
their own were worth nothing at all (0.998x, a hair slower, and consistently
so). The pins stay in for two reasons: the webs want the literal factors in
registers too, because without them a web-resident `x` would still reload
`1.0000001` from its home on every iteration; and a loop with constants but no
carried values is the one shape where the pins are the whole story.

The same change on the other kernels in this directory, one run each, ratios of
the printed timings (web build over both switches off):

| file | key | ratio |
|---|---|---|
| `linear_bwd_shape.lir` | `SHAPE_MS_STRUCT` | 1.20x |
| `linear_bwd_shape.lir` | `SHAPE_MS_HOISTED` | 1.12x |
| `softmax_ce_fusion.lir` | `FUSE_MS_SEPARATE` | 1.07x |
| `softmax_ce_fusion.lir` | `FUSE_MS_FUSED` | 1.05x |
| `haib_parts.lir` | `PARTS_MS_STEP_FWD` | 1.04x |
| `loop_alignment.lir` | `ALIGN_MS_TWO_LEVEL` | 1.04x |
| `soa_deep_step.lir` | `SOA_STEP_MS` | 0.99x |

Those are single runs, so they are shape rather than size: every computed value
in every file in this directory is identical with the webs on and off, and the
one that reads 0.99x is inside the noise this host produces.

## Native training speed investigations (2026-12-04)

The full-corpus baseline in `training_runs/noema_v3_pretrain_20261204/`
trained 581,041 optimizer rows with 2,270 deep updates at chunk size 256,
taking 147.967 seconds. Timers indicated approximately 62.095 ms per step
for forward/backward versus 1.624 ms for the optimizer; speeding up only the
optimizer cannot halve the total time.

Two candidate changes were rejected and are not enabled:

* Replacing scalar `nv3_axpy` with `@vec_axpy`: four alternating 50/10 runs
  had median durations of 8052 ms before and 8012.5 ms after. Checkpoints were
  identical, but the difference is too small to establish a training speedup.
* Replacing the remaining power-of-two scaling loops in `nv3_exp` with binary
  decomposed factors: alternating 32,768-row, 256-row-chunk runs took 12.296
  and 12.810 s before versus 13.428 and 14.752 s after. The output checkpoint
  hashes matched, but the candidate was slower.

Changing chunk size is not an equivalent performance optimization: in a
32,768-row run, chunks of 64, 256, 1024 and 4096 performed 512, 128, 32 and
8 deep optimizer updates respectively, and produced different merged BPB
(4.570041, 5.121214, 5.679584 and 5.970842). These are not comparable training
workloads. No twofold end-to-end improvement has been demonstrated; the
later compiler-managed vectorization experiment is recorded below.

### Fused softmax scratch elimination

The fused forward/backward path now stores exponentials directly in `dlogits`,
as the separate backward path already does, removing one allocation per call.
The native fusion probe compared 165,121 values including zero and negative
weights and invalid targets, and found no mismatch. Its 1.97x ratio compares
the existing fused algorithm with separate forward and backward, not this
allocation change and not end-to-end training. Alternating 32,768-row native
training runs, chunk 256: baseline 12.656/12.502 s, candidate 12.052/12.684 s;
all produced merged BPB 5.121214 and checkpoint SHA256
`24e2a6894b2711444fd49e6e4c68d3c653d997cab39f720b9c802a8e66e64334`.
Two pairs are insufficient to claim a training speedup.

### Byte readout forward vector path (2026-12-04)

`nv3_linear_forward` uses the checked `@vec_axpy` path for 256 outputs; the
other dimensions retain the existing loop. This is an explicit SSE2 intrinsic,
not automatic AVX2/FMA vectorization. The regression probe
`linear_forward_vec_test.lir` compares the scalar reference and implementation
on native and VM, including empty/fallback dimensions and overlapping
weight/output buffers. It is part of CI.

Alternating full-corpus native uploads, one warm-start pass, identical corpus,
chunk size 256 and all other settings (wall-clock includes ingest and output):

| Order | Baseline (s) | Candidate (s) |
|---|---:|---:|
| baseline then candidate | 143.609 | 127.200 |
| candidate then baseline | 138.392 | 126.698 |

Median 141.001 s versus 126.949 s, **1.11x**, not 2x. Each run trained 581,041
rows with 2,270 deep optimizer steps, zero untrained deep rows, `ok=1`, merged
BPB 3.231196 and checkpoint SHA256
`abfc75979b56e3335cff455125eaccf89ef9e425f968e8a64c824efa91c46093`.
Logs: `training_runs/noema_native_speed_20261204/`. Two paired observations
are not sufficient to quantify variability across machines.

An experimental split readout backward pass using `@vec_axpy` was rejected:
two 32,768-row comparisons had baseline 11.034/11.089 s versus candidate
10.916/11.129 s, with identical checkpoints. The evidence does not establish
an improvement and the split would impose extra aliasing constraints.

### Runtime AVX2 dispatch for explicit `@vec_axpy`

The native host-mode builtin now detects AVX, OSXSAVE, XCR0 SSE/YMM state,
and AVX2 once at startup and dispatches its disjoint-buffer path to a 256-bit
loop when available. The portable `--cpu=baseline` path stays SSE2. This is
**not** general automatic loop vectorization, and the path deliberately uses
separate multiply and add, not FMA, to preserve the builtin's existing rounding.
Forward-overlap still uses the scalar loop; tail and span checks are retained.
The host/fallback, unaligned and overlap cases are tested at all optimization
levels; an additional test forces the runtime fallback flag off.

On this host 12 alternating pairs of the 256-element axpy microbenchmark gave
11.900 ms AVX2 versus 14.522 ms SSE2; the 4096-element benchmark gave 21.386
ms AVX2 versus 19.542 ms SSE2. One full-corpus pair (AVX2 first, SSE2 second)
took 129.133 s versus 125.612 s. Both trained 581,041 rows with 2,270 updates,
BPB 3.231196, and the same checkpoint SHA256
`abfc75979b56e3335cff455125eaccf89ef9e425f968e8a64c824efa91c46093`.
Logs are in `training_runs/noema_avx2_dispatch_20261204/`. This pair shows no
training speedup; use `--cpu=baseline` to select the SSE2 implementation.

### Native O2 automatic loop vectorization (2026-12-04)

The native x86-64 O2 pass now recognizes safe scalar f64 AXPY and dot loops.
It keeps trip counts below 32 (and counts above the proven signed-index range)
on the original scalar loop. Automatic AXPY uses multiply then add to preserve
per-element rounding. Automatic dot is lowered through an exact sequential
reduction helper rather than an FMA/tree reduction, so training artifacts stay
identical; dot is therefore not SIMD-accelerated in this exact mode. Tests cover
trip counts 0 through 40, including both sides of the vector threshold, and
unaligned and overlapping AXPY buffers.

A/B/A/B full-corpus native runs compared the same trainer build with the
automatic pass enabled and with only the pass invocation disabled. Each run
used the same 581,964-byte corpus, warm-start checkpoint, 256-row slices, and
2,270 deep optimizer steps; wall time includes ingest and output:

| Order | Auto disabled (s) | Auto enabled (s) |
|---|---:|---:|
| disabled then enabled | 164.424 | 163.004 |
| enabled then disabled | 162.649 | 164.409 |
| **Mean** | **164.417** | **162.827** |

The measured ratio is **1.010x**, not the 2x target. All four runs passed with
`ok=1`, `anti_verbatim_audit_ok=1`, and zero untrained deep rows. Auto and
non-auto `.npg3` SHA-256 both equal
`abfc75979b56e3335cff455125eaccf89ef9e425f968e8a64c824efa91c46093`; `.nv3g`
SHA-256 matches at
`672d33b95d254ca5de12a00ac612264d9f070b44a90a289196dacd90236a29b7`. The
pair logs, timings, and hashes are in
`training_runs/noema_auto_vectorization_20261204/auto_guard_pair*` and
`noauto_guard_pair*`.

### Large-row AXPY follow-up (2026-12-05)

The 256-output linear-forward path now keeps its AXPY source loop scalar and
routes widths `>= 32` through `nv3_axpy`, which the native O2 pass vectorizes;
short rows stay on the unrolled scalar path. Linear-backward similarly exposes
the independent weight-gradient AXPY only when the gradient span is disjoint
from both operands; potentially aliasing calls retain the original interleaved
scalar loop. `linear_forward_vec_test.lir` and
`linear_backward_vec_test.lir` compare exact outputs, including overlap cases.

A fresh A/B/A/B full-corpus run used the same 581,964-byte input from the
historical large-corpus artifact (removed with the pre-v3 training directory),
promoted warm-start, full mode, 256-row chunks, and 2,270 deep optimizer steps.
Timings include ingest and output. Current corpus generation uses the retained
NOEMA v3 sources documented under `ai/noema_v3/data/` and `ai/noema_v3/`.

| Order | Auto disabled (s) | Auto enabled (s) |
|---|---:|---:|
| A then B | 141.413 | 109.205 |
| A then B (repeat) | 144.299 | 104.980 |
| **Mean** | **142.856** | **107.093** |

The measured ratio is **1.334x**. Every run reported `ok=1`,
`anti_verbatim_audit_ok=1`, `warm_start_ok=1`, 2,270 optimizer steps, zero
untrained rows, and no deadline stop. All four `.npg3` files have SHA-256
`abfc75979b56e3335cff455125eaccf89ef9e425f968e8a64c824efa91c46093`; all four
`.nv3g` files have SHA-256
`672d33b95d254ca5de12a00ac612264d9f070b44a90a289196dacd90236a29b7`. Full
logs, wall times, and per-run hashes are in
`training_runs/noema_auto_vectorization_20261205_splitforward/`. This improves
the result materially over 1.010x, but the **2x acceptance criterion remains
unmet**.

### Small-width linear-backward split (2026-12-04)

The disjoint weight-gradient path in `nv3_linear_backward` previously started at
`out_dim >= 32`, leaving the upload trainer's repeated 8-, 12-, and 20-wide
HAIB/SwiGLU projections on the interleaved loop. Lowering the gate to 8 keeps
the original path for narrower rows and for any `dw` range that aliases `w` or
`dy`. `ai/tests/noema_v3_17_linear_backward_small.lir` pins exact equality for
production widths, a tail, the scalar fallback, and overlap cases.

On the same full-corpus upload workload (581,041 deep rows, 2,270 updates,
256-row chunks), native full-pipeline A/B/A/B wall means fell from **73.217 s**
to **68.259 s**: **6.77% less wall time**, with 7.26% more deep rows per second.
All runs reported full success and produced identical `.npg3` and `.nv3g`
hashes. Detailed configs/logs and the bottleneck phase map are in
`training_runs/noema_training_bottlenecks_20261204/README.md`.

A reusable SwiGLU scratch workspace and explicit `@vec_axpy` for short rows
were both measured and rejected; neither improved an equivalent workload. The
phase profile points to the top decoder backward and HAIB sequence backward as
the remaining compute-heavy regions; text/graph/stream ingest and output are
small on this corpus. The profile numbers are diagnostic, not directly
comparable to the uninstrumented A/B wall times because timing instrumentation
changes native code layout.

### Row-parallel softmax probe (2026-12-06)

`softmax_parallel_probe.lir` compares the fused 256-row × 256-vocabulary
softmax/CE kernel with a two-worker implementation. Each worker owns a disjoint
row range and writes per-row losses; the caller folds those losses serially in
the original order, keeping the reduction deterministic. `PARALLEL_SOFTMAX_MISMATCH`
checks every `dlogits` cell and total loss before timing.

Across two standalone invocations (12 paired rounds total, 20 calls per
variant), the serial fused kernel averaged 40.519 ms and two OS workers 43.950 ms
(**8.47% slower**). Paired timings varied; only one of the 12 pairs favored
parallelism. This host has two cores, and worker startup plus memory traffic
outweighed row-level parallelism. Per-pair numbers are in
`training_runs/noema_training_bottlenecks_20261204/parallel_softmax/summary.md`.
The probe is diagnostic only, with no production changes or full-corpus run.

### Further no-retain candidates (2026-12-06)

Three additional exact-output candidates were checked in matched 8,192-row,
256-row-chunk native trainer smokes: direct accumulation of SwiGLU parameter
grads (3.184 s baseline vs 3.276 s candidate, +2.90%), vectorized softmax
normalization via scaled AXPY (3.107 s vs 3.303 s, +6.30%), and caching each
HAIB step's already-computed `v_old` for backward (2.957 s vs 3.147 s, +6.44%).
Finite-difference / HAIB regression tests passed and artifact hashes matched,
but none improved wall time, so all source edits were reverted. Per-run details
and logs are in `training_runs/noema_training_bottlenecks_20261204/followup_experiments.md`.

### HAIB forward write-row reuse probe (2026-12-04)

The profiled `nv3_haib_write_raw` computes `gamma * m_in[i,j]` once for the
`v_old` reduction and again for the output. A candidate stored the scaled value
in `m_out` during the reduction, then applied the `delta * k` update in a second
pass. Each value retained the same multiplication/addition order, and
`haib_parts` reported exact checksums. Ten paired rounds improved the isolated
`WRITE_RAW` best-of-five median by 8.79% (34.701 → 31.650 ms) and `STEP_FWD` by
3.68% (47.488 → 45.740 ms).

That did **not** improve the workload that matters: four full-corpus native
runs per build had median times of 90.459 s baseline vs 92.193 s candidate
(candidate +1.92%), while all 581,041 rows / 2,270 optimizer updates and
`.npg3`/`.nv3g` hashes matched. The candidate was reverted; the isolated loop result is not treated as
an end-to-end training win. Two other local HAIB changes—eliding recurrent
scratch clearing and fusing the two `k[j]` reductions—were also slower in the
step microbench. Details and full-run artifacts are in
`training_runs/noema_training_bottlenecks_20261204/followup_experiments.md`.

### Reuse HAIB forward intermediates during training backward (2026-12-04)

Each training-mode level forward now optionally retains its `k_raw`, normalized
`k`, `v`, `q`, and quantized recurrent-state history. The descending backward
reuses these intermediates instead of projecting and replaying the recurrent
forward a second time. The backward's gradient operations remain unchanged, and
the produced model/graph artifacts stayed byte-identical. A flattened cache-size
guard caps all per-level state and projection arrays at 16 MiB; larger shapes
use the old checkpoint/recompute path, and evaluation allocates no cache.

Six balanced full-corpus native runs per build (581,041 rows, 2,270 updates,
256-row chunks) measured mean/median wall times of 90.066/89.691 s baseline and
88.650/87.618 s with reuse: **1.57% faster by mean, 2.31% by median**. The
candidate set includes a 94.592 s outlier; all runs are included in the
statistics and completed without untrained rows or deadline stops. All six
`.npg3` and `.nv3g` artifact hashes matched across builds. `noema_v3_02_seg_ckpt_haib`
and `noema_v3_04_ek_hnb_causality` passed on native, VM, and C, and the complete
AI suite passed 234/234. Full logs/configs and run hashes are under
`training_runs/noema_training_bottlenecks_20261204/forward_state_reuse/`.

### Opt-in native fast-math A/B (full corpus)

Added `--fast-math` for native x86-64 Linux `-O2 --cpu=host`. It preserves the
model and objective, but permits FMA on the guarded AVX2 AXPY path and a
reassociated AVX2/FMA dot reduction for loops proven safe by the existing
vectorizer. AVX-512 AXPY continues to use separate multiply/add. The default
remains exact-order; portable backends/CPU mode reject the option. Tests check
FMA instruction selection, runtime feature fallback, and bounded numeric drift.

Five interleaved full runs per mode used 581,041 rows, 2,270 updates, and
256-row chunks. Exact wall times had a 93.833 s mean / 94.916 s median; fast-math
had a 91.824 s mean / 90.766 s median. The median adjacent-pair ratio was only
1.005x (geometric mean 1.022x); one pair was 2.30% slower with fast-math and
run-to-run times spanned 87.346–100.685 s. This is, at most, a small/noisy
change, not a robust speedup and nowhere near the ≥11× goal.

Training telemetry changed slightly: `deep_bpb_last` 3.483803 → 3.498940
(+0.435%), while `deep_bpb_merged` 3.231196 → 3.230035 (-0.036%). The `.npg3`
hashes differ; `.nv3g` hashes match. These are training metrics, not an
independent held-out evaluation. Full configurations, logs, timings, hashes,
and the exact/fast-math limitation notes are in
`training_runs/noema_precision_11x_20261207/`.

#### Six-pair recheck and AVX-512 follow-up

A six-pair exact-vs-fast-math rerun on the 581,964-byte upload corpus measured
75.352 s exact and 74.197 s fast-math means (1.53% lower mean wall time;
paired geometric ratio 1.016x, fast-math faster in 5/6 pairs). This is a small,
variable gain rather than a robust step-change. It retains the numeric tradeoff:
`deep_bpb_last` moved 3.483803 → 3.498940, `deep_bpb_merged` moved 3.231196 →
3.230035, and the `.npg3` hashes differ. Those are in-training proxies, not a
held-out evaluation. Details are in
`training_runs/noema_1mbs_20261204/fastmath_recheck_full/summary.md`.

A scratch-only AVX-512F/FMA extension for fast dot and AXPY passed compiler and
AI tests but lost the six-pair full-corpus comparison: 80.045 s candidate mean
vs 78.544 s for current AVX2 fast-math, slower in 4/6 pairs, with slightly
worse reported BPB proxies. It was not ported; see
`training_runs/noema_1mbs_20261204/avx512_fastmath_full/summary.md`.

A scratch-only exact-order token-contiguous SoA dX kernel was also tested to
vectorize independent rows while preserving each row's four-accumulator
reduction order. It passed the AI suite and artifact equality checks, but the
8,192-row smoke regressed 12.1%; a head-only version still regressed 5.8%. It
was not ported. Details: `training_runs/noema_1mbs_20261204/soa_dx_smoke/summary.md`.

The f32 smoke path is not a compact-storage candidate: current `*f32` pointer
indexing still uses 8-byte strides and generic 8-byte dereferences, and the
pointer-based probe differed between native and VM. No packed-f32 training
speedup is claimed; that would require a separate correctness/lowering change
and matched quality/performance evaluation.

### Batched backward accumulation for decoder and HAIB projections (2026-12-04)

The upload trainer now uses `nv3_linear_backward_batch` for independent rows in
the 256-way byte decoder head and the per-level HAIB k/v/q projection
backward. Each parameter's gradient still receives row updates in canonical
sequence order; the row-local dX reductions are unchanged. In the HAIB case,
three short per-token dX AXPYs become three contiguous sequence-wide AXPYs.
`noema_v3_18_linear_backward_batch.lir` checks exact equality with the
row-wise kernel, including the 256-wide path, scalar tails, and repeated
accumulation.

Three alternating full-corpus A/B runs per build (same native `--cpu=host
-O2`, 256-row chunks, all 581,041 rows and 2,270 updates) measured mean wall
time of 86.738 s before vs 73.533 s after, a **15.22% wall reduction** /
**17.96% throughput increase**. All six runs reported `ok=1`, zero untrained
rows, no nonfinite-step drops or deadline stop, and identical `.npg3` /
`.nv3g` hashes; `deep_bpb_merged` remained 3.231196. The updated end-to-end
rate is 7,914 raw corpus B/s (0.007914 decimal MB/s), still well below the
1 MB/s target. Detailed metric, runs, hashes, and constraints:
`training_runs/noema_1mbs_20261204/assessment.md`.

### Additional exact fast-path experiments (latest continuation)

Six more isolated candidates were evaluated: bulk-wide bias copies / zero-bias
forward / null-bias and AXPY bias-gradient paths; a fused K/V/Q projection
forward; narrow-only direct dW writes; HAIB backward zero-fill removal;
four-lane scalar AXPY for short rows; and an explicit noalias AXPY builtin with
runtime span checks retained. The bundled fast-path candidate passed
240/240 AI scenarios and matched full-corpus artifacts, but its matched
three-run full-pipeline mean was **2.99% slower** (72.953 s baseline, 75.134 s
candidate). The other five candidates lost bounded-smoke comparisons by
3.54–23.10%. A single-change ablation of the bundled copy/zero-bias/null-bias/
bias-AXPY edits found no smoke winner (the best was still 0.61% slower, within
noise). None was promoted; the full details and exact source diffs are in
`training_runs/noema_1mbs_20261204/additional_fastpaths/summary.md`.

The accepted exact-equivalent result remains 73.533 s / 0.007914 decimal MB/s;
the 33× and 1 MB/s goals remain unmet. No training work or quality checks were
removed to obtain a faster headline.

### Trainer-only fast-math enablement (2026-12-04)

After an explicit request to enable any measured speedup, even a small one, a
fresh three-pair full-corpus recheck on the current checkout measured exact
mean/median wall time of 74.254/72.494 s and fast-math mean/median of
72.181/72.046 s. Fast-math was faster in all three pairs, with 2.79% lower mean
wall time and a 1.0280x paired geometric speed ratio. This is still a modest,
noisy gain (the first exact run was an outlier), not a guaranteed per-run win.

Fast-math changes arithmetic identity: `.npg3` hashes differ and
`deep_bpb_last` was 0.435% higher/worse, while `deep_bpb_merged` was 0.036%
lower/better; `.nv3g` hashes matched. These are in-training proxies, not a
held-out quality evaluation. The strict bit-equality `noema_v3_17` microtest
therefore fails in fast-math mode (20 mismatches), while finite-difference,
HAIB/causality, and batched-backward checks pass. The standard exact-mode AI
suite passed 237/237 scenarios across native, VM, and C.

In response to the user's enablement criterion, only the NOEMA upload trainer's
native x86-64 Linux fallback compile and documented prebuilt build command now
use `-O2 --backend=native --cpu=host --fast-math`. Generic LIR compilation,
inference binaries, and non-x86/Linux paths keep their ordinary arithmetic.
Prebuilt trainer binaries are used as-is and need rebuilding to pick up the
flag. Full commands, per-run timing/config/log/hash artifacts, output hashes,
and numeric caveats: `training_runs/noema_1mbs_20261204/fastmath_enable_current/summary.md`.
