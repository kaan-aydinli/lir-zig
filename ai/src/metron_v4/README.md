# METRON-v4

A byte-level model whose segmentation, memory and loss are all derived from one
quantity: the surprise of each byte under a frozen prior model. The stack is
built as separate `.lir` modules so every boundary is a plain array of numbers,
which is what makes the bit-exactness tests possible.

| file | layer | what it owns |
|---|---|---|
| `metron_v4_math.lir` | 0 | Q16.16 helpers, `-log2`, `2^-x`, fixed-order `exp` |
| `metron_v4_layer0.lir` | 0 | priors, surprise plane, patch/macro/deep boundaries, the streaming engine |
| `metron_v4_layer12.lir` | 1–2 | exclusive patch plan, `alpha`, canonical reduction, striped permutation, patch-vector encoder |
| `metron_v4_backbone.lir` | 3 | quantisation, FWHT linear, RMSNorm, SwiGLU, RoPE, gated delta recurrence, landmark MQA |
| `metron_v4_decoder.lir` | 4 | the next-byte head and its Medusa branch |
| `metron_v4_objective.lir` | 5 | the loss terms and their gradients |

`miscompile_repro.lir` is not part of the model: it is a standing regression
guard for the native `-O2` store-through-cast-pointer bug found while building
this stack.

## Invariants the tests enforce

1. **Strict causality.** Flipping byte `j` may not change anything the model
   computed for `t < j`, including the id of any patch that lies entirely before
   `j`. Checked on the tensors, not on the loss.
2. **Train and infer are separate phases.** `mt0_run(..., learn)` freezes the
   priors when `learn == 0`, and an inference pass leaves them bit-identical.
   Training on a different segment then measuring is what makes the causality
   test meaningful at all: train on the measured stream and every position
   depends on every other through the weights.
3. **Streaming equals batch.** `mt0_run_from` takes a `Mt0Carry`, so a stream can
   be cut at any window boundary and the pieces reproduce the whole. Without the
   carry, a pack trainer and a batched trainer are different computations.
4. **The patch plan is an exclusive partition.** Ids are non-decreasing, step by
   exactly one, never empty, and `alpha` sums to 1 over exactly the bytes that
   carry each id.
5. **The horizon scan is exact.** A Blelloch exclusive scan and a left-to-right
   fold of the same window sums agree to the bit; `scan_mode` selects between
   them and must not change a single output.
6. **Every kernel is deterministic and workspace-pure.** Same inputs, fresh
   allocations in a different order, same bits.

## Notes

- Structs are local to a module. LIR rejects an imported struct type in an
  importer's signature, so a driver allocates and owns its buffers instead of
  handing them back from a helper.
- `patch_id[t]` is the id the byte carries while its patch is still open, i.e.
  the *exclusive* prefix sum of the closing flags. The last byte of a patch
  closes it; a stream may end with an open tail, which never enters `z`.
- The horizon is a group of 16 windows, not a prefix of the whole stream, so a
  run allocates the same window state regardless of stream length.

## Test map

Every check below runs on all three backends (`native`, `vm`, `c`) and compares
byte-identical stdout, so a kernel that drifts between backends fails on its
first run:

| test | what it pins down |
|---|---|
| `metron_v4_01` | L0 priors learn: `bpb 5.1160` vs a cold `5.2734` start |
| `metron_v4_03` | the horizon scan, window carry and streaming split: all mismatch counters `0` |
| `metron_v4_04` | patch/macro/deep segmentation on a real corpus (`patches=1037`) |
| `metron_v4_05` | train/infer separation: every prior delta `0.000000000000` |
| `metron_v4_06` | canonical reduction over the strip permutation (`reduce_channel3`) |
| `metron_v4_07` | `E4M3` round-trip error bounds |
| `metron_v4_08` | decoder parameter count and the Medusa low-rank branch |
| `metron_v4_09` | `alpha_GN` scaling: the MJEPA gradient stays at `0.150` of the CE one |
| `metron_v4_10` | the absolute MoD threshold and the `W_kv_bridge` gradient vs a redot and a central difference |
| `metron_v4_11` | one end-to-end training step through all of L0–L5 (`bpb 134.34 -> 126.15`) |
| `metron_v4_12` | hybrid FP8 gradient stability at `lr 1e-4`: cos-sim `0.9989` vs FP32 |
| `metron_v4_13` | Turkish UTF-8 + source code + a raw binary block in one stream: no split sequence, no unbounded value, no leak |
| `metron_v4_14` | throughput and peak memory of the front |
| `66_pow2_chain_fold` | not the model: the `(x * 2^k) * 2^j` constant-fold regression |

## Measured profile

The numbers below are from `metron_v4_14` on the development host (2 cores,
no GPU, `-O2`, native backend). They are reported by the test but filtered out
of its `.expected` file, because machine speed is not an invariant.

| metric | value |
|---|---|
| layer 0 (prior lookup + segmentation) | ~110 ms for 64 KiB → ~0.6 MB/s |
| L1/L2 (embed + patch vectors) | ~0.56 s for 64 KiB → ~0.12 MB/s |
| front total | ~0.67 s for 64 KiB → ~0.1 MB/s |
| patches / second | ~25 000 |
| static priors (L0 + L1/L2 tables) | 286 720 B |
| stream buffers (one 64 KiB stream) | 35 311 616 B |
| peak tracked | 186 966 744 B |
| tracked bytes per input byte | 2 852.9 |
| live after free | 0 |

That is a **front-end** profile: the tensors are the full L1/L2 patch-vector
matrices for every patch in the stream, which is why the tracked footprint is
~2 850× the input at this size.

## Pretraining throughput

`ai/bench/metron_v4_pretrain_throughput.lir` measures a whole optimisation step
end to end — T=2048 tokens, 8 steps with the first one warmed up, 2.86 M
parameters — and reports the phase split. On the development host (Xeon
2.6 GHz, 2 cores, no GPU, no BLAS):

| metric | value |
|---|---:|
| `ms_per_step` | 12 956 (12 956–13 243 across runs) |
| `mb_per_min` | 0.0056 |
| `bpb_last` | 127.278219 |

The model is compiled and measured on the native backend only: the AI stack is
LIR-only, so there is no second implementation of the same program to time
against. `bpb_last` is the invariant a change must preserve; the earlier
rows that carried a `c` column were a cross-backend check of the codegen, not
part of this benchmark.

The step used to be 80% decoder forward; it is now decoder forward 62%,
attention backward 8%, body backward 12%, cross-entropy head 6%, so the phase
profile is flat instead of one pathological block.

Two compiler changes moved it there, neither of them a model change (the
`c` figures below are performance history from when the same program was also
compiled through the C backend as a codegen check; the framework itself builds
native only):

* **Span coalescing.** A loop written for independent accumulator chains
  touches `w[o .. o+3]` in one iteration. In C that is free; in LIR each `*p`
  carried its own verifier, so four columns cost four probes and four address
  computations - which is why four columns measured *slower* than two, while
  the same code in C gained 3.2x. The pass flattens each access address to a
  linear form over vregs and, for a run of adjacent accesses, keeps only the
  first and last checked: the chunk verifier accepts an address only when its
  8 bytes are inside one live chunk, so the two extremes prove the low and
  high edge and everything between them is covered. Four columns: 31 115 ->
  21 039 ms/step.
* **Bounds hoisting that can see plain loads.** The hoisting analysis had
  only ever recognised the `read_u64`-style builtins as accesses, so every
  numeric loop - which reads its weights with `*p` - was refused at the body
  allowlist: `loops_considered=384 loops_hoisted=0`. Teaching it to see
  `deref_load`/`deref_store` as access sites, and to split the folded address
  form (`a + (idx << 3)`) into a base pointer and an affine offset, moved the
  same bench to 19 650 ms with 61 loops proven and 101 accesses unchecked.

The honest caveat: the first of those two was worth more to the C backend than
to the native one, and the second does nothing for C at all. What is left is
per-access guard work in the hot loop, and it is measured: a build with every
`emitPtrTrapN` compiled out runs the same bench in **8 406–8 641 ms/step**
instead of ~19 500, so the probes are ~57 % of the step. The probes that remain
are 1 400 checked accesses in the IR and 1 526 probe sites in the emitted code,
against 831 accesses that hoisting and coalescing already elided. Closing that
needs vector code (SSE2/AVX2) in the native codegen rather than more scalar
scheduling. Six attempts to cheapen or remove the probes were measured this
round and all were neutral or unsound; they are listed under "Measured dead
ends" below so nobody re-runs them.

What moved it 1.35x before the compiler work above: independent accumulator chains. A dot
product with one accumulator retires one f64 add per ~4 cycles, and every hot
loop in the decoder was written that way. Measured in plain C on the same shape
(256x128, noinline): one accumulator 114.9 ns per 128-term dot, two 94.8, four
36.0, eight 23.2. The same dot in f32 with four accumulators measured 101.2 ns -
slower than f64 with one - so the float width was never the lever. Four columns
was tried in the `a1 -> h1` contraction at that point and was *slower* in LIR
(each extra column stream added four per-access address guards); with span
coalescing it became the faster choice and is what the decoder runs now.

What moved it 3x earlier: bounds checks lower as a first-class `check_ptr` instruction
instead of `cond_jump ? body : trap` blocks. One block per array access forced
every live value across an edge, and plain C with the verifier calls re-inserted
into a build that had none went from 3.4 ms to 29.5 ms per step for that reason
alone. The verifier itself is now a few straight-line compares; a bigger body
there cost 26 ms per step, not because the compares are expensive but because
GCC stopped keeping the loop accumulators in registers.

## Struct-field base pointers: the 1.49x that had nothing to do with arithmetic

The decoder forward was the heaviest phase (12 251 µs/step, 63 % of the step)
and every millisecond of it looked like GEMM arithmetic. It was not, or not
only. `mt4_forward` reaches its tensors as `w.cat[i]`, `w.conv[...]`,
`w.a1[...]` through a **by-value struct parameter**, and the backend reloads
that struct field out of the parameter's stack home on every iteration of the
loop that uses it.

Measured on the identical gate GEMM (`/tmp/gemm/g3.lir`, same 134 MFLOP):

| how the row is reached | ms |
|---|---:|
| plain `*f64` parameter | **143** |
| `mut w: Wk` by value, `w.wg[...]` | **260** |
| struct field, hoisted into a `let` first (271×256 probe) | **201** (from 481) |

So the fix is a source-level one, one line per tensor, no semantic change:

```lir
fn mt4_forward(p: Mt4Params, hprev: *f64, raw: *i64, mut w: Mt4Work) {
    let cat = w.cat
    let ein = w.ein
    let convo = w.conv
    ...
    // all hot loops below use the locals
```

| metric | before | after |
|---|---:|---:|
| `phase_l4_fwd_us` | 12 251 206 | **5 127 463–5 286 808** (2.39x) |
| `ms_per_step` | 19 341 256 | **12 955 665–13 243 194** (1.49x) |
| `bpb_last` | 127.278219 | 127.278219 |

Attempted and rejected in the same round: the same hoisting in
`mt4_backward_attn` / `mt4_backward_body` moved those phases by less than run
noise (2 524 → 2 709–2 800, 3 317 → 3 512–3 662 µs), so it is not in the tree.
Their inner loops already go through locals.

What is left, and what it is worth, is written up with a measured cost model in
`ai/docs/METRON-V4-GEMM-DESIGN.md`: the projection GEMMs are still scalar f64
at 1.2 GFLOP/s, and the 4×16 AVX2+FMA kernel measured 20 ms against 208 ms for
the same 268 MFLOP (10.4x on that block, 2.55x on the step if the backward
passes get it too).

## Measured dead ends (native guard work)

Each of these was compiled, run on `ai/bench/metron_v4_pretrain_throughput.lir`
three times, and compared against the 19 434–19 719 ms/step baseline of that
round (the current, lower baseline is 12 956: see "Struct-field base pointers"
below).
Every one was reverted: none is in the tree.

| attempt | result | why |
|---|---|---|
| Drop one of the two hot compares | **15 925–16 011 ms** vs 19 290–19 530 interleaved — **18 %** | **Unsound, and proven so.** The compare is not a redundant bound: `p <= hi` does not imply `p >= lo`, and the cold body does not catch the gap because it asks a different question — "are these 8 bytes inside *some* live chunk" — so it accepts an address that walked into the neighbouring chunk. A 64-byte allocation read at a runtime `p + 64 + 16` printed a value under this build and traps (`SIGILL`) under the clean one. Reverted; the reasoning and the 18 % are recorded at `kor/native.zig:emitPtrTrapN` so it is not re-discovered as a win. |
| Keep dedup anchors across a checked store | 19 546–19 704 ms | Neutral. The `load; store` pairs in the kernels are already one check (dedup folds the store into the load's anchor); the store was clearing a window that a following store re-opened anyway. |
| Add `deref_load`/`deref_store` to the dedup pass | neutral, 0 elisions in `mt4_backward_attn` | The pass never sees a repeated plain address in one block — the address vreg is recomputed per statement. |
| Store-to-load forwarding (`x[i] = x[i] + v`) | neutral | The dominant shape is `load; store`, not `store; load`, so there is nothing to forward. |
| Let a body keep an already-`unchecked` store | 61 loops proven either way | 126 candidate loops have one, but they die immediately afterwards on two varying terms (`a[f * D + d]`). |
| Treat `field_access` on a struct parameter as a permitted body op | 19 568–19 825 ms | Neutral. It admits more loops, but the loops it admits were already dying on the induction-variable test. |

What the same runs *did* establish: the probe cost is 57 % of the step
(8 406 ms with every probe compiled out), and the cold path is never entered
— an instrumented build counted 30.7 G guards with `cold=0, slow=0`. The
guards are pure straight-line compare work, so the remaining lever is not a
cheaper check but fewer memory operations to check: vector code.

Performance history worth keeping: `mt_pow2_int` used to scale `mt4_exp`
linearly in the activation magnitude, which cost 760 µs for a 272-way exp on
large activations; it now builds the exponent field directly and takes 23.5 µs,
bit-identical on `k ∈ [-1074, 1023]`.
