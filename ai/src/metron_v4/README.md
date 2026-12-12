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

| metric | native | c |
|---|---|---|
| `ms_per_step` | 19 650 | 34 200 |
| `mb_per_min` | 0.0056 | 0.0032 |
| `bpb_last` | 127.278219 | 127.278219 |

The step used to be 80% decoder forward; it is now decoder forward 62%,
attention backward 8%, body backward 12%, cross-entropy head 6%, so the phase
profile is flat instead of one pathological block.

The native backend is now the faster one, and by a wide margin: 19 650 ms
against 34 200 ms for the same program compiled through the C backend at the
same `-O2` IR level. Two compiler changes did that, neither of them a model
change:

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

The honest caveat: the first of those two is worth more to the C backend than
to the native one, and the second does nothing for C at all - the C backend is
now the slow path and stays scalar. A hand-written C kernel of the `a1 -> h1`
shape at `-O2 -march=native` still beats both (143 ms vs 202 ms for LIR native
on a 40-pass microbench, 51 ms at `-O3`), so the remaining gap to compiler-tuned
C is per-access guard work in the hot loop. Closing *that* needs real vector
code (SSE2/AVX2) in the C backend, not more scalar scheduling.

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

Performance history worth keeping: `mt_pow2_int` used to scale `mt4_exp`
linearly in the activation magnitude, which cost 760 µs for a 272-way exp on
large activations; it now builds the exponent field directly and takes 23.5 µs,
bit-identical on `k ∈ [-1074, 1023]`.
