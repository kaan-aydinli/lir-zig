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
