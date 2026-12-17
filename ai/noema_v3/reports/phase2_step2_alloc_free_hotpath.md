# Phase 2, Step 2 — Zero-allocation bit reinterpretation and decoder hot-loop fixes

> Archived historical benchmark for a removed pre-v3 model. Its training source
> and benchmark fixture were removed during the NOEMA-v3-only cleanup; the
> compiler observations remain historical and cannot be reproduced from this
> checkout.

Measured on `arena/8951dad5-lir-zig`, on top of Step 1.2 (`d9f8876`).
All bench figures are the native `-O2` binary of
the former METRON-v4 pretrain barometer (source removed during the v3-only
cleanup), three runs each, back-to-back in the same session on the same host.

---

## 1. The root finding: `@f64_to_bits` / `@f64_from_bits` are copies

The two new builtins were first lowered on the native backend as a `movq`
between register files (`66 0F 7E` / `66 0F 6E`), matching the existing `itof`
arm. That is wrong for this backend, and the first correctness probe said so:

```
one=4
neg2=4611686018427387904
half=0
zero=0
back_one=0.0
back_neg=-2.0
```

`@f64_to_bits(1.0)` returned `4`, `7`, or `0` depending on what the allocator
had left in the register. The cause is not an encoding bug: **an f64 value in
this backend is already its IEEE-754 bits, in a 64-bit GPR vreg.** The SSE
register file is a cache over that representation (`fp_vreg`, `fp_xmm_cache_on`,
`fpCacheAcquire`/`fpPublish`), not the representation itself. `movq rax, xmm0`
therefore read a register that never held the value the vreg named.

Both directions are copies, and that is the entire operation:

```zig
.f64_to_bits => {
    self.fpHomeRepair(inst.args[0]);
    self.loadVregToReg(inst.args[0], 0);
    self.storeRegToVreg(0, inst.dest);
},
```

(`fpHomeRepair` is required only because the source may be an SSE-cached result
that has not been written home yet; the copy itself is a register move.)

Correctness probe after the fix, all at `-O0/-O1/-O2`:

| expression | expected | measured |
|---|---|---|
| `@f64_to_bits(1.0)` | `4607182418800017408` (0x3FF0000000000000) | `4607182418800017408` |
| `@f64_to_bits(0.5)` | `4602678819172646912` (0x3FE0000000000000) | `4602678819172646912` |
| `@f64_to_bits(0.0)` | `0` | `0` |
| `@f64_to_bits(-2.0)` | `-4611686018427387904` | `-4611686018427387904` |
| `@f64_from_bits(0x3FF0…)` | `1.0` | `1.0` |
| `@f64_from_bits(0xC000…)` | `-2.0` | `-2.0` |
| round trip `1.25` | identical bits | `4614256656552045841`, `rt_eq=1` |

A second defect surfaced on the way: the IR printer matched the new ops in the
generic one-operand arm, which prints `inst.src1`. Ops emitted through the
generic builtin-call site carry their operand in `inst.args[0]`, so every dump
showed `f64_to_bits v0` while the real operand was `v3`. The printer now has a
dedicated arm for these two ops.

Deleted in the model:

* `mt_pow2_int` — was `@malloc(8)` + `@write_u64` + read back through a `*f64` +
  `@free`; now `@f64_from_bits(<field arithmetic>)`.
* `mt_f64_bits` / `mt_bits_f64` — were a scratch-buffer round trip; now
  `@f64_to_bits` / `@f64_from_bits`. The `sp: *u8` parameter is kept so the
  ~30 call sites across three files keep compiling, and is documented as dead.
* `mt_log2_f` — drops the `@malloc(8)` it allocated purely to feed
  `mt_f64_bits`.

## 2. Decoder hot-loop fixes

**Q/K projection ran 8x more work than it stored.** In `mt4_forward` the
projection loop ran `i < MT4_D` (256) and computed both Q and K dot products for
all 256 outputs, then stored them only under `if i < MT4_DQK` (32). The other
224 outputs were computed and discarded: 224 × 2 × 32 = 14 336 wasted
multiply-adds per position. Split into a `i < MT4_DQK` Q/K loop and a separate
`i < MT4_D` V loop (V genuinely needs all 256 outputs, and reads all 256 inputs,
which the Q/K loop does not). `MT4_DQK` divides neither dimension of the V loop,
so the two cannot share one bound.

**`dd * mt4_silu(ag)` recomputed a sigmoid.** `mt4_silu(x)` is
`x * mt4_sigmoid(x)`, and `sg = mt4_sigmoid(ag)` was already on the line above
for the `dg1` gradient — the same `exp` on the same input, bit for bit, once per
`MT4_DFF` element per position. Now `dd * (ag * sg)`.

**Struct fields hoisted.** `mt4_backward_attn` (7 `w.*` + 6 `g.*`) and
`mt4_backward_body` (6 + 8) reached their tensors as `w.field[...]` inside the
hot loops, which makes the backend reload the field every iteration. Every field
is now bound to a local once at function entry. Measured precedent in the code:
260 ms through `w.wg[]` against 143 ms through a local.

**8192 allocator round trips per step removed.** `mt4_head_backward_lowrank_each`
`@malloc`'d two `MT4_MEDUSA_R`-double scratch buffers on entry and `@free`'d
them on exit, and it is called once per (head, position) — 2 × T = 4096 times
per step at T = 2048. The buffers now come from `mt4_step`, allocated once per
step alongside the already-hoisted `drow`.

Remaining `@malloc` after this step, and why each is not in the timed loop:
`mt4_work_new`/`mt4_grad_new`/`mt4_new` (setup, once), `mt4_free`/
`mt4_work_free`/`mt4_grad_free` (teardown, once), `mt4_step` (3 per step, loop
setup), `mt_print_fixed` (reporting only, after the loop).

## 3. Gates

| gate | result |
|---|---|
| `zig build test --summary all` | **170/170 passed** |
| `python3 ai/run_tests.py` | **102 / 0** |
| `bpb_last` | **127.278219** — unchanged, at every measurement |
| `ms_per_step` baseline (Step 1.2 source, same session) | 14 584.848 / 15 255.913 / 14 876.322 → **median 14 876** |
| `ms_per_step` after Step 2 | 13 678.596 / 13 713.801 / 13 588.313 → **median 13 714** |

**−7.8% per step (medians), −1 162 ms, with `bpb_last` identical.** Min-to-min
is 14 584.848 → 13 588.313, −6.8%. No reassociation was introduced: the Q/K loop
split is a pure dead-work removal, `dd * (ag * sg)` is the same product of the
same two values, and the hoists only change how the address is formed.

## 4. Known dead ends recorded

* `movq` between register files for bit reinterpretation — see §1. Wrong model
  of the value representation, not a bad encoding.
* IR printer arms for new one-operand ops must read `inst.args[0]`; copying the
  `src1` shape from `neg`/`ftoi` silently misreports every dump.
