# HYPER-SIEVE v2 — Phase 1, Step 0 baseline

> Historical compiler/training benchmark. Its pre-v3 model and benchmark source
> files were removed during the NOEMA-v3-only cleanup; the archived measurements
> below are not reproducible from the current checkout.

Measured before any change to a production training path. Branch
`arena/8951dad5-lir-zig`, base `3e18bdf`, HEAD at time of measurement `d10f020`.
Host: 2 vCPU x86-64 sandbox, 3.9 GB RAM, no swap, ext4 overlay, Zig 0.13.0,
kernel with `io_uring` available.

Everything in this report is a number I ran. Nothing is projected, and no
throughput figure is quoted from a design document.

---

## 1. What the training path actually costs today

Historical METRON-v4 pretrain barometer (source removed during the v3-only cleanup), 3 runs, minimum taken:

| quantity | run 1 | run 2 | run 3 | reported |
|---|---:|---:|---:|---:|
| `ms_per_step` | 12 916 | 13 063 | 12 987 | **12 916** |
| `bytes_per_s` | 156.5 | 156.9 | 158.6 | **158.6** |
| `mb_per_min` | 0.0090 | 0.0090 | 0.0091 | **0.0090** |
| `bpb_last` | 127.278219 | 127.278219 | 127.278219 | **127.278219** |

`bpb_last` is the parity gate for the whole phase: it must not move. It did not
move across 3 runs, and it is the value the SoA path has produced since
`d10f020`.

Per-phase split of one step (from the existing profile, unchanged):

| phase | seconds | share |
|---|---:|---:|
| L4 forward | 5.13–5.29 | 39.9 % |
| body backward | 3.30 | 25.7 % |
| attention backward | 2.92 | 22.8 % |
| CE + optimizer | 1.04 | 8.1 % |
| everything else (I/O, prep, bookkeeping) | ~0.41 | 3.2 % |

**Consequence for this phase, stated up front:** shard I/O is ~3 % of a step.
`.nslab` v2 cannot make the step measurably faster, and this report does not
claim it does. What it can remove is the *tail* — the per-shard load that
happens at a shard boundary and the `prov`/`docs.idx` bytes read on every step
— plus allocator churn. The Phase 1 win is structural and verifiable
(one open, one exact `malloc`, zero copies; bit-exact), not a step-time win.

## 2. Shard loading baseline

`nv3_soa_load(dir, max_bytes)` on the locked fixtures, as reported by the
existing probe:

| shard | bytes | load time |
|---|---:|---:|
| `corpus_locked/train_soa` | 646 | 132 / 147 / 167 µs |

Median over 400 runs (`ai/noema_v3/perf/nslab_load_bench.lir`, after this phase's
container existed), same shards:

| shard | tokens | `nv3_soa_load` | `nslab_load` (hot+cold) | `nslab_load_hot` | hot vs SoA |
|---|---:|---:|---:|---:|---:|
| `corpus_locked/train_soa` | 646 | 89 025 ns | 64 164 ns | 48 707 ns | **1.83×** |
| `corpus_locked/dev_soa` | 297 | 80 779 ns | 39 875 ns | 32 603 ns | **2.48×** |
| `corpus_v3_multishard/train_shard_0` | 789 | 129 760 ns | 78 796 ns | 57 023 ns | **2.28×** |
| `fixtures/soa_shard_edge` | 107 | 72 545 ns | 25 430 ns | 13 151 ns | **5.52×** |

The absolute numbers are large because both paths are dominated by 5–6
`open`/`pread`/`close` syscall round-trips on this host (~20 µs each), not by
byte movement. That is exactly the cost the hot-only path removes: 1 file
instead of 5–6.

## 3. Filesystem reality check

Every `.bin` under `ai/noema_v3` totals **21.1 KiB**; the largest file is
3 156 bytes. Shard token counts are 42–789 bytes.

This has a design consequence that must not be papered over:

* **A 64-byte slab is 32 tokens.** For a 42-byte shard the container is
  *larger* than the five files it replaces (one 64-byte slab + a 4 KiB header
  and a 4 KiB sidecar header). `.nslab` is not a size win on repo fixtures, and
  never will be. It is a **syscall and copy win**, and on fixtures that is the
  whole cost.
* **The 3-tier preloader has no natural test subject here.** `RAM_MMAP` is the
  default for shards ≤ `ram_budget`; `IO_URING_DIRECT` is for shards above it.
  With 789-byte shards, no shard in this repository can ever select either tier
  on size alone. Any zero-stall or zero-alloc proof therefore needs a
  purpose-built multi-MB shard, and that shard has to be generated, not found.

## 4. Builtin / syscall boundary (what LIR gives me)

Verified by compiling and running probes, not by reading the docs:

| capability | status | evidence |
|---|---|---|
| `@syscall(nr, …≤6)` | works | mmap(9), munmap(11), madvise(28), futex(202), nanosleep(35) all rc=0 |
| `mmap` + `MADV_HUGEPAGE` + `MADV_SEQUENTIAL` | works via syscall | same probe; 1 ms `nanosleep` = 1 094 µs |
| `io_uring_setup(425)` | available | returns fd 3 |
| `@pread` | builtin | `ir_gen.zig:3621` |
| `@thread_create` / `@thread_join` | works, **by name string** | `@thread_create("worker", arg)` → join=42, 38 µs |
| `@madvise` / `@mmap` / `@prefetch` builtins | **absent** | must go through `@syscall` |
| `comptime`, `@sizeOf`, `extern struct` | **absent in LIR** | layout proofs must be runtime assertions in tests |
| `@clock_gettime` | **absent**; `@time_ns()` exists | benchmark uses `@time_ns()` |

Measured I/O ceilings on this host:

| probe | result |
|---|---:|
| 4 KiB-stride `pread` | 129–151 µs per MiB (~7.5 GB/s) |
| already-resident page touch | < 1 µs per MiB |
| `nv3_soa_load` on 646 B | 132 / 147 / 167 µs |

So a page fault on this host costs roughly as much as a 4 KiB `pread`. That is
the reason `RAM_MMAP` is the default tier: below the RAM budget, mapping once
and touching beats per-slab `pread`.

## 5. Fixture byte layouts (confirmed against the builders, not assumed)

| file | encoding | confirmed |
|---|---|---|
| `stream.bin` | raw UTF-8 bytes, `N` bytes | yes |
| `prov.bin` | `N` bytes, one tag per token, 0..4 | yes |
| `reset.bit` | **MSB-first bitset**, `(N+7)/8` bytes, bit `t` = byte `t/8` shift `7-(t%8)` | yes — 646 tokens = 81 bytes, first byte `0x80` |
| `weight.bin` | `<Nf`, little-endian f32 | yes |
| `docs.idx` | 16-byte header `"NV3D"`+`u32 version 3`+`u64 num_docs`, then `num_docs × 32` bytes `[offset u64, length u64, sha256_64, fnv1a64]` | yes |

Two schema invariants that constrain the container and were found by running,
not by reading:

* `nv3_soa_load` **rejects** any weight that is not finite or is negative
  (returns error 7). Negative and infinite values are therefore *not* part of
  the shard alphabet. The edge-case fixture was rebuilt around this.
* `nv3_soa_load` requires documents to tile the stream exactly
  (`offset[d] + length[d] == offset[d+1]`, last one ends at `N`) and requires a
  reset bit **at every document start**. A mid-slab reset is legal only where a
  document starts there.

## 6. Leak probes (Step 3 inputs), as they stand

| probe | result |
|---|---|
| `ai/noema_v3/perf/struct_pass_leak.lir` | exit 0, `PS_ACC=114400000.0`, maxrss 25 140 KB |
| `ai/noema_v3/perf/struct_literal_leak.lir` | exit 0, `SL_ACC=600000.0`, maxrss 8 440 KB |

Both are flat on the iterations they run. No leak is reproduced by either, so
Step 3 does not have a live leak to chase from these two sources; the arena work
has to be justified by allocation *count* per step, which is measured separately
in `phase1_results.md`.

## 7. Test suite baseline

`python3 ai/run_tests.py` is 95 passed / 0 failed at `d10f020`. That is the
regression gate for this phase; the number must stay 95/0 and the roundtrip test
below must be added on top of it.

## 8. Compiler defect found during this step (blocking, needs a decision)

`if/else` whose two arms write different variables is lowered to
`select` and **both arms are evaluated unconditionally**. When an arm computes
a shift whose amount was meant to be guarded, the unguarded evaluation executes
`shl` with a negative count, which Zig emits as `ud2` → `SIGILL` at `-O2`
(the same program is correct at `-O0`/`-O1`).

Minimal reproduction, 20 lines, no framework code:

```lir
fn main() -> i64 {
    var a: i64 = 0
    var b: i64 = 0
    var j: i64 = 0
    while j < 32 {
        let e: i64 = 4
        if j < 16 { a = a + 1 } else { b = b | (e << (j - 16)) }
        j = j + 1
    }
    printInt(a) print(" ") printInt(b) println("")
    return 0
}
```

`-O1` prints `16 262140`; `-O2` dies with `Illegal instruction`. Replacing the
guarded shift with an unguarded `e << j` also dies, so the guard is not even
what triggers it — the trigger is "one arm does arithmetic the other arm does
not". `lir ir` shows the lowering: `v38 = select v13 ? v16 : v34`.

This is a **compiler bug, not a framework bug**. I did not touch the optimizer
in this step; the container was instead written so that no `shl` amount can ever
be negative (32 tokens × 2 bits = exactly one `u64`, no split). Fixing the
optimizer is out of scope for Phase 1 and is recorded here as a Phase 2 item
with a reproducer. It matters beyond this phase: any training kernel that
branches on a per-lane condition is one `-O2` build away from `SIGILL`.

---

## 9. Runtime defect found while building the preloader (blocks Step 2)

This one is bigger than the `select` bug in §8 and it is in the same class:
the native backend's memory-safety machinery rejects memory the process owns.

### What happens

```
@malloc(n); @free(p); then mmap() anything and read one byte of it  ->  SIGILL
```

Not a segfault, not an error code: `ud2`, because the generated bounds check on
the raw pointer access decides the address is invalid. The size of `n` that
triggers it is not a constant — it is whatever makes the allocator's *arena*
large enough that the kernel's next anonymous mapping lands inside it.

Measured, in this order, in one process lifetime:

| heap state before the probe | probe result |
|---|---|
| `@malloc(1024)` + free | mmap read OK |
| `@malloc(2048)` + free | mmap read OK |
| `@malloc(3000)` + free | mmap read OK |
| `@malloc(4096)` + free | **SIGILL** |
| `@malloc(65536)` + free | **SIGILL** |
| `@malloc(192512)` + free | **SIGILL** |
| `@malloc(4096)`, no free | mmap read OK |
| `@malloc(65536)`, no free | mmap read OK |

Earlier runs of the same probe gave a threshold of 192 512 bytes; this run gave
4 096. It moves because it depends on where the allocator's current chunk ends
and where the kernel chooses to place the next mapping, not on the value of `n`.

### Why

`src/bootstrap/kor/native.zig` (`emitAllocRoutines`, `__lir_free`):

1. `__lir_free` narrows the *heap window* (`heap_min`/`heap_max`, at
   `DATA_VADDR+0x88`/`+0x90`) to the live chunk it just released, so the window
   is not the whole address space — it is a moving sub-range.
2. The verified-access trap for every raw pointer load/store is
   `[heap_min, heap_max]` plus a **region directory** enumeration
   (`DATA_VADDR+0x100`, `region_count` at `+0x98`). Only three kinds are
   registered: SLAB (allocator chunks), LIVE_MMAP and FREED_MMAP — and the last
   two are only created by the allocator's own internal `mmap` fallback and by
   the allocator's own live-mapping bookkeeping, never by a user `@syscall`.
3. `mmap` issued through `@syscall` therefore creates a mapping the region
   directory has never heard of. If it lands inside `[heap_min, heap_max]`,
   every access to it is a trap.

`MAP_FIXED` does not help. Measured on this kernel: a *file* mapping succeeds at
a caller-chosen address, a *shared io_uring ring* mapping does not (EINVAL even
with `MAP_FIXED_NOREPLACE` or a plain hint), and the window cannot be pushed
past a mapping either — `@malloc` lands inside the arena and leaves `heap_max`
exactly where it was.

### What this means for Phase 1

* `RAM_MMAP` (tier 0) is sound **only while the heap window is small**, so it is
  correct on every committed fixture and will be correct in a training process
  only if the first mapping happens before the allocator grows. It cannot be
  made sound by placement alone.
* `IO_URING_DIRECT` (tier 1) depends entirely on where the kernel puts the ring.
  Measured 20/20 successes in a minimal process, and the tier test passes when
  run alone, but it failed 3 times out of 3 when run after the other tiers in
  one process. That is a coin flip, not a design.
* `PREAD_RING` (tier 2) is **the only tier with no dependency on kernel
  placement**: every byte lives in a `@malloc` block the allocator registered,
  and the prefetch thread only ever writes there. Its measured cost is the copy.

The honest Step 2 deliverable is therefore: three tiers, all implemented and
all byte-verified against a plain `pread`, with tier 2 as the only one that is
unconditionally safe, and the window constraint documented as a **compiler
requirement** — the missing piece is a `@register_region(ptr, len)`-style intrinsic that
registers a user mapping in the region directory. That is a compiler change,
not a framework change, and inventing it in `.lir` is not possible.

## 10. Step 4 — container auto-detection

The `.nslab` container is optional per shard directory: `stream.bin`,
`weight.bin`, `reset.bit`, `prov.bin` and `docs.idx` stay the source of truth,
and `shard.nslab` (+ `shard.ncold`) sits next to them when a shard has been
converted. Detection is one `@open()` and nothing else:

```
nslab_present(dir)  ->  1 if dir + "/shard.nslab" opens, 0 otherwise
                        (the fd is closed immediately; measured: a missing
                        file gives -2, a directory gives 3, so the test is
                        `fd >= 0` and not "errno != ENOENT")
```

`nslab_probe(dir, container)` wraps that and reports which path a caller
should take in `container[0]`: `0` = five-file, `1` = `.nslab` + sidecar,
`2` = `.nslab` hot only.

### Why detection lives in the caller and not in the loader

The five-file path is the one Phase 1 promises not to disturb. Putting an
`open()` at the top of `nv3_soa_load` would add a syscall and a branch to every
load of every already-working shard, and would make "the SoA path is
bit-identical" a claim that depends on a check *not* changing behaviour.
`ai/tests/noema_v3_19_nslab_autodetect.lir` instead proves the stronger
property directly: with a container present it loads the same directory twice,
once through each path, and compares stream bytes, weight bit patterns, reset
bits, prov bytes and all three doc arrays. Same answer, either way. It then
deletes the container and re-loads the directory five-file to show the result
does not drift when a container is present.

### Failure policy

A container that is present but corrupt (bad magic, short read, failed payload
checksum) is an **error**, never a fallback. Returning the five-file answer in
that case would turn "the compressed copy disagrees with its own checksum" into
a successful load, which is exactly the situation the checksum exists to catch.
`nslab_load` reports `NSLAB_ERR_*`; the container branch surfaces it as
`100 + code` so the two failure ranges cannot be confused, and the test asserts
that a single flipped byte at offset 4200 (inside the first slab record, past
the header, so only the payload checksum can see it) produces
`NSLAB_ERR_CHECKSUM` and not `ok`.

### Bridging the two modules (a LIR limitation, recorded so it is not re-learned)

`Nv3SoaShard` is declared in `noema_v3_soa.lir`; `noema_v3_nslab.lir` imports
that file. LIR will not resolve `Nv3SoaShard` as an *imported* type in a
signature (`error[LIR-E2005]: unsupported or unknown type 'Nv3SoaShard'`), and
the reverse direction fails the same way for `NslabView`. So neither module can
return the other's struct. The bridge is a flat `*i64` handle of 16 words
(`nslab_handle_load` / `nslab_handle_free`, `NSLAB_H_*` indices) plus
`nv3_soa_from_handle` in the file that owns the struct. Field order is the
contract, and it is stated in both places.

One real bug came out of that seam and is worth recording: the container
decodes `reset` and `prov` as one **byte** per token, while `Nv3SoaShard`
carries one **i64** per token. Handing the byte arrays straight through built a
shard whose `reset`/`prov` were null, and the first comparison against them
trapped (`ud2` -> SIGILL) rather than printing a mismatch. The widening now
happens once, inside `nslab_handle_load`, with a comment stating that the two
widened buffers are owned by the shard and must not be freed by
`nslab_handle_free` as well.

### Test status

`ai/tests/noema_v3_18_preloader_tiers` and `noema_v3_19_nslab_autodetect` are
both in `run_tests.py` now (suite: **98 passed, 0 failed**). The tier test's
tier-1 branch accepts exactly two outcomes — bytes verified, or
`PRELOAD_ERR_WINDOW` — because ring placement is the kernel's decision (§9); any
other error code is a failure, so a silent degradation cannot pass.

## 11. Step 3 — three ownership defects found while measuring, and what is still open

Step 3 was meant to be a scratch arena. Measuring allocation behaviour with
`/proc/self/statm` instead turned up three real defects in the code the phase
already depends on. All three are fixed; the arena itself is not built yet, and
the reason is at the end of this section.

The measurement is resident pages, not allocator bookkeeping: `/proc/self/statm`
field 2 times 4 KiB, read before and after a loop. It is coarse (4 KiB) but it
cannot be fooled by a "successful" `@free` — a block that is never released and a
block that is released into a pool that keeps growing both show up, and that is
exactly the distinction that matters here.

### 11.1 `nv3_soa_empty_fail` leaked 7 blocks per failed load

It allocated seven 8-byte dummy arrays on **every** call and freed none of them,
so every rejected load permanently cost 56 bytes and seven allocator slots. It is
only reached on failure, which is why a suite that loads good shards never saw
it. Fixed by making every field of a failure shard null: `@free` is a documented
no-op on null (measured: `@free(0 as *u8)` exits 0), so `nv3_soa_free` stays safe
on a failure shard, and the failure path now allocates nothing at all.

### 11.2 `nslab_cold_load` double-freed the palette weights

On the `HAS_EXT_F32_WEIGHTS` branch the loader freed `v.in_weights`, then
allocated the replacement and left `v.in_weights` pointing at the **old** block
until the end of the function. Every error return in between calls
`nslab_view_free(v)`, which frees `v.in_weights` again. The fix is ordering, not
a flag: adopt the new block into the view first, then release the old one, so the
view never names a freed pointer.

### 11.3 `nslab_handle_free` never released the sidecar

The container's flat bridge (`nslab_handle_load`, §10) transferred a few buffers
to the shard and simply forgot the rest: `in_reset`, `cold_owned` (the whole
sidecar), `prov`, `doc_fnv`, plus the container's own slab buffer. Measured cost
before the fix: **8.5 KB retained per iteration** on a 24-token shard, i.e. the
entire sidecar leaked on every load. The handle now records each of those
pointers in a named slot (`NSLAB_H_*_OWNED`) and `nslab_handle_free` releases all
of them. After the fix the same handle loop retains **0.38 KB per iteration**
(6 000 iterations: 5 384 → 6 888 KB), against 8.5 KB per iteration before. That
residue is not the loader: it is the unfreeable `@string_new` in §11.5, one
`dir + "/shard.nslab"`-style join per iteration, and a join built from a string
*variable* is exactly the ~0.6 KB/iteration shape measured there.

`ai/tests/noema_v3_19_nslab_autodetect.lir` now loads the edge shard eight times
in a row and compares every array each time, so a regression in this split fails
a test instead of quietly growing the process.

### 11.4 The scratch arena is not built, and this is why

Allocation *inside a loop* is a hard error in LIR (`LIR-E3004: allocation churn in
loop`), so a step body has to hoist its buffers out and reuse them. The trainer
already does exactly that (`ai/src/noema_v3/noema_v3_trainer.lir`, the six
`@malloc`s above the slice loop, freed once after it), and there is no evidence of
a per-step leak: the allocator-under-test loop is flat (18 000 iterations of five
allocs and five frees: 4 KB before and after), and both committed leak probes
(`perf/struct_pass_leak.lir`, `perf/struct_literal_leak.lir`) are flat as well.

A scratch arena would therefore not be fixing a measured leak — it would be a
rewrite of an already-hoisted allocation pattern, and it would have to be
justified by a cost. §1 already establishes that neither the step time nor the
shard I/O budget leaves room for a win this phase can measure: I/O and prep are
~3 % of a step. Building it now would be unmeasured churn dressed up as
optimisation, which is the one thing this report has refused to do throughout.

### 11.5 One measurement trap worth recording

Two things made this section slow, and both are recorded so they are not
re-learned:

* **`@string_new` is not freeable.** Every call allocates a string buffer that no
  `@free` accepts (`@free expects a heap pointer or container`, and a `*u8` in a
  `string` parameter is not one). `dir + "/shard.nslab"` allocated once per call
  accumulates ~600 bytes per load. Measured: 20 000 iterations → +2.4 MB. This is
  a runtime limitation, not a fixable defect at framework level; it is why the
  load loops in §11.3 are counted in thousands, not millions, and why every
  string that can be built once is built once.
* **`if/else` that assigns two different variables in its two arms miscompiles**
  (§8). An RSS parser written that way returned field 1 instead of field 2 of
  `/proc/self/statm` — plausible-looking numbers, off by a factor. The working
  shape is two `while (cond)` loops with a "found" flag; every measurement above
  uses it.
