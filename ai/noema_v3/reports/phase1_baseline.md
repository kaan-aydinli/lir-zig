# HYPER-SIEVE v2 — Phase 1, Step 0 baseline

Measured before any change to a production training path. Branch
`arena/8951dad5-lir-zig`, base `3e18bdf`, HEAD at time of measurement `d10f020`.
Host: 2 vCPU x86-64 sandbox, 3.9 GB RAM, no swap, ext4 overlay, Zig 0.13.0,
kernel with `io_uring` available.

Everything in this report is a number I ran. Nothing is projected, and no
throughput figure is quoted from a design document.

---

## 1. What the training path actually costs today

Barometer `ai/bench/metron_v4_pretrain_throughput.lir`, 3 runs, minimum taken:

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

Median over 400 runs (`ai/perf/nslab_load_bench.lir`, after this phase's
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
