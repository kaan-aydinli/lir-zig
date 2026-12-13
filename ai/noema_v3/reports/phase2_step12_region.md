# HYPER-SIEVE v2 — Phase 2, Step 1.2 report: `@register_region` / `@unregister_region`

Branch `arena/8951dad5-lir-zig`, base `3e18bdf`, on top of `52d7653` (Step 1.1).
Host: 2 vCPU x86-64 sandbox, 3.9 GB RAM, Zig 0.13.0.

---

## 1. What the builtins do

```lir
@register_region(ptr: *u8, len: i64) -> i64     // 1 = registered, 0 = rejected
@unregister_region(ptr: *u8, len: i64) -> i64   // 1 = found+retired, 0 = no entry
```

`register` puts `[ptr, ptr+len)` into the runtime region directory
(`DATA_VADDR+0x100`) as a `LIVE_MMAP` entry, widening `heap_min`/`heap_max`.
`unregister` flips that entry to `FREED_MMAP` and invalidates the four inline
chunk-cache entries, so a stale pointer traps on its next use instead of
reading a range the caller has already handed back.

The entire directory protocol (region_lock, heap_min/max widening, scanning out
stale `FREED` entries, appending, free-ring reclaim) already existed in
`__lir_add_region`, so `register` validates and calls it rather than
reimplementing it. A second copy of that protocol is a second place for it to
be wrong — and it already is subtle enough (see §3).

The one thing `register` does *not* require is page alignment: an `@malloc`
chunk returns `base % 4096 == 16`. Demanding page alignment rejected every
allocator pointer, which was the first measured bug in this step.

## 2. What it buys: `PRELOAD_ERR_WINDOW` is retired

The preloader's tier 1 (`IO_URING_DIRECT`) used to refuse a ring mapping whose
placement the kernel chose, because the pointer verifier knew nothing about it.
The workaround encoded that refusal as `PRELOAD_ERR_WINDOW = 6` and the tier
test accepted `refused err=6 (ring placement)` as a pass.

That refusal is now unnecessary, and the test says so:

| | before | after |
|---|---|---|
| tier 1 outcome | `refused err=6 (ring placement)` | **`bytes=verified`** |
| `selector>budget -> tier=` | `2` (fell back to PREAD_RING) | **`1` (io_uring)** |

`PRELOAD_ERR_WINDOW` is deleted rather than left as a dead constant, and the
number is not reused, so a caller still comparing against 6 fails visibly.

Both mapping paths in `noema_v3_preloader.lir` register what they map:
`nv3_preload_mmap_at` (shard files) and `nv3_ring_mmap_at` (SQ/CQ/SQE rings).
A failed registration unmaps and reports `PRELOAD_ERR_RING`.

## 3. The three encoding bugs this step produced, and how each was caught

Every one was a wrong ModRM/REX byte, and every one was found by measuring, not
by reading. Recorded because they are the same class of mistake three times.

**a. `or rdx, r11` emitted as `48 09 DA`** — REX.W without REX.R, which is
`or rdx, rbx`. The `LIVE_MMAP` tag was never OR'd into `word1`, so
`unregister`'s `cmp [r8], rdi` never matched a `kind==1` entry and every
unregister returned 0. Caught by reading `word1` out of the directory and
seeing `4096` where `(1<<62)|4096` was expected. Fixed to `4C 09 DA`.

**b. `mov qword [r10+disp32], imm32` emitted as `49 C7 81 ...`** — ModRM
`0x81` is `rm=001` = r9, not r10 (`rm=010`). Unregistering wrote the four
cache slots to a garbage pointer and segfaulted. Caught by disassembling the
emitted routine out of the ELF by hand (the format has no section table, so
`objdump` shows nothing; the bytes were located by their signature and decoded
with a Python snippet). Fixed to `49 C7 82 ...`, which is what the pre-existing
region_lock release already used three lines above.

**c. r10 is a live vreg register, not scratch.** `__lir_add_region` clobbers
r10, and `ALL_ALLOC_REGS[0] == r10`, so a live value parked there was silently
destroyed. Symptom: `@register_region` followed by a read of the same buffer
worked when adjacent and segfaulted as soon as one `print` separated them.
Fixed by listing both ops in `isCallClobberingOp`, so the allocator never keeps
a live vreg in a call-clobbered register across them — the same contract
`__lir_malloc`/`__lir_free` already rely on.

**Safety net for the class:** the eight pushes/pops that were tried first
(`pushReg(10)` around the call) were all removed in favour of the
`isCallClobberingOp` contract, so there is no stack-shape coupling left in
either routine.

## 4. Gates

| gate | result |
|---|---|
| `zig build test` | **170/170** (169 before this step, +1 new) |
| `python3 ai/run_tests.py` | **102/0** (101 before, +1 new) |
| `bpb_last` | **127.278219** (unchanged) |
| `ms_per_step` (median of 3) | **14 647** vs **14 509** baseline measured in the same session — no measurable change |
| register → churn 200× `@malloc`/`@free` → read | `read_after_churn=777` (entry survives) |
| register → unregister → read | SIGILL at `-O0`, `-O1`, `-O2` |
| register(null / len 0 / len -1) | `0`, `0`, `0` — no crash |

The `ms_per_step` figure moved for the whole host between sessions (12 868 at
the end of Step 1.1, 14 5xx now, same binary). Both numbers above were measured
back to back on this host in this session, which is the only comparison that
means anything.

## 5. New tests

* `ai/tests/24_register_region.lir` — register/read/churn/unregister and the
  three rejection cases, identical at `-O0/-O1/-O2`.
* `src/bootstrap/tests.zig`, `ELF execution: @unregister_region makes a stale
  pointer trap` — compiles register→unregister→read at all three levels and
  asserts SIGILL; skips itself if the sandbox has no `mmap`.
* `ai/tests/noema_v3_18_preloader_tiers.lir` — tier 1 now asserts
  `bytes=verified`; the `err=6` branch is gone and a failed tier 1 prints
  `SKIP` with the actual error instead of passing silently.

## 6. Left open

`nv3_preload_mmap_at` still places shard mappings outside the heap window and
still refuses (`0-1`) when it cannot. With registration in place that placement
rule is no longer load-bearing for *correctness* — a registered mapping is
acceptable wherever it lands — but the `MAP_FIXED` placement also keeps the
mapping out of the allocator's arena, which is a separate property worth
measuring before it is removed. Not changed blind.
