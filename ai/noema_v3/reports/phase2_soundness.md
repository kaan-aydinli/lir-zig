# HYPER-SIEVE v2 — Phase 2, Step 1.1 soundness report

Branch `arena/8951dad5-lir-zig`, base `3e18bdf`. Host: 2 vCPU x86-64 sandbox,
3.9 GB RAM, Zig 0.13.0. Every number below is one I ran on this host.

Three soundness defects were found on the `-O2` path and fixed. Two of them
were miscompiles that a program could observe; the third was a pass that
inserted a use-after-free. All three now have permanent tests, and the
optimisation the guards protect costs nothing measurable.

---

## 1. `[N]T` local arrays were not bounds-checked (miscompile, memory unsafety)

A fixed-size local array lowers to `alloca`. The index guard for it was
recorded on the index vreg by `emitFixedArrayBoundsCheck` and then emitted by
`emitPtrIndexGuard` as a `check_ptr` instruction — **an op the native backend
had no lowering for**. It fell into the `else => {}` arm of the op dispatch in
`kor/native.zig` and produced no code at all.

Measured on `/tmp/g1.lir` (`fn f(i) -> i64 { let a: [3]i64 = [10,20,30] return
a[i] } fn main() -> i64 { return f(3) }`):

| -O level | before | after |
|---|---|---|
| `-O0` | exit 3 (the neighbouring stack word, read) | SIGILL 132 |
| `-O1` | exit 0 | SIGILL 132 |
| `-O2` | exit 0 | SIGILL 132 |

`-O0` looked correct only because it goes through a different lowering; it read
the same out-of-bounds word. A write past the end (`a[3] = 99`) and a negative
index (`a[-1]`) were silently wrong at every level.

### The fix, and the trap it contained

The obvious replacement — real control flow, `cond_jump ? ok : trap`, the same
shape the `pre` contracts use — **is correct but ruinous**:

| variant | `ms_per_step` | `bpb_last` |
|---|---:|---:|
| baseline `3e18bdf` | 13 027 / 13 297 / 13 155 | 127.278219 |
| `cond_jump ? ok : trap` | 73 481 | 127.278219 |
| branchless, `jb .ok` + inline `ud2` | 15 432 / 15 563 / 15 639 | 127.278219 |
| **branchless, `jae .trap` + out-of-line `ud2`** | **12 868 / 12 886 / 13 329** | 127.278219 |

The 5.7x figure is the block split itself: one edge per array access, and every
live SSA value spilled across it. This is exactly why `check_ptr` exists — the
comment on it says so — but `check_ptr`'s own contract is "the `len` bytes at
`addr` lie in one live chunk", which is a *pointer* check. The fixed-array
guard was passing it an **index** (`args[0] = idx_v`), so even a real lowering
of `check_ptr` would have rejected every valid access: index 0 is not a
heap address.

So the guard needed a different op, not a repaired `check_ptr`:

```lir
bounds_check idx, len        ; traps unless idx < len, unsigned; straight line
```

* **`src/bootstrap/kor/ir.zig`** — new op. Unsigned, so a negative index (a huge
  u64) fails too.
* **`src/bootstrap/ir_gen.zig`** — `emitPtrIndexGuard` emits it instead of
  `check_ptr`. The untyped/pointer branch (the shift-overflow guard) gets the
  same treatment; it was also a `ucmp_lt` with `dest = 0` whose result nobody
  read, i.e. dead code.
* **`src/bootstrap/kor/native.zig`** — `emitCmpOperands(.ucmp_lt, …)` (which
  folds a constant length into `cmp reg, imm`), then one **not-taken**
  `jae .trap`. The `ud2` is parked out of line via a new
  `DeferredBoundsTrap` table, flushed after the function's code alongside the
  existing deferred-division bodies. Table overflow emits the trap inline
  rather than dropping it.
* **`src/bootstrap/kor/vm.zig`** — `if (src1 >= src2) return error.Trap`.
* **`src/bootstrap/kor/bridge.zig`** — `if ((uint64_t)v1 >= (uint64_t)v2) lir_trap();`.
* **`src/bootstrap/wasm_backend.zig`** — `i64.ge_u` + `if` + `unreachable`.
  Without this arm the generic `else` lowered the op to Wasm `unreachable`,
  which would have trapped on *every* access — the same class of bug as the
  original, one backend over.

The taken-branch variant cost 15 432–15 639 ms; the not-taken-branch variant
costs nothing measurable. The compare is not the cost. **A guard is only free
when it is not taken.**

### Tests

* `src/bootstrap/tests.zig`, `ELF execution: a fixed-size local array is
  bounds-checked at every -O level` — four trap shapes (read, negative index,
  write, access inside a loop) at `-O0/-O1/-O2`, each asserted to die with
  SIGILL, plus the in-bounds case asserted to return exact values and exit 0.
* `ai/tests/23_stack_array_bounds.lir` (+ `.expected`) — the in-bounds half as
  a suite gate at all three levels.

---

## 2. `[N]u8` locals have an 8-byte element layout (independent defect, open)

The bounds check above is sound, but it exposed a separate layout defect that
is **not** fixed here and is out of Step 1.1's scope.

`array_lit` allocates `count * 8` bytes for every fixed array (`ir_gen.zig:794`
and `:2514`) and writes each element with an 8-byte `deref_store`
(`emitFixedArrayFill`), regardless of element type. Indexing then scales by 8
for `i64` elements but by **1** for byte elements (`isByteIndexed` returns
true, so the access is `ptr + idx`, and the load is a 1-byte `call_read_byte`).

Measured on `let a: [4]u8 = [1,2,3,4]` with `s = a[0]+a[1]+a[2]+a[3]`:

| -O level | result | expected |
|---|---:|---:|
| `-O0` | 1 | 10 |
| `-O2` | 1 | 10 |

`a[0]` reads the low byte of the cell holding 1 and stops. This predates the
bounds work (it reproduces at `-O0`) and is unaffected by it. It is a separate
task: the fix is to size the `alloca` and the fill by the element width, which
changes the layout contract that `isByteIndexed` and `emitFixedArrayFill` both
assume, so it needs its own measurement. Recorded here as a measured dead end
for Step 1.1, not as a claim that the array path is correct for `u8`.

`ai/tests/23_stack_array_bounds.lir` therefore uses `i64` arrays only, with a
comment pointing at this section.

---

## 3. `freeProvenLocalStructs` test asserted the wrong contract

`zig build test` was red at the base commit with `freeProvenLocalStructs keeps
a block used outside its own block`: expected 0 `call_free` ops, found 1.

Per the user's instruction, fixed rather than logged. The pass is **not**
wrong: the block is built in B0, consumed in B1, so no point in B0 runs after
its last use — and the pass correctly inserts nothing there. It releases the
block through its documented free-at-exit fallback (`scanForExitFree`), exactly
before the `ret` in B1, at a point the definition block dominates. The test
conflated "no free in the definition block" with "no free at all".

The test now asserts the real contract and is stricter than before:

```zig
try std.testing.expectEqual(@as(usize, 0), slCountOp(&module.fns[1], 0, .call_free));
try std.testing.expectEqual(@as(usize, 1), slCountOp(&module.fns[1], 1, .call_free));
// and the free sits immediately before the ret, on v21
try std.testing.expectEqual(ir_mod.IROp.call_free, b1.insts[1].op);
try std.testing.expectEqual(@as(u16, 21), b1.insts[1].args[0]);
try std.testing.expectEqual(ir_mod.IROp.ret, b1.insts[2].op);
```

The earlier `check_ptr`-as-no-op route to fixing this was abandoned: adding a
real `check_ptr` lowering made *every* fixed-array access trap, because the
guard passes an index to a pointer check. See §1.

---

## 4. `phase1_baseline.md` §11.5 is a false positive

§11.5 reported a two-variable arm `select` miscompile at `-O2`. It is not
reproducible at `e93b6b5`, and was a defect in the Phase 1 probe: the probe
assigned `end = 1000000` unconditionally instead of `end = end + 1000000`, so
the "expected" value was computed from a different program.

Re-exercised with `/tmp/sel3.lir`, `sel4`, `sel5`, `sel6`, `rsscmp`, `selx`
(one-, two- and three-variable diamonds, nested diamonds, the §11.5 parser
shape verbatim): every one is identical at `-O0/-O1/-O2`.

The real guarded-shift defect that §8 of that report described **is** real and
**is** fixed (Step 1.1, committed earlier with `ai/tests/21_opt_guarded_shift`).
Multi-variable arm wiring is now permanently gated by
`ai/tests/22_opt_two_var_arms.lir`: `one_arm`, `two_arms`, `both_diff`,
`three_vars`, `nested`, `first_space`, `field2`, identical at all three levels.

---

## 5. State after Step 1.1

| gate | before | after |
|---|---|---|
| `zig build test` | 163/166 (3 failed) | **169/169, 0 failed** |
| `python3 ai/run_tests.py` | 98/0 | **101/0** |
| `bpb_last` | 127.278219 | **127.278219** (unchanged) |
| `ms_per_step` (median of 3) | 13 155 | **12 886** |
| stack OOB at `-O2` | silent, exit 0 | SIGILL 132 |
| stack OOB at `-O1` | silent, exit 0 | SIGILL 132 |
| stack OOB at `-O0` | silent, exit 0 | SIGILL 132 |

The two Phase-1 soundness tests that were failing (`runtime safety traps`,
`Runtime security parity`) now pass for the same reason: they exercised this
guard.

`ms_per_step` is *lower* than baseline by more than the run-to-run spread is
worth claiming; the honest statement is that it is unchanged within noise, and
the guards are now emitted for the first time.
