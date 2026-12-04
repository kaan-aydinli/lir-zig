# LIR vs optimized Rust: heavy integer math workloads

Eleven programs, each written **twice**: once in LIR (`NN_name.lir`) and once in
Rust (`rust/NN_name.rs`). Every pair computes exactly the same thing and prints
exactly the same number, so a timing difference is a code-generation difference
and not a difference in what the program does.

## Running

```
# LIR side
./zig-out/bin/lir build 01_matrix_mul.lir -O2 -o /tmp/m01 && /tmp/m01

# Rust side (needs rustc; see "Toolchain" below)
rustc -O -C target-cpu=native rust/01_matrix_mul.rs -o /tmp/r01 && /tmp/r01
```

`run_all.py` does both sides for all eleven programs and prints a table.

## Running without a Rust toolchain

If `rustc` cannot be installed, `c/NN_name.c` holds a hand-written C twin of each
Rust source (same constants, same order of operations, same printed value) and
`run_c.py` times three binaries per workload:

```
python3 run_c.py                 # LIR -O2 vs zig cc -O3 -march=native vs gcc -O2
python3 run_c.py --verify-only   # check outputs only, no timing
```

It verifies every side against `expected.txt` before timing, samples the three
binaries interleaved and in both orders, and reports the median of the per-round
ratios. The `zig cc` column is labelled **LLVM C twin**, not Rust: rustc emits
LLVM IR and uses the same optimiser and x86-64 backend, so it is the closest
available proxy, but it is not the Rust compiler.

## The workloads

| # | file | kernel | what it stresses |
|---|------|--------|------------------|
| 01 | `01_matrix_mul` | 60x60 integer matmul, i-k-j order, 3 reps | memory traffic, inner-loop addressing |
| 02 | `02_nbody` | 500 bodies x 200 steps, integer pairwise forces | nested loops with two divisions in the body |
| 03 | `03_sieve` | sieve to 2,000,000 x 5 passes | byte stores with stride, tight counting loop |
| 04 | `04_mandelbrot` | 800x800 16.16 fixed-point escape time | dependent multiply chain, data-dependent exit |
| 05 | `05_collatz` | total stopping time below 2,000,000 | unpredictable branches, divide-by-two |
| 06 | `06_fib_mod` | Fibonacci mod 2^31-1, 30,000,000 iterations | the tightest possible loop body |
| 07 | `07_prime_count` | pi(2,000,000) by trial division | division, early exits |
| 08 | `08_bitmix` | splitmix64 over 20,000,000 values + popcount | multiplies, shifts, popcount |
| 09 | `09_tak` | tak(24,16,8) | call overhead, deep recursion |
| 10 | `10_isqrt` | isqrt over 5,000,000 values + icbrt | division with input-dependent trip count |
| 11 | `11_kmeans` | 1-D k-means, 200,000 points, k=8, 30 iterations | pointer loads/stores, nearest-centroid search |

All arithmetic is 64-bit integer. Moduli are kept below 2^31 wherever a product
is reduced, so a single 64-bit multiply followed by `%` is exact and cannot wrap;
the two places that do need full 64-bit wrap use `@wrapping_mul` (LIR) and
`wrapping_mul` (Rust) on both sides.

## Expected outputs

`expected.txt` holds the value each program must print. Both sides are checked
against it before any timing is reported.

## Toolchain

The LIR side needs only `zig build -Doptimize=ReleaseFast` to produce
`zig-out/bin/lir`. The Rust side needs `rustc`; if it is not installed,
`run_all.py --lir-only` still runs and checks all eleven LIR programs.

## Measured results

`run_c.py`, 2-core Xeon @ 2.60 GHz shared VM, LIR at its highest level (`-O2`).
All eleven outputs are checked against `expected.txt` before anything is timed.
Every cell is the median of three runs, and the three runs of this build were
alternated with three runs of the previous commit's build on the same machine
minutes apart, so the two tables below are a *pair* - which is the only form of
this measurement that means anything (see the caveats at the end).

| workload | LIR ms | LLVM C ms | gcc ms | LIR/LLVM | LIR/gcc |
|---|---:|---:|---:|---:|---:|
| 01_matrix_mul | 1.24 | 1.58 | 1.63 | 0.79 | 0.76 |
| 02_nbody | 21.97 | 17.57 | 18.92 | 1.25 | 1.15 |
| 03_sieve | 29.24 | 20.29 | 20.73 | 1.43 | 1.37 |
| 04_mandelbrot | 75.48 | 64.68 | 60.35 | 1.17 | 1.25 |
| 05_collatz | 162.87 | 173.92 | 277.75 | 0.93 | 0.57 |
| 06_fib_mod | 29.58 | 30.64 | 31.42 | 0.99 | 0.97 |
| 07_prime_count | 186.52 | 182.71 | 296.95 | 1.03 | 0.64 |
| 08_bitmix | 40.55 | 34.19 | 63.30 | 1.19 | 0.64 |
| 09_tak | 3.89 | 4.65 | 4.87 | 0.84 | 0.80 |
| 10_isqrt | 101.55 | 91.34 | 112.02 | 1.11 | 0.91 |
| 11_kmeans | 12.66 | 8.28 | 16.01 | 1.51 | 0.78 |
| **geomean** | | | | **1.092** | **0.861** |

The previous commit, measured in the same session with the same harness, is
1.092 / 0.863 - so this turn moved the geomean by less than the noise and one
row: `03_sieve` went 1.55 -> 1.43 against the clang twin and 1.51 -> 1.37
against the gcc twin, agreeing in all three rounds, and `08_bitmix` moved
1.21 -> 1.19. An interleaved A/B of the two builds (nine round-robin rounds,
which cancels drift the sequential harness cannot) puts sieve at 0.946 and
bitmix at 0.980 of the previous build's wall clock, with the nine workloads
whose code is byte-identical landing between 0.988 and 1.017.

The earlier table in this file's history read 1.063 / 0.848. That was a
different machine state, not a regression: re-measured now, the *same binary*
that produced 1.063 produces 1.092, and `03_sieve`'s ratio moves 1.28 -> 1.55
with a hot loop that has not changed. Numbers from different sessions are not
comparable, including the ratios.

LIR now beats the gcc twins on 8 of 11 and is within a few percent of the
clang `-O3 -march=native` twins on 6 of 11. The same table measured against an
earlier state of the native backend read 2.75 / 2.16; the distance was closed by
folding pointer arithmetic into x86 addressing modes, if-converting the
copy-only diamonds that `destructSSA` leaves behind into `cmov` chains, letting
a converted diamond write the variables it assigns instead of temporaries,
collapsing `t = x + 1; x = copy t` back into an in-place update, and budgeting
the registers promised to wide literals against the pressure the function
actually has.

The remaining gap is concentrated where the twins get something the backend
still does not: `08_bitmix` and `10_isqrt` want a shorter dependent-operation
chain per iteration, and `03_sieve`'s marking loop still pays a full four-
instruction chunk-range check per stored byte, because its stride is a runtime
value that access-span hoisting cannot bound. `11_kmeans` still pays a bounds check per point
assignment that the C twins do not pay at all; that one is the price of memory
safety and is not coming down without a range proof for a data-dependent index.

`11_kmeans` is worth spelling out, because the last two turns guessed wrong
about it and the measurement that settled it is cheap to repeat.

The guess was that its centroid loop was the problem: twelve instructions per
centroid against clang's ten, with a `best_d` -> `cmp` -> `cmovl` -> `best_d`
two-cycle recurrence, so unrolling the eight centroids was the fix to reach
for. Disassembling the clang twin killed that twice over. It contains five
vector instructions in total, all of them zeroing the centroid, sum and count
buffers, so there is no SIMD to imitate; and its centroid reduction is *not* a
tree - it is the same serial `cmp`/`cmovge` chain LIR emits, one link per
centroid. Unrolling would not have bought much either: the trip count is eight,
so an unrolled body needs its `iv <= limit - factor` guard re-evaluated once per
point, and counting the guard, the per-repetition index `lea`s and the
write-backs, the unrolled form comes out within a few instructions of the loop.

What the centroid loop was hiding is the block after it. Assigning one point
runs `sum[best] += v` and `cnt[best] += 1`, and each of those lowered to two
independent heap accesses with two `@ptr_add`s, two probe `lea`s and two full
bounds checks - twenty-six instructions where clang emits two, because
`best` is a runtime index that access-span hoisting cannot prove a range for.
The second check of each pair tests the same pointer against the same
single-entry chunk cache a few instructions after the first one did, with
nothing in between that can move that cache, so it is a tautology at runtime.
`dedupAccessChecks` now marks it `unchecked_access`, which drops the probe `lea`
and the four check instructions and lets the access fold back into its SIB
operand. Ten instructions per point, 21% off the wall clock (11.53 -> 9.41 ms),
ratio 1.83 -> 1.50 - and the first check still traps, which the out-of-chunk
regression test pins at all three optimisation levels.

Where sieve's remaining 1.43 actually is
-----------------------------------------

The whole row is one loop. Marking composites runs about six million times per
pass - `sum(n/p)` over the primes below `sqrt(n)` - and its body is nine
instructions, five of which are the bounds check and the `lea` that feeds it:

    lea (%rbx,%r12,1),%rax ; cmp chunk_lo,%rax ; jb cold
                           ; cmp chunk_hi,%rax ; ja cold
    movb $0x0,(%rax) ; add %rsi,%r12 ; cmp $0x1e8480,%r12 ; jle top

The counting loop beside it has no check at all - six instructions, folded
address included - because its stride is the constant 1 and its trip count is
known, so span hoisting proves `[sieve, sieve + limit]` and emits one guard
outside. The marking loop's stride is `p`, a runtime value, and the span
hoisting arithmetic reaches its bound as `init + stride * (trips - 1)`, which
needs both.

Neither is actually required. The loop's own exit test bounds the index: the
store runs only where `m <= limit`, the buffer is `malloc(limit + 1)`, and `m`
starts at `p * p >= 0`, so every address it touches is in
`[sieve, sieve + limit]` regardless of what `p` is. The proof that is missing is
not a span computation but a sign proof on the step - `m += p` only stays inside
`[init, limit]` if `p > 0`, and `p` is itself an induction variable two loops
out, starting at 2 and stepping by 1. That is a small range analysis over
nested induction variables, and it is the difference between sieve at 1.43 and
something near 1.1, worth roughly two points of geomean on its own. It is
deliberately not attempted yet: a wrong sign proof here is a silent
out-of-bounds write, which is the one failure mode this backend has no runtime
backstop for once the check is gone.

A cheaper second-order item is visible in the counting loop. Its step cannot run
in place, because the folded load reads the index register at the load, so the
allocator emits `lea 0x1(%rdi),%r12` + `mov %r12,%rdi` where `add $0x1,%rdi`
would do - two instructions and a two-cycle loop-carried chain instead of one
and one. Flipping it means incrementing first and letting the fold absorb the
step as a negative displacement (`movzbq -0x1(%rbx,%r12,1)`), which is sound
and which `foldWindowAdjust` already knows how to express in the other
direction. Ten million iterations here, and the same shape in most of the other
workloads, but it is a throughput win on loops that are usually memory-bound, so
it needs measuring before it is believed.

The general lesson is the one worth keeping: the backend is now close enough to
the twins that per-loop instruction counts no longer point at the gap. Find it
by disassembling both sides and counting instructions per *iteration of the
outermost hot loop*, not per inner-loop body.

Separately, `unrollCountedLoops` was instrumented this turn and never fires -
not on the eleven workloads, not on any of the 226 `.lir` files in the
repository. The rejection reasons, counted over the eleven
workloads plus a synthetic counted-loop probe, say what enabling it would
actually cost. 24 candidate loops fail the purity test because the body
contains a call - and the same 24 report `iv_defs = 0`, meaning the induction
variable is not updated inside the header block at all, so those are multi-block
loops the pass's single-block shape cannot describe even with calls admitted.
12 fail because the block's exit test is not a plain `cmp_lt`/`cmp_le` feeding
the back-edge branch. 4 are longer than the pass's 14-instruction limit. And 2
reach the induction-variable check and fail it because out-of-SSA code hands
over `t = add iv, 1; iv = copy t` where the pass only recognises an in-place
`iv = add iv, 1`. Its unroll guard is fine, incidentally: it reuses the loop's
own comparison op against `limit - (factor - 1)`, which is the correct bound
for both `cmp_lt` and `cmp_le`. Reviving it would mean handling multi-block
bodies and the post-SSA induction-variable form, a much larger change than the
counts suggest - and after the measurement above, no longer the obvious next
step for kmeans.

`08_bitmix` came down from 1.39 to 1.18 without touching its arithmetic. Its
loop body updates three variables, and `destructSSA` emits out-of-SSA updates as
three definitions followed by three grouped copies:

    [9]  v13 = add v51, v12       [13] v51 = copy v13
    [11] v17 = add v52, v16       [14] v52 = copy v17
    [12] v20 = add v53, v19       [15] v53 = copy v20

`coalesceCopiesPostSSA` will not touch these - `def_cnt[v51] != 1`, and relaxing
that check once already broke `a = b; b = t` swaps - so the register allocator
handles them instead, by giving the temporary the operand's register and letting
the copy emit nothing. That aliasing existed but only matched when the copy was
the *immediately next* instruction, which grouped copies never are. Widening the
match to a copy later in the same block turns each pair into one in-place `add`
and took five instructions out of a twenty-seven-instruction loop; the same
shape appears in nine of the eleven workloads, worth 2 to 15 instructions each.

The gap is what makes it interesting. Sharing a register across a distance is
only sound if nothing in between reads the operand, and one thing reads it
without saying so in the IR: a `@read_u64` whose address `planAddrFolds` folded
into a SIB operand reads its base and index *at the access*, not at the
`@ptr_add` that built it. `02_nbody`'s accumulation loop has exactly that in the
gap, and aliasing through it made the loop counter advance before the load used
it as an index - reading one element further each iteration, past the end of a
buffer whose checks span hoisting had already removed, and printing a different
wrong number on every run. `instReadsVregFolded` is the read-side twin of the
exception the live-range builder already carries for the same fold, and the
regression test for it records the three garbage values the unguarded build
produced.

Byte accesses fold into the addressing mode too
------------------------------------------------

`planAddrFolds` used to fold only the 64-bit pair, so every `@read_u8` and
`@write_u8` materialised its address in a register first:

    lea (%rbx,%rsi,1),%r11 ; movb $0x1,(%r11)   ->   movb $0x1,(%rbx,%rsi,1)

`03_sieve` re-initialises its 2,000,001-byte buffer with that pair on every one
of five passes, and it is one of the two loops in the benchmark whose accesses
span hoisting unchecks - the marking loop keeps a per-access check because its
stride is a runtime value - so here the fold reaches the memory operand with no
probe `lea` in the way. That is the whole of the row's movement above: the loop body goes from
`lea`/`movb`/`add`/`cmp`/`jle` to `movb`/`add`/`cmp`/`jle`, one instruction out
of five, ten million times.

The counting loop next to it did not get faster, and the reason is worth
recording because it is a trade, not a miss. Its address folds now, but the
step that loop rotation placed *between* the `@ptr_add` and the load is an
in-place candidate, and the fold reads the counter at the load, so aliasing it
is refused: `add $0x1,%rdi` became `lea 0x1(%rdi),%r12` plus `mov %r12,%rdi`.
Same instruction count as before, one more cycle in the loop-carried chain, and
the loop moves 10 MB of bytes either way.

Two miscompiles came out of switching the byte width on. The second was already
in the tree.

**The guard recognised the fold by an op list.** `instReadsVregFolded` and the
live-range builder both identified a folded access by naming `call_read_u64`
and `call_write_u64`. A byte access was consequently planned as reading its
base and index at the access while every scan that has to know about that still
believed it read nothing at all, and the allocator ran the induction step in
place on the index register *before* the load. `03_sieve` printed 745070
instead of 744665: one element late on every iteration, and one byte past the
span the hoist guard had already proved, which makes it a silent
out-of-bounds read rather than a trap. Both sites now test the fold table
instead of an op list, so a width that can fold is a width they account for.
The regression test records what the ungated build did to a program of the same
shape: a wrong last sum at `-O2` (326 where the answer is 198) and death on the
bounds trap at `-O1`, with no output at all.

**Register 0 meant two different things.** `emitFoldedMemAccess` spelled "this
access has no index" as register 0 - but `pickScratchReg` offers rax first, and
rax *is* register 0, so an index that had to be reloaded from a spill slot
arrived as 0 and the emitter took the no-index branch. `buf[(off + j) * 8]` was
emitted as `mov (%base)`, reading element 0 on every iteration. No trap,
because element 0 is inside the chunk; and the checked path was immune because
it branches on the offset *vreg* rather than on the register the offset landed
in. So the bug needs an access whose bounds check span hoisting already lifted,
in a function under enough pressure to spill the index. That is rare in the
eleven workloads and common in the `ai/tests` corpus: `noema_jsonl_find_string`
has 23 locals, its key-comparison loop is hoisted, and it had been comparing
`bytes[0]` against `key[j]` for every `j`, so no key ever matched - the test
that pins it printed 2 of 6 checks passing. It was latent for the 64-bit path (nothing in
the corpus reached it) and live the moment byte accesses could fold. The
sentinel is now `NO_REG`, and the regression test covers both widths: with the
bug restored the 64-bit case prints 1008 where the answer is 19801 and the byte
case prints 100 where the answer is 19099, which is exactly the arithmetic of
reading element 0 every time (16 + j summed over 32 iterations, and 1 summed
over 100).

After the fix, the whole sentinel class was checked rather than the one site
that bit. `pickScratchReg` and `foldOperandReg` are the only producers of a
register for a folded operand, `foldOperandReg` has exactly two callers, and no
remaining comparison in the fold path tests a *register* for 0 - the two that
look like it test `idx_v`, the vreg, where 0 legitimately means "no index". The
only other place in the file that compares a physical register to 0 picks the
`popcnt` destination, and there both branches are real registers, so nothing is
being used as a sentinel.

The general rule both bugs are instances of: a fold moves operands from where
the IR says they are read to where the machine reads them, so *every* analysis
that asks "who reads this vreg?" has to answer for the folded position too, and
it has to answer from the same table the emitter reads. An op list is a second
source of truth and will drift. And a physical register has no free value to
mean "absent" - rax is 0 - so absence has to be carried by the vreg or by an
out-of-range sentinel like `NO_REG`, never by the register number.

Two caveats worth repeating before anyone reads a single row too closely. The
workloads are ~1-150 ms and the harness interleaves rounds, so a row whose
kernel is under a millisecond (`01`, `09`) carries several percent of process
startup and code-layout noise: `01_matrix_mul` measures up to 6% either way
between builds whose hot loop is byte-identical. Absolute milliseconds also
drift between runs of this whole table - one session measured `03_sieve` at
23.45 ms and the next at 20.03 ms, with the clang twin moving from 15.06 to
18.39 ms alongside it, so neither LIR nor the twin got slower. The ratio column
survives that kind of drift, because both sides of a ratio are timed in the
same run on the same loaded 2-core VM, but it does not survive a change of
machine state: `03_sieve`'s ratio for a byte-identical hot loop has been
measured at 1.28 and at 1.55 in different sessions. Compare two builds by
running them alternately in one session, or better with the interleaved A/B
described above; never compare a row against the same row from an older table. And the C columns are
hand-written twins of the Rust sources, not Rust; see the top of this file for
why that substitution was necessary.

`08_bitmix` used to disagree with its twin by 7.4e12. The benchmark was wrong,
not the compiler: the LIR source shifted a signed value (arithmetic `>>`) while
the Rust twin cast to `u64` first (logical `>>`), so the two were computing
different functions. The LIR side now bridges through `u64` explicitly and all
three implementations print `1335377554`.
