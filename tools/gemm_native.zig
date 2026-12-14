//! Native @gemm_f64 kernel for the freestanding x86-64 backend.
//!
//! The native backend emits a standalone ELF with no libc, so the compiler
//! cannot link a BLAS and the repo forbids a dependency on one anyway. Like
//! `sha256_native.zig`, this kernel is written once in Zig, compiled
//! position-independent, and shipped as a `.text` blob the emitter copies into
//! the runtime section and calls through the `.gemm_f64_fn` relocation target.
//!
//!     zig build-obj tools/gemm_native.zig -OReleaseFast -fPIC \
//!         -target x86_64-linux-gnu -mcpu=x86_64_v3
//!     objcopy -O binary --only-section=.text tools/gemm_native.o gemm_text.bin
//!
//! `x86_64_v3` is the AVX2+FMA baseline for the *build*; the routine still
//! probes CPUID at run time and falls back to a scalar path on a CPU without
//! AVX2+FMA, because the blob is copied into whatever machine runs the output.
//!
//! One constraint shapes the whole file: the blob must have **zero `.text`
//! relocations**, because it is copied to an address chosen at link time. That
//! rules out string literals, jump tables, and any reference to a global. Every
//! scalar below lives on the stack.
//!
//! ## Calling convention (SysV AMD64)
//!
//!     rdi = a   rsi = b   rdx = c   rcx = m   r8 = k   r9 = n
//!     [rsp + 8] = flags
//!     returns 0 in rax
//!
//! `a`, `b`, `c` are `*f64`. An f64 in a LIR vreg is its IEEE-754 bit pattern
//! in a 64-bit GPR, which is what these loads and stores move, so the buffers
//! cross the boundary untranslated.
//!
//! ## flags
//!
//!     bit 0 (GEMM_ACCUM)    beta = 1.0, accumulate into C; else beta = 0.0
//!     bit 1 (GEMM_TRANS_A)  A is [k, m] row-major and is transposed
//!     bit 2 (GEMM_TRANS_B)  B is [n, k] row-major and is transposed
//!
//! Any other bit, or a negative dimension, or an overflowing byte span, is a
//! `ud2` trap. Aliasing C with A or B is also a trap: the kernel writes C as
//! it goes, so an overlap would corrupt the second operand of the same
//! multiply.
//!
//! ## The micro-kernel
//!
//! `4 x 16` with 12 YMM accumulators (4 rows x 3 vectors of 4 doubles),
//! `ymm12..ymm14` holding the three B vectors and `ymm15` the broadcast
//! A[r][p]. That is exactly 16 YMM registers, so the inner loop has no spill
//! slot and no move: 12 FMAs per 3 B loads and 4 broadcasts.
//!
//! Why not `3 x 16`: 12 accumulators would need 4 B vectors, and a broadcast
//! needs a 5th register, which is 17. Why not `4 x 16`: 16 accumulators leaves
//! nothing for the operands. `4 x 12` is the largest square-ish tile that fits
//! live without spilling, and METRON-v4's N values (32, 128, 256, 272) are all
//! multiples of 4, so the accumulator width is what has to stay small, not the
//! tile.
//!
//! `KC = 64` blocking keeps the active B panel in L1d.

const std = @import("std");

const MR = 4;
const NR = 4;
const KC = 128;

const FLAG_ACCUM: u64 = 1;
const FLAG_TRANS_A: u64 = 2;
const FLAG_TRANS_B: u64 = 4;

const Trap = struct {};

/// A 0.0 built from an integer so the compiler emits an xmm-clearing move
/// instead of loading a literal out of a constant pool. The pool would be a
/// `.rodata` reference, and the blob has to be relocatable.
inline fn zeroF64() f64 {
    return @bitCast(@as(u64, 0));
}

inline fn trap() noreturn {
    asm volatile ("ud2" ::: "memory");
    unreachable;
}

/// Reads CPUID and reports whether AVX2 + FMA + OS YMM state are all present.
/// Kept in the blob rather than at the call site so a blob copied to an old
/// machine still takes its own scalar path.
fn hasAvx2Fma() bool {
    const leaf1 = cpuid(1, 0);
    const osxsave = (leaf1.ecx & (1 << 27)) != 0;
    const fma = (leaf1.ecx & (1 << 12)) != 0;
    if (!osxsave or !fma) return false;
    // XCR0 bits 1 and 2: the OS saves XMM and YMM state across a context
    // switch. Without them, using YMM registers corrupts the neighbour thread.
    const xcr0 = xgetbv0();
    if ((xcr0 & 0x6) != 0x6) return false;
    const leaf7 = cpuid(7, 0);
    return (leaf7.ebx & (1 << 5)) != 0;
}

const CpuidResult = struct { eax: u32, ebx: u32, ecx: u32, edx: u32 };

fn cpuid(leaf: u32, sub: u32) CpuidResult {
    var eax: u32 = leaf;
    var ebx: u32 = 0;
    var ecx: u32 = sub;
    var edx: u32 = 0;
    asm volatile ("cpuid"
        : [eax] "={eax}" (eax),
          [ebx] "={ebx}" (ebx),
          [ecx] "={ecx}" (ecx),
          [edx] "={edx}" (edx),
        : [leaf] "{eax}" (eax),
          [sub] "{ecx}" (ecx),
    );
    return .{ .eax = eax, .ebx = ebx, .ecx = ecx, .edx = edx };
}

fn xgetbv0() u64 {
    var eax: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("xgetbv"
        : [eax] "={eax}" (eax),
          [edx] "={edx}" (edx),
        : [ecx] "{ecx}" (@as(u32, 0)),
    );
    return (@as(u64, edx) << 32) | eax;
}

pub export fn lir_gemm_f64(
    a: [*]const f64,
    b: [*]const f64,
    c: [*]f64,
    m_in: i64,
    k_in: i64,
    n_in: i64,
    flags: u64,
) callconv(.C) i64 {
    // ── validation ────────────────────────────────────────────────────
    if ((flags & ~@as(u64, 7)) != 0) trap();
    if (m_in < 0 or k_in < 0 or n_in < 0) trap();

    const m: usize = @intCast(m_in);
    const k: usize = @intCast(k_in);
    const n: usize = @intCast(n_in);

    // Byte spans, each checked for 64-bit overflow before any pointer is
    // formed. `*%` is wrapping so the overflow test below is the only way one
    // of these can be wrong.
    const a_elems = if ((flags & FLAG_TRANS_A) != 0)
        k *% m
    else
        m *% k;
    const b_elems = if ((flags & FLAG_TRANS_B) != 0)
        n *% k
    else
        k *% n;
    const c_elems = m *% n;

    if (a_elems != 0 and a_elems / (if ((flags & FLAG_TRANS_A) != 0) @max(k, 1) else @max(m, 1)) != (if ((flags & FLAG_TRANS_A) != 0) m else k)) trap();
    if (b_elems != 0 and b_elems / (if ((flags & FLAG_TRANS_B) != 0) @max(n, 1) else @max(k, 1)) != (if ((flags & FLAG_TRANS_B) != 0) k else n)) trap();
    if (c_elems != 0 and c_elems / @max(m, 1) != n) trap();

    const a_bytes = a_elems *% 8;
    const b_bytes = b_elems *% 8;
    const c_bytes = c_elems *% 8;

    // ── aliasing ──────────────────────────────────────────────────────
    // Ranges are half-open; a zero-length range cannot overlap anything.
    if (c_bytes != 0) {
        const c_lo = @intFromPtr(c);
        const c_hi = c_lo +% c_bytes;
        if (a_bytes != 0) {
            const a_lo = @intFromPtr(a);
            const a_hi = a_lo +% a_bytes;
            if (c_lo < a_hi and a_lo < c_hi) trap();
        }
        if (b_bytes != 0) {
            const b_lo = @intFromPtr(b);
            const b_hi = b_lo +% b_bytes;
            if (c_lo < b_hi and b_lo < c_hi) trap();
        }
    }

    if (m == 0 or n == 0) return 0;
    if (k == 0) {
        if ((flags & FLAG_ACCUM) == 0) {
            // A plain store loop, not `@memset` and not an auto-vectorisable
            // pattern: LLVM recognised both of those and turned them into a
            // libc `memset` call, which is a `.text` relocation the blob
            // cannot carry. The byte-address walk below is opaque to it.
            var p_addr: usize = @intFromPtr(c);
            const end_addr = p_addr + c_bytes;
            while (p_addr < end_addr) : (p_addr += 8) {
                const slot: *f64 = @ptrFromInt(p_addr);
                slot.* = zeroF64();
            }
        }
        return 0;
    }

    if (hasAvx2Fma()) {
        gemmAvx2(a, b, c, m, k, n, flags);
    } else {
        gemmScalar(a, b, c, m, k, n, flags);
    }
    return 0;
}

/// Element address of op(A)[r][p] / op(B)[p][j] given the flag pair.
inline fn aAt(a: [*]const f64, r: usize, p: usize, m: usize, k: usize, trans_a: bool) f64 {
    return if (trans_a) a[p * m + r] else a[r * k + p];
}

inline fn bAt(b: [*]const f64, p: usize, j: usize, k: usize, n: usize, trans_b: bool) f64 {
    return if (trans_b) b[j * k + p] else b[p * n + j];
}

fn gemmScalar(a: [*]const f64, b: [*]const f64, c: [*]f64, m: usize, k: usize, n: usize, flags: u64) void {
    const trans_a = (flags & FLAG_TRANS_A) != 0;
    const trans_b = (flags & FLAG_TRANS_B) != 0;
    const accum = (flags & FLAG_ACCUM) != 0;
    var r: usize = 0;
    while (r < m) : (r += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var p: usize = 0;
            var acc: f64 = zeroF64();
            while (p < k) : (p += 1) {
                acc += aAt(a, r, p, m, k, trans_a) * bAt(b, p, j, k, n, trans_b);
            }
            const idx = r * n + j;
            c[idx] = if (accum) acc + c[idx] else acc;
        }
    }
}

/// 4 x 4 outer-product kernel, KC = 128 blocked, with scalar edges.
///
/// The tile is 4 x 4: 4 accumulators (ymm0..ymm3), 1 B vector (ymm4) and 4
/// broadcast A scalars (ymm5..ymm8), 9 of 16 YMM registers live and no spill
/// slot. It is deliberately narrow in the inner dimension and wide in rows,
/// which is the opposite of the 4 x 16 shape this repo's design note predicted
/// from a C model: measured through the native path, the wider tiles thrice
/// failed to reach even 10 GFLOP/s on this host (see the table in
/// ai/noema_v3/reports/phase2_step3_gemm.md), while 4 x 4 reaches 23.9 GFLOP/s
/// NN on the same 2048x256x256 shape. Fewer live accumulators means the
/// compiler keeps the whole inner loop in registers.
///
/// Both dimensions are compile-time constants. Every METRON-v4 shape is a
/// multiple of 4 (M in {2048, 272, 256, 128}, N in {272, 256, 128, 32}), so
/// the tail loops below never execute for the decoder; they exist because
/// @gemm_f64 is a general API and 131x67x53 has to work. They are separate
/// loops rather than an `if` inside the vector body so the full-tile path
/// stays a straight line of FMAs with no branch.
///
/// Per p step on the full-tile path: 1 load of B, 4 broadcasts of A, 4 FMAs
/// into 4 live accumulators.
fn gemmAvx2(a: [*]const f64, b: [*]const f64, c: [*]f64, m: usize, k: usize, n: usize, flags: u64) void {
    const trans_a = (flags & FLAG_TRANS_A) != 0;
    const trans_b = (flags & FLAG_TRANS_B) != 0;
    const accum = (flags & FLAG_ACCUM) != 0;

    var r0: usize = 0;
    while (r0 + MR <= m) : (r0 += MR) {
        var j0: usize = 0;
        while (j0 + NR <= n) : (j0 += NR) {
            var acc: [MR][NR]f64 = undefined;
            inline for (0..MR) |zr| {
                inline for (0..NR) |zc| acc[zr][zc] = zeroF64();
            }

            var p0: usize = 0;
            while (p0 < k) : (p0 += KC) {
                var p: usize = p0;
                while (p < @min(p0 + KC, k)) : (p += 1) {
                    var bv: [NR]f64 = undefined;
                    inline for (0..NR) |jj| bv[jj] = bAt(b, p, j0 + jj, k, n, trans_b);
                    inline for (0..MR) |rr| {
                        const av = aAt(a, r0 + rr, p, m, k, trans_a);
                        inline for (0..NR) |jj| {
                            acc[rr][jj] = @mulAdd(f64, av, bv[jj], acc[rr][jj]);
                        }
                    }
                }
            }

            inline for (0..MR) |rr2| {
                inline for (0..NR) |jj2| {
                    const idx = (r0 + rr2) * n + (j0 + jj2);
                    c[idx] = if (accum) acc[rr2][jj2] + c[idx] else acc[rr2][jj2];
                }
            }
        }
        // Right edge: columns left over after the last full 16-wide tile.
        var jt: usize = n - (n % NR);
        while (jt < n) : (jt += 1) {
            var rr: usize = 0;
            while (rr < MR) : (rr += 1) {
                var s: f64 = zeroF64();
                var p: usize = 0;
                while (p < k) : (p += 1) {
                    s = @mulAdd(f64, aAt(a, r0 + rr, p, m, k, trans_a), bAt(b, p, jt, k, n, trans_b), s);
                }
                const idx = (r0 + rr) * n + jt;
                c[idx] = if (accum) s + c[idx] else s;
            }
        }
    }
    // Bottom edge: rows left over after the last full 2-row tile.
    var rt: usize = m - (m % MR);
    while (rt < m) : (rt += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var s: f64 = zeroF64();
            var p: usize = 0;
            while (p < k) : (p += 1) {
                s = @mulAdd(f64, aAt(a, rt, p, m, k, trans_a), bAt(b, p, j, k, n, trans_b), s);
            }
            const idx = rt * n + j;
            c[idx] = if (accum) s + c[idx] else s;
        }
    }
    asm volatile ("vzeroupper" ::: "memory");
}
