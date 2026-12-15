//! @gemm_f64 compute path for AVX2+FMA CPUs.
//!
//! Compiled at `-mcpu=x86_64_v3` into its own blob; the emitter only jumps here
//! after `__lir_check_avx2_fma` has confirmed OSXSAVE, XGETBV YMM state, FMA
//! and AVX2 at run time.
const std = @import("std");
const core = @import("gemm_core.zig");

const NR = 4;
const KC = 128;

const zeroF64 = core.zeroF64;
const FLAG_ACCUM = core.FLAG_ACCUM;
const FLAG_TRANS_A = core.FLAG_TRANS_A;
const FLAG_TRANS_B = core.FLAG_TRANS_B;
const aAt = core.aAt;
const bAt = core.bAt;

pub export fn lir_gemm_f64(
    a: [*]const f64,
    b: [*]const f64,
    c: [*]f64,
    m_in: i64,
    k_in: i64,
    n_in: i64,
    flags: u64,
) callconv(.C) i64 {
    return core.entry(gemmCompute, a, b, c, m_in, k_in, n_in, flags);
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
/// MR = 4 (16 accumulators) is the best NN/NT shape; MR = 8 (32 accumulators)
/// spills registers but halves the wasted half-line on the transposed operand
/// of TRANS_A (TN/TT), where each micro-tile otherwise reads 4 elements from
/// each 8-element cache line of A. Measured on the 2048x256x256 shape: NN 22.2
/// GFLOP/s at MR=4 vs 10.1 at MR=8; TN 13.9 GFLOP/s at MR=4 vs 26.4 at MR=8.
/// Both specializations keep the per-element p = 0..k-1 accumulation order, so
/// the output is bit-identical to the unblocked scalar loop.
fn gemmAvx2(comptime MR: usize, a: [*]const f64, b: [*]const f64, c: [*]f64, m: usize, k: usize, n: usize, flags: u64) void {
    const trans_a = (flags & FLAG_TRANS_A) != 0;
    const trans_b = (flags & FLAG_TRANS_B) != 0;
    const accum = (flags & FLAG_ACCUM) != 0;

    // Block C into RB x JB micro-tiles (RB*MR rows, JB*NR cols) and walk each
    // block's tiles together, so the block's A strip and B strip stay in L2
    // instead of every micro-tile re-streaming a full k-long strip of both.
    // Every output still accumulates p = 0, 1, ..., k-1 in order, so the
    // result is bit-identical to the unblocked loop.
    const m_full = m - (m % MR);
    const j_full = n - (n % NR);
    const RB = 4;
    const JB = 8;
    var rblk: usize = 0;
    while (rblk < m_full) : (rblk += RB * MR) {
        const r_end = @min(rblk + RB * MR, m_full);
        var jblk: usize = 0;
        while (jblk < j_full) : (jblk += JB * NR) {
            const j_end = @min(jblk + JB * NR, j_full);
            var r0: usize = rblk;
            while (r0 < r_end) : (r0 += MR) {
                var j0: usize = jblk;
                while (j0 < j_end) : (j0 += NR) {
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
            }
        }
        // Right edge: columns left over after the last full NR-wide tile.
        var jt: usize = j_full;
        while (jt < n) : (jt += 1) {
            var r0: usize = rblk;
            while (r0 < r_end) : (r0 += MR) {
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

/// Goto-style blocked kernel: C is walked in MC x NC blocks whose K loop runs
/// in KC chunks, with the block's C tile held in a stack buffer between
/// chunks. For each (MC, NC, KC) block the A chunk (KC x MC doubles) and B
/// chunk (KC x NC doubles) are 4 KiB each - they stay in L1 across the block's
/// micro-tiles, so the strips are loaded once per block instead of once per
/// micro-tile. Every output still accumulates p = 0, 1, ..., k-1 in order
/// (the tile is loaded, updated by KC sequential FMAs and stored back), so the
/// result is bit-identical to the unblocked loop.
fn gemmBlocked(comptime MR: usize, a: [*]const f64, b: [*]const f64, c: [*]f64, m: usize, k: usize, n: usize, flags: u64) void {
    const trans_a = (flags & FLAG_TRANS_A) != 0;
    const trans_b = (flags & FLAG_TRANS_B) != 0;
    const accum = (flags & FLAG_ACCUM) != 0;
    const KC_BLK = 16;
    const RB = 4;
    const JB = 8;
    const MC = RB * MR;
    const NC = JB * NR;
    const m_full = m - (m % MR);
    const j_full = n - (n % NR);
    // Fixed NC-stride tile: every block is a whole number of MR x NR tiles
    // (m_full / j_full are multiples of MR / NR and MC / NC are too), so the
    // load/store loops unroll into plain vector moves with no runtime-length
    // copies (the blob is raw .text and cannot carry memcpy relocations).
    var tile: [MC * NC]f64 = undefined;

    var rblk: usize = 0;
    while (rblk < m_full) : (rblk += MC) {
        const mrows = @min(MC, m_full - rblk);
        var jblk: usize = 0;
        while (jblk < j_full) : (jblk += NC) {
            const ncols = @min(NC, j_full - jblk);
            var zr: usize = 0;
            while (zr < mrows) : (zr += MR) {
                var zc: usize = 0;
                while (zc < ncols) : (zc += NR) {
                    inline for (0..MR) |rr| {
                        inline for (0..NR) |jj| tile[(zr + rr) * NC + zc + jj] = zeroF64();
                    }
                }
            }

            var p0: usize = 0;
            while (p0 < k) : (p0 += KC_BLK) {
                const p_end = @min(p0 + KC_BLK, k);
                var r0: usize = 0;
                while (r0 < mrows) : (r0 += MR) {
                    var j0: usize = 0;
                    while (j0 < ncols) : (j0 += NR) {
                        var acc: [MR][NR]f64 = undefined;
                        inline for (0..MR) |rr| {
                            inline for (0..NR) |jj| {
                                acc[rr][jj] = tile[(r0 + rr) * NC + j0 + jj];
                            }
                        }
                        var p: usize = p0;
                        while (p < p_end) : (p += 1) {
                            var bv: [NR]f64 = undefined;
                            inline for (0..NR) |jj| bv[jj] = bAt(b, p, jblk + j0 + jj, k, n, trans_b);
                            inline for (0..MR) |rr| {
                                const av = aAt(a, rblk + r0 + rr, p, m, k, trans_a);
                                inline for (0..NR) |jj| {
                                    acc[rr][jj] = @mulAdd(f64, av, bv[jj], acc[rr][jj]);
                                }
                            }
                        }
                        inline for (0..MR) |rr| {
                            inline for (0..NR) |jj| {
                                tile[(r0 + rr) * NC + j0 + jj] = acc[rr][jj];
                            }
                        }
                    }
                }
            }

            // Write the block back into C, one MR x NR tile at a time.
            var r1: usize = 0;
            while (r1 < mrows) : (r1 += MR) {
                var j1: usize = 0;
                while (j1 < ncols) : (j1 += NR) {
                    inline for (0..MR) |rr| {
                        inline for (0..NR) |jj| {
                            const idx = (rblk + r1 + rr) * n + (jblk + j1 + jj);
                            const tv = tile[(r1 + rr) * NC + j1 + jj];
                            c[idx] = if (accum) tv + c[idx] else tv;
                        }
                    }
                }
            }
        }
    }
}

/// Edges outside the full MR x NR micro-tile grid: right-edge columns and
/// bottom-edge rows, scalar p = 0..k-1 accumulation.
fn gemmEdges(comptime MR: usize, a: [*]const f64, b: [*]const f64, c: [*]f64, m: usize, k: usize, n: usize, flags: u64) void {
    const trans_a = (flags & FLAG_TRANS_A) != 0;
    const trans_b = (flags & FLAG_TRANS_B) != 0;
    const accum = (flags & FLAG_ACCUM) != 0;
    const m_full = m - (m % MR);
    const j_full = n - (n % NR);
    var jt: usize = j_full;
    while (jt < n) : (jt += 1) {
        var r0: usize = 0;
        while (r0 < m_full) : (r0 += MR) {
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
    var rt: usize = m_full;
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
}

fn gemmCompute(a: [*]const f64, b: [*]const f64, c: [*]f64, m: usize, k: usize, n: usize, flags: u64) void {
    if ((flags & FLAG_TRANS_A) != 0) {
        gemmBlocked(8, a, b, c, m, k, n, flags);
        gemmEdges(8, a, b, c, m, k, n, flags);
    } else {
        gemmBlocked(4, a, b, c, m, k, n, flags);
        gemmEdges(4, a, b, c, m, k, n, flags);
    }
    asm volatile ("vzeroupper" ::: "memory");
}
