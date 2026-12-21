//! @gemm_f64 compute path for x86-64 without AVX2.
//!
//! Compiled at `-mcpu=x86_64` into its own blob. This is the fallback the
//! emitter selects when `__lir_check_avx2_fma` says no, and it is the blob that
//! must contain zero VEX instructions - checked by objdump in
//! tools/gen_native_blobs.py on every regeneration.
const std = @import("std");
const core = @import("gemm_core.zig");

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
) callconv(.c) i64 {
    return core.entry(gemmScalar, a, b, c, m_in, k_in, n_in, flags);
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

fn gemmCompute(a: [*]const f64, b: [*]const f64, c: [*]f64, m: usize, k: usize, n: usize, flags: u64) void {
    gemmScalar(a, b, c, m, k, n, flags);
}
