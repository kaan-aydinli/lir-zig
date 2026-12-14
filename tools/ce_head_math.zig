//! Transcendental helpers shared by the two @ce_head_f64 kernel builds.
//!
//! No libm: the native backend emits a freestanding ELF and a blob cannot carry
//! a `.text` relocation, so `exp` and `log2` are the same series the LIR
//! reference (`mt4_exp`, `mt_log2_f`) runs. Bit-identical output across the
//! scalar blob, the AVX2 blob, the VM, and the C backend is the acceptance
//! gate (`max_abs_diff < 1e-9` on a fixture, and the blobs agree exactly).
//!
//! Every f64 constant goes through `fc(bits)`: a plain float literal becomes a
//! constant-pool load, which is a `.text` relocation the blob cannot carry.
const std = @import("std");
const core = @import("ce_head_core.zig");

const zeroF64 = core.zeroF64;
const fc = core.fc;

/// An integer the optimizer cannot constant-fold. Used for the series loop
/// bound: with a comptime 14, LLVM fully unrolls the loop and turns each
/// `@floatFromInt(k)` into a .rodata.cst8 load, which is a `.text` relocation
/// the blob cannot carry. Opaque bound -> `cvtsi2sd` stays in .text and the
/// recurrence runs in exactly the order `mt4_exp` does.
inline fn opaqueInt(v: i64) i64 {
    var r: i64 = undefined;
    asm ("movq %[v], %[r]"
        : [r] "=r" (r),
        : [v] "r" (v),
    );
    return r;
}

const F_ONE = 0x3FF0000000000000;
const F_TWO = 0x4000000000000000;
const F_700 = 0x4085E00000000000;
const F_N700 = 0xC085E00000000000;
const F_MAGIC = 0x4338000000000000; // 1.5 * 2^52, RNE magic
const F_INVLN2 = 0x3FF71547652B82FE;
const F_LN2 = 0x3FE62E42FEFA39EF;
const F_C1_3 = 0x3FD5555555555555;
const F_C1_5 = 0x3FC999999999999A;
const F_C1_7 = 0x3FC2492492492492;
const F_DBL_MAX = 0x7FEFFFFFFFFFFFFF;
const F_MIN_SUB = 0x0000000000000001;

/// 2^k as an f64 built from the exponent field, exact across the whole normal
/// range; subnormal and saturation handled explicitly. Same function as
/// `mt_pow2_int` in metron_v4_math.lir.
pub inline fn pow2Int(k: i64) f64 {
    if (k >= 1024) return fc(F_DBL_MAX);
    if (k < -1074) return zeroF64();
    if (k == -1074) return fc(F_MIN_SUB);
    if (k <= -1022) {
        const sh: u32 = @intCast(k + 1074);
        return @bitCast(@as(u64, 1) << @intCast(sh));
    }
    const e: u64 = @intCast(k + 1023);
    return @bitCast(e << 52);
}

/// floor(t) for |t| < 2^51 without a libm call or roundsd (the baseline
/// `-mcpu=x86_64` build is SSE2-only and `@floor` lowers to a libm call there,
/// which is a relocation). RNE via the 1.5*2^52 magic, then step down when the
/// nearest value overshot.
pub inline fn floorScalar(t: f64) f64 {
    const magic = fc(F_MAGIC);
    var r = (t + magic) - magic;
    if (r > t) r = r - fc(F_ONE);
    return r;
}

pub inline fn floorVec4(t: @Vector(4, f64)) @Vector(4, f64) {
    const magic: @Vector(4, f64) = @splat(fc(F_MAGIC));
    const one: @Vector(4, f64) = @splat(fc(F_ONE));
    var r = (t + magic) - magic;
    const mask = r > t;
    r = @select(f64, mask, r - one, r);
    return r;
}

/// exp(x): clamp to +-700, split x = k*ln2 + y with k = floor(x/ln2), 14-term
/// Taylor series in y, scale by 2^k. Same recurrence as `mt4_exp`.
pub inline fn expScalar(x: f64) f64 {
    var xc = x;
    if (xc > fc(F_700)) xc = fc(F_700);
    if (xc < fc(F_N700)) xc = fc(F_N700);
    const t = xc * fc(F_INVLN2);
    const lo_f = floorScalar(t);
    const frac = t - lo_f;
    const y = frac * fc(F_LN2);
    var term: f64 = fc(F_ONE);
    var s: f64 = fc(F_ONE);
    var k: i64 = 1;
    const n_terms = opaqueInt(14);
    while (k <= n_terms) : (k += 1) {
        term = term * y / @as(f64, @floatFromInt(k));
        s = s + term;
    }
    return s * pow2Int(@intFromFloat(lo_f));
}

/// Vector exp for 4 lanes; identical arithmetic to `expScalar` per lane so the
/// two builds still agree bit for bit.
pub inline fn expVec4(x: @Vector(4, f64)) @Vector(4, f64) {
    const lo_c: @Vector(4, f64) = @splat(fc(F_N700));
    const hi_c: @Vector(4, f64) = @splat(fc(F_700));
    const xc = @min(@max(x, lo_c), hi_c);
    const inv_ln2: @Vector(4, f64) = @splat(fc(F_INVLN2));
    const ln2: @Vector(4, f64) = @splat(fc(F_LN2));
    const t = xc * inv_ln2;
    const lo_f = floorVec4(t);
    const frac = t - lo_f;
    const y = frac * ln2;
    var term: @Vector(4, f64) = @splat(fc(F_ONE));
    var s: @Vector(4, f64) = @splat(fc(F_ONE));
    var k: i64 = 1;
    const n_terms = opaqueInt(14);
    while (k <= n_terms) : (k += 1) {
        const kf: @Vector(4, f64) = @splat(@as(f64, @floatFromInt(k)));
        term = term * y / kf;
        s = s + term;
    }
    const lo_i: @Vector(4, i64) = @intFromFloat(lo_f);
    var out: @Vector(4, f64) = undefined;
    inline for (0..4) |lane| {
        out[lane] = s[lane] * pow2Int(lo_i[lane]);
    }
    return out;
}

/// log2(x) for x > 0: exponent field + 3-term series in z = (m-1)/(m+1).
/// Same series as `mt_log2_f`.
pub inline fn log2Scalar(x: f64) f64 {
    if (x <= zeroF64()) return zeroF64();
    const b: u64 = @bitCast(x);
    var e: i64 = @as(i64, @intCast((b >> 52) & 2047)) - 1023;
    var m = x * pow2Int(0 - e);
    if (m < fc(F_ONE)) {
        m = m * fc(F_TWO);
        e = e - 1;
    }
    const z = (m - fc(F_ONE)) / (m + fc(F_ONE));
    const z2 = z * z;
    const z4 = z2 * z2;
    const z6 = z4 * z2;
    const l = fc(F_TWO) * z * (fc(F_ONE) + z2 * fc(F_C1_3) + z4 * fc(F_C1_5) + z6 * fc(F_C1_7)) * fc(F_INVLN2);
    return @as(f64, @floatFromInt(e)) + l;
}
