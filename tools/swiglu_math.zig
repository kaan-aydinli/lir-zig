//! SwiGLU forward/backward compute, built on the shared exp series from
//! ce_head_math.zig. Compiled twice (SSE2 baseline + AVX2+FMA), same split as
//! @ce_head_f64, and both flavours must agree bit for bit.
//!
//! The scalar and vector paths run the exact same arithmetic element by
//! element: the vector path only widens the loop over the independent elements
//! of `n`, never reassociates a reduction (there is none here - every element
//! is independent), so the two builds produce identical bits for every index.
const std = @import("std");
const core = @import("ce_head_core.zig");
const math = @import("ce_head_math.zig");

const zeroF64 = core.zeroF64;
const fc = core.fc;

const F_ONE = 0x3FF0000000000000;

/// sigmoid(x) with the same shape as `mt4_sigmoid` in metron_v4_decoder.lir:
/// one exp of -|x|, numerator 1 when x >= 0 and e when x < 0.
///
/// |x| is computed with a compare-and-select rather than a bit mask: the mask
/// form compiles to `andpd` with a 16-byte constant-pool load, which is a
/// `.text` relocation the blob cannot carry.
inline fn sigmoidScalar(x: f64) f64 {
    var ax = x;
    if (x < zeroF64()) ax = zeroF64() - x;
    const e = math.expScalar(zeroF64() - ax);
    const den = fc(F_ONE) + e;
    if (x >= zeroF64()) return fc(F_ONE) / den;
    return e / den;
}

inline fn sigmoidVec4(x: @Vector(4, f64)) @Vector(4, f64) {
    const zero: @Vector(4, f64) = @splat(zeroF64());
    const ax = @select(f64, x < zero, zero - x, x);
    const one: @Vector(4, f64) = @splat(fc(F_ONE));
    const e = math.expVec4(zero - ax);
    const den = one + e;
    const ge = x >= zero;
    return @select(f64, ge, one / den, e / den);
}

/// silu(x) = x * sigmoid(x)
inline fn siluScalar(x: f64) f64 {
    return x * sigmoidScalar(x);
}

inline fn siluVec4(x: @Vector(4, f64)) @Vector(4, f64) {
    return x * sigmoidVec4(x);
}

pub inline fn runFwd(
    comptime vector: bool,
    g: [*]const f64,
    u: [*]const f64,
    out: [*]f64,
    n: usize,
) void {
    if (vector) {
        var i: usize = 0;
        while (i + 4 <= n) : (i += 4) {
            const gv: @Vector(4, f64) = .{ g[i], g[i + 1], g[i + 2], g[i + 3] };
            const uv: @Vector(4, f64) = .{ u[i], u[i + 1], u[i + 2], u[i + 3] };
            const r = siluVec4(gv) * uv;
            inline for (0..4) |lane| out[i + lane] = r[lane];
        }
        while (i < n) : (i += 1) out[i] = siluScalar(g[i]) * u[i];
    } else {
        var i: usize = 0;
        while (i < n) : (i += 1) out[i] = siluScalar(g[i]) * u[i];
    }
}

pub inline fn runBwd(
    comptime vector: bool,
    da: [*]const f64,
    g: [*]const f64,
    u: [*]const f64,
    dg: [*]f64,
    du: [*]f64,
    n: usize,
) void {
    if (vector) {
        var i: usize = 0;
        while (i + 4 <= n) : (i += 4) {
            const dav: @Vector(4, f64) = .{ da[i], da[i + 1], da[i + 2], da[i + 3] };
            const gv: @Vector(4, f64) = .{ g[i], g[i + 1], g[i + 2], g[i + 3] };
            const uv: @Vector(4, f64) = .{ u[i], u[i + 1], u[i + 2], u[i + 3] };
            const one: @Vector(4, f64) = @splat(fc(F_ONE));
            const sg = sigmoidVec4(gv);
            // dg = da * u * (sg * (1 + g * (1 - sg)))
            const dsilu = sg * (one + gv * (one - sg));
            const dgr = dav * uv * dsilu;
            // du = da * (g * sg)
            const dur = dav * (gv * sg);
            inline for (0..4) |lane| {
                dg[i + lane] = dgr[lane];
                du[i + lane] = dur[lane];
            }
        }
        while (i < n) : (i += 1) {
            const dd = da[i];
            const ag = g[i];
            const au = u[i];
            const sg = sigmoidScalar(ag);
            dg[i] = dd * au * (sg * (fc(F_ONE) + ag * (fc(F_ONE) - sg)));
            du[i] = dd * (ag * sg);
        }
    } else {
        var i: usize = 0;
        while (i < n) : (i += 1) {
            const dd = da[i];
            const ag = g[i];
            const au = u[i];
            const sg = sigmoidScalar(ag);
            dg[i] = dd * au * (sg * (fc(F_ONE) + ag * (fc(F_ONE) - sg)));
            du[i] = dd * (ag * sg);
        }
    }
}
