//! @dwconv1d_fwd_f64 / @dwconv1d_bwd_f64 compute.
//!
//! Forward: out[t*d + c] = sum_j x[(t-win+1+j)*d + c] * w[c*win + j] with the
//! window clamped to positions >= 0 (causal: zero pad on the left).
//! Backward accumulates into both dw and dx, the way the decoder's backward
//! loop does:
//!   dw[c*win + j] += sum_t x[(t-win+1+j)*d + c] * dout[t*d + c]
//!   dx[(t-win+1+j)*d + c] += dout[t*d + c] * w[c*win + j]
//! for every position >= 0 that the sum covers.
//!
//! The arithmetic of the scalar and vector builds is per output element
//! identical (no reduction is reassociated): the vector build only processes
//! 4 channels at once.
const std = @import("std");
const core = @import("ce_head_core.zig");

const zeroF64 = core.zeroF64;

pub inline fn runFwd(
    comptime vector: bool,
    x: [*]const f64,
    w: [*]const f64,
    out: [*]f64,
    t_len: usize,
    d: usize,
    win: usize,
) void {
    var t: usize = 0;
    while (t < t_len) : (t += 1) {
        if (vector) {
            var c: usize = 0;
            while (c + 4 <= d) : (c += 4) {
                var acc: @Vector(4, f64) = @splat(zeroF64());
                var j: usize = 0;
                while (j < win) : (j += 1) {
                    const back = @as(i64, @intCast(t)) - @as(i64, @intCast(win)) + 1 + @as(i64, @intCast(j));
                    var xv: @Vector(4, f64) = @splat(zeroF64());
                    if (back >= 0) {
                        const b: usize = @intCast(back);
                        xv = .{ x[b * d + c], x[b * d + c + 1], x[b * d + c + 2], x[b * d + c + 3] };
                    }
                    const wv: @Vector(4, f64) = .{ w[c * win + j], w[(c + 1) * win + j], w[(c + 2) * win + j], w[(c + 3) * win + j] };
                    acc = acc + xv * wv;
                }
                inline for (0..4) |lane| out[t * d + c + lane] = acc[lane];
            }
            while (c < d) : (c += 1) {
                var a: f64 = zeroF64();
                var j: usize = 0;
                while (j < win) : (j += 1) {
                    const back = @as(i64, @intCast(t)) - @as(i64, @intCast(win)) + 1 + @as(i64, @intCast(j));
                    var v: f64 = zeroF64();
                    if (back >= 0) v = x[@as(usize, @intCast(back)) * d + c];
                    a = a + v * w[c * win + j];
                }
                out[t * d + c] = a;
            }
        } else {
            var c: usize = 0;
            while (c < d) : (c += 1) {
                var a: f64 = zeroF64();
                var j: usize = 0;
                while (j < win) : (j += 1) {
                    const back = @as(i64, @intCast(t)) - @as(i64, @intCast(win)) + 1 + @as(i64, @intCast(j));
                    var v: f64 = zeroF64();
                    if (back >= 0) v = x[@as(usize, @intCast(back)) * d + c];
                    a = a + v * w[c * win + j];
                }
                out[t * d + c] = a;
            }
        }
    }
}

pub inline fn runBwd(
    comptime vector: bool,
    x: [*]const f64,
    w: [*]const f64,
    dout: [*]const f64,
    dx: [*]f64,
    dw: [*]f64,
    t_len: usize,
    d: usize,
    win: usize,
) void {
    _ = vector;
    var t: usize = 0;
    while (t < t_len) : (t += 1) {
        var c: usize = 0;
        while (c < d) : (c += 1) {
            const gc = dout[t * d + c];
            var j: usize = 0;
            while (j < win) : (j += 1) {
                const back = @as(i64, @intCast(t)) - @as(i64, @intCast(win)) + 1 + @as(i64, @intCast(j));
                var v: f64 = zeroF64();
                if (back >= 0) v = x[@as(usize, @intCast(back)) * d + c];
                const wi = c * win + j;
                dw[wi] = dw[wi] + v * gc;
                if (back >= 0) {
                    const bi: usize = @intCast(back);
                    dx[bi * d + c] = dx[bi * d + c] + w[wi] * gc;
                }
            }
        }
    }
}
