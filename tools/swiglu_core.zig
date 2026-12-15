//! Shared validation for @swiglu_fwd_f64 / @swiglu_bwd_f64, compiled into two
//! blobs each (SSE2 baseline + AVX2+FMA), same split as @ce_head_f64.
//!
//! Forward:  out[i] = silu(g[i]) * u[i],   silu(x) = x * sigmoid(x)
//! Backward: dg[i]  = da[i] * u[i] * dsilu(g[i])
//!           du[i]  = da[i] * silu(g[i])
//!           dsilu(x) = s * (1 + x * (1 - s)), s = sigmoid(x)
//!
//! sigmoid is the same shape as `mt4_sigmoid` in metron_v4_decoder.lir: one
//! exp of -|x|, 1/(1+e) when x >= 0, e/(1+e) when x < 0.
//!
//! Nothing here returns a value (the builtins return i64 0); the observable
//! behaviour is the written outputs and the trap on an invalid call.
const std = @import("std");

pub inline fn trap() noreturn {
    asm volatile ("ud2" ::: "memory");
    unreachable;
}

fn overlaps(alo: usize, ahi: usize, blo: usize, bhi: usize) bool {
    return alo < bhi and blo < ahi;
}

inline fn checkSpan(ptr: usize, elems: usize) void {
    if (elems > (std.math.maxInt(usize) >> 3)) trap();
    const bytes = elems * 8;
    if (bytes != 0 and ptr > std.math.maxInt(usize) - bytes) trap();
}

pub inline fn entryFwd(
    comptime runFwd: anytype,
    g_in: [*]const f64,
    u_in: [*]const f64,
    out_in: [*]f64,
    n_in: i64,
) i64 {
    if (n_in < 0) trap();
    const n: usize = @intCast(n_in);
    checkSpan(@intFromPtr(g_in), n);
    checkSpan(@intFromPtr(u_in), n);
    checkSpan(@intFromPtr(out_in), n);
    if (n != 0) {
        const olo = @intFromPtr(out_in);
        const ohi = olo + n * 8;
        if (overlaps(olo, ohi, @intFromPtr(g_in), @intFromPtr(g_in) + n * 8)) trap();
        if (overlaps(olo, ohi, @intFromPtr(u_in), @intFromPtr(u_in) + n * 8)) trap();
    }
    if (n != 0) runFwd(g_in, u_in, out_in, n);
    return 0;
}

pub inline fn entryBwd(
    comptime runBwd: anytype,
    da_in: [*]const f64,
    g_in: [*]const f64,
    u_in: [*]const f64,
    dg_in: [*]f64,
    du_in: [*]f64,
    n_in: i64,
) i64 {
    if (n_in < 0) trap();
    const n: usize = @intCast(n_in);
    checkSpan(@intFromPtr(da_in), n);
    checkSpan(@intFromPtr(g_in), n);
    checkSpan(@intFromPtr(u_in), n);
    checkSpan(@intFromPtr(dg_in), n);
    checkSpan(@intFromPtr(du_in), n);
    if (n != 0) {
        const bytes = n * 8;
        const ins = [_]usize{ @intFromPtr(da_in), @intFromPtr(g_in), @intFromPtr(u_in) };
        const outs = [_]usize{ @intFromPtr(dg_in), @intFromPtr(du_in) };
        for (outs, 0..) |o, oi| {
            for (ins) |inp| {
                if (overlaps(o, o + bytes, inp, inp + bytes)) trap();
            }
            for (outs[oi + 1 ..]) |o2| {
                if (overlaps(o, o + bytes, o2, o2 + bytes)) trap();
            }
        }
    }
    if (n != 0) runBwd(da_in, g_in, u_in, dg_in, du_in, n);
    return 0;
}
