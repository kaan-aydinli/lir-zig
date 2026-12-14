//! Shared validation for @dwconv1d_fwd_f64 / @dwconv1d_bwd_f64.
//!
//! Forward args (SysV): rdi=x, rsi=w, rdx=out, rcx=t_len, r8=d, r9=win.
//! Backward args: rdi=x, rsi=w, rdx=dout, rcx=dx, r8=dw, r9=t_len, [rsp+8]=packed_in
//! where packed_in = d | (win << 32).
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

inline fn mulUsize(a: usize, b: usize) usize {
    const r = a *% b;
    if (b != 0 and r / b != a) trap();
    return r;
}

pub inline fn entryFwd(
    comptime runFwd: anytype,
    x_in: [*]const f64,
    w_in: [*]const f64,
    out_in: [*]f64,
    t_in: i64,
    d_in: i64,
    win_in: i64,
) i64 {
    if (t_in < 0) trap();
    if (d_in <= 0 or win_in <= 0 or win_in > 64) trap();
    const d: usize = @intCast(d_in);
    const win: usize = @intCast(win_in);
    const t_len: usize = @intCast(t_in);
    const x_elems = mulUsize(t_len, d);
    const w_elems = mulUsize(d, win);
    checkSpan(@intFromPtr(x_in), x_elems);
    checkSpan(@intFromPtr(w_in), w_elems);
    checkSpan(@intFromPtr(out_in), x_elems);
    if (x_elems != 0) {
        const xlo = @intFromPtr(out_in);
        const xhi = xlo + x_elems * 8;
        if (overlaps(xlo, xhi, @intFromPtr(x_in), @intFromPtr(x_in) + x_elems * 8)) trap();
        if (overlaps(xlo, xhi, @intFromPtr(w_in), @intFromPtr(w_in) + w_elems * 8)) trap();
    }
    if (x_elems != 0) runFwd(x_in, w_in, out_in, t_len, d, win);
    return 0;
}

pub inline fn entryBwd(
    comptime runBwd: anytype,
    x_in: [*]const f64,
    w_in: [*]const f64,
    dout_in: [*]const f64,
    dx_in: [*]f64,
    dw_in: [*]f64,
    t_in: i64,
    packed_in: u64,
) i64 {
    if ((packed_in >> 48) != 0) trap();
    if (t_in < 0) trap();
    const d_in: i64 = @intCast(packed_in & 0xFFFFFFFF);
    const win_in: i64 = @intCast((packed_in >> 32) & 0xFFFF);
    if (d_in <= 0 or win_in <= 0 or win_in > 64) trap();
    const d: usize = @intCast(d_in);
    const win: usize = @intCast(win_in);
    const t_len: usize = @intCast(t_in);
    const x_elems = mulUsize(t_len, d);
    const w_elems = mulUsize(d, win);
    checkSpan(@intFromPtr(x_in), x_elems);
    checkSpan(@intFromPtr(w_in), w_elems);
    checkSpan(@intFromPtr(dout_in), x_elems);
    checkSpan(@intFromPtr(dx_in), x_elems);
    checkSpan(@intFromPtr(dw_in), w_elems);
    if (x_elems != 0) {
        const xbytes = x_elems * 8;
        const wbytes = w_elems * 8;
        const ins = [_]usize{ @intFromPtr(x_in), @intFromPtr(w_in), @intFromPtr(dout_in) };
        const ins_bytes = [_]usize{ xbytes, wbytes, xbytes };
        const outs = [_]usize{ @intFromPtr(dx_in), @intFromPtr(dw_in) };
        const outs_bytes = [_]usize{ xbytes, wbytes };
        for (outs, 0..) |o, oi| {
            for (ins, 0..) |inp, ii| {
                if (overlaps(o, o + outs_bytes[oi], inp, inp + ins_bytes[ii])) trap();
            }
            for (outs[oi + 1 ..], oi + 1..) |o2, oi2| {
                if (overlaps(o, o + outs_bytes[oi], o2, o2 + outs_bytes[oi2])) trap();
            }
        }
    }
    if (x_elems != 0) runBwd(x_in, w_in, dout_in, dx_in, dw_in, t_len, d, win);
    return 0;
}
