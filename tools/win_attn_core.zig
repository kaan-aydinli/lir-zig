//! Shared validation for @win_attn_fwd_f64 / @win_attn_bwd_f64.
//!
//! dims = d | (dqk << 16) | (win << 32); bits above 47 trap, win <= 64.
//! Forward args: rdi=q, rsi=k, rdx=v, rcx=out, r8=t_len, r9=dims.
//! Backward args: rdi=ptrs ([7]i64: q,k,v,datt,dq,dk,dv), rsi=t_len, rdx=dims.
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

const Dims = struct { d: usize, dqk: usize, win: usize };

inline fn parseDims(dims: u64) Dims {
    if ((dims >> 48) != 0) trap();
    const d: usize = @intCast(dims & 0xFFFF);
    const dqk: usize = @intCast((dims >> 16) & 0xFFFF);
    const win: usize = @intCast((dims >> 32) & 0xFFFF);
    if (d == 0 or dqk == 0 or win == 0 or win > 64) trap();
    return .{ .d = d, .dqk = dqk, .win = win };
}

pub inline fn entryFwd(
    comptime runFwd: anytype,
    q_in: [*]const f64,
    k_in: [*]const f64,
    v_in: [*]const f64,
    out_in: [*]f64,
    t_in: i64,
    dims: u64,
) i64 {
    const dm = parseDims(dims);
    if (t_in < 0) trap();
    const t_len: usize = @intCast(t_in);
    const q_elems = mulUsize(t_len, dm.dqk);
    const v_elems = mulUsize(t_len, dm.d);
    checkSpan(@intFromPtr(q_in), q_elems);
    checkSpan(@intFromPtr(k_in), q_elems);
    checkSpan(@intFromPtr(v_in), v_elems);
    checkSpan(@intFromPtr(out_in), v_elems);
    if (v_elems != 0) {
        const vbytes = v_elems * 8;
        const qbytes = q_elems * 8;
        const olo = @intFromPtr(out_in);
        const ohi = olo + vbytes;
        if (overlaps(olo, ohi, @intFromPtr(q_in), @intFromPtr(q_in) + qbytes)) trap();
        if (overlaps(olo, ohi, @intFromPtr(k_in), @intFromPtr(k_in) + qbytes)) trap();
        if (overlaps(olo, ohi, @intFromPtr(v_in), @intFromPtr(v_in) + vbytes)) trap();
    }
    if (v_elems != 0) runFwd(q_in, k_in, v_in, out_in, t_len, dm.d, dm.dqk, dm.win);
    return 0;
}

pub inline fn entryBwd(
    comptime runBwd: anytype,
    ptrs_in: [*]const i64,
    t_in: i64,
    dims: u64,
) i64 {
    const dm = parseDims(dims);
    if (t_in < 0) trap();
    const t_len: usize = @intCast(t_in);
    checkSpan(@intFromPtr(ptrs_in), 7);
    const q_in: [*]const f64 = @ptrFromInt(@as(usize, @bitCast(ptrs_in[0])));
    const k_in: [*]const f64 = @ptrFromInt(@as(usize, @bitCast(ptrs_in[1])));
    const v_in: [*]const f64 = @ptrFromInt(@as(usize, @bitCast(ptrs_in[2])));
    const datt_in: [*]const f64 = @ptrFromInt(@as(usize, @bitCast(ptrs_in[3])));
    const dq_in: [*]f64 = @ptrFromInt(@as(usize, @bitCast(ptrs_in[4])));
    const dk_in: [*]f64 = @ptrFromInt(@as(usize, @bitCast(ptrs_in[5])));
    const dv_in: [*]f64 = @ptrFromInt(@as(usize, @bitCast(ptrs_in[6])));
    const q_elems = mulUsize(t_len, dm.dqk);
    const v_elems = mulUsize(t_len, dm.d);
    checkSpan(@intFromPtr(q_in), q_elems);
    checkSpan(@intFromPtr(k_in), q_elems);
    checkSpan(@intFromPtr(v_in), v_elems);
    checkSpan(@intFromPtr(datt_in), v_elems);
    checkSpan(@intFromPtr(dq_in), q_elems);
    checkSpan(@intFromPtr(dk_in), q_elems);
    checkSpan(@intFromPtr(dv_in), v_elems);
    if (v_elems != 0) {
        const qbytes = q_elems * 8;
        const vbytes = v_elems * 8;
        const ins = [_]usize{ @intFromPtr(q_in), @intFromPtr(k_in), @intFromPtr(v_in), @intFromPtr(datt_in) };
        const ins_bytes = [_]usize{ qbytes, qbytes, vbytes, vbytes };
        const outs = [_]usize{ @intFromPtr(dq_in), @intFromPtr(dk_in), @intFromPtr(dv_in) };
        const outs_bytes = [_]usize{ qbytes, qbytes, vbytes };
        for (outs, 0..) |o, oi| {
            for (ins, 0..) |inp, ii| {
                if (overlaps(o, o + outs_bytes[oi], inp, inp + ins_bytes[ii])) trap();
            }
            for (outs[oi + 1 ..], oi + 1..) |o2, oi2| {
                if (overlaps(o, o + outs_bytes[oi], o2, o2 + outs_bytes[oi2])) trap();
            }
        }
    }
    if (v_elems != 0) runBwd(q_in, k_in, v_in, datt_in, dq_in, dk_in, dv_in, t_len, dm.d, dm.dqk, dm.win);
    return 0;
}
