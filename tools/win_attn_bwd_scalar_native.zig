//! @win_attn_bwd_f64 compute path (scalar build, -mcpu=x86_64).
const core = @import("win_attn_core.zig");
const math = @import("win_attn_math.zig");

pub export fn lir_win_attn_bwd(ptrs: [*]const i64, t_in: i64, dims: u64) callconv(.c) i64 {
    return core.entryBwd(entryBwd, ptrs, t_in, dims);
}

fn entryBwd(q: [*]const f64, k: [*]const f64, v: [*]const f64, datt: [*]const f64, dq: [*]f64, dk: [*]f64, dv: [*]f64, t_len: usize, d: usize, dqk: usize, win: usize) void {
    math.runBwd(false, q, k, v, datt, dq, dk, dv, t_len, d, dqk, win);
}
