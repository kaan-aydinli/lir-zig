//! @win_attn_fwd_f64 compute path (scalar build, -mcpu=x86_64).
const core = @import("win_attn_core.zig");
const math = @import("win_attn_math.zig");

pub export fn lir_win_attn_fwd(q: [*]const f64, k: [*]const f64, v: [*]const f64, out: [*]f64, t_in: i64, dims: u64) callconv(.C) i64 {
    return core.entryFwd(entryFwd, q, k, v, out, t_in, dims);
}

fn entryFwd(q: [*]const f64, k: [*]const f64, v: [*]const f64, out: [*]f64, t_len: usize, d: usize, dqk: usize, win: usize) void {
    math.runFwd(false, q, k, v, out, t_len, d, dqk, win);
}
