//! @dwconv1d_fwd_f64 compute path (avx2 build, -mcpu=x86_64_v3).
const core = @import("dwconv1d_core.zig");
const math = @import("dwconv1d_math.zig");

pub export fn lir_dwconv1d_fwd(x: [*]const f64, w: [*]const f64, out: [*]f64, t_in: i64, d_in: i64, win_in: i64) callconv(.C) i64 {
    return core.entryFwd(entryFwd, x, w, out, t_in, d_in, win_in);
}

fn entryFwd(x: [*]const f64, w: [*]const f64, out: [*]f64, t_len: usize, d: usize, win: usize) void {
    math.runFwd(true, x, w, out, t_len, d, win);
}
