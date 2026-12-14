//! @dwconv1d_bwd_f64 compute path (avx2 build, -mcpu=x86_64_v3).
const core = @import("dwconv1d_core.zig");
const math = @import("dwconv1d_math.zig");

pub export fn lir_dwconv1d_bwd(x: [*]const f64, w: [*]const f64, dout: [*]const f64, dx: [*]f64, dw: [*]f64, t_in: i64, packed_in: u64) callconv(.C) i64 {
    return core.entryBwd(entryBwd, x, w, dout, dx, dw, t_in, packed_in);
}

fn entryBwd(x: [*]const f64, w: [*]const f64, dout: [*]const f64, dx: [*]f64, dw: [*]f64, t_len: usize, d: usize, win: usize) void {
    math.runBwd(true, x, w, dout, dx, dw, t_len, d, win);
}
