//! @swiglu_fwd_f64 compute path (scalar build, -mcpu=x86_64).
const core = @import("swiglu_core.zig");
const math = @import("swiglu_math.zig");

pub export fn lir_swiglu_fwd(g: [*]const f64, u: [*]const f64, out: [*]f64, n_in: i64) callconv(.c) i64 {
    return core.entryFwd(entryFwd, g, u, out, n_in);
}

fn entryFwd(g: [*]const f64, u: [*]const f64, out: [*]f64, n: usize) void {
    math.runFwd(false, g, u, out, n);
}
