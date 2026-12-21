//! @swiglu_bwd_f64 compute path (avx2 build, -mcpu=x86_64_v3).
const core = @import("swiglu_core.zig");
const math = @import("swiglu_math.zig");

pub export fn lir_swiglu_bwd(da: [*]const f64, g: [*]const f64, u: [*]const f64, dg: [*]f64, du: [*]f64, n_in: i64) callconv(.c) i64 {
    return core.entryBwd(entryBwd, da, g, u, dg, du, n_in);
}

fn entryBwd(da: [*]const f64, g: [*]const f64, u: [*]const f64, dg: [*]f64, du: [*]f64, n: usize) void {
    math.runBwd(true, da, g, u, dg, du, n);
}
