//! @ce_head_f64 compute path for AVX2+FMA CPUs.
//!
//! Compiled at `-mcpu=x86_64_v3` into its own blob; the emitter only jumps here
//! after `__lir_check_avx2_fma` has confirmed OSXSAVE, XGETBV YMM state, FMA
//! and AVX2 at run time.
const core = @import("ce_head_core.zig");
const compute = @import("ce_head_compute.zig");

pub export fn lir_ce_head_f64(
    h2: [*]const f64,
    head: [*]const f64,
    targets: [*]const i64,
    dhead: [*]f64,
    dh2: [*]f64,
    n_pos_in: i64,
    meta: u64,
) callconv(.C) f64 {
    return core.entry(entryAvx2, h2, head, targets, dhead, dh2, n_pos_in, meta);
}

fn entryAvx2(
    h2: [*]const f64,
    head: [*]const f64,
    targets: [*]const i64,
    dhead: [*]f64,
    dh2: [*]f64,
    n_pos: usize,
    d: usize,
    v: usize,
    backward: bool,
) f64 {
    return compute.run(true, h2, head, targets, dhead, dh2, n_pos, d, v, backward);
}
