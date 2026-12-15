//! @ce_head_f64 compute path for x86-64 without AVX2.
//!
//! Compiled at `-mcpu=x86_64` into its own blob. This is the fallback the
//! emitter selects when `__lir_check_avx2_fma` says no, and it is the blob that
//! must contain zero VEX instructions - checked by objdump in
//! tools/gen_native_blobs.py on every regeneration.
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
    return core.entry(entryScalar, h2, head, targets, dhead, dh2, n_pos_in, meta);
}

fn entryScalar(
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
    return compute.run(false, h2, head, targets, dhead, dh2, n_pos, d, v, backward);
}
