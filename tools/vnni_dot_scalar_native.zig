//! @vnni_dot_u8_i8 fallback for x86-64 without AVX-512_VNNI.
//!
//! Compiled at `-mcpu=x86_64` into its own blob. This is the blob that must
//! contain zero VEX instructions — checked by objdump in
//! tools/gen_native_blobs.py on every regeneration. The accumulation wraps
//! in i32 exactly like the hardware `vpdpbusd` accumulator, so this scalar
//! path and the AVX-512_VNNI blob agree bit for bit on every input,
//! including sums that overflow i32.
pub export fn lir_vnni_dot_u8_i8(
    x: [*]const u8,
    w: [*]const i8,
    n_in: i64,
) callconv(.c) i32 {
    // Callers (the emitter) reject n < 0 before dispatch; clamp defensively
    // so a hand-entered blob can never walk backwards.
    if (n_in <= 0) return 0;
    const n: usize = @intCast(n_in);
    var acc: i32 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        acc +%= @as(i32, x[i]) *% @as(i32, w[i]);
    }
    return acc;
}
