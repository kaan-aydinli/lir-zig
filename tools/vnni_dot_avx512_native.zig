//! @vnni_dot_u8_i8 fast path for CPUs with AVX-512F + AVX-512_VNNI.
//!
//! Compiled at `-mcpu=x86_64_v4+avx512vnni` into its own blob and selected
//! by the emitter's CPUID dispatcher (`kor/native.zig`) only after leaf 7
//! reports both AVX512F (EBX bit 16) and AVX512_VNNI (EDX bit 11) and XGETBV
//! shows the OS enabled opmask/ZMM state — the same fail-closed shape as
//! the AVX2/FMA dispatchers. The contraction itself is one `vpdpbusd` per
//! 64-byte group of unsigned x signed byte products into i32 lanes;
//! `+%=` scalar tails keep the i32-wrapping semantics identical to the
//! scalar blob on every input, including i32-overflowing sums.
pub export fn lir_vnni_dot_u8_i8(
    x: [*]const u8,
    w: [*]const i8,
    n_in: i64,
) callconv(.c) i32 {
    if (n_in <= 0) return 0;
    const n: usize = @intCast(n_in);
    var acc: @Vector(16, i32) = @splat(0);
    var i: usize = 0;
    while (i + 64 <= n) : (i += 64) {
        const a: @Vector(64, u8) = @bitCast(x[i..][0..64].*);
        const b: @Vector(64, i8) = @bitCast(w[i..][0..64].*);
        // vpdpbusd acc, a, b: acc.dword[j] += sum of the low-order byte
        // products in group j (u8 activations x i8 weights, i32 lanes).
        asm volatile ("vpdpbusd %[b], %[a], %[acc]"
            : [acc] "+x" (acc),
            : [a] "x" (a),
              [b] "x" (b),
        );
    }
    var total: i32 = 0;
    for (0..16) |k| total +%= acc[k];
    while (i < n) : (i += 1) {
        total +%= @as(i32, x[i]) *% @as(i32, w[i]);
    }
    return total;
}
