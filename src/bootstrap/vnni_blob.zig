//! Native @vnni_dot_u8_i8 kernel blobs for the freestanding x86-64 backend.
//!
//! Two blobs, same split as @gemm_f64 (see gemm_blob.zig for why the CPUID
//! dispatch lives in the emitter and not inside a blob):
//!
//!   `vnni_dot_avx512_text.bin`  built at -mcpu=x86_64_v4+avx512vnni, one
//!                              EVEX `vpdpbusd` per 64-byte group
//!   `vnni_dot_scalar_text.bin`  built at -mcpu=x86_64, 0 VEX instructions
//!
//! Regenerate both with `python3 tools/gen_native_blobs.py`, which asserts
//! 0 `.text` relocations on each and 0 VEX mnemonics on the baseline blob,
//! and rewrites the length constants below.

pub const vnni_dot_avx512_text = @embedFile("vnni_dot_avx512_text.bin");
pub const vnni_dot_scalar_text = @embedFile("vnni_dot_scalar_text.bin");

pub const vnni_dot_avx512_len: usize = 349;
pub const vnni_dot_scalar_len: usize = 219;

comptime {
    if (vnni_dot_avx512_text.len != vnni_dot_avx512_len) {
        @compileError("vnni_dot_avx512_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    }
    if (vnni_dot_scalar_text.len != vnni_dot_scalar_len) {
        @compileError("vnni_dot_scalar_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    }
}
