//! Native kernel blobs for the freestanding x86-64 backend (SSE2 baseline + AVX2+FMA split, same as @ce_head_f64).
//! Regenerate with `python3 tools/gen_native_blobs.py`.

pub const dwconv1d_fwd_avx2_text = @embedFile("dwconv1d_fwd_avx2_text.bin");
pub const dwconv1d_fwd_scalar_text = @embedFile("dwconv1d_fwd_scalar_text.bin");
pub const dwconv1d_bwd_avx2_text = @embedFile("dwconv1d_bwd_avx2_text.bin");
pub const dwconv1d_bwd_scalar_text = @embedFile("dwconv1d_bwd_scalar_text.bin");

pub const dwconv1d_fwd_avx2_len: usize = 3198;
pub const dwconv1d_fwd_scalar_len: usize = 717;
pub const dwconv1d_bwd_avx2_len: usize = 1173;
pub const dwconv1d_bwd_scalar_len: usize = 697;

comptime {
    if (dwconv1d_fwd_avx2_text.len != dwconv1d_fwd_avx2_len) @compileError("dwconv1d_fwd_avx2_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    if (dwconv1d_fwd_scalar_text.len != dwconv1d_fwd_scalar_len) @compileError("dwconv1d_fwd_scalar_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    if (dwconv1d_bwd_avx2_text.len != dwconv1d_bwd_avx2_len) @compileError("dwconv1d_bwd_avx2_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    if (dwconv1d_bwd_scalar_text.len != dwconv1d_bwd_scalar_len) @compileError("dwconv1d_bwd_scalar_text.bin length changed — regenerate with tools/gen_native_blobs.py");
}
