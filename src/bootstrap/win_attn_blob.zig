//! Native kernel blobs for the freestanding x86-64 backend (SSE2 baseline + AVX2+FMA split, same as @ce_head_f64).
//! Regenerate with `python3 tools/gen_native_blobs.py`.

pub const win_attn_fwd_avx2_text = @embedFile("win_attn_fwd_avx2_text.bin");
pub const win_attn_fwd_scalar_text = @embedFile("win_attn_fwd_scalar_text.bin");
pub const win_attn_bwd_avx2_text = @embedFile("win_attn_bwd_avx2_text.bin");
pub const win_attn_bwd_scalar_text = @embedFile("win_attn_bwd_scalar_text.bin");

pub const win_attn_fwd_avx2_len: usize = 1980;
pub const win_attn_fwd_scalar_len: usize = 1784;
pub const win_attn_bwd_avx2_len: usize = 3910;
pub const win_attn_bwd_scalar_len: usize = 3419;

comptime {
    if (win_attn_fwd_avx2_text.len != win_attn_fwd_avx2_len) @compileError("win_attn_fwd_avx2_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    if (win_attn_fwd_scalar_text.len != win_attn_fwd_scalar_len) @compileError("win_attn_fwd_scalar_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    if (win_attn_bwd_avx2_text.len != win_attn_bwd_avx2_len) @compileError("win_attn_bwd_avx2_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    if (win_attn_bwd_scalar_text.len != win_attn_bwd_scalar_len) @compileError("win_attn_bwd_scalar_text.bin length changed — regenerate with tools/gen_native_blobs.py");
}
