//! Native @swiglu_fwd_f64 / @swiglu_bwd_f64 kernel blobs for the freestanding
//! x86-64 backend. Same split as @ce_head_f64: the emitter's cached
//! CPUID+XGETBV probe picks the AVX2 blob or the SSE2-baseline fallback.
//!
//! Regenerate with `python3 tools/gen_native_blobs.py`, which asserts 0 `.text`
//! relocations and 0 VEX mnemonics on every baseline blob and rewrites the
//! length constants below.

pub const swiglu_fwd_avx2_text = @embedFile("swiglu_fwd_avx2_text.bin");
pub const swiglu_fwd_scalar_text = @embedFile("swiglu_fwd_scalar_text.bin");
pub const swiglu_bwd_avx2_text = @embedFile("swiglu_bwd_avx2_text.bin");
pub const swiglu_bwd_scalar_text = @embedFile("swiglu_bwd_scalar_text.bin");

pub const swiglu_fwd_avx2_len: usize = 2011;
pub const swiglu_fwd_scalar_len: usize = 808;
pub const swiglu_bwd_avx2_len: usize = 2612;
pub const swiglu_bwd_scalar_len: usize = 1009;

comptime {
    if (swiglu_fwd_avx2_text.len != swiglu_fwd_avx2_len) {
        @compileError("swiglu_fwd_avx2_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    }
    if (swiglu_fwd_scalar_text.len != swiglu_fwd_scalar_len) {
        @compileError("swiglu_fwd_scalar_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    }
    if (swiglu_bwd_avx2_text.len != swiglu_bwd_avx2_len) {
        @compileError("swiglu_bwd_avx2_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    }
    if (swiglu_bwd_scalar_text.len != swiglu_bwd_scalar_len) {
        @compileError("swiglu_bwd_scalar_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    }
}
