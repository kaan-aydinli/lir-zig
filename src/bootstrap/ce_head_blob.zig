//! Native @ce_head_f64 kernel blobs for the freestanding x86-64 backend.
//!
//! Two blobs of one source, same split as @gemm_f64: the emitter's cached
//! CPUID+XGETBV probe picks the AVX2 blob or the SSE2-baseline fallback.
//!
//! Regenerate both with `python3 tools/gen_native_blobs.py`, which also
//! asserts 0 `.text` relocations on each and 0 VEX mnemonics on every baseline
//! blob, and rewrites the length constants below.

pub const ce_head_avx2_text = @embedFile("ce_head_avx2_text.bin");
pub const ce_head_scalar_text = @embedFile("ce_head_scalar_text.bin");

pub const ce_head_avx2_len: usize = 4711;
pub const ce_head_scalar_len: usize = 2668;

comptime {
    if (ce_head_avx2_text.len != ce_head_avx2_len) {
        @compileError("ce_head_avx2_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    }
    if (ce_head_scalar_text.len != ce_head_scalar_len) {
        @compileError("ce_head_scalar_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    }
}
