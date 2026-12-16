//! Native @gemm_f64 kernel blobs for the freestanding x86-64 backend.
//!
//! The native backend emits a standalone ELF with no libc, so it cannot call a
//! BLAS, and the repo forbids depending on one anyway. As with
//! `sha256_blob.zig`, the kernels are written once in Zig, compiled
//! position-independent, and shipped as `.text` blobs the emitter copies into
//! the runtime section.
//!
//! There are **two** blobs per kernel, not one. The kernel has to run on a CPU
//! without AVX2, and a single Zig function cannot hold both paths behind a
//! CPUID branch: LLVM emits VEX instructions in the prologue and for register
//! moves, so the `-mcpu=x86_64` build of a dispatch function is not baseline at
//! all (measured on the first version of this file: 1141 VEX instructions
//! before the first `cpuid`). The dispatch therefore lives in the emitter
//! (`__lir_check_avx2_fma` in kor/native.zig), which selects a whole blob:
//!
//!   `gemm_avx2_text.bin`    built at -mcpu=x86_64_v3, AVX2 + FMA
//!   `gemm_scalar_text.bin`  built at -mcpu=x86_64, SSE2 baseline, 0 VEX
//!
//! Regenerate both with `python3 tools/gen_native_blobs.py`, which also
//! asserts 0 `.text` relocations on each and 0 VEX mnemonics on every baseline
//! blob, and rewrites the length constants below.
//!
//! The zero-relocation constraint is not free: it is why the kernels avoid
//! `@memset` (LLVM turns it into a libc call) and why their tile dimensions
//! are compile-time constants (a runtime-width loop became a memcpy + gather
//! sequence). Both were caught only by checking `readelf -r` and would
//! otherwise have produced a blob that assembles and then jumps into unmapped
//! memory.

pub const gemm_avx2_text = @embedFile("gemm_avx2_text.bin");
pub const gemm_scalar_text = @embedFile("gemm_scalar_text.bin");

pub const gemm_avx2_len: usize = 27915;
pub const gemm_scalar_len: usize = 3183;

comptime {
    if (gemm_avx2_text.len != gemm_avx2_len) {
        @compileError("gemm_avx2_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    }
    if (gemm_scalar_text.len != gemm_scalar_len) {
        @compileError("gemm_scalar_text.bin length changed — regenerate with tools/gen_native_blobs.py");
    }
}
