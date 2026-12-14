//! Native @gemm_f64 kernel blob for the freestanding x86-64 backend.
//!
//! The native backend emits a standalone ELF with no libc, so it cannot call a
//! BLAS, and the repo forbids depending on one anyway. As with
//! `sha256_blob.zig`, the kernel is written once in Zig
//! (`tools/gemm_native.zig`), compiled position-independent, and shipped as a
//! `.text` blob the emitter copies verbatim into the runtime section and calls
//! through the `.gemm_f64_fn` relocation target.
//!
//! Regenerate with `tools/gen_gemm_blob.py` after any change to the kernel:
//!
//!     zig build-obj tools/gemm_native.zig -OReleaseFast -fPIC \
//!         -target x86_64-linux-gnu -mcpu=x86_64_v3 -fno-unwind-tables
//!     objcopy -O binary --only-section=.text tools/gemm_native.o /tmp/g_text.bin
//!     python3 tools/gen_gemm_blob.py /tmp/g_text.bin
//!
//! The blob has **zero `.text` relocations**, which is what lets it be copied
//! to an address chosen at link time. That constraint is not free: it is why
//! the kernel avoids `@memset` (LLVM turns it into a libc call) and why its
//! tile dimensions are compile-time constants (a runtime-width loop became a
//! memcpy + gather sequence). Both are recorded in
//! `ai/noema_v3/reports/phase2_step3_gemm.md`, because both were caught only
//! by checking `readelf -r` and would otherwise have produced a blob that
//! assembles and then jumps into unmapped memory.
//!
//! Correctness is pinned by unit tests in `src/bootstrap/tests.zig`: the
//! kernel is executed through a compiled LIR program that calls `@gemm_f64`
//! across all four flag combinations at shapes from 1x1 up to 256x256, plus the
//! trap cases. A stale or corrupt blob fails the build.
/// The kernel's `.text`, byte for byte. `expect` pins the length so a
/// regenerated binary that silently changes size fails the build instead of
/// shifting every relocation target in the output ELF.
pub const gemm_code = @embedFile("gemm_text.bin");

comptime {
    if (gemm_code.len != 17410) {
        @compileError("gemm_code size mismatch — regenerate the blob");
    }
}

pub fn code() []const u8 {
    return gemm_code;
}
