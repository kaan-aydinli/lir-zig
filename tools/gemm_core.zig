//! Shared validation for @gemm_f64, compiled into two blobs.
//!
//! The kernel has to run on a CPU without AVX2, so there are two builds of the
//! same source: one at `-mcpu=x86_64` (SSE2 baseline) and one at
//! `-mcpu=x86_64_v3` (AVX2+FMA). A single binary cannot hold both behind a
//! CPUID branch in Zig source, because LLVM emits VEX instructions in the
//! prologue and for register moves - the "baseline" build of a dispatch
//! function is therefore not baseline at all (measured: 1141 VEX instructions
//! before the first CPUID in the first version of this file). The dispatch
//! lives in the emitter instead (`__lir_check_avx2_fma` in ir_codegen.zig),
//! which picks a whole blob.
//!
//! Each flavour defines `fn gemmCompute(...)`; that is the only difference.
//! This core is what they must agree on: the argument validation, the byte-span
//! limit, and the aliasing rule.
const std = @import("std");

pub const FLAG_ACCUM: u64 = 1;
pub const FLAG_TRANS_A: u64 = 2;
pub const FLAG_TRANS_B: u64 = 4;

/// A 0.0 built from an integer so the compiler emits an xmm-clearing move
/// rather than loading from a constant pool, which would be a relocation.
pub inline fn zeroF64() f64 {
    return @bitCast(@as(u64, 0));
}

pub inline fn trap() noreturn {
    asm volatile ("ud2" ::: "memory");
    unreachable;
}

pub inline fn aAt(a: [*]const f64, r: usize, p: usize, m: usize, k: usize, trans_a: bool) f64 {
    return if (trans_a) a[p * m + r] else a[r * k + p];
}

pub inline fn bAt(b: [*]const f64, p: usize, j: usize, k: usize, n: usize, trans_b: bool) f64 {
    return if (trans_b) b[j * k + p] else b[p * n + j];
}

/// Validate, then hand the matrices to the flavour's `gemmCompute`.
pub inline fn entry(
    comptime gemmCompute: anytype,
    a: [*]const f64,
    b: [*]const f64,
    c: [*]f64,
    m_in: i64,
    k_in: i64,
    n_in: i64,
    flags: u64,
) i64 {
    // ── validation ────────────────────────────────────────────────────
    if ((flags & ~@as(u64, 7)) != 0) trap();
    if (m_in < 0 or k_in < 0 or n_in < 0) trap();

    const m: usize = @intCast(m_in);
    const k: usize = @intCast(k_in);
    const n: usize = @intCast(n_in);

    // Byte spans, each checked for 64-bit overflow before any pointer is
    // formed. `*%` is wrapping so the overflow test below is the only way one
    // of these can be wrong.
    const a_elems = if ((flags & FLAG_TRANS_A) != 0)
        k *% m
    else
        m *% k;
    const b_elems = if ((flags & FLAG_TRANS_B) != 0)
        n *% k
    else
        k *% n;
    const c_elems = m *% n;

    if (a_elems != 0 and a_elems / (if ((flags & FLAG_TRANS_A) != 0) @max(k, 1) else @max(m, 1)) != (if ((flags & FLAG_TRANS_A) != 0) m else k)) trap();
    if (b_elems != 0 and b_elems / (if ((flags & FLAG_TRANS_B) != 0) @max(n, 1) else @max(k, 1)) != (if ((flags & FLAG_TRANS_B) != 0) k else n)) trap();
    if (c_elems != 0 and c_elems / @max(m, 1) != n) trap();

    // An element count above 2^60 makes `* 8` wrap the 64-bit byte span to
    // something small. m = k = 1 << 31 is the case that matters: the product
    // 2^62 does not overflow, so an `imul` + `jo` check passes it, and
    // 2^62 * 8 == 0 mod 2^64. Trap before the shift rather than after.
    if (a_elems > (std.math.maxInt(usize) >> 3) or
        b_elems > (std.math.maxInt(usize) >> 3) or
        c_elems > (std.math.maxInt(usize) >> 3)) trap();

    const a_bytes = a_elems * 8;
    const b_bytes = b_elems * 8;
    const c_bytes = c_elems * 8;

    // ── aliasing ──────────────────────────────────────────────────────
    // Ranges are half-open; a zero-length range cannot overlap anything.
    // A byte span that pushes the end address past the top of the address
    // space cannot be a real allocation, and the wrapped end would make the
    // overlap test below compare against the wrong bound.
    if (a_bytes != 0 and @intFromPtr(a) > std.math.maxInt(usize) - a_bytes) trap();
    if (b_bytes != 0 and @intFromPtr(b) > std.math.maxInt(usize) - b_bytes) trap();
    if (c_bytes != 0 and @intFromPtr(c) > std.math.maxInt(usize) - c_bytes) trap();

    if (c_bytes != 0) {
        const c_lo = @intFromPtr(c);
        const c_hi = c_lo + c_bytes;
        if (a_bytes != 0) {
            const a_lo = @intFromPtr(a);
            const a_hi = a_lo + a_bytes;
            if (c_lo < a_hi and a_lo < c_hi) trap();
        }
        if (b_bytes != 0) {
            const b_lo = @intFromPtr(b);
            const b_hi = b_lo + b_bytes;
            if (c_lo < b_hi and b_lo < c_hi) trap();
        }
    }

    if (m == 0 or n == 0) return 0;
    if (k == 0) {
        if ((flags & FLAG_ACCUM) == 0) {
            // A plain store loop, not `@memset` and not an auto-vectorisable
            // pattern: LLVM recognised both of those and turned them into a
            // libc `memset` call, which is a `.text` relocation the blob
            // cannot carry. The byte-address walk below is opaque to it.
            var p_addr: usize = @intFromPtr(c);
            const end_addr = p_addr + c_bytes;
            while (p_addr < end_addr) : (p_addr += 8) {
                const slot: *f64 = @ptrFromInt(p_addr);
                slot.* = zeroF64();
            }
        }
        return 0;
    }

    if (m == 0 or n == 0) return 0;
    if (k == 0) {
        if ((flags & FLAG_ACCUM) == 0) {
            // A plain byte-address store loop, not `@memset` and not an
            // auto-vectorisable pattern: LLVM turned both of those into a
            // libc `memset` call, which is a `.text` relocation a
            // position-independent blob cannot carry.
            var p_addr: usize = @intFromPtr(c);
            const end_addr = p_addr + c_bytes;
            while (p_addr < end_addr) : (p_addr += 8) {
                const slot: *f64 = @ptrFromInt(p_addr);
                slot.* = zeroF64();
            }
        }
        return 0;
    }

    gemmCompute(a, b, c, m, k, n, flags);
    return 0;
}
