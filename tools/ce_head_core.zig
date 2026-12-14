//! Shared validation for @ce_head_f64, compiled into two blobs.
//!
//! Same split as @gemm_f64: two builds of one source, one at `-mcpu=x86_64`
//! (SSE2 baseline) and one at `-mcpu=x86_64_v3` (AVX2+FMA), selected by the
//! emitter's cached CPUID+XGETBV probe. Each flavour defines `ceHeadCompute`;
//! this core is what they must agree on: the argument validation, the
//! aliasing rule for the backward outputs, and the `entry` wrapper.
//!
//! Argument order (SysV):
//!   rdi = h2       [n_pos, d] f64
//!   rsi = head     [d, v] row-major f64   (column j of the head is head[i*v+j])
//!   rdx = targets  [n_pos] i64 class indices
//!   rcx = dhead    [d, v] f64, written when backward
//!   r8  = dh2      [n_pos, d] f64, written when backward
//!   r9  = n_pos    i64
//!   [rsp+8] = meta u64 = v | d<<24 | backward<<48
//!
//! Returns the summed cross-entropy in bits (natural-log-2 based, i.e.
//! -log2(p_sym) per position), as an f64.
const std = @import("std");

pub const V_MAX: u64 = 512;

/// A 0.0 built from an integer so the compiler emits an xmm-clearing move
/// rather than loading from a constant pool, which would be a relocation.
pub inline fn zeroF64() f64 {
    return @bitCast(@as(u64, 0));
}

pub inline fn trap() noreturn {
    asm volatile ("ud2" ::: "memory");
    unreachable;
}

/// Constant-bits f64 load that compiles to `movabs` + `movq`, never a
/// constant-pool load (which would leave a `.text` relocation in the blob).
pub inline fn fc(comptime bits: u64) f64 {
    var r: u64 = undefined;
    asm ("movabs %[imm], %[r]"
        : [r] "=r" (r),
        : [imm] "i" (bits),
    );
    return @bitCast(r);
}

/// Integer splat for @Vector(4, u64) that avoids a constant pool.
pub inline fn isplat(comptime val: u64) @Vector(4, u64) {
    var r: u64 = undefined;
    asm ("movabs %[imm], %[r]"
        : [r] "=r" (r),
        : [imm] "i" (val),
    );
    return @splat(r);
}

fn overlaps(alo: usize, ahi: usize, blo: usize, bhi: usize) bool {
    return alo < bhi and blo < ahi;
}

/// Validate, then hand the arrays to the flavour's `ceHeadCompute`.
///
/// `compute` signature:
///   fn (h2: [*]const f64, head: [*]const f64, targets: [*]const i64,
///       dhead: [*]f64, dh2: [*]f64, n_pos: usize, d: usize, v: usize,
///       backward: bool) f64
pub inline fn entry(
    comptime compute: anytype,
    h2_in: [*]const f64,
    head_in: [*]const f64,
    targets_in: [*]const i64,
    dhead_in: [*]f64,
    dh2_in: [*]f64,
    n_pos_in: i64,
    meta: u64,
) f64 {
    if ((meta >> 49) != 0) trap();
    const v: u64 = meta & 0xFFFFFF;
    const d: u64 = (meta >> 24) & 0xFFFFFF;
    const backward = ((meta >> 48) & 1) != 0;
    if (v == 0 or d == 0 or v > V_MAX) trap();
    if (n_pos_in < 0) trap();

    const n_pos: usize = @intCast(n_pos_in);
    const d_us: usize = @intCast(d);
    const v_us: usize = @intCast(v);

    // Byte spans, each checked for 64-bit overflow before any pointer is
    // formed. `*%` is wrapping so the overflow test below is the only way one
    // of these can be wrong, and an element count above 2^60 makes `* 8`
    // wrap the span to something small.
    const h2_elems = @as(usize, n_pos) *% d_us;
    const head_elems = d_us *% v_us;
    if (d_us != 0 and h2_elems / d_us != n_pos) trap();
    if (d_us != 0 and head_elems / d_us != v_us) trap();
    const h2_bytes = h2_elems * 8;
    const head_bytes = head_elems * 8;
    const tgt_bytes = n_pos *% 8;

    if (h2_elems > (std.math.maxInt(usize) >> 3) or
        head_elems > (std.math.maxInt(usize) >> 3) or
        n_pos > (std.math.maxInt(usize) >> 3)) trap();

    // End-of-address-space wrap cannot be a real allocation.
    if (h2_bytes != 0 and @intFromPtr(h2_in) > std.math.maxInt(usize) - h2_bytes) trap();
    if (head_bytes != 0 and @intFromPtr(head_in) > std.math.maxInt(usize) - head_bytes) trap();
    if (tgt_bytes != 0 and @intFromPtr(targets_in) > std.math.maxInt(usize) - tgt_bytes) trap();

    if (backward) {
        const dhead_bytes = head_bytes;
        const dh2_bytes = h2_bytes;
        if (dhead_bytes != 0 and @intFromPtr(dhead_in) > std.math.maxInt(usize) - dhead_bytes) trap();
        if (dh2_bytes != 0 and @intFromPtr(dh2_in) > std.math.maxInt(usize) - dh2_bytes) trap();

        // dhead must not alias any input or dh2; dh2 must not alias any input.
        const dlo = @intFromPtr(dhead_in);
        const dhi = dlo + dhead_bytes;
        if (dhead_bytes != 0) {
            if (h2_bytes != 0 and overlaps(dlo, dhi, @intFromPtr(h2_in), @intFromPtr(h2_in) + h2_bytes)) trap();
            if (head_bytes != 0 and overlaps(dlo, dhi, @intFromPtr(head_in), @intFromPtr(head_in) + head_bytes)) trap();
            if (tgt_bytes != 0 and overlaps(dlo, dhi, @intFromPtr(targets_in), @intFromPtr(targets_in) + tgt_bytes)) trap();
            if (dh2_bytes != 0 and overlaps(dlo, dhi, @intFromPtr(dh2_in), @intFromPtr(dh2_in) + dh2_bytes)) trap();
        }
        const hlo = @intFromPtr(dh2_in);
        const hhi = hlo + dh2_bytes;
        if (dh2_bytes != 0) {
            if (h2_bytes != 0 and overlaps(hlo, hhi, @intFromPtr(h2_in), @intFromPtr(h2_in) + h2_bytes)) trap();
            if (head_bytes != 0 and overlaps(hlo, hhi, @intFromPtr(head_in), @intFromPtr(head_in) + head_bytes)) trap();
            if (tgt_bytes != 0 and overlaps(hlo, hhi, @intFromPtr(targets_in), @intFromPtr(targets_in) + tgt_bytes)) trap();
        }
    }

    if (n_pos == 0) return zeroF64();

    return compute(h2_in, head_in, targets_in, dhead_in, dh2_in, n_pos, d_us, v_us, backward);
}
