//! The @ce_head_f64 computation, written once and instantiated twice: the
//! scalar build (`vector = false`, baseline SSE2) and the AVX2 build
//! (`vector = true`). Both run the exact same arithmetic in the exact same
//! order per output element - only the width of the j loop changes - so the
//! two blobs agree bit for bit (checked by the generator's test harness and by
//! the emitter's dispatch tests).
//!
//! `head` is [d, v] row-major: column j of the head for row t is
//! head[i*v + j], i = 0..d-1.
const std = @import("std");
const core = @import("ce_head_core.zig");
const math = @import("ce_head_math.zig");

const zeroF64 = core.zeroF64;
const fc = core.fc;
const isplat = core.isplat;

pub inline fn run(
    comptime vector: bool,
    h2: [*]const f64,
    head: [*]const f64,
    targets: [*]const i64,
    dhead: [*]f64,
    dh2: [*]f64,
    n_pos: usize,
    d: usize,
    v: usize,
    backward: bool,
) f64 {
    var logits: [core.V_MAX]f64 = undefined;
    var drow: [core.V_MAX]f64 = undefined;
    var total: f64 = zeroF64();
    const mx_init = fc(0xC1CDCD6500000000); // -1e9

    var t: usize = 0;
    while (t < n_pos) : (t += 1) {
        const hrow = h2 + t * d;
        const drow_h = dh2 + t * d;
        const sym = targets[t];

        // ── logits[j] = sum_i hrow[i] * head[i*v + j] ──────────────────
        if (vector) {
            var j: usize = 0;
            while (j + 4 <= v) : (j += 4) {
                var acc: @Vector(4, f64) = @splat(zeroF64());
                var i: usize = 0;
                while (i < d) : (i += 1) {
                    const hv: @Vector(4, f64) = @splat(hrow[i]);
                    const base = i * v + j;
                    const w: @Vector(4, f64) = .{ head[base], head[base + 1], head[base + 2], head[base + 3] };
                    acc = acc + hv * w;
                }
                inline for (0..4) |lane| logits[j + lane] = acc[lane];
            }
            while (j < v) : (j += 1) {
                var a: f64 = zeroF64();
                var i: usize = 0;
                while (i < d) : (i += 1) {
                    a = a + hrow[i] * head[i * v + j];
                }
                logits[j] = a;
            }
        } else {
            var j: usize = 0;
            while (j < v) : (j += 1) {
                var a: f64 = zeroF64();
                var i: usize = 0;
                while (i < d) : (i += 1) {
                    a = a + hrow[i] * head[i * v + j];
                }
                logits[j] = a;
            }
        }

        // ── max shift, exp, denominator ────────────────────────────────
        var mx: f64 = mx_init;
        var j2: usize = 0;
        while (j2 < v) : (j2 += 1) {
            if (logits[j2] > mx) mx = logits[j2];
        }
        var den: f64 = zeroF64();
        if (vector) {
            var j: usize = 0;
            while (j + 4 <= v) : (j += 4) {
                const x: @Vector(4, f64) = .{ logits[j] - mx, logits[j + 1] - mx, logits[j + 2] - mx, logits[j + 3] - mx };
                const e = math.expVec4(x);
                inline for (0..4) |lane| {
                    logits[j + lane] = e[lane];
                    den = den + e[lane];
                }
            }
            while (j < v) : (j += 1) {
                const e = math.expScalar(logits[j] - mx);
                logits[j] = e;
                den = den + e;
            }
        } else {
            var j: usize = 0;
            while (j < v) : (j += 1) {
                const e = math.expScalar(logits[j] - mx);
                logits[j] = e;
                den = den + e;
            }
        }
        if (den <= zeroF64()) den = fc(0x3FF0000000000000);

        // ── cross-entropy of the target symbol ─────────────────────────
        const in_range = sym >= 0 and @as(u64, @intCast(sym)) < @as(u64, @intCast(v));
        var p_sym: f64 = zeroF64();
        if (in_range) {
            p_sym = logits[@intCast(sym)] / den;
        }
        if (p_sym > zeroF64()) {
            total = total + (zeroF64() - math.log2Scalar(p_sym));
        }

        // ── backward ───────────────────────────────────────────────────
        if (backward) {
            var j3: usize = 0;
            while (j3 < v) : (j3 += 1) {
                drow[j3] = logits[j3] / den;
            }
            if (in_range) {
                drow[@intCast(sym)] = drow[@intCast(sym)] - fc(0x3FF0000000000000);
            }
            var i: usize = 0;
            while (i < d) : (i += 1) {
                const hv = hrow[i];
                var s: f64 = zeroF64();
                const hbase = i * v;
                var j: usize = 0;
                if (vector) {
                    while (j + 4 <= v) : (j += 4) {
                        const dv: @Vector(4, f64) = .{ drow[j], drow[j + 1], drow[j + 2], drow[j + 3] };
                        const w: @Vector(4, f64) = .{ head[hbase + j], head[hbase + j + 1], head[hbase + j + 2], head[hbase + j + 3] };
                        const prod = dv * w;
                        inline for (0..4) |lane| s = s + prod[lane];
                        const hv4: @Vector(4, f64) = @splat(hv);
                        const upd = dv * hv4;
                        inline for (0..4) |lane| dhead[hbase + j + lane] = dhead[hbase + j + lane] + upd[lane];
                    }
                }
                while (j < v) : (j += 1) {
                    const dj = drow[j];
                    s = s + dj * head[hbase + j];
                    dhead[hbase + j] = dhead[hbase + j] + hv * dj;
                }
                drow_h[i] = drow_h[i] + s;
            }
        }
    }
    return total;
}
