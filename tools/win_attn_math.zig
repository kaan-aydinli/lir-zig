//! @win_attn_fwd_f64 / @win_attn_bwd_f64 compute.
//!
//! Single-head causal sliding-window attention with the decoder's exact
//! arithmetic: scores s = (q[t] . k[j]) * (1/sqrt(dqk)), max-shifted softmax
//! over the window, weighted sum of v; the backward recomputes the softmax and
//! accumulates dq/dk/dv the way mt4_backward_attn's loop does.
//!
//! Window <= 64, so the per-row score/prob scratch is a fixed-size stack array
//! (no allocation inside the blob, no `.text` relocation).
const std = @import("std");
const core = @import("ce_head_core.zig");
const math = @import("ce_head_math.zig");

const zeroF64 = core.zeroF64;
const fc = core.fc;

const F_ONE = 0x3FF0000000000000;
const F_NEG_BIG = 0xC1CDCD6500000000; // -1e9, the mx seed
const WIN_MAX: usize = 64;

/// 1/sqrt(n) via the hardware sqrt, the same value @sqrt gives in LIR/VM/C.
inline fn invSqrt(n: usize) f64 {
    const nf: f64 = @floatFromInt(n);
    const rt = @sqrt(nf);
    return fc(F_ONE) / rt;
}

pub inline fn runFwd(
    comptime vector: bool,
    q: [*]const f64,
    k: [*]const f64,
    v: [*]const f64,
    out: [*]f64,
    t_len: usize,
    d: usize,
    dqk: usize,
    win: usize,
) void {
    _ = vector;
    var score: [WIN_MAX]f64 = undefined;
    var prob: [WIN_MAX]f64 = undefined;
    const scale = invSqrt(dqk);
    var t: usize = 0;
    while (t < t_len) : (t += 1) {
        const from: usize = if (t + 1 > win) t + 1 - win else 0;
        const n = t - from + 1;
        var mx: f64 = fc(F_NEG_BIG);
        var j: usize = from;
        var c: usize = 0;
        while (j <= t) : ({
            j += 1;
            c += 1;
        }) {
            var s: f64 = zeroF64();
            var i: usize = 0;
            while (i < dqk) : (i += 1) {
                s = s + q[t * dqk + i] * k[j * dqk + i];
            }
            s = s * scale;
            score[c] = s;
            if (s > mx) mx = s;
        }
        var den: f64 = zeroF64();
        c = 0;
        while (c < n) : (c += 1) {
            const e = math.expScalar(score[c] - mx);
            prob[c] = e;
            den = den + e;
        }
        if (den <= zeroF64()) den = fc(F_ONE);
        var d3: usize = 0;
        while (d3 < d) : (d3 += 1) {
            var a: f64 = zeroF64();
            c = 0;
            while (c < n) : (c += 1) {
                a = a + (prob[c] / den) * v[(from + c) * d + d3];
            }
            out[t * d + d3] = a;
        }
    }
}

pub inline fn runBwd(
    comptime vector: bool,
    q: [*]const f64,
    k: [*]const f64,
    v: [*]const f64,
    datt: [*]const f64,
    dq: [*]f64,
    dk: [*]f64,
    dv: [*]f64,
    t_len: usize,
    d: usize,
    dqk: usize,
    win: usize,
) void {
    _ = vector;
    var score: [WIN_MAX]f64 = undefined;
    var prob: [WIN_MAX]f64 = undefined;
    var dp: [WIN_MAX]f64 = undefined;
    const scale = invSqrt(dqk);
    var t: usize = 0;
    while (t < t_len) : (t += 1) {
        const from: usize = if (t + 1 > win) t + 1 - win else 0;
        const n = t - from + 1;
        var mx: f64 = fc(F_NEG_BIG);
        var j: usize = from;
        var c: usize = 0;
        while (j <= t) : ({
            j += 1;
            c += 1;
        }) {
            var s: f64 = zeroF64();
            var ii: usize = 0;
            while (ii < dqk) : (ii += 1) {
                s = s + q[t * dqk + ii] * k[j * dqk + ii];
            }
            s = s * scale;
            score[c] = s;
            if (s > mx) mx = s;
        }
        var den: f64 = zeroF64();
        c = 0;
        while (c < n) : (c += 1) {
            const e = math.expScalar(score[c] - mx);
            prob[c] = e;
            den = den + e;
        }
        if (den <= zeroF64()) den = fc(F_ONE);
        c = 0;
        j = from;
        while (c < n) : ({
            c += 1;
            j += 1;
        }) {
            const pr = prob[c] / den;
            var d4: usize = 0;
            while (d4 < d) : (d4 += 1) {
                dv[j * d + d4] = dv[j * d + d4] + pr * datt[t * d + d4];
            }
        }
        var wsum: f64 = zeroF64();
        c = 0;
        while (c < n) : (c += 1) {
            var acc: f64 = zeroF64();
            var d5: usize = 0;
            const jj = from + c;
            while (d5 < d) : (d5 += 1) {
                acc = acc + datt[t * d + d5] * v[jj * d + d5];
            }
            dp[c] = acc;
            wsum = wsum + (prob[c] / den) * acc;
        }
        c = 0;
        while (c < n) : (c += 1) {
            const ds = (prob[c] / den) * (dp[c] - wsum);
            const jj = from + c;
            var ii4: usize = 0;
            while (ii4 < dqk) : (ii4 += 1) {
                dq[t * dqk + ii4] = dq[t * dqk + ii4] + ds * scale * k[jj * dqk + ii4];
                dk[jj * dqk + ii4] = dk[jj * dqk + ii4] + ds * scale * q[t * dqk + ii4];
            }
        }
    }
}
