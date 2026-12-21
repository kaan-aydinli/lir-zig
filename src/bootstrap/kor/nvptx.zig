// ════════════════════════════════════════════════════════════════════════════
// NVPTX BACKEND — verified IRModule -> PTX text for Hopper sm_90a
// ════════════════════════════════════════════════════════════════════════════
//
// `lir build --target=nvptx-sm90a` emits PTX source (`.target sm_90a`); it
// never executes here — ptxas and the GPU driver compile it further. This is
// a deliberately documented subset, fail-closed outside it
// (error.UnsupportedNvptx), in the same spirit as the wasm32-wasi backend's
// documented exclusions:
//
//   * Uniform 64-bit vreg ABI: every IR vreg is a `.b64` register and every
//     parameter a `.param .u64`, exactly like the C11 bridge's uint64_t
//     model. f32/f64 values travel as their 64-bit patterns; float ops move
//     through `.f64` temporaries. Typed PTX params are future work.
//   * `@kernel` functions become `.visible .entry` launch roots (they may
//     not be called from device code), `@kernel(smem_max = N)` allocates a
//     file-scope `.shared` array of N bytes, and `@kernel(cluster = N)` is
//     recorded in a comment plus a `%clusterid.x` read at entry — cluster
//     *launch* configuration itself is the host launcher's job, as in CUDA.
//   * Arithmetic, comparisons, branches (SSA phi lowered to predicated
//     parallel copies on edges), 64-bit global loads/stores through pointer
//     params, calls between non-kernel functions, `@vnni_dot_u8_i8` (a PTX
//     helper function), and `@wgmma_m64n32k16_f32_f16` (a real
//     fence/mma_async/commit/wait sequence) are supported.
//   * Not supported (error, never a guess): host I/O and allocation
//     builtins, `addr_of`/`alloca`, indirect calls, the f64 GEMM-family
//     blob ops, threads/channels, and struct-value returns. Division and
//     remainder by zero emit a `trap;` guard so the Lir trap contract holds
//     on device; float-to-int conversions saturate like PTX `cvt` (the one
//     documented semantic difference from the host trap-on-overflow).

const std = @import("std");
const ir = @import("ir.zig");

const IRFn = ir.IRFn;
const IRInst = ir.IRInst;
const IRModule = ir.IRModule;

const MAX_TRACKED_CONSTS = 4096;
const MAX_VREGS = 8192;

const PhiMove = struct { dst: u16, src: u16 };

fn isValidPtxIdent(name: []const u8) bool {
    if (name.len == 0) return false;
    for (name, 0..) |c, i| {
        const alpha = (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z') or c == '_' or c == '$';
        const digit = c >= '0' and c <= '9';
        if (i == 0 and !alpha) return false;
        if (!alpha and !digit) return false;
    }
    return true;
}

fn fnName(module: *const IRModule, source: []const u8, fi: u32, buf: *[128]u8) []const u8 {
    const f = &module.fns[fi];
    const fsrc = module.sourceFor(f.source_id, source);
    if (@as(usize, f.name_start) + @as(usize, f.name_len) <= fsrc.len) {
        const name = fsrc[f.name_start..][0..f.name_len];
        if (isValidPtxIdent(name)) return name;
    }
    return std.fmt.bufPrint(buf, "lir_fn_{d}", .{fi}) catch "lir_fn";
}

fn collectEdgeMoves(f: *const IRFn, pred: u16, target: u16, out: *[128]PhiMove) usize {
    var n: usize = 0;
    if (target >= f.block_count) return 0;
    const blk = &f.blocks[target];
    for (0..blk.inst_count) |ii| {
        const inst = blk.insts[ii];
        if (inst.op != .phi) break;
        for (0..inst.arg_count) |ai| {
            if (inst.phi_blocks[ai] == pred and n < out.len) {
                out[n] = .{ .dst = inst.dest, .src = inst.args[ai] };
                n += 1;
                break;
            }
        }
    }
    return n;
}

/// Sequentializes one edge's phi moves (a parallel copy) into %v regs,
/// breaking cycles through the %t0 scratch register. `pred` is an optional
/// PTX predicate prefix (e.g. "@%p0 ") for conditional edges.
fn emitParallelCopy(w: anytype, moves: []PhiMove, pred: []const u8) !void {
    // Drop self-moves.
    var pending: [128]PhiMove = undefined;
    var pn: usize = 0;
    for (moves) |m| {
        if (m.dst != m.src and pn < pending.len) {
            pending[pn] = m;
            pn += 1;
        }
    }
    var guard: usize = 0;
    while (pn > 0) : (guard += 1) {
        if (guard > 4096) return error.UnsupportedNvptx;
        var progress = false;
        var i: usize = 0;
        while (i < pn) {
            const m = pending[i];
            var blocked = false;
            for (pending[0..pn]) |other| {
                if (other.dst == m.src) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) {
                try w.print("{s}mov.b64 %v{d}, %v{d};\n", .{ pred, m.dst, m.src });
                // remove i (order irrelevant)
                pending[i] = pending[pn - 1];
                pn -= 1;
                progress = true;
            } else {
                i += 1;
            }
        }
        if (!progress) {
            // Cycle: park one source in the scratch register.
            const m = pending[0];
            try w.print("{s}mov.b64 %t0, %v{d};\n", .{ pred, m.src });
            for (pending[0..pn]) |*other| {
                if (other.src == m.src) other.src = 0; // 0 encodes %t0 below
            }
            pending[0].src = 0;
            // Emit the parked copies now that the temp is safe: rewrite
            // src==0 as the temp register in the loop above by handling it
            // at print time.
            var j: usize = 0;
            while (j < pn) {
                const mm = pending[j];
                var blocked2 = false;
                for (pending[0..pn]) |other| {
                    if (other.dst == mm.src and mm.src != 0) {
                        blocked2 = true;
                        break;
                    }
                }
                if (!blocked2) {
                    if (mm.src == 0) {
                        try w.print("{s}mov.b64 %v{d}, %t0;\n", .{ pred, mm.dst });
                    } else {
                        try w.print("{s}mov.b64 %v{d}, %v{d};\n", .{ pred, mm.dst, mm.src });
                    }
                    pending[j] = pending[pn - 1];
                    pn -= 1;
                } else {
                    j += 1;
                }
            }
            if (pn > 0) {
                // Remaining moves wait for the temp to be consumed first in
                // a later round by re-emitting the cycle break; simplest
                // correct fallback: fail closed rather than guess.
                return error.UnsupportedNvptx;
            }
        }
    }
}

pub fn emitPtx(alloc: std.mem.Allocator, module: *const IRModule, source: []const u8) ![]u8 {
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(alloc);
    var aw: std.Io.Writer.Allocating = .init(alloc);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("// Generated by lir (ZigLIR bootstrap) — PTX for NVIDIA Hopper sm_90a.\n");
    try w.writeAll("// Uniform .b64 vreg ABI: see kor/nvptx.zig for the supported subset.\n");
    try w.writeAll(".version 8.0\n.target sm_90a\n.address_size 64\n\n");

    // @kernel(smem_max = N) shared-memory declarations.
    for (0..module.fn_count) |fi| {
        const f = &module.fns[fi];
        if (f.accel.is_kernel and f.accel.kernel_smem_bytes > 0) {
            try w.print(".shared .align 16 .b8 __lir_smem_{d}[{d}];\n", .{ fi, f.accel.kernel_smem_bytes });
        }
    }
    if (module.fn_count > 0) try w.writeAll("\n");

    // @vnni_dot_u8_i8 helper, emitted once when used.
    var uses_vnni = false;
    outer: for (module.fns[0..module.fn_count]) |*f| {
        for (f.blocks[0..f.block_count]) |*b| {
            for (b.insts[0..b.inst_count]) |inst| {
                if (inst.op == .call_vnni_dot) {
                    uses_vnni = true;
                    break :outer;
                }
            }
        }
    }
    if (uses_vnni) {
        try w.writeAll(
            \\.visible .func (.param .b64 lir_ret) __lir_vnni_dot_u8_i8(.param .u64 lir_x, .param .u64 lir_w, .param .u64 lir_n) {
            \\    .reg .b64 %rd<8>;
            \\    .reg .b8 %rh<2>;
            \\    .reg .pred %pp<2>;
            \\    .reg .b32 %rr<1>;
            \\    ld.param.u64 %rd0, [lir_x];
            \\    ld.param.u64 %rd1, [lir_w];
            \\    ld.param.u64 %rd2, [lir_n];
            \\    setp.lt.s64 %pp0, %rd2, 0;
            \\    @%pp0 trap;
            \\    mov.u64 %rd3, 0;
            \\    mov.u64 %rd4, 0;
            \\Lvnni_loop:
            \\    setp.ge.s64 %pp0, %rd3, %rd2;
            \\    @%pp0 bra.uni Lvnni_done;
            \\    add.s64 %rd5, %rd0, %rd3;
            \\    ld.global.u8 %rh0, [%rd5];
            \\    cvt.u64.u8 %rd6, %rh0;
            \\    add.s64 %rd5, %rd1, %rd3;
            \\    ld.global.u8 %rh1, [%rd5];
            \\    cvt.u64.u8 %rd7, %rh1;
            \\    setp.lt.s64 %pp0, %rd7, 128;
            \\    @%pp0 bra.uni Lvnni_pos;
            \\    sub.s64 %rd7, %rd7, 256;
            \\Lvnni_pos:
            \\    mul.lo.s64 %rd6, %rd6, %rd7;
            \\    add.s64 %rd4, %rd4, %rd6;
            \\    add.s64 %rd3, %rd3, 1;
            \\    bra.uni Lvnni_loop;
            \\Lvnni_done:
            \\    mov.b32 %rr0, %rd4;
            \\    cvt.s64.s32 %rd5, %rr0;
            \\    st.param.b64 [lir_ret], %rd5;
            \\    ret;
            \\}
            \\
            \\
        );
    }

    var name_buf: [128]u8 = undefined;
    for (0..module.fn_count) |fi| {
        try emitFunction(w, module, source, @intCast(fi), &name_buf);
    }

    return aw.toOwnedSlice();
}

fn emitFunction(w: anytype, module: *const IRModule, source: []const u8, fi: u32, name_buf: *[128]u8) !void {
    const f = &module.fns[fi];
    const fname = fnName(module, source, fi, name_buf);
    const is_entry = f.accel.is_kernel;
    const void_ret = f.ret_tag == ir.Tag.void_t or f.ret_tag == ir.Tag.none;

    if (f.accel.is_extern) {
        // PTX extern declaration in the same uniform .b64 ABI as the rest of
        // this module (documented; it is not the C ABI).
        if (void_ret) {
            try w.print(".extern .func {s}(", .{fname});
        } else {
            try w.print(".extern .func (.param .b64 lir_ret_{d}) {s}(", .{ fi, fname });
        }
        for (0..f.param_count) |pi| {
            if (pi > 0) try w.writeAll(", ");
            try w.print(".param .u64 lir_p{d}", .{pi});
        }
        try w.writeAll(");\n\n");
        return;
    }

    if (is_entry and !void_ret) return error.UnsupportedNvptx;
    if (f.vreg_count > MAX_VREGS) return error.UnsupportedNvptx;

    if (is_entry) {
        try w.print("// lir: @kernel cluster={d} smem_max={d}{s}\n", .{
            f.accel.kernel_cluster,
            f.accel.kernel_smem_bytes,
            if (f.accel.is_wgmma) " wgmma" else "",
        });
        try w.print(".visible .entry {s}(", .{fname});
    } else if (void_ret) {
        try w.print(".visible .func {s}(", .{fname});
    } else {
        try w.print(".visible .func (.param .b64 lir_ret_{d}) {s}(", .{ fi, fname });
    }
    for (0..f.param_count) |pi| {
        if (pi > 0) try w.writeAll(", ");
        try w.print(".param .u64 lir_p{d}", .{pi});
    }
    try w.writeAll(") {\n");

    // Register declarations.
    const nv: u32 = @max(f.vreg_count, 1);
    try w.print("    .reg .b64 %v<{d}>;\n", .{nv + 1});
    const ns: u32 = @max(f.total_locals, 1);
    try w.print("    .reg .b64 %s<{d}>;\n", .{ns + 2});
    try w.writeAll("    .reg .b64 %t<4>;\n    .reg .f64 %fd<4>;\n    .reg .f32 %f<20>;\n    .reg .pred %p<4>;\n    .reg .b32 %r32<2>;\n    .reg .b16 %r16<2>;\n    .reg .b8 %r8<2>;\n");

    // Parameter loads into slot registers.
    for (0..f.param_count) |pi| {
        const slot = f.param_slots[pi];
        try w.print("    ld.param.u64 %s{d}, [lir_p{d}];\n", .{ slot, pi });
    }
    if (is_entry and f.accel.kernel_cluster > 0) {
        // Cluster dimension is a launch property; reading the cluster id at
        // entry keeps the annotation observable in the generated PTX.
        try w.writeAll("    mov.u32 %r32_0, %clusterid.x;\n");
    }

    var consts: [MAX_TRACKED_CONSTS]?i64 = @splat(null);

    var last_was_ret = false;
    for (0..f.block_count) |bi| {
        const blk = &f.blocks[bi];
        if (bi > 0) try w.print("L{d}_{d}:\n", .{ fi, bi });
        var ii: usize = 0;
        while (ii < blk.inst_count) : (ii += 1) {
            const inst = blk.insts[ii];
            last_was_ret = inst.op == .ret;
            // f32 element load peephole: IRGen widens a 4-byte f32 load as a
            // 64-bit load followed by f32_to_f64. On device the 64-bit form
            // can read past the last element, so load exactly 4 bytes here.
            if (inst.op == .deref_load and ii + 1 < blk.inst_count) {
                const next = blk.insts[ii + 1];
                if (next.op == .f32_to_f64 and next.src1 == inst.dest) {
                    try w.print("    ld.global.u32 %r32_0, [%v{d}];\n    mov.b32 %f0, %r32_0;\n    cvt.f64.f32 %fd0, %f0;\n    mov.b64 %v{d}, %fd0;\n", .{ inst.src1, next.dest });
                    ii += 1;
                    continue;
                }
            }
            try emitInst(w, module, source, fi, f, @intCast(bi), inst, &consts);
        }
    }

    if (!last_was_ret) try w.writeAll("    ret;\n");
    try w.writeAll("}\n\n");
}

fn emitInst(
    w: anytype,
    module: *const IRModule,
    source: []const u8,
    fi: u32,
    f: *const IRFn,
    bi: u16,
    inst: IRInst,
    consts: *[MAX_TRACKED_CONSTS]?i64,
) !void {
    const d = inst.dest;
    switch (inst.op) {
        .phi, .nop, .struct_decl, .module_import => {},
        .check_ptr, .bounds_check => {
            // No lir heap-region directory exists on device; kernel pointer
            // safety is the launcher's contract (documented subset).
        },
        .const_int => {
            try w.print("    mov.u64 %v{d}, 0x{x};\n", .{ d, @as(u64, @bitCast(inst.imm)) });
            if (d < MAX_TRACKED_CONSTS) consts[d] = inst.imm;
        },
        .const_str => return error.UnsupportedNvptx,
        .copy => try w.print("    mov.b64 %v{d}, %v{d};\n", .{ d, inst.src1 }),
        .load_local => try w.print("    mov.b64 %v{d}, %s{d};\n", .{ d, inst.slot }),
        .store_local => try w.print("    mov.b64 %s{d}, %v{d};\n", .{ inst.slot, inst.src1 }),
        .alloca, .addr_of => return error.UnsupportedNvptx,
        .add => try w.print("    add.s64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.src1, inst.src2 }),
        .sub => try w.print("    sub.s64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.src1, inst.src2 }),
        .mul => try w.print("    mul.lo.s64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.src1, inst.src2 }),
        .div, .mod, .udiv, .umod => {
            const signed = inst.op == .div or inst.op == .mod;
            const is_mod = inst.op == .mod or inst.op == .umod;
            try w.print("    setp.eq.s64 %p0, %v{d}, 0;\n    @%p0 trap;\n", .{inst.src2});
            if (signed and is_mod) {
                try w.print("    rem.s64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.src1, inst.src2 });
            } else if (signed) {
                try w.print("    div.s64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.src1, inst.src2 });
            } else if (is_mod) {
                try w.print("    rem.u64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.src1, inst.src2 });
            } else {
                try w.print("    div.u64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.src1, inst.src2 });
            }
        },
        .shl => try w.print("    shl.b64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.src1, inst.src2 }),
        .shr => try w.print("    shr.s64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.src1, inst.src2 }),
        .ushr => try w.print("    shr.u64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.src1, inst.src2 }),
        .bit_and => try w.print("    and.b64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.src1, inst.src2 }),
        .bit_or => try w.print("    or.b64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.src1, inst.src2 }),
        .bit_xor => try w.print("    xor.b64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.src1, inst.src2 }),
        .bit_not => try w.print("    not.b64 %v{d}, %v{d};\n", .{ d, inst.src1 }),
        .neg => try w.print("    neg.s64 %v{d}, %v{d};\n", .{ d, inst.src1 }),
        .logic_not => {
            try w.print("    setp.eq.s64 %p0, %v{d}, 0;\n    selp.u64 %v{d}, 1, 0, %p0;\n", .{ inst.src1, d });
        },
        .cmp_eq,
        .cmp_ne,
        .cmp_lt,
        .cmp_le,
        .cmp_gt,
        .cmp_ge,
        .ucmp_lt,
        .ucmp_le,
        .ucmp_gt,
        .ucmp_ge,
        .fcmp_eq,
        .fcmp_ne,
        .fcmp_lt,
        .fcmp_le,
        .fcmp_gt,
        .fcmp_ge,
        => {
            const mop = switch (inst.op) {
                .cmp_eq, .fcmp_eq => "eq",
                .cmp_ne, .fcmp_ne => "ne",
                .cmp_lt, .ucmp_lt, .fcmp_lt => "lt",
                .cmp_le, .ucmp_le, .fcmp_le => "le",
                .cmp_gt, .ucmp_gt, .fcmp_gt => "gt",
                else => "ge",
            };
            const is_float = switch (inst.op) {
                .fcmp_eq, .fcmp_ne, .fcmp_lt, .fcmp_le, .fcmp_gt, .fcmp_ge => true,
                else => false,
            };
            const is_unsigned = switch (inst.op) {
                .ucmp_lt, .ucmp_le, .ucmp_gt, .ucmp_ge => true,
                else => false,
            };
            if (is_float) {
                try w.print("    mov.b64 %fd0, %v{d};\n    mov.b64 %fd1, %v{d};\n", .{ inst.src1, inst.src2 });
                try w.print("    setp.{s}.f64 %p0, %fd0, %fd1;\n    selp.u64 %v{d}, 1, 0, %p0;\n", .{ mop, d });
            } else {
                const ty = if (is_unsigned) "u64" else "s64";
                try w.print("    setp.{s}.{s} %p0, %v{d}, %v{d};\n    selp.u64 %v{d}, 1, 0, %p0;\n", .{ mop, ty, inst.src1, inst.src2, d });
            }
        },
        .fadd, .fsub, .fmul, .fdiv => {
            const mop = switch (inst.op) {
                .fadd => "add.f64",
                .fsub => "sub.f64",
                .fmul => "mul.f64",
                else => "div.f64",
            };
            try w.print("    mov.b64 %fd0, %v{d};\n    mov.b64 %fd1, %v{d};\n    {s} %fd2, %fd0, %fd1;\n    mov.b64 %v{d}, %fd2;\n", .{ inst.src1, inst.src2, mop, d });
        },
        .fmadd => {
            try w.print("    mov.b64 %fd0, %v{d};\n    mov.b64 %fd1, %v{d};\n    mov.b64 %fd2, %v{d};\n    fma.rn.f64 %fd3, %fd0, %fd1, %fd2;\n    mov.b64 %v{d}, %fd3;\n", .{ inst.src1, inst.src2, inst.imm, d });
        },
        .fneg => try w.print("    mov.b64 %fd0, %v{d};\n    neg.f64 %fd1, %fd0;\n    mov.b64 %v{d}, %fd1;\n", .{ inst.src1, d }),
        .itof => try w.print("    cvt.f64.s64 %fd0, %v{d};\n    mov.b64 %v{d}, %fd0;\n", .{ inst.src1, d }),
        .uitof => try w.print("    cvt.f64.u64 %fd0, %v{d};\n    mov.b64 %v{d}, %fd0;\n", .{ inst.src1, d }),
        .ftoi => try w.print("    mov.b64 %fd0, %v{d};\n    cvt.s64.f64 %v{d}, %fd0;\n", .{ inst.src1, d }),
        .ftou => try w.print("    mov.b64 %fd0, %v{d};\n    cvt.u64.f64 %v{d}, %fd0;\n", .{ inst.src1, d }),
        .f32_to_f64 => {
            try w.print("    mov.b32 %r32_0, %v{d};\n    mov.b32 %f0, %r32_0;\n    cvt.f64.f32 %fd0, %f0;\n    mov.b64 %v{d}, %fd0;\n", .{ inst.src1, d });
        },
        .f64_to_f32 => {
            try w.print("    mov.b64 %fd0, %v{d};\n    cvt.f32.f64 %f0, %fd0;\n    mov.b32 %r32_0, %f0;\n    cvt.u64.u32 %v{d}, %r32_0;\n", .{ inst.src1, d });
        },
        .f64_to_bits, .f64_from_bits => try w.print("    mov.b64 %v{d}, %v{d};\n", .{ d, inst.args[0] }),
        .sext8 => try w.print("    mov.b8 %r8_0, %v{d};\n    cvt.s64.s8 %v{d}, %r8_0;\n", .{ inst.src1, d }),
        .sext16 => try w.print("    mov.b16 %r16_0, %v{d};\n    cvt.s64.s16 %v{d}, %r16_0;\n", .{ inst.src1, d }),
        .sext32 => try w.print("    mov.b32 %r32_0, %v{d};\n    cvt.s64.s32 %v{d}, %r32_0;\n", .{ inst.src1, d }),
        .zext8 => try w.print("    mov.b8 %r8_0, %v{d};\n    cvt.u64.u8 %v{d}, %r8_0;\n", .{ inst.src1, d }),
        .zext16 => try w.print("    mov.b16 %r16_0, %v{d};\n    cvt.u64.u16 %v{d}, %r16_0;\n", .{ inst.src1, d }),
        .zext32 => try w.print("    mov.b32 %r32_0, %v{d};\n    cvt.u64.u32 %v{d}, %r32_0;\n", .{ inst.src1, d }),
        .select => try w.print("    selp.u64 %v{d}, %v{d}, %v{d}, %v{d};\n", .{ d, inst.src2, inst.args[0], inst.src1 }),
        .deref_load, .load_mem => try w.print("    ld.global.u64 %v{d}, [%v{d}];\n", .{ d, inst.src1 }),
        .deref_store, .store_mem => try w.print("    st.global.u64 [%v{d}], %v{d};\n", .{ inst.src1, inst.src2 }),
        .field_access => {
            try w.print("    add.s64 %t0, %v{d}, {d};\n    ld.global.u64 %v{d}, [%t0];\n", .{ inst.src1, inst.field_offset, d });
        },
        .field_store => {
            try w.print("    add.s64 %t0, %v{d}, {d};\n    st.global.u64 [%t0], %v{d};\n", .{ inst.src1, inst.field_offset, inst.src2 });
        },
        .jump => {
            var moves: [128]PhiMove = undefined;
            const n = collectEdgeMoves(f, bi, inst.target_block, &moves);
            try emitParallelCopy(w, moves[0..n], "    ");
            try w.print("    bra.uni L{d}_{d};\n", .{ fi, inst.target_block });
        },
        .cond_jump => {
            try w.print("    setp.ne.s64 %p0, %v{d}, 0;\n", .{inst.src1});
            var tmoves: [128]PhiMove = undefined;
            const tn = collectEdgeMoves(f, bi, inst.target_block, &tmoves);
            try emitParallelCopy(w, tmoves[0..tn], "    @%p0 ");
            try w.print("    @%p0 bra.uni L{d}_{d};\n", .{ fi, inst.target_block });
            var fmoves: [128]PhiMove = undefined;
            const fn2 = collectEdgeMoves(f, bi, inst.alt_block, &fmoves);
            try emitParallelCopy(w, fmoves[0..fn2], "    ");
            try w.print("    bra.uni L{d}_{d};\n", .{ fi, inst.alt_block });
        },
        .ret => {
            if (f.accel.is_kernel) {
                try w.writeAll("    ret;\n");
            } else if (f.ret_tag == ir.Tag.void_t or f.ret_tag == ir.Tag.none) {
                try w.writeAll("    ret;\n");
            } else {
                try w.print("    st.param.b64 [lir_ret_{d}], %v{d};\n    ret;\n", .{ fi, inst.src1 });
            }
        },
        .unreachable_trap => try w.writeAll("    trap;\n"),
        .call => try emitCall(w, module, source, inst),
        .call_vnni_dot => {
            try w.print("    call (%t0), __lir_vnni_dot_u8_i8, (%v{d}, %v{d}, %v{d});\n    mov.b64 %v{d}, %t0;\n", .{ inst.args[0], inst.args[1], inst.args[2], d });
        },
        .call_wgmma_mma => try emitWgmma(w, inst, consts),
        .call_cluster_sync => try w.writeAll("    barrier.cluster.arrive.aligned;\n    barrier.cluster.wait.aligned;\n"),
        .call_dsmem_map => try w.print("    mapa.shared::cluster.u64 %v{d}, %v{d}, %v{d};\n", .{ d, inst.args[0], inst.args[1] }),
        .call_dsmem_store_f32 => try w.print("    mov.b64 %fd0, %v{d};\n    cvt.f32.f64 %f0, %fd0;\n    st.shared::cluster.f32 [%v{d}], %f0;\n", .{ inst.args[1], inst.args[0] }),
        .call_dsmem_load_f32 => try w.print("    ld.shared::cluster.f32 %f0, [%v{d}];\n    cvt.f64.f32 %fd0, %f0;\n    mov.b64 %v{d}, %fd0;\n", .{ inst.args[0], d }),
        .call_read_byte => try w.print("    ld.global.u8 %r8_0, [%v{d}];\n    cvt.u64.u8 %v{d}, %r8_0;\n", .{ inst.args[0], d }),
        .call_write_byte => try w.print("    mov.b8 %r8_0, %v{d};\n    st.global.u8 [%v{d}], %r8_0;\n", .{ inst.args[1], inst.args[0] }),
        .call_read_u32 => try w.print("    ld.global.u32 %r32_0, [%v{d}];\n    cvt.u64.u32 %v{d}, %r32_0;\n", .{ inst.args[0], d }),
        .call_write_u32 => try w.print("    mov.b32 %r32_0, %v{d};\n    st.global.u32 [%v{d}], %r32_0;\n", .{ inst.args[1], inst.args[0] }),
        .call_read_u64 => try w.print("    ld.global.u64 %v{d}, [%v{d}];\n", .{ d, inst.args[0] }),
        .call_write_u64 => try w.print("    st.global.u64 [%v{d}], %v{d};\n", .{ inst.args[0], inst.args[1] }),
        else => return error.UnsupportedNvptx,
    }
}

fn emitCall(w: anytype, module: *const IRModule, source: []const u8, inst: IRInst) !void {
    if (inst.callee_fn_idx < 0) return error.UnsupportedNvptx;
    const ci: u32 = @intCast(inst.callee_fn_idx);
    if (ci >= module.fn_count) return error.UnsupportedNvptx;
    const callee = &module.fns[ci];
    if (callee.accel.is_kernel) return error.UnsupportedNvptx; // launch roots are not callable
    var name_buf: [128]u8 = undefined;
    const cname = fnName(module, source, ci, &name_buf);
    // Copy the name: fnName may reuse the caller's buffer on the fallback path.
    var fixed: [128]u8 = undefined;
    const name_copy = fixed[0..@min(cname.len, fixed.len)];
    @memcpy(name_copy, cname[0..name_copy.len]);

    const void_ret = callee.ret_tag == ir.Tag.void_t or callee.ret_tag == ir.Tag.none;
    if (void_ret) {
        try w.print("    call {s}, (", .{name_copy});
    } else {
        try w.print("    call (%t0), {s}, (", .{name_copy});
    }
    for (0..inst.arg_count) |ai| {
        if (ai > 0) try w.writeAll(", ");
        try w.print("%v{d}", .{inst.args[ai]});
    }
    try w.writeAll(");\n");
    if (!void_ret and inst.dest != 0) {
        try w.print("    mov.b64 %v{d}, %t0;\n", .{inst.dest});
    }
}

fn emitWgmma(w: anytype, inst: IRInst, consts: *[MAX_TRACKED_CONSTS]?i64) !void {
    const scale_v = inst.args[3];
    const scale = if (scale_v < MAX_TRACKED_CONSTS) consts[scale_v] else null;
    const scale_d = scale orelse return error.UnsupportedNvptx;
    if (scale_d != 0 and scale_d != 1) return error.UnsupportedNvptx;
    const acc = inst.args[2];
    // Load this thread's 16-register .f32 accumulator fragment.
    for (0..16) |i| {
        try w.print("    add.s64 %t0, %v{d}, {d};\n    ld.global.f32 %f{d}, [%t0];\n", .{ acc, i * 4, i });
    }
    try w.writeAll("    wgmma.fence.sync.aligned;\n");
    try w.writeAll("    wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {");
    for (0..16) |i| {
        if (i > 0) try w.writeAll(", ");
        try w.print("%f{d}", .{i});
    }
    try w.print("}}, %v{d}, %v{d}, {d}, 1, 1, 0, 0;\n", .{ inst.args[0], inst.args[1], scale_d });
    try w.writeAll("    wgmma.commit_group.sync.aligned;\n    wgmma.wait_group.sync.aligned 0;\n");
    for (0..16) |i| {
        try w.print("    add.s64 %t0, %v{d}, {d};\n    st.global.f32 [%t0], %f{d};\n", .{ acc, i * 4, i });
    }
    try w.print("    mov.u64 %v{d}, 0;\n", .{inst.dest});
}
