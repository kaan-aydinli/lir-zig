// Native x86-64 loop vectorization. The pass recognizes fully-proven f64
// elementwise-add, AXPY, dot-reduction, and Noema shifted-exp/store/sum idioms; every unsupported
// loop remains scalar. The default keeps exact AXPY rounding and dot order;
// `--fast-math` opts eligible AXPY/dot loops into FMA and reassociation. Both
// modes retain runtime CPU dispatch, bounds checks, overlap handling, and scalar
// tails/fallbacks. Explicit vector builtins retain their existing semantics.

const std = @import("std");
const ir = @import("kor/ir.zig");

const IROp = ir.IROp;
const IRInst = ir.IRInst;
const IRBlock = ir.IRBlock;
const IRFn = ir.IRFn;
const IRModule = ir.IRModule;

const MAX_TRACKED_VREGS = 4096;
const MAX_PREDS = 32;
const MIN_VECTOR_TRIP_COUNT: i64 = 8;

/// Minimum trip count worth vectorizing in one function. An `@simd(N)`
/// annotation is the programmer asserting that N-wide vector setup pays off
/// in this function, so it replaces the default threshold of 8; every other
/// dispatch guard (bounds, overlap, scalar fallback) is unchanged.
pub fn minTripCount(f: *const IRFn) i64 {
    const w = f.accel.simd_width;
    if (w >= 4 and w <= 64) return @intCast(w);
    return MIN_VECTOR_TRIP_COUNT;
}
const MAX_SAFE_TRIP_COUNT: i64 = @as(i64, 1) << 59;

const DefInfo = struct {
    count: u8 = 0,
    block: u16 = 0,
    inst: u16 = 0,
};

const VectorLoopKind = enum { add, axpy, scaled_axpy, dot, scaled_dot, exp_sum };

const VectorLoop = struct {
    kind: VectorLoopKind,
    preheader: u16,
    header: u16,
    body: u16,
    guard: u16,
    exit: u16,
    induction: u16,
    bound: u16,
    dst: u16,
    scale: u16,
    scale2: u16 = 0,
    src: u16,
    src2: u16 = 0,
    accumulator: u16 = 0,
    exp_fn_idx: i32 = -1,
};

pub const Stats = struct {
    functions: u32 = 0,
    loops: u32 = 0,
};

fn successors(block: *const IRBlock, out: *[2]u16) u8 {
    if (block.inst_count == 0) return 0;
    const term = block.insts[block.inst_count - 1];
    return switch (term.op) {
        .jump => blk: {
            out[0] = term.target_block;
            break :blk 1;
        },
        .cond_jump => blk: {
            out[0] = term.target_block;
            if (term.alt_block == term.target_block) break :blk 1;
            out[1] = term.alt_block;
            break :blk 2;
        },
        else => 0,
    };
}

fn buildDefs(f: *const IRFn, defs: *[MAX_TRACKED_VREGS]DefInfo) void {
    @memset(defs, .{});
    for (0..f.block_count) |bi| {
        const block = &f.blocks[bi];
        for (0..block.inst_count) |ii| {
            const inst = block.insts[ii];
            const d = inst.dest;
            if (d == 0 or d >= MAX_TRACKED_VREGS) continue;
            if (defs[d].count < 2) {
                defs[d].count += 1;
                defs[d].block = @intCast(bi);
                defs[d].inst = @intCast(ii);
            }
        }
    }
}

fn definitionInBlock(f: *const IRFn, block_idx: u16, vreg: u16) ?IRInst {
    if (block_idx >= f.block_count or vreg == 0) return null;
    const block = &f.blocks[block_idx];
    var found: ?IRInst = null;
    for (0..block.inst_count) |ii| {
        const inst = block.insts[ii];
        if (inst.dest == vreg) found = inst;
    }
    return found;
}

fn isFunctionNamed(module: *const IRModule, fn_idx: i32, name: []const u8) bool {
    if (fn_idx < 0 or @as(u32, @intCast(fn_idx)) >= module.fn_count) return false;
    const f = &module.fns[@intCast(fn_idx)];
    const source = module.sourceFor(f.source_id, "");
    const start: usize = f.name_start;
    const len: usize = f.name_len;
    return start <= source.len and len <= source.len - start and
        std.mem.eql(u8, source[start..][0..len], name);
}

fn isNv3ExpCall(module: *const IRModule, inst: IRInst) bool {
    return inst.op == .call and inst.arg_count == 1 and isFunctionNamed(module, inst.callee_fn_idx, "nv3_exp");
}

fn constantValue(f: *const IRFn, defs: *const [MAX_TRACKED_VREGS]DefInfo, vreg: u16) ?i64 {
    var current = vreg;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        if (current == 0) return 0;
        if (current >= MAX_TRACKED_VREGS or defs[current].count != 1) return null;
        const def = f.blocks[defs[current].block].insts[defs[current].inst];
        switch (def.op) {
            .const_int => return def.imm,
            .copy => current = def.src1,
            else => return null,
        }
    }
    return null;
}

fn constantInBlock(f: *const IRFn, defs: *const [MAX_TRACKED_VREGS]DefInfo, block_idx: u16, vreg: u16) ?i64 {
    if (block_idx >= f.block_count or vreg == 0) return if (vreg == 0) 0 else null;
    const block = &f.blocks[block_idx];
    var found: ?i64 = null;
    for (0..block.inst_count) |ii| {
        const inst = block.insts[ii];
        if (inst.dest != vreg) continue;
        found = switch (inst.op) {
            .const_int => inst.imm,
            .copy => constantValue(f, defs, inst.src1),
            else => null,
        };
    }
    return found;
}

fn invariantVreg(defs: *const [MAX_TRACKED_VREGS]DefInfo, vreg: u16, loop_blocks: *const [ir.MAX_BLOCKS_PER_FN]bool) bool {
    return vreg > 0 and vreg < MAX_TRACKED_VREGS and defs[vreg].count == 1 and !loop_blocks[defs[vreg].block];
}

fn readsVreg(inst: IRInst, vreg: u16) bool {
    if (inst.src1 == vreg or inst.src2 == vreg) return true;
    for (inst.args[0..@min(inst.arg_count, inst.args.len)]) |arg| {
        if (arg == vreg) return true;
    }
    return false;
}

fn findAxpyAddress(f: *const IRFn, body_idx: u16, address_vreg: u16, offset_vreg: u16) ?u16 {
    const address_def = definitionInBlock(f, body_idx, address_vreg) orelse return null;
    if (address_def.op != .add and address_def.op != .call_ptr_add) return null;
    const lhs = if (address_def.op == .call_ptr_add) address_def.args[0] else address_def.src1;
    const rhs = if (address_def.op == .call_ptr_add) address_def.args[1] else address_def.src2;
    if (lhs == offset_vreg and rhs != offset_vreg) return rhs;
    if (rhs == offset_vreg and lhs != offset_vreg) return lhs;
    return null;
}

/// True when block `idx` is a bounds-hoist guard block: the hoist pass splices
/// a `bounds_hoist_guard` verifier onto a loop's entry edge, placing it in its
/// own block that ends in a plain `jump` to the (shifted) header. Such a block
/// is structurally transparent — the real preheader and its entry test sit
/// behind it — so the vectorizer must look through it.
fn isHoistGuardBlock(f: *const IRFn, idx: u16) bool {
    if (idx >= f.block_count) return false;
    const blk = &f.blocks[idx];
    if (blk.inst_count == 0) return false;
    if (blk.insts[blk.inst_count - 1].op != .jump) return false;
    for (0..blk.inst_count) |ii| {
        if (blk.insts[ii].op == .bounds_hoist_guard) return true;
    }
    return false;
}

/// True when control from block `blk` reaches `header_idx` directly, or via a
/// chain of bounds-hoist guard blocks (each jumping straight to the header).
fn leadsToHeader(f: *const IRFn, blk: u16, header_idx: u16) bool {
    if (blk == header_idx) return true;
    if (blk >= f.block_count) return false;
    const b = &f.blocks[blk];
    if (b.inst_count == 0) return false;
    const term = b.insts[b.inst_count - 1];
    if (term.op != .jump) return false;
    return isHoistGuardBlock(f, blk) and term.target_block == header_idx;
}

/// Follow any bounds-hoist guard blocks sitting between `start` and the header,
/// returning the block whose terminator is the actual entry test (the real
/// preheader). The guard block's single predecessor is that preheader.
fn followHoistGuards(
    f: *const IRFn,
    start: u16,
    header_idx: u16,
    cfg_preds: *const [ir.MAX_BLOCKS_PER_FN][MAX_PREDS]u16,
    pred_counts: *const [ir.MAX_BLOCKS_PER_FN]u8,
) ?u16 {
    var cur = start;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        if (cur >= f.block_count) return null;
        if (!isHoistGuardBlock(f, cur)) return cur;
        if (pred_counts[cur] != 1) return null;
        const p = cfg_preds[cur][0];
        if (p == cur or p == header_idx) return null;
        cur = p;
    }
    return null;
}

fn findVectorLoop(
    module: *const IRModule,
    f: *const IRFn,
    defs: *const [MAX_TRACKED_VREGS]DefInfo,
    cfg_preds: *const [ir.MAX_BLOCKS_PER_FN][MAX_PREDS]u16,
    pred_counts: *const [ir.MAX_BLOCKS_PER_FN]u8,
    loop_blocks: *[ir.MAX_BLOCKS_PER_FN]bool,
) ?VectorLoop {
    if (f.block_count < 3 or f.block_count > 128 or f.vreg_count >= MAX_TRACKED_VREGS) return null;

    for (0..f.block_count) |body_usize| {
        const body_idx: u16 = @intCast(body_usize);
        const body = &f.blocks[body_idx];
        if (body.inst_count < 10) continue;
        const term = body.insts[body.inst_count - 1];
        if (term.op != .cond_jump or term.target_block == term.alt_block) continue;

        const backedge_options = [_]struct { header: u16, exit: u16 }{
            .{ .header = term.target_block, .exit = term.alt_block },
            .{ .header = term.alt_block, .exit = term.target_block },
        };
        for (backedge_options) |edge| {
            const header_idx = edge.header;
            const exit_idx = edge.exit;
            // `cond_jump` takes its target on true. This matcher only handles
            // the canonical signed `i < n` loop with the true edge returning
            // to the header; accepting an inverted edge or <= would change the
            // trip count by one.
            if (term.target_block != header_idx or term.alt_block != exit_idx) continue;
            // Rotated loops put the entry test in the preheader and the
            // latch test at the end of the body, so the body is its own
            // header (a single self-looping block). The non-rotated form has
            // a separate header block that tests and then enters the body.
            const rotated = header_idx == body_idx;
            if (header_idx >= f.block_count or exit_idx >= f.block_count or
                exit_idx == body_idx or pred_counts[header_idx] != 2 or
                (!rotated and pred_counts[body_idx] != 1))
            {
                continue;
            }
            if (!rotated and cfg_preds[body_idx][0] != header_idx) continue;
            if (body.insts[body.inst_count - 1].src1 == 0) continue;

            var guard_idx: u16 = body_idx;
            if (!rotated) {
                const header = &f.blocks[header_idx];
                if (header.inst_count == 0) continue;
                const header_term = header.insts[header.inst_count - 1];
                if (header_term.op != .cond_jump or header_term.target_block == header_term.alt_block) continue;
                const body_is_target = header_term.target_block == body_idx;
                const body_is_alt = header_term.alt_block == body_idx;
                if (!body_is_target and !body_is_alt) continue;
                guard_idx = if (body_is_target) header_term.alt_block else header_term.target_block;
                if (guard_idx >= f.block_count or guard_idx == exit_idx) continue;
                const guard = &f.blocks[guard_idx];
                if (guard.inst_count == 0 or guard.insts[guard.inst_count - 1].op != .unreachable_trap) continue;
                if (pred_counts[guard_idx] != 1 or cfg_preds[guard_idx][0] != header_idx) continue;
            }
            @memset(loop_blocks, false);
            loop_blocks[header_idx] = true;
            loop_blocks[body_idx] = true;
            if (!rotated) loop_blocks[guard_idx] = true;

            var preheader_idx: ?u16 = null;
            for (0..pred_counts[header_idx]) |pi| {
                const pred = cfg_preds[header_idx][pi];
                if (pred != body_idx) {
                    if (preheader_idx != null) {
                        preheader_idx = null;
                        break;
                    }
                    preheader_idx = pred;
                }
            }
            const pre_idx0 = preheader_idx orelse continue;
            // A bounds-hoist guard block may sit between the real preheader and
            // the header; follow through it(them) to the entry test.
            const pre_idx = followHoistGuards(f, pre_idx0, header_idx, cfg_preds, pred_counts) orelse continue;
            if (pre_idx >= f.block_count or pre_idx == exit_idx or pre_idx >= exit_idx) continue;
            const preheader = &f.blocks[pre_idx];
            if (preheader.inst_count == 0) continue;
            const pre_term = preheader.insts[preheader.inst_count - 1];
            if (pre_term.op != .cond_jump or pre_term.target_block == pre_term.alt_block) continue;
            // The loop edge reaches the header directly or through a hoist guard.
            if (!leadsToHeader(f, pre_term.target_block, header_idx) and
                !leadsToHeader(f, pre_term.alt_block, header_idx)) continue;
            const pre_loop_is_target = leadsToHeader(f, pre_term.target_block, header_idx);
            const pre_exit = if (pre_loop_is_target) pre_term.alt_block else pre_term.target_block;
            if (!pre_loop_is_target or pre_exit != exit_idx) continue;

            // Identify the counted induction variable from the post-increment
            // condition at the tail of the scalar body.
            const cmp = definitionInBlock(f, body_idx, term.src1) orelse continue;
            if (cmp.op != .cmp_lt) continue;
            const induction = cmp.src1;
            const bound = cmp.src2;
            if (induction == 0 or bound == 0 or induction >= MAX_TRACKED_VREGS or bound >= MAX_TRACKED_VREGS) continue;
            const iv_update = definitionInBlock(f, body_idx, induction) orelse continue;
            if (iv_update.op != .copy or defs[induction].count != 2) continue;
            const step_vreg = iv_update.src1;
            const step_inst = definitionInBlock(f, body_idx, step_vreg) orelse continue;
            if (step_inst.op != .add) continue;
            const step_value = if (step_inst.src1 == induction)
                constantValue(f, defs, step_inst.src2)
            else if (step_inst.src2 == induction)
                constantValue(f, defs, step_inst.src1)
            else
                null;
            if (step_value == null or step_value.? != 1) continue;
            if (constantInBlock(f, defs, pre_idx, induction) == null or constantInBlock(f, defs, pre_idx, induction).? != 0) continue;
            if (defs[induction].block != pre_idx and defs[induction].block != body_idx) continue;

            // A preheader guard must bypass the loop for non-positive lengths;
            // the scalar body tests its trip condition after the first iteration.
            const entry_cmp = definitionInBlock(f, pre_idx, pre_term.src1) orelse continue;
            const entry_zero = if (entry_cmp.src1 == bound)
                constantInBlock(f, defs, pre_idx, entry_cmp.src2)
            else if (entry_cmp.src2 == bound)
                constantInBlock(f, defs, pre_idx, entry_cmp.src1)
            else
                null;
            const entry_is_positive = switch (entry_cmp.op) {
                .cmp_gt => entry_cmp.src1 == bound and entry_zero != null and entry_zero.? == 0,
                .cmp_lt => entry_cmp.src2 == bound and entry_zero != null and entry_zero.? == 0,
                else => false,
            };
            if (!entry_is_positive or !invariantVreg(defs, bound, loop_blocks)) continue;

            // Do not install a dispatch for statically short loops: the scalar
            // loop is already the cheapest path, and the guards would only add
            // overhead. Dynamic bounds retain the checked scalar fallback below.
            const static_bound = constantValue(f, defs, bound) orelse constantInBlock(f, defs, pre_idx, bound);
            if (static_bound) |trip_count| {
                if (trip_count < minTripCount(f) or trip_count > MAX_SAFE_TRIP_COUNT) continue;
            }

            // The memory expressions must be exactly [base + induction*8].
            // Accept AXPY, a zero-seeded dot reduction, or the specific Noema
            // shifted-exp/store/source-order-sum idiom; all other effects stay
            // scalar.
            var offset_vreg: ?u16 = null;
            var load_a: ?u16 = null;
            var load_b: ?u16 = null;
            var mul_vreg: ?u16 = null;
            var first_mul_vreg: ?u16 = null;
            var add_vreg: ?u16 = null;
            var exp_sub_vreg: ?u16 = null;
            var exp_call: ?IRInst = null;
            var address_a: ?u16 = null;
            var address_b: ?u16 = null;
            var store_address: ?u16 = null;
            var store_value: ?u16 = null;
            var accumulator: ?u16 = null;
            var store_count: u8 = 0;
            var load_count: u8 = 0;
            var fmul_count: u8 = 0;
            var fadd_count: u8 = 0;
            var fsub_count: u8 = 0;
            var loop_add_count: u8 = 0;
            var induction_copy_count: u8 = 0;
            var accumulator_copy_count: u8 = 0;
            var cmp_count: u8 = 0;
            var shl_count: u8 = 0;
            var valid_body = true;

            for (0..body.inst_count - 1) |ii| {
                const inst = body.insts[ii];
                switch (inst.op) {
                    .shl => {
                        if (inst.src1 != induction or constantValue(f, defs, inst.src2) != 3 or offset_vreg != null) {
                            valid_body = false;
                            break;
                        }
                        offset_vreg = inst.dest;
                        shl_count += 1;
                    },
                    .add => {
                        if (inst.dest == step_vreg) {
                            loop_add_count += 1;
                        } else if (inst.src1 == induction or inst.src2 == induction) {
                            // The scaled induction is only permitted as the
                            // input to the two pointer expressions.
                            valid_body = false;
                            break;
                        }
                    },
                    .deref_load, .load_mem => {
                        load_count += 1;
                        if (load_count == 1) {
                            load_a = inst.dest;
                            address_a = inst.src1;
                        } else if (load_count == 2) {
                            load_b = inst.dest;
                            address_b = inst.src1;
                        } else {
                            valid_body = false;
                            break;
                        }
                    },
                    .fmul => {
                        if (fmul_count == 0) first_mul_vreg = inst.dest;
                        mul_vreg = inst.dest;
                        fmul_count += 1;
                        if (fmul_count > 2) {
                            valid_body = false;
                            break;
                        }
                    },
                    .fadd => {
                        add_vreg = inst.dest;
                        fadd_count += 1;
                    },
                    .fsub => {
                        exp_sub_vreg = inst.dest;
                        fsub_count += 1;
                        if (fsub_count != 1) {
                            valid_body = false;
                            break;
                        }
                    },
                    .call => {
                        if (exp_call != null or !isNv3ExpCall(module, inst)) {
                            valid_body = false;
                            break;
                        }
                        exp_call = inst;
                    },
                    .deref_store, .store_mem => {
                        store_count += 1;
                        if (store_count != 1) {
                            valid_body = false;
                            break;
                        }
                        store_address = inst.src1;
                        store_value = inst.src2;
                    },
                    .copy => {
                        if (inst.dest == induction) {
                            induction_copy_count += 1;
                        } else if (add_vreg != null and inst.src1 == add_vreg.? and accumulator == null) {
                            accumulator = inst.dest;
                            accumulator_copy_count += 1;
                        } else {
                            valid_body = false;
                            break;
                        }
                    },
                    .cmp_lt, .ucmp_lt, .cmp_le, .ucmp_le => {
                        if (inst.dest == term.src1) cmp_count += 1 else {
                            valid_body = false;
                            break;
                        }
                    },
                    .const_int => {}, // dead/constant-only IR produced by local lowering
                    .nop => {},
                    // Safety guards are value-neutral: the vector path proves
                    // both full spans before touching memory (the native
                    // lowering emits its own checks), and the scalar tail keeps
                    // these original guards. `bounds_check` is the inline
                    // ud2-behind-branch guard; the `shr` that feeds one is the
                    // shift-overflow guard for `[base + i*8]`. Neither value is
                    // observable by the loop's result, and the vector dispatch
                    // has already established the trip count is in range.
                    .bounds_check => {},
                    .shr => {},

                    else => {
                        valid_body = false;
                        break;
                    },
                }
            }
            const is_exp_sum = exp_call != null;
            const is_vector_add = store_count == 1 and !is_exp_sum and fsub_count == 0 and fmul_count == 0;
            const is_axpy = store_count == 1 and !is_exp_sum and fsub_count == 0 and fmul_count == 1;
            const is_scaled_axpy = store_count == 1 and !is_exp_sum and fsub_count == 0 and fmul_count == 2;
            const is_dot = store_count == 0 and exp_call == null and fsub_count == 0 and fmul_count == 1;
            const is_scaled_dot = store_count == 0 and exp_call == null and fsub_count == 0 and fmul_count == 2;
            if (!valid_body or shl_count != 1 or load_count == 0 or store_count > 1 or
                fadd_count != 1 or loop_add_count != 1 or induction_copy_count != 1 or
                cmp_count != 1 or (!is_vector_add and !is_axpy and !is_scaled_axpy and !is_dot and !is_scaled_dot and !is_exp_sum))
            {
                continue;
            }
            if ((is_vector_add or is_axpy or is_scaled_axpy) and (load_count != 2 or accumulator_copy_count != 0 or exp_call != null)) continue;
            if ((is_dot or is_scaled_dot) and (accumulator_copy_count != 1 or accumulator == null)) continue;
            if (is_exp_sum and (load_count != 1 or accumulator_copy_count != 1 or accumulator == null or fmul_count != 0 or fsub_count != 1 or store_address == null or store_value == null)) continue;
            if (offset_vreg == null or load_a == null or address_a == null or add_vreg == null) continue;
            if ((is_axpy or is_scaled_axpy) and (load_b == null or address_b == null or mul_vreg == null)) continue;
            if ((is_dot or is_scaled_dot) and mul_vreg == null) continue;
            if (is_scaled_dot and (load_count != 2 or address_b == null or first_mul_vreg == null)) continue;

            const add_inst = definitionInBlock(f, body_idx, add_vreg.?) orelse continue;
            var vector_kind: VectorLoopKind = .axpy;
            var dst_base: u16 = 0;
            var src_base: u16 = 0;
            var src2_base: u16 = 0;
            var scale: u16 = 0;
            var scale2: u16 = 0;
            var accumulator_vreg: u16 = 0;
            var exp_fn_idx: i32 = -1;
            if (is_vector_add) {
                if (store_address == null or store_value.? != add_vreg.?) continue;
                const lhs_address = if (add_inst.src1 == load_a.?) address_a.? else if (add_inst.src1 == load_b.?) address_b.? else continue;
                const rhs_address = if (add_inst.src2 == load_a.?) address_a.? else if (add_inst.src2 == load_b.?) address_b.? else continue;
                dst_base = findAxpyAddress(f, body_idx, store_address.?, offset_vreg.?) orelse continue;
                src_base = findAxpyAddress(f, body_idx, lhs_address, offset_vreg.?) orelse continue;
                src2_base = findAxpyAddress(f, body_idx, rhs_address, offset_vreg.?) orelse continue;
                vector_kind = .add;
            } else if (is_axpy) {
                const mul_inst = definitionInBlock(f, body_idx, mul_vreg.?) orelse continue;
                // AXPY must compute old_dst + (scale * src) and store it back
                // to the exact destination address.
                if (add_inst.src1 != load_a.? and add_inst.src2 != load_a.?) continue;
                const product_other = if (add_inst.src1 == mul_vreg.?) add_inst.src2 else if (add_inst.src2 == mul_vreg.?) add_inst.src1 else continue;
                if (product_other != load_a.? or store_address.? != address_a.? or store_value.? != add_vreg.?) continue;
                scale = if (mul_inst.src1 == load_b.?) mul_inst.src2 else if (mul_inst.src2 == load_b.?) mul_inst.src1 else continue;
                if (!invariantVreg(defs, scale, loop_blocks)) continue;
                vector_kind = .axpy;
            } else if (is_scaled_axpy) {
                const first_mul = definitionInBlock(f, body_idx, first_mul_vreg orelse continue) orelse continue;
                const final_mul = definitionInBlock(f, body_idx, mul_vreg.?) orelse continue;
                const dst_is_a = store_address.? == address_a.?;
                const dst_is_b = store_address.? == address_b.?;
                if (!dst_is_a and !dst_is_b) continue;
                const dst_load = if (dst_is_a) load_a.? else load_b.?;
                const src_load = if (dst_is_a) load_b.? else load_a.?;
                const src_address = if (dst_is_a) address_b.? else address_a.?;
                if (store_value.? != add_vreg.? or add_inst.src1 != dst_load or add_inst.src2 != mul_vreg.?) continue;
                if (first_mul.src2 != src_load or final_mul.src1 != first_mul.dest) continue;
                scale = first_mul.src1;
                scale2 = final_mul.src2;
                if (!invariantVreg(defs, scale, loop_blocks) or !invariantVreg(defs, scale2, loop_blocks)) continue;
                vector_kind = .scaled_axpy;
                dst_base = findAxpyAddress(f, body_idx, store_address.?, offset_vreg.?) orelse continue;
                src_base = findAxpyAddress(f, body_idx, src_address, offset_vreg.?) orelse continue;
            } else if (is_dot) {
                const mul_inst = definitionInBlock(f, body_idx, mul_vreg.?) orelse continue;
                // A zero-seeded reduction must carry exactly one accumulator
                // through the copy following the multiply-add.
                accumulator_vreg = accumulator.?;
                if (accumulator_vreg == induction or defs[accumulator_vreg].count != 2) continue;
                if (constantInBlock(f, defs, pre_idx, accumulator_vreg) == null or constantInBlock(f, defs, pre_idx, accumulator_vreg).? != 0) continue;
                const fadd_is_recurrence =
                    (add_inst.src1 == accumulator_vreg and add_inst.src2 == mul_vreg.?) or
                    (add_inst.src2 == accumulator_vreg and add_inst.src1 == mul_vreg.?);
                if (!fadd_is_recurrence) continue;
                const second_load = load_b orelse load_a.?;
                const mul_reads_a = mul_inst.src1 == load_a.? or mul_inst.src2 == load_a.?;
                const mul_reads_b = mul_inst.src1 == second_load or mul_inst.src2 == second_load;
                if (!mul_reads_a or !mul_reads_b) continue;
                vector_kind = .dot;
            } else if (is_scaled_dot) {
                const first_mul = definitionInBlock(f, body_idx, first_mul_vreg.?) orelse continue;
                const final_mul = definitionInBlock(f, body_idx, mul_vreg.?) orelse continue;
                accumulator_vreg = accumulator.?;
                if (accumulator_vreg == induction or defs[accumulator_vreg].count != 2) continue;
                if (constantInBlock(f, defs, pre_idx, accumulator_vreg) == null or constantInBlock(f, defs, pre_idx, accumulator_vreg).? != 0) continue;
                // Only accept the source-order form (scale * a[i]) * b[i].
                // The emitter performs both multiplies in that order before
                // adding each product to the scalar accumulator.
                if (first_mul.src2 != load_a.? or final_mul.src1 != first_mul_vreg.? or final_mul.src2 != load_b.?) continue;
                scale = first_mul.src1;
                if (!invariantVreg(defs, scale, loop_blocks)) continue;
                if (add_inst.src1 != accumulator_vreg or add_inst.src2 != mul_vreg.?) continue;
                vector_kind = .scaled_dot;
            } else {
                const sub_vreg = exp_sub_vreg orelse continue;
                const call_inst = exp_call.?;
                const sub_inst = definitionInBlock(f, body_idx, sub_vreg) orelse continue;
                if (sub_inst.src1 != load_a.? or call_inst.args[0] != sub_vreg) continue;
                if (store_address == null or store_value.? != call_inst.dest) continue;
                scale = sub_inst.src2;
                if (!invariantVreg(defs, scale, loop_blocks)) continue;
                accumulator_vreg = accumulator.?;
                if (accumulator_vreg == induction or defs[accumulator_vreg].count != 2) continue;
                if (constantInBlock(f, defs, pre_idx, accumulator_vreg) == null or constantInBlock(f, defs, pre_idx, accumulator_vreg).? != 0) continue;
                const fadd_is_recurrence =
                    (add_inst.src1 == accumulator_vreg and add_inst.src2 == call_inst.dest) or
                    (add_inst.src2 == accumulator_vreg and add_inst.src1 == call_inst.dest);
                if (!fadd_is_recurrence) continue;
                exp_fn_idx = call_inst.callee_fn_idx;
                if (!isFunctionNamed(module, exp_fn_idx, "nv3_exp")) continue;
                vector_kind = .exp_sum;
            }

            const offset_def = definitionInBlock(f, body_idx, offset_vreg.?) orelse continue;
            if (offset_def.op != .shl or offset_def.src1 != induction or constantValue(f, defs, offset_def.src2) != 3) continue;
            if (is_exp_sum) {
                dst_base = findAxpyAddress(f, body_idx, store_address.?, offset_vreg.?) orelse continue;
                src_base = findAxpyAddress(f, body_idx, address_a.?, offset_vreg.?) orelse continue;
            } else if (!is_scaled_axpy and !is_vector_add) {
                // Elementwise add resolved dst/lhs/rhs from the store and both
                // loads above. Keep those three bases distinct; the generic
                // AXPY/dot path below only has two operands.
                dst_base = findAxpyAddress(f, body_idx, address_a.?, offset_vreg.?) orelse continue;
                if (is_axpy or is_scaled_axpy or is_dot or is_scaled_dot) {
                    if (address_b) |addr_b| {
                        src_base = findAxpyAddress(f, body_idx, addr_b, offset_vreg.?) orelse continue;
                    } else if (is_dot) {
                        // `a[i] * a[i]` loads one element twice; the scalar
                        // loop was folded to a single load, so the source is
                        // the same base as the destination side.
                        src_base = dst_base;
                    } else {
                        continue;
                    }
                } else if (load_b) |load| {
                    _ = load;
                    src_base = findAxpyAddress(f, body_idx, address_b.?, offset_vreg.?) orelse continue;
                } else {
                    src_base = dst_base;
                }
            }
            if (!invariantVreg(defs, dst_base, loop_blocks) or !invariantVreg(defs, src_base, loop_blocks) or
                (vector_kind == .add and !invariantVreg(defs, src2_base, loop_blocks))) continue;

            // Reject a source/destination base derived from the induction
            // variable through aliases; otherwise address matching could have
            // accidentally accepted loop-varying memory.
            if (dst_base == induction or src_base == induction or (vector_kind == .add and src2_base == induction)) continue;

            // Ensure no loop-carried body value other than the induction is
            // written by this loop. (The exact body whitelist above protects
            // effects; this also prevents a second accumulator recurrence.)
            for (0..body.inst_count - 1) |ii| {
                const d = body.insts[ii].dest;
                if (d != 0 and d < MAX_TRACKED_VREGS and d != induction and d != accumulator_vreg and defs[d].count > 1) {
                    valid_body = false;
                    break;
                }
            }
            if (!valid_body) continue;

            // The vector path skips the induction updates and does not execute
            // loop-body temporaries. Only a dot accumulator is explicitly
            // redefined by the vector call; reject every other body value that
            // escapes, including the induction variable itself.
            var unsupported_escape = false;
            for (0..f.block_count) |outside_bi| {
                if (outside_bi == pre_idx or outside_bi == header_idx or outside_bi == body_idx or outside_bi == guard_idx) continue;
                const outside = &f.blocks[outside_bi];
                for (0..outside.inst_count) |ii| {
                    const inst = outside.insts[ii];
                    if (readsVreg(inst, induction)) {
                        unsupported_escape = true;
                        break;
                    }
                    for (0..body.inst_count - 1) |body_ii| {
                        const d = body.insts[body_ii].dest;
                        if (d == 0 or d == accumulator_vreg) continue;
                        if (readsVreg(inst, d)) {
                            unsupported_escape = true;
                            break;
                        }
                    }
                    if (unsupported_escape) break;
                }
                if (unsupported_escape) break;
            }
            if (unsupported_escape) continue;

            // The fast edge adds one predecessor to the loop exit. Without a
            // dedicated incoming value, an exit phi cannot be preserved.
            if (pred_counts[exit_idx] >= MAX_PREDS) continue;
            var exit_has_phi = false;
            for (0..f.blocks[exit_idx].inst_count) |ii| {
                if (f.blocks[exit_idx].insts[ii].op == .phi) {
                    exit_has_phi = true;
                    break;
                }
            }
            if (exit_has_phi) continue;

            var pre_target_matches = false;
            if (pre_loop_is_target) pre_target_matches = leadsToHeader(f, pre_term.target_block, header_idx) else pre_target_matches = leadsToHeader(f, pre_term.alt_block, header_idx);
            if (!pre_target_matches) continue;
            return .{
                .kind = vector_kind,
                .preheader = pre_idx,
                .header = header_idx,
                .body = body_idx,
                .guard = guard_idx,
                .exit = exit_idx,
                .induction = induction,
                .bound = bound,
                .dst = dst_base,
                .scale = scale,
                .scale2 = scale2,
                .src = src_base,
                .src2 = src2_base,
                .accumulator = accumulator_vreg,
                .exp_fn_idx = exp_fn_idx,
            };
        }
    }
    return null;
}

fn insertBlocksBefore(f: *IRFn, before_idx: u16, count: u16) bool {
    const old_count = f.block_count;
    if (before_idx > old_count or count == 0 or old_count + count > f.blocks.len) return false;
    for (f.blocks[0..old_count]) |*block| {
        if (@as(usize, block.inst_count) > block.insts.len) return false;
        for (block.insts[0..block.inst_count]) |inst| {
            if (inst.op == .phi and @as(usize, inst.arg_count) > inst.phi_blocks.len) return false;
        }
    }

    const insertion_idx: usize = before_idx;
    const insert_count: usize = count;
    var bi: usize = old_count;
    while (bi > insertion_idx) {
        bi -= 1;
        f.blocks[bi + insert_count] = f.blocks[bi];
    }
    f.block_count = old_count + count;
    for (0..f.block_count) |block_idx| {
        f.blocks[block_idx].label = @intCast(block_idx);
    }

    // The newly-created gap contains undefined storage until the caller fills
    // it. Remap edges only in the original blocks on either side of that gap.
    for (0..old_count) |old_idx| {
        const block_idx = if (old_idx < insertion_idx) old_idx else old_idx + insert_count;
        var block = &f.blocks[block_idx];
        for (0..block.inst_count) |ii| {
            var inst = &block.insts[ii];
            if (inst.op == .jump or inst.op == .cond_jump) {
                if (inst.target_block >= before_idx) inst.target_block += count;
                if (inst.op == .cond_jump and inst.alt_block >= before_idx) inst.alt_block += count;
            }
            if (inst.op == .phi) {
                for (0..inst.arg_count) |ai| {
                    if (inst.phi_blocks[ai] >= before_idx) inst.phi_blocks[ai] += count;
                }
            }
        }
    }
    return true;
}

fn vectorizeFunction(module: *const IRModule, f: *IRFn, fast_math: bool) u32 {
    if (f.block_count < 3 or f.block_count > 128 or f.vreg_count == 0 or f.vreg_count >= MAX_TRACKED_VREGS) return 0;

    var vectorized_loops: u32 = 0;
    while (vectorized_loops < 8) {
        // Leave room for the single range-check dispatch and vector block.
        if (f.block_count > 126 or f.vreg_count > std.math.maxInt(u16) - 4 or f.vreg_count > MAX_TRACKED_VREGS - 4) break;

        var cfg_preds: [ir.MAX_BLOCKS_PER_FN][MAX_PREDS]u16 = undefined;
        var pred_counts: [ir.MAX_BLOCKS_PER_FN]u8 = @splat(0);
        var preds_valid = true;
        for (0..f.block_count) |bi| {
            var succs: [2]u16 = undefined;
            const n = successors(&f.blocks[bi], &succs);
            for (0..n) |si| {
                const succ = succs[si];
                if (succ >= f.block_count) continue;
                if (pred_counts[succ] >= MAX_PREDS) {
                    preds_valid = false;
                    break;
                }
                cfg_preds[succ][pred_counts[succ]] = @intCast(bi);
                pred_counts[succ] += 1;
            }
            if (!preds_valid) break;
        }
        if (!preds_valid) break;

        var defs: [MAX_TRACKED_VREGS]DefInfo = undefined;
        buildDefs(f, &defs);
        var loop_blocks: [ir.MAX_BLOCKS_PER_FN]bool = @splat(false);
        const candidate = findVectorLoop(module, f, &defs, &cfg_preds, &pred_counts, &loop_blocks) orelse break;

        // Keep both unsafe huge counts and short, setup-dominated loops scalar.
        // Only a positive count in [MIN_VECTOR_TRIP_COUNT, 2^59] reaches SIMD.
        if (candidate.exit <= candidate.preheader or f.block_count + 2 > 128) break;
        const preheader = candidate.preheader;
        const pre_block = &f.blocks[preheader];
        if (pre_block.inst_count == 0) break;
        const pre_term_before_insert = pre_block.insts[pre_block.inst_count - 1];
        if (pre_term_before_insert.op != .cond_jump or
            !leadsToHeader(f, pre_term_before_insert.target_block, candidate.header)) break;

        // A loop-header phi keeps the preheader value on the dispatch edge.
        // Validate that mapping before mutating the block array.
        var header_phis_valid = true;
        for (0..f.blocks[candidate.header].inst_count) |ii| {
            const phi = f.blocks[candidate.header].insts[ii];
            if (phi.op != .phi) continue;
            var has_preheader = false;
            for (0..phi.arg_count) |ai| {
                if (phi.phi_blocks[ai] == preheader) has_preheader = true;
            }
            if (!has_preheader) {
                header_phis_valid = false;
                break;
            }
        }
        if (!header_phis_valid) break;

        const inserted_at = candidate.exit;
        if (!insertBlocksBefore(f, inserted_at, 2)) break;

        const block_shift: u16 = 2;
        const header = candidate.header + @as(u16, @intFromBool(candidate.header >= inserted_at)) * block_shift;
        const exit = candidate.exit + block_shift;
        const dispatch = inserted_at;
        const vector_block = inserted_at + 1;
        const scalar_header = header;
        const min_trip_vreg = f.vreg_count;
        const trip_delta_vreg = f.vreg_count + 1;
        const max_delta_vreg = f.vreg_count + 2;
        const fits_vreg = f.vreg_count + 3;
        f.vreg_count += 4;

        // The preheader already proves `bound > 0`. Therefore
        // `bound - MIN_VECTOR_TRIP_COUNT <= MAX_SAFE_TRIP_COUNT - MIN...`
        // as an unsigned comparison is one range check for [32, 2^59]. A
        // short positive count underflows and fails this comparison.
        const min_trip = minTripCount(f);
        f.blocks[dispatch] = .{ .label = dispatch, .inst_count = 5 };
        f.blocks[dispatch].insts[0] = .{ .op = .const_int, .dest = min_trip_vreg, .imm = min_trip };
        f.blocks[dispatch].insts[1] = .{ .op = .sub, .dest = trip_delta_vreg, .src1 = candidate.bound, .src2 = min_trip_vreg };
        f.blocks[dispatch].insts[2] = .{ .op = .const_int, .dest = max_delta_vreg, .imm = MAX_SAFE_TRIP_COUNT - min_trip };
        f.blocks[dispatch].insts[3] = .{ .op = .ucmp_le, .dest = fits_vreg, .src1 = trip_delta_vreg, .src2 = max_delta_vreg };
        f.blocks[dispatch].insts[4] = .{ .op = .cond_jump, .src1 = fits_vreg, .target_block = vector_block, .alt_block = scalar_header };

        var vector_args: [8]u16 = @splat(0);
        f.blocks[vector_block] = .{ .label = vector_block, .inst_count = 2 };
        if (candidate.kind == .add) {
            vector_args[0] = candidate.dst;
            vector_args[1] = candidate.src;
            vector_args[2] = candidate.src2;
            vector_args[3] = candidate.bound;
            // Internal mode 5 is an exact elementwise f64 add with checked spans.
            f.blocks[vector_block].insts[0] = .{ .op = .call_vec_axpy, .imm = 5, .args = vector_args, .arg_count = 4 };
        } else if (candidate.kind == .axpy) {
            vector_args[0] = candidate.dst;
            vector_args[1] = candidate.scale;
            vector_args[2] = candidate.src;
            vector_args[3] = candidate.bound;
            // Exact mode uses separate multiply/add rounding. The opt-in fast
            // mode uses FMA (one final rounding), which may change the last bits.
            f.blocks[vector_block].insts[0] = .{ .op = .call_vec_axpy, .imm = if (fast_math) 1 else 2, .args = vector_args, .arg_count = 4 };
        } else if (candidate.kind == .scaled_axpy) {
            vector_args[0] = candidate.dst;
            vector_args[1] = candidate.scale;
            vector_args[2] = candidate.src;
            vector_args[3] = candidate.scale2;
            vector_args[4] = candidate.bound;
            f.blocks[vector_block].insts[0] = .{ .op = .call_vec_axpy, .imm = 4, .args = vector_args, .arg_count = 5 };
        } else if (candidate.kind == .dot) {
            vector_args[0] = candidate.dst;
            vector_args[1] = candidate.src;
            vector_args[2] = candidate.bound;
            // Exact mode keeps the source reduction order; fast mode uses two
            // independent FMA accumulators and a tree reduction.
            f.blocks[vector_block].insts[0] = .{ .op = .call_vec_dot, .dest = candidate.accumulator, .imm = if (fast_math) 1 else 2, .args = vector_args, .arg_count = 3 };
        } else if (candidate.kind == .scaled_dot) {
            vector_args[0] = candidate.dst;
            vector_args[1] = candidate.src;
            vector_args[2] = candidate.scale;
            vector_args[3] = candidate.bound;
            f.blocks[vector_block].insts[0] = .{ .op = .call_vec_dot, .dest = candidate.accumulator, .imm = 3, .args = vector_args, .arg_count = 4 };
        } else {
            vector_args[0] = candidate.src;
            vector_args[1] = candidate.dst;
            vector_args[2] = candidate.scale;
            vector_args[3] = candidate.bound;
            f.blocks[vector_block].insts[0] = .{
                .op = .call_vec_exp_sum,
                .dest = candidate.accumulator,
                .callee_fn_idx = candidate.exp_fn_idx,
                .args = vector_args,
                .arg_count = 4,
            };
        }
        f.blocks[vector_block].insts[1] = .{ .op = .jump, .target_block = exit };

        // The dispatch is now the scalar loop's entry predecessor; replacing
        // that phi edge preserves the value selected by the preheader.
        for (0..f.blocks[header].inst_count) |ii| {
            var phi = &f.blocks[header].insts[ii];
            if (phi.op != .phi) continue;
            var replaced_predecessor = false;
            for (0..phi.arg_count) |ai| {
                if (phi.phi_blocks[ai] == preheader) {
                    phi.phi_blocks[ai] = dispatch;
                    replaced_predecessor = true;
                }
            }
            std.debug.assert(replaced_predecessor);
        }

        // The old true edge targeted the scalar header (possibly through a
        // bounds-hoist guard block); the checked dispatch keeps a scalar edge
        // for out-of-range and short-trip-count loops.
        var pre_term = &f.blocks[preheader].insts[f.blocks[preheader].inst_count - 1];
        std.debug.assert(pre_term.op == .cond_jump and leadsToHeader(f, pre_term.target_block, header));
        pre_term.target_block = dispatch;
        vectorized_loops += 1;
    }
    return vectorized_loops;
}

pub fn vectorizeNativeWithFastMath(module: *IRModule, fast_math: bool) Stats {
    var stats: Stats = .{};
    for (module.fns[0..module.fn_count]) |*f| {
        const loops = vectorizeFunction(module, f, fast_math);
        if (loops > 0) {
            stats.functions += 1;
            stats.loops += loops;
        }
    }
    return stats;
}

pub fn vectorizeNative(module: *IRModule) Stats {
    return vectorizeNativeWithFastMath(module, false);
}
